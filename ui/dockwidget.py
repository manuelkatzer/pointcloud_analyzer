# -*- coding: utf-8 -*-
import math
import os
from contextlib import contextmanager

import numpy as np
from qgis.PyQt import QtWidgets, uic
from qgis.PyQt.QtCore import QTimer, pyqtSignal
from qgis.PyQt.QtWidgets import QApplication, QMessageBox
from qgis.core import (
    QgsProject, QgsPointCloudLayer, QgsCoordinateTransform, QgsRectangle,
)

from ..viewer.loader import PointcloudLoaderThread
from ..viewer.processor import PointcloudProcessor
from ..viewer.scene_controller import ViewerSceneController
from ..viewer.models import ViewerSelection
from .canvas_preview import CanvasPreviewController
from .box_editing_mixin import BoxEditingMixin
from .detection_layer_mixin import DetectionLayerMixin
from .layout_mixin import UiLayoutMixin

FORM_CLASS, _ = uic.loadUiType(os.path.join(
    os.path.dirname(__file__), 'dockwidget_base.ui'))


class PointcloudDockWidget(UiLayoutMixin, DetectionLayerMixin, BoxEditingMixin, QtWidgets.QDockWidget, FORM_CLASS):

    closingPlugin = pyqtSignal()

    def __init__(self, iface=None, parent=None):
        super().__init__(parent)
        self.setupUi(self)
        self.resize(900, 700)
        self.setMinimumHeight(180)
        self.viewportContainer.setMinimumHeight(120)

        self._iface = iface
        self._loader_thread = None
        self._pending_sources = []
        self._loaded_chunks = []
        self._display_point_budget = PointcloudProcessor.MAX_DISPLAY_POINTS
        self._display_xyz = None
        self._display_rgb = None
        self._display_layers = []
        self._display_bounds = None
        self._centroid = None
        self._overlay_origin = None
        self._has_rgb = False
        self._viewer_click_mode = 'select'
        self._attribute_dialogs = []

        # Track connected detection layer visibility signals
        self._detection_visibility_connections = {}

        # Box editing state
        self._edit_panel = None
        self._panel_docked = False
        self._selected_layer_id = None
        self._selected_feature_id = None
        self._selection = ViewerSelection()
        self._placement_action = None  # 'add' or 'reposition'
        self._active_target_layer_id = None
        self._viewer_checked_states = {}
        self._unscoped_layer_ids = set()
        self._show_full_resolution = False
        self._last_view_sync_state = None
        self._last_manual_view_down_canvas_state = None
        self._last_manual_view_down_camera_state = None
        self._transform_cache = {}
        self._layer_tree_signal_connections = []
        self._pending_layer_tree_refresh = False
        self._updating_project_tree_visibility = 0

        # Sync guard: counter-based, never gets stuck (see _sync_guard)
        self._suppress_sync = 0

        # Edit session: wraps an entire drag sequence or panel editing session
        # in a single QGIS EditCommand for clean undo support
        self._edit_session = None
        self._connected_map_tool = None
        self._selection_guard_depth = 0

        self._install_internal_splitter()
        self._install_scope_toolbar()
        self._install_layer_tree()
        self._install_viewport_area()
        self._canvas_preview = CanvasPreviewController(
            self._iface.mapCanvas() if self._iface is not None else None
        )

        self._scene_controller = ViewerSceneController(self._iface, self)
        self._scene_controller.status_changed.connect(self._on_scene_status_changed)
        self._scene_controller.progress_changed.connect(self.progressBar.setValue)
        self._scene_controller.loading_changed.connect(self._on_scene_loading_changed)
        self._scene_controller.point_cloud_ready.connect(self._on_scene_point_cloud_ready)
        self._scene_controller.scope_changed.connect(self._on_scope_changed)
        self._scene_controller.load_failed.connect(self._on_load_error)

        # Populate color mode combo
        self.comboColorMode.addItems(['RGB', 'Höhe', 'Einfarbig'])
        self.checkFullResolution.toggled.connect(self._on_full_resolution_toggled)

        # Connect signals
        self.btnRefresh.clicked.connect(self._on_refresh)
        self.btnDisplay.clicked.connect(self._on_display)
        self.btnAddBox.clicked.connect(self._on_add_box)
        self.btnViewerSelect.clicked.connect(self._on_viewer_select_mode_requested)
        self.btnViewerIdentify.clicked.connect(self._on_viewer_identify_mode_requested)
        self.sliderPointSize.valueChanged.connect(self._on_point_size_changed)
        self.comboColorMode.currentIndexChanged.connect(self._on_color_mode_changed)
        self.btnViewDown.clicked.connect(self._on_view_down_requested)
        self.btnViewUp.clicked.connect(self._on_view_up_requested)
        self.spinScopeMargin.valueChanged.connect(self._scene_controller.set_margin)
        self.btnFitScope.clicked.connect(self.viewer.fit_to_scope)
        self.btnFitSelection.clicked.connect(self.viewer.fit_to_selection)
        self.btnResetView.clicked.connect(self.viewer.reset_camera)

        # 3D viewer signals
        self.viewer.box_selected.connect(self._on_viewer_box_selected)
        self.viewer.box_placement_requested.connect(self._on_viewer_placement)
        self.viewer.handle_drag_started.connect(self._on_handle_drag_started)
        self.viewer.handle_dragging.connect(self._on_handle_drag_update)
        self.viewer.handle_drag_done.connect(self._on_handle_drag_finished)

        # Listen for layer changes in the project
        QgsProject.instance().layersAdded.connect(self._refresh_layer_list)
        QgsProject.instance().layersAdded.connect(self._on_layers_added)
        QgsProject.instance().layersRemoved.connect(self._refresh_layer_list)
        QgsProject.instance().layersRemoved.connect(self._on_layers_removed)
        self._connect_project_layer_tree_signals()

        self._iface.mapCanvas().mapToolSet.connect(self._on_map_tool_set)
        QApplication.instance().focusChanged.connect(self._on_focus_changed)
        self._on_map_tool_set(self._iface.mapCanvas().mapTool())

        # Initial population
        self._check_for_new_detection_layers()
        self._refresh_layer_list()
        self._scene_controller.sync_scope_from_canvas(force=True)
        self._set_viewer_click_mode('select')

        # CHANGED: show the separate 3D-viewer window the first time the
        # dock is created, next to wherever the dock itself ends up.
        self.show_viewer_window()

    # ------------------------------------------------------------------
    # Layer list management
    # ------------------------------------------------------------------

    def _refresh_layer_list(self, *args):
        """Populate the layer tree with point cloud and detection layers."""
        if self._active_target_layer_id is None:
            active_layer = self._iface.activeLayer() if self._iface is not None else None
            if self._layer_supports_box_editing(active_layer):
                self._active_target_layer_id = active_layer.id()
        self._layer_tree_bridge.refresh(
            checked_states=self._viewer_checked_states,
            active_target_id=self._active_target_layer_id,
            load_states=self._scene_controller.load_states,
        )
        self._update_layer_action_buttons()
        self._on_layer_selection_changed()
        self._update_add_box_button()

    def _get_checked_layer_ids(self, layer_type='pointcloud'):
        """Return list of layer IDs that are checked, filtered by type."""
        return self._layer_tree_bridge.checked_layer_ids(layer_type)

    def _current_overlay_origin(self):
        if self._centroid is not None:
            return self._centroid
        return self._overlay_origin

    def _ensure_overlay_origin(self):
        if self._centroid is not None:
            return self._centroid
        if self._overlay_origin is None:
            self._overlay_origin = self._compute_detection_origin()
        return self._overlay_origin

    def _compute_detection_origin(self):
        layer_ids = list(self._get_checked_layer_ids('detection'))
        if self._selected_layer_id is not None and self._selected_layer_id not in layer_ids:
            layer_ids.append(self._selected_layer_id)
        if not layer_ids:
            layer_ids = [
                layer.id()
                for layer in QgsProject.instance().mapLayers().values()
                if self._is_detection_layer(layer)
            ]

        min_x = min_y = min_z = None
        max_x = max_y = max_z = None
        for layer_id in layer_ids:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer is None or not self._is_detection_layer(layer):
                continue

            extent = layer.extent()
            if extent is not None and not extent.isEmpty():
                x0 = float(extent.xMinimum())
                y0 = float(extent.yMinimum())
                x1 = float(extent.xMaximum())
                y1 = float(extent.yMaximum())
                min_x = x0 if min_x is None else min(min_x, x0)
                min_y = y0 if min_y is None else min(min_y, y0)
                max_x = x1 if max_x is None else max(max_x, x1)
                max_y = y1 if max_y is None else max(max_y, y1)

            fields = layer.fields()
            min_z_idx = fields.lookupField('min_z')
            max_z_idx = fields.lookupField('max_z')
            if min_z_idx < 0 and max_z_idx < 0:
                continue
            for feature in layer.getFeatures():
                if not feature.isValid():
                    continue
                feature_min_z = feature['min_z'] if min_z_idx >= 0 else None
                feature_max_z = feature['max_z'] if max_z_idx >= 0 else None
                if feature_min_z is not None:
                    feature_min_z = float(feature_min_z)
                    min_z = feature_min_z if min_z is None else min(min_z, feature_min_z)
                if feature_max_z is not None:
                    feature_max_z = float(feature_max_z)
                    max_z = feature_max_z if max_z is None else max(max_z, feature_max_z)

        if min_x is None or min_y is None or max_x is None or max_y is None:
            return None

        if min_z is None or max_z is None:
            min_z = 0.0
            max_z = 0.0

        return np.array([
            (min_x + max_x) / 2.0,
            (min_y + max_y) / 2.0,
            (min_z + max_z) / 2.0,
        ], dtype=np.float64)

    def _set_selected_layers_checked(self, checked):
        self._set_group_nodes_checked(self._layer_tree_bridge.selected_group_nodes(), checked)
        self._set_layer_ids_checked(self._layer_tree_bridge.selected_layer_ids(), checked)

    def _set_all_layers_checked(self, checked):
        self._set_group_nodes_checked(self._layer_tree_bridge.group_nodes(), checked)
        self._set_layer_ids_checked(self._layer_tree_bridge.layer_ids(), checked)

    def _set_group_nodes_checked(self, group_nodes, checked):
        for group_node in group_nodes:
            self._set_project_tree_node_checked(group_node.tree_node, checked)

    def _set_layer_ids_checked(self, layer_ids, checked):
        for layer_id in layer_ids:
            node = self._layer_tree_bridge.node(layer_id)
            if node is None:
                continue
            self._layer_tree_bridge.set_checked_state(layer_id, checked)
            self._on_viewer_layer_check_changed(layer_id, checked, node.layer_type)
        self._update_layer_action_buttons()

    def _update_layer_action_buttons(self, *args):
        selected_ids = self._layer_tree_bridge.selected_layer_ids() if hasattr(self, '_layer_tree_bridge') else []
        all_ids = self._layer_tree_bridge.layer_ids() if hasattr(self, '_layer_tree_bridge') else []
        has_selection = len(selected_ids) > 0
        has_layers = len(all_ids) > 0
        self.btnCheckSelectedLayers.setEnabled(has_selection)
        self.btnUncheckSelectedLayers.setEnabled(has_selection)
        self.btnCheckAllLayers.setEnabled(has_layers)
        self.btnUncheckAllLayers.setEnabled(has_layers)

    def _on_layer_selection_changed(self, *args):
        """Enable/disable display button based on the active viewer sources."""
        self.btnDisplay.setEnabled(self._has_viewer_sources())

    def _has_viewer_sources(self):
        return (
            len(self._get_checked_layer_ids('pointcloud')) > 0
            or len(self._get_checked_layer_ids('detection')) > 0
        )

    def _on_viewer_layer_check_changed(self, layer_id, checked, layer_type):
        self._viewer_checked_states[layer_id] = bool(checked)
        if layer_type == 'pointcloud':
            self._scene_controller.set_checked_layer_ids(self._get_checked_layer_ids('pointcloud'))
            self._on_layer_selection_changed()
            return

        visible = bool(checked)
        if visible and not self.viewer.has_overlay(layer_id):
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer is not None:
                self._sync_detection_layer(layer)
        self.viewer.set_detection_visible(layer_id, visible)
        self._on_layer_selection_changed()

        tree_root = QgsProject.instance().layerTreeRoot()
        tree_layer = tree_root.findLayer(layer_id)
        if tree_layer:
            self._set_project_tree_node_checked(tree_layer, visible)

    def _on_viewer_group_check_changed(self, tree_node, checked, layer_type):
        self._set_project_tree_node_checked(tree_node, checked)

    def _set_active_target_layer(self, layer_id):
        layer = QgsProject.instance().mapLayer(layer_id)
        if not self._layer_supports_box_editing(layer):
            return
        self._active_target_layer_id = layer_id
        self._layer_tree_bridge.set_active_target(layer_id)

    def _on_isolate_layer_requested(self, layer_id):
        node = self._layer_tree_bridge.node(layer_id)
        if node is None:
            return
        target_type = node.layer_type
        for other_id, other_node in list(self._layer_tree_bridge.nodes().items()):
            checked = other_id == layer_id if other_node.layer_type == target_type else other_node.checked_for_viewer
            self._viewer_checked_states[other_id] = checked
            self._layer_tree_bridge.set_checked_state(other_id, checked)
            self._on_viewer_layer_check_changed(other_id, checked, other_node.layer_type)
        if target_type == 'pointcloud':
            self._on_display()

    def _on_scope_layer_requested(self, layer_id):
        self._unscoped_layer_ids.discard(layer_id)
        self._scene_controller.set_unscoped_layers(self._unscoped_layer_ids)
        if layer_id in self._viewer_checked_states:
            self._viewer_checked_states[layer_id] = True
        layer = QgsProject.instance().mapLayer(layer_id)
        if isinstance(layer, QgsPointCloudLayer):
            self._scene_controller.reload_scoped_once(self._get_checked_layer_ids('pointcloud'))
        elif layer is not None and self._is_detection_layer(layer):
            self._scene_controller.sync_scope_from_canvas(force=True)
            self._sync_detection_layer(layer)

    def _on_show_all_layer_requested(self, layer_id):
        self._unscoped_layer_ids.add(layer_id)
        self._scene_controller.set_unscoped_layers(self._unscoped_layer_ids)
        layer = QgsProject.instance().mapLayer(layer_id)
        if isinstance(layer, QgsPointCloudLayer):
            self._scene_controller.reload(force_scope_refresh=False)
        elif layer is not None and self._is_detection_layer(layer):
            self._sync_detection_layer(layer)

    def _primary_pointcloud_layer(self):
        checked_ids = self._get_checked_layer_ids('pointcloud')
        for layer_id in checked_ids:
            layer = QgsProject.instance().mapLayer(layer_id)
            if isinstance(layer, QgsPointCloudLayer):
                return layer
        return None

    def _transform_canvas_extent_to_pointcloud_extent(self, extent):
        canvas = self._iface.mapCanvas() if self._iface is not None else None
        if canvas is None or extent is None:
            return extent

        primary_layer = self._primary_pointcloud_layer()
        pointcloud_crs = primary_layer.crs() if primary_layer is not None else canvas.mapSettings().destinationCrs()
        canvas_crs = canvas.mapSettings().destinationCrs()
        if pointcloud_crs is None or canvas_crs is None or pointcloud_crs == canvas_crs:
            return extent

        key = (canvas_crs.authid(), pointcloud_crs.authid())
        transform = self._transform_cache.get(key)
        if transform is None:
            transform = QgsCoordinateTransform(canvas_crs, pointcloud_crs, QgsProject.instance().transformContext())
            self._transform_cache[key] = transform
        return transform.transformBoundingBox(extent)

    def _build_canvas_view_state(self):
        if self._centroid is None:
            return None

        canvas = self._iface.mapCanvas() if self._iface is not None else None
        if canvas is None:
            return None

        extent = canvas.extent()
        if extent is None or extent.isEmpty():
            return None

        extent = self._transform_canvas_extent_to_pointcloud_extent(extent)
        cx_off, cy_off, _cz_off = self._centroid
        center_z = self._display_center_z()
        return {
            'center_x': (float(extent.xMinimum()) + float(extent.xMaximum())) / 2.0 - cx_off,
            'center_y': (float(extent.yMinimum()) + float(extent.yMaximum())) / 2.0 - cy_off,
            'width': max(float(extent.width()), 1.0),
            'height': max(float(extent.height()), 1.0),
            'center_z': center_z,
            'rotation_deg': float(canvas.rotation()) if hasattr(canvas, 'rotation') else 0.0,
        }

    @staticmethod
    def _rotation_delta_deg(a, b):
        return abs(((float(a) - float(b) + 180.0) % 360.0) - 180.0)

    def _view_state_changed_significantly(self, new_state):
        old_state = self._last_view_sync_state
        if old_state is None:
            return True

        span = max(
            float(old_state['width']),
            float(old_state['height']),
            float(new_state['width']),
            float(new_state['height']),
            1.0,
        )
        center_threshold = max(span * 0.01, 0.25)
        zoom_threshold = 0.02
        rotation_threshold = 0.35

        dx = abs(float(new_state['center_x']) - float(old_state['center_x']))
        dy = abs(float(new_state['center_y']) - float(old_state['center_y']))
        zoom_dx = abs(math.log(max(float(new_state['width']), 1.0) / max(float(old_state['width']), 1.0)))
        zoom_dy = abs(math.log(max(float(new_state['height']), 1.0) / max(float(old_state['height']), 1.0)))
        rotation_delta = self._rotation_delta_deg(new_state['rotation_deg'], old_state['rotation_deg'])

        return (
            dx >= center_threshold
            or dy >= center_threshold
            or zoom_dx >= zoom_threshold
            or zoom_dy >= zoom_threshold
            or rotation_delta >= rotation_threshold
        )

    def _sync_view_from_canvas(self, force=False, update_status=False):
        view_state = self._build_canvas_view_state()
        if view_state is None:
            return
        if not force and not self._view_state_changed_significantly(view_state):
            return

        canvas = self._iface.mapCanvas() if self._iface is not None else None
        self.viewer.set_map_synced_top_down_view(
            view_state['center_x'],
            view_state['center_y'],
            view_state['width'],
            view_state['height'],
            center_z=view_state['center_z'],
            map_rotation_deg=view_state['rotation_deg'],
        )
        self._last_view_sync_state = dict(view_state)
        if canvas is not None:
            extent = canvas.extent()
            self._last_manual_view_down_canvas_state = {
                'extent': QgsRectangle(extent.xMinimum(), extent.yMinimum(), extent.xMaximum(), extent.yMaximum()),
                'rotation_deg': float(canvas.rotation()) if hasattr(canvas, 'rotation') else 0.0,
            }
            self._last_manual_view_down_camera_state = self.viewer.current_camera_state()
        if update_status:
            self.labelStatus.setText('3D-Ansicht aus 2D-Kartenausschnitt übernommen')

    @staticmethod
    def _camera_states_match(current_state, reference_state):
        if current_state is None or reference_state is None:
            return False

        center_tol = 0.05
        distance_tol = max(reference_state['distance'] * 0.005, 0.1)
        angle_tol = 0.15
        return (
            abs(float(current_state['center_x']) - float(reference_state['center_x'])) <= center_tol
            and abs(float(current_state['center_y']) - float(reference_state['center_y'])) <= center_tol
            and abs(float(current_state['center_z']) - float(reference_state['center_z'])) <= center_tol
            and abs(float(current_state['distance']) - float(reference_state['distance'])) <= distance_tol
            and PointcloudDockWidget._rotation_delta_deg(current_state['azimuth'], reference_state['azimuth']) <= angle_tol
            and abs(float(current_state['elevation']) - float(reference_state['elevation'])) <= angle_tol
        )

    def _on_view_down_requested(self):
        self._sync_view_from_canvas(force=True, update_status=True)

    def _on_view_up_requested(self):
        if self._centroid is None:
            return

        canvas = self._iface.mapCanvas() if self._iface is not None else None
        if canvas is None:
            return

        current_camera_state = self.viewer.current_camera_state()
        if self._camera_states_match(current_camera_state, self._last_manual_view_down_camera_state):
            cached_canvas_state = self._last_manual_view_down_canvas_state
            if cached_canvas_state is not None:
                self._scene_controller.push_ignore_canvas_events()
                try:
                    if hasattr(canvas, 'setRotation'):
                        canvas.setRotation(float(cached_canvas_state['rotation_deg']))
                    canvas.setExtent(cached_canvas_state['extent'])
                    canvas.refresh()
                    self._last_view_sync_state = self._build_canvas_view_state()
                finally:
                    self._scene_controller.pop_ignore_canvas_events()
                self.labelStatus.setText('2D-Kartenausschnitt aus 3D-Ansicht übernommen')
                return

        primary_layer = self._primary_pointcloud_layer()
        pointcloud_crs = primary_layer.crs() if primary_layer is not None else canvas.mapSettings().destinationCrs()
        canvas_crs = canvas.mapSettings().destinationCrs()

        cx_off, cy_off, _cz_off = self._centroid
        top_down_extent = self.viewer.current_top_down_extent()
        if top_down_extent is not None:
            world_rect = QgsRectangle(
                top_down_extent['xmin'] + cx_off,
                top_down_extent['ymin'] + cy_off,
                top_down_extent['xmax'] + cx_off,
                top_down_extent['ymax'] + cy_off,
            )
            map_rotation = float(top_down_extent['rotation_deg'])
        else:
            plane_z = self._display_center_z()
            bounds = self.viewer.current_view_bounds_on_plane(plane_z=plane_z)
            if bounds is None:
                return
            mins, maxs = bounds
            world_rect = QgsRectangle(
                mins[0] + cx_off,
                mins[1] + cy_off,
                maxs[0] + cx_off,
                maxs[1] + cy_off,
            )
            map_rotation = float(canvas.rotation()) if hasattr(canvas, 'rotation') else 0.0
        if pointcloud_crs is not None and canvas_crs is not None and pointcloud_crs != canvas_crs:
            transform = QgsCoordinateTransform(pointcloud_crs, canvas_crs, QgsProject.instance().transformContext())
            world_rect = transform.transformBoundingBox(world_rect)

        self._scene_controller.push_ignore_canvas_events()
        try:
            if hasattr(canvas, 'setRotation'):
                canvas.setRotation(map_rotation)
            canvas.setExtent(world_rect)
            canvas.refresh()
            self._last_view_sync_state = self._build_canvas_view_state()
        finally:
            self._scene_controller.pop_ignore_canvas_events()
        self.labelStatus.setText('2D-Kartenausschnitt aus 3D-Ansicht übernommen')

    # ------------------------------------------------------------------
    # Point cloud loading
    # ------------------------------------------------------------------

    def _on_display(self):
        """Load and display checked layers in the 3D viewer."""
        self._show_full_resolution = bool(self.checkFullResolution.isChecked())
        self._scene_controller.set_show_full_resolution(self._show_full_resolution)
        pointcloud_ids = self._get_checked_layer_ids('pointcloud')
        if not pointcloud_ids:
            self._display_detection_layers_only()
            return

        self._scene_controller.set_checked_layer_ids(pointcloud_ids)
        self._scene_controller.reload(force_scope_refresh=True)
        # CHANGED: make sure the viewer window is visible whenever the
        # user actually asks to display something in it.
        self.show_viewer_window()

    def _display_detection_layers_only(self, fit_camera=True):
        detection_ids = self._get_checked_layer_ids('detection')
        self.viewer.set_point_clouds([], float(self.sliderPointSize.value()), fit_camera=False)
        self._display_xyz = None
        self._display_rgb = None
        self._display_layers = []
        self._has_rgb = False
        self._centroid = self._compute_detection_origin()
        self._overlay_origin = None
        self._display_bounds = None
        self._last_view_sync_state = None
        self._scene_controller.set_checked_layer_ids([])

        self._sync_all_detection_layers()
        self._apply_detection_visibility_from_tree()

        overlay_ids = detection_ids or None
        self._display_bounds = self.viewer._overlay_bounds(overlay_ids=overlay_ids, visible_only=True)
        if fit_camera:
            self.viewer.fit_to_overlays(overlay_ids=overlay_ids, visible_only=True)
        self._refresh_layer_list()
        self._update_detection_only_viewer_status(detection_ids)

        object_count = sum(len(self.viewer._overlay_boxes.get(layer_id, [])) for layer_id in detection_ids)
        if object_count > 0:
            self._finish_loading(f'{object_count:,} Objekte im Viewer')
        else:
            self._finish_loading('Keine Objektlayer für den Viewer aktiviert')

    def _load_next_source(self):
        """Load the next source file in the queue."""
        if not self._pending_sources:
            self._combine_and_display()
            return

        source = self._pending_sources.pop(0)
        remaining = len(self._pending_sources)
        total = remaining + len(self._loaded_chunks) + 1
        current = len(self._loaded_chunks) + 1
        mode_text = 'volle Auflösung' if self._show_full_resolution else 'reduzierte Anzeige'
        self.labelStatus.setText(f'Lade Datei {current}/{total} ({mode_text})...')

        self._loader_thread = PointcloudLoaderThread(
            source, max_points=self._display_point_budget, parent=self
        )
        self._loader_thread.progress.connect(self._on_load_progress)
        self._loader_thread.finished_loading.connect(self._on_chunk_loaded)
        self._loader_thread.error_occurred.connect(self._on_load_error)
        self._loader_thread.start()

    def _on_load_progress(self, value):
        total_files = len(self._loaded_chunks) + len(self._pending_sources) + 1
        current_file = len(self._loaded_chunks)
        overall = int((current_file * 100 + value) / total_files)
        self.progressBar.setValue(overall)

    def _on_chunk_loaded(self, data):
        """One file finished loading. Store and load next."""
        self._loaded_chunks.append(data)
        self._load_next_source()

    def _combine_and_display(self):
        """Combine all loaded chunks and display in 3D."""
        if not self._loaded_chunks:
            self._finish_loading('Keine Daten geladen')
            return

        self.labelStatus.setText('Verarbeite...')

        loaded_chunks = self._loaded_chunks
        self._loaded_chunks = []

        total_source_points = sum(int(c.get('point_count') or 0) for c in loaded_chunks)
        n_layers = len(loaded_chunks)

        all_xyz = np.concatenate([c['xyz'] for c in loaded_chunks], axis=0)
        if all_xyz.size == 0:
            self._display_xyz = None
            self._display_rgb = None
            self._centroid = None
            self._overlay_origin = None
            self._has_rgb = False
            self._finish_loading('Keine Daten geladen')
            return

        has_rgb = all(c['has_rgb'] for c in loaded_chunks)
        all_rgb = None
        if has_rgb:
            all_rgb = np.concatenate([c['rgb'] for c in loaded_chunks], axis=0)

        self._has_rgb = has_rgb

        # Global safety cap after per-layer sampling.
        xyz, rgb, was_downsampled, sampled_input_count = (
            PointcloudProcessor.downsample_if_needed(
                all_xyz,
                all_rgb,
                max_points=None if self._show_full_resolution else PointcloudProcessor.MAX_DISPLAY_POINTS,
            )
        )
        del all_xyz
        del all_rgb

        display_count = len(xyz)

        # Center for OpenGL
        self._display_xyz, self._centroid = PointcloudProcessor.center_points(xyz)
        self._overlay_origin = None
        self._display_rgb = rgb

        # Auto-select color mode
        if not has_rgb and self.comboColorMode.currentText() == 'RGB':
            self.comboColorMode.setCurrentText('Höhe')

        color_mode = self._get_color_mode()
        colors = PointcloudProcessor.compute_colors(
            self._display_xyz, self._display_rgb, color_mode
        )

        point_size = float(self.sliderPointSize.value())
        self.viewer.set_point_cloud(self._display_xyz, colors, point_size)

        source_count_for_status = max(total_source_points, sampled_input_count)
        status = f'{display_count:,} Punkte aus {n_layers} Layern'
        if self._show_full_resolution:
            status += ' (volle Auflösung)'
        elif source_count_for_status > display_count:
            status += f' (reduziert aus {source_count_for_status:,})'
        elif was_downsampled:
            status += f' (reduziert aus {sampled_input_count:,})'
        self._finish_loading(status)

        # Re-sync any existing detection layers
        self._sync_all_detection_layers()

        # Apply visibility based on tree check states
        self._apply_detection_visibility_from_tree()

    def _finish_loading(self, status_text):
        self.labelStatus.setText(status_text)
        self.progressBar.setVisible(False)
        self.btnDisplay.setEnabled(self._has_viewer_sources())
        self.btnRefresh.setEnabled(True)
        self._update_add_box_button()

    def _on_scene_status_changed(self, status_text):
        self.labelStatus.setText(status_text)

    def _on_scene_loading_changed(self, is_loading):
        self.progressBar.setVisible(bool(is_loading))
        self.btnDisplay.setEnabled(not is_loading and self._has_viewer_sources())
        self.btnRefresh.setEnabled(not is_loading)

    def _on_scene_point_cloud_ready(self, payload):
        self._display_xyz = None
        self._display_rgb = None
        self._display_layers = list(payload.get('layers') or [])
        self._display_bounds = payload.get('bounds')
        self._centroid = payload['centroid']
        self._overlay_origin = None
        self._has_rgb = payload['has_rgb']
        self._last_view_sync_state = None

        if not self._has_rgb and self.comboColorMode.currentText() == 'RGB':
            self.comboColorMode.setCurrentText('Höhe')

        self.viewer.set_point_clouds(
            self._build_viewer_point_cloud_layers(self._get_color_mode()),
            float(self.sliderPointSize.value()),
        )
        self._refresh_layer_list()
        self._sync_all_detection_layers()
        self._apply_detection_visibility_from_tree()
        self._update_viewer_status(payload)
        self._finish_loading(f"{payload['display_count']:,} Punkte im Viewer")

    def _on_scope_changed(self, scope):
        self.spinScopeMargin.blockSignals(True)
        try:
            self.spinScopeMargin.setValue(scope.margin_m)
        finally:
            self.spinScopeMargin.blockSignals(False)

        if scope.bounds_world is None:
            self.labelScopeInfo.setText('Ausschnitt: noch nicht gesetzt')
            return

        mins, maxs = scope.bounds_world
        self.labelScopeInfo.setText(
            f'Ausschnitt: {mins[0]:.1f}, {mins[1]:.1f} -> {maxs[0]:.1f}, {maxs[1]:.1f} ({scope.crs_authid or "ohne CRS"})'
        )

    def _update_viewer_status(self, payload):
        scope = payload.get('scope')
        source_count = len(self._get_checked_layer_ids('pointcloud'))
        if self._show_full_resolution:
            mode = 'voll'
        else:
            mode = 'Teilbereich' if payload.get('scope_applied') else 'reduziert'
        if scope is not None and scope.bounds_world is not None:
            mins, maxs = scope.bounds_world
            extent_text = f'{mins[0]:.1f},{mins[1]:.1f} -> {maxs[0]:.1f},{maxs[1]:.1f}'
        else:
            extent_text = '-'
        self.labelViewerStatus.setText(
            f'Ausschnitt: {extent_text} | Quelllayer: {source_count} | Punkte: {payload["display_count"]:,} | Modus: {mode}'
        )

    def _update_detection_only_viewer_status(self, detection_ids=None):
        detection_ids = list(detection_ids or self._get_checked_layer_ids('detection'))
        bounds = self._display_bounds
        if bounds is None:
            bounds = self.viewer._overlay_bounds(overlay_ids=detection_ids or None, visible_only=True)
        if bounds is not None:
            mins, maxs = bounds
            extent_text = f'{mins[0]:.1f},{mins[1]:.1f} -> {maxs[0]:.1f},{maxs[1]:.1f}'
        else:
            extent_text = '-'
        object_count = sum(len(self.viewer._overlay_boxes.get(layer_id, [])) for layer_id in detection_ids)
        self.labelViewerStatus.setText(
            f'Ausschnitt: {extent_text} | Quelllayer: 0 | Objekte: {object_count} | Modus: Objekt'
        )

    def _on_load_error(self, message):
        self._finish_loading('Laden fehlgeschlagen')
        QMessageBox.critical(self, 'Ladefehler', f'Punktwolke konnte nicht geladen werden:\n{message}')

    # ------------------------------------------------------------------
    # UI callbacks
    # ------------------------------------------------------------------

    def _on_refresh(self):
        """Refresh the layer list AND re-sync all detection overlays."""
        if self._centroid is None:
            self._overlay_origin = None
        self._refresh_layer_list()
        self._sync_all_detection_layers()
        self._apply_detection_visibility_from_tree()
        if self._get_checked_layer_ids('pointcloud'):
            self._scene_controller.reload(force_scope_refresh=True)
        elif self._get_checked_layer_ids('detection'):
            self._display_detection_layers_only(fit_camera=False)

    def _apply_detection_visibility_from_tree(self):
        """Apply visibility to detection overlays based on tree check states."""
        for layer_id in self._get_checked_layer_ids('detection'):
            self.viewer.set_detection_visible(layer_id, True)
        for layer_id, node in self._layer_tree_bridge.nodes().items():
            if node.layer_type == 'detection' and layer_id not in self._get_checked_layer_ids('detection'):
                self.viewer.set_detection_visible(layer_id, False)

    def _set_project_tree_node_checked(self, tree_node, checked):
        setter = getattr(tree_node, 'setItemVisibilityChecked', None)
        if not callable(setter):
            return
        self._updating_project_tree_visibility += 1
        try:
            setter(bool(checked))
        finally:
            self._updating_project_tree_visibility = max(0, self._updating_project_tree_visibility - 1)

    def _connect_project_layer_tree_signals(self):
        self._disconnect_project_layer_tree_signals()
        root = QgsProject.instance().layerTreeRoot()
        for node in self._iter_project_layer_tree_nodes(root):
            self._connect_layer_tree_signal(node, 'addedChildren', self._schedule_layer_tree_structure_refresh)
            self._connect_layer_tree_signal(node, 'removedChildren', self._schedule_layer_tree_structure_refresh)
            self._connect_layer_tree_signal(node, 'nameChanged', self._schedule_layer_tree_structure_refresh)
            self._connect_layer_tree_signal(node, 'visibilityChanged', self._on_project_layer_tree_visibility_changed)

    def _disconnect_project_layer_tree_signals(self):
        for signal, slot in self._layer_tree_signal_connections:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._layer_tree_signal_connections = []

    def _connect_layer_tree_signal(self, node, signal_name, slot):
        signal = getattr(node, signal_name, None)
        if signal is None:
            return
        try:
            signal.connect(slot)
        except (RuntimeError, TypeError):
            return
        self._layer_tree_signal_connections.append((signal, slot))

    def _iter_project_layer_tree_nodes(self, node):
        yield node
        children_getter = getattr(node, 'children', None)
        if not callable(children_getter):
            return
        try:
            children = list(children_getter() or [])
        except Exception:
            children = []
        for child in children:
            yield from self._iter_project_layer_tree_nodes(child)

    def _schedule_layer_tree_structure_refresh(self, *args):
        if self._pending_layer_tree_refresh:
            return
        self._pending_layer_tree_refresh = True
        QTimer.singleShot(0, self._refresh_after_layer_tree_structure_change)

    def _refresh_after_layer_tree_structure_change(self):
        self._pending_layer_tree_refresh = False
        self._connect_project_layer_tree_signals()
        self._sync_viewer_visibility_from_project_tree()
        self._refresh_layer_list()
        self._apply_detection_visibility_from_tree()

    def _on_project_layer_tree_visibility_changed(self, *args):
        if self._updating_project_tree_visibility > 0:
            return
        self._sync_viewer_visibility_from_project_tree()
        self._refresh_layer_list()
        self._apply_detection_visibility_from_tree()
        self._scene_controller.set_checked_layer_ids(self._get_checked_layer_ids('pointcloud'))
        self._on_layer_selection_changed()

    def _project_tree_layer_visible(self, layer_id):
        tree_layer = QgsProject.instance().layerTreeRoot().findLayer(layer_id)
        if tree_layer is None:
            return False
        visible_getter = getattr(tree_layer, 'isVisible', None)
        if callable(visible_getter):
            try:
                return bool(visible_getter())
            except Exception:
                pass
        checked_getter = getattr(tree_layer, 'itemVisibilityChecked', None)
        if callable(checked_getter):
            try:
                return bool(checked_getter())
            except Exception:
                pass
        return True

    def _sync_viewer_visibility_from_project_tree(self):
        for layer_id, node in list(self._layer_tree_bridge.nodes().items()):
            if node.layer_type != 'detection':
                continue
            visible = self._project_tree_layer_visible(layer_id)
            self._viewer_checked_states[layer_id] = visible
            self._layer_tree_bridge.set_checked_state(layer_id, visible)
            if visible and not self.viewer.has_overlay(layer_id):
                layer = QgsProject.instance().mapLayer(layer_id)
                if layer is not None and self._is_detection_layer(layer):
                    self._sync_detection_layer(layer)
            self.viewer.set_detection_visible(layer_id, visible)

    def _on_point_size_changed(self, value):
        self.viewer.set_point_size(float(value))

    def _on_full_resolution_toggled(self, checked):
        self._show_full_resolution = bool(checked)
        self._scene_controller.set_show_full_resolution(self._show_full_resolution)
        self.checkFullResolution.setToolTip(
            'Lädt und rendert die vollständige Punktwolke ohne Sampling.'
            if checked else
            'Lädt eine reduzierte Anzeige für bessere Performance.'
        )
        if not self._has_display_points():
            mode_text = 'volle Auflösung' if checked else 'reduzierte Anzeige'
            self.labelStatus.setText(f'Keine Layer geladen ({mode_text})')

    def _on_color_mode_changed(self, index):
        if not self._has_display_points():
            return
        self.viewer.update_colors(self._build_layer_color_updates(self._get_color_mode()))

    def _get_color_mode(self):
        text = self.comboColorMode.currentText()
        if text == 'RGB':
            return 'rgb'
        elif text in {'Elevation', 'Höhe'}:
            return 'elevation'
        return 'single'

    def _has_display_points(self):
        return bool(self._display_layers)

    def _display_z_limits(self):
        if self._display_bounds is None:
            return None
        mins, maxs = self._display_bounds
        return float(mins[2]), float(maxs[2])

    def _display_center_z(self):
        z_limits = self._display_z_limits()
        if z_limits is None:
            return 0.0
        return (z_limits[0] + z_limits[1]) / 2.0

    def _build_layer_color_updates(self, color_mode):
        z_limits = self._display_z_limits()
        updates = []
        for layer in self._display_layers:
            updates.append({
                'layer_id': layer.get('layer_id'),
                'colors': PointcloudProcessor.compute_colors(
                    layer['xyz'],
                    layer.get('rgb'),
                    color_mode,
                    z_limits=z_limits,
                ),
            })
        return updates

    def _build_viewer_point_cloud_layers(self, color_mode):
        z_limits = self._display_z_limits()
        layers = []
        for layer in self._display_layers:
            layers.append({
                'layer_id': layer.get('layer_id'),
                'xyz': layer['xyz'],
                'colors': PointcloudProcessor.compute_colors(
                    layer['xyz'],
                    layer.get('rgb'),
                    color_mode,
                    z_limits=z_limits,
                ),
            })
        return layers

    # ------------------------------------------------------------------
    # Box editing: sync guard, edit sessions, core helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _sync_guard(self):
        """Temporarily suppress overlay rebuilds from layer-change signals.

        Uses a counter so nested guards work correctly and the guard can
        never get stuck (thanks to the ``finally`` block).
        """
        self._suppress_sync += 1
        try:
            yield
        finally:
            self._suppress_sync -= 1

    @contextmanager
    def _selection_guard(self):
        self._selection_guard_depth += 1
        if getattr(self, '_scene_controller', None) is not None:
            self._scene_controller.push_ignore_canvas_events()
        try:
            yield
        finally:
            if getattr(self, '_scene_controller', None) is not None:
                self._scene_controller.pop_ignore_canvas_events()
            self._selection_guard_depth = max(0, self._selection_guard_depth - 1)

    def shutdown(self):
        try:
            self._commit_edit_session()
        except Exception:
            pass

        try:
            QgsProject.instance().layersAdded.disconnect(self._refresh_layer_list)
            QgsProject.instance().layersAdded.disconnect(self._on_layers_added)
            QgsProject.instance().layersRemoved.disconnect(self._refresh_layer_list)
            QgsProject.instance().layersRemoved.disconnect(self._on_layers_removed)
            self._disconnect_project_layer_tree_signals()
            self._iface.mapCanvas().mapToolSet.disconnect(self._on_map_tool_set)
            QApplication.instance().focusChanged.disconnect(self._on_focus_changed)
        except TypeError:
            pass

        self._close_open_attribute_dialogs()
        self._attribute_dialogs = []

        self.viewer.clear()

        # CHANGED: actually tear down the separate viewer window on
        # plugin unload -- shutdown() means we're really done, not just
        # hiding the dock, so we destroy it rather than hide it.
        self._destroy_viewer_window()

    def closeEvent(self, event):
        try:
            self._commit_edit_session()
        except Exception:
            pass

        self._close_open_attribute_dialogs()
        self.hide()

        # CHANGED: closing the dock (not unloading the plugin) just
        # hides the viewer window too, keeping its state intact so it
        # reappears correctly if the dock is reopened.
        if getattr(self, '_viewer_window', None) is not None:
            self._viewer_window.hide()

        self.closingPlugin.emit()
        event.ignore()
