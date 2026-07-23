# -*- coding: utf-8 -*-
"""3D point cloud viewer with interactive box editing handles."""

import math

from qgis.PyQt.QtWidgets import QWidget, QVBoxLayout
from qgis.PyQt.QtCore import pyqtSignal, QObject, QEvent, QElapsedTimer, Qt, QTimer
from qgis.PyQt.QtGui import QCursor, QMatrix4x4, QVector4D
import numpy as np

from .camera_navigation import (
    DEFAULT_MINIMUM_CAMERA_DISTANCE,
    camera_distance_for_extent,
    depth_anchored_pivot,
    focus_distance_for_radius,
    orbit_angles_for_drag,
    wheel_zoom_distance,
    zoom_center_for_anchor,
)
from . import box_geometry, interaction, overlay_styles, picking
from .models import EditProxy, OverlayObject, OverlaySelectionState, PickNode, RenderPrimitive

try:
    from qgis.core import QgsProject, QgsVectorLayer
except Exception:  # pragma: no cover - fallback for lightweight test doubles
    QgsProject = None
    QgsVectorLayer = None


# ======================================================================
# Event filter: clicks + handle dragging
# ======================================================================

class _ViewerInteractionFilter(QObject):
    """Event filter on GLViewWidget that detects clicks and handle drags.

    - A left press+release with < 5 px movement and < 300 ms → ``clicked``
    - A left press on a drag handle → consume events, drive the drag,
      emit ``drag_update`` / ``drag_finished``
    - Everything else passes through so pyqtgraph camera orbit keeps working.
    """

    clicked = pyqtSignal(int, int)          # screen_x, screen_y
    drag_update = pyqtSignal(dict)          # viewer-coords box dict (live)
    drag_finished = pyqtSignal(dict)        # viewer-coords box dict (final)

    _MAX_CLICK_MOVE = 5     # px
    _MAX_CLICK_TIME = 300   # ms

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self._viewer = viewer

        # Click detection
        self._press_pos = None
        self._captured_object_press = False
        self._timer = QElapsedTimer()

        # Drag state
        self._dragging = False
        self._drag_handle = None        # 'move' | 'top' | 'bottom' | 'width'
        self._drag_start_pos = None     # QPoint
        self._drag_start_box = None     # dict snapshot
        self._drag_screen_dir = None    # (dx, dy) normalised
        self._drag_ppu = 1.0            # pixels per unit along drag axis
        self._drag_state = {}

    # ------------------------------------------------------------------

    def eventFilter(self, obj, event):
        etype = event.type()
        btn = event.button() if hasattr(event, 'button') else None

        # --- LEFT PRESS ---
        if etype == QEvent.MouseButtonPress and btn == Qt.LeftButton:
            handle = self._viewer._pick_handle_at(event.pos().x(), event.pos().y())
            object_hit = self._viewer._has_pickable_object_at_screen_pos(
                event.pos().x(),
                event.pos().y(),
            )
            action = interaction.mouse_press_action(
                self._viewer._interaction_mode,
                'left',
                object_hit=object_hit,
                handle_hit=handle is not None,
            )
            if action == 'handle':
                self._begin_drag(handle, event.pos())
                return True                     # consume
            if action == 'object_press':
                self._press_pos = event.pos()
                self._captured_object_press = True
                self._timer.start()
                return True
            self._press_pos = event.pos()
            self._timer.start()

        # --- LEFT RELEASE ---
        elif etype == QEvent.MouseButtonRelease and btn == Qt.LeftButton:
            if self._dragging:
                self._finish_drag()
                return True

            if self._press_pos is not None:
                delta = event.pos() - self._press_pos
                dist = (delta.x() ** 2 + delta.y() ** 2) ** 0.5
                elapsed = self._timer.elapsed()
                captured = self._captured_object_press
                self._press_pos = None
                self._captured_object_press = False
                if dist <= self._MAX_CLICK_MOVE and elapsed <= self._MAX_CLICK_TIME:
                    self.clicked.emit(event.pos().x(), event.pos().y())
                if captured:
                    return True

        # --- MOUSE MOVE ---
        elif etype == QEvent.MouseMove:
            if self._dragging:
                self._do_drag(event.pos())
                return True
            if self._captured_object_press:
                return True

        return False        # let pyqtgraph handle everything else

    # ------------------------------------------------------------------
    # Drag lifecycle
    # ------------------------------------------------------------------

    def _begin_drag(self, handle, pos):
        oid = self._viewer._selected_overlay_id
        idx = self._viewer._selected_box_index
        if oid is None or idx is None:
            return

        self._dragging = True
        self._drag_handle = handle
        self._drag_start_pos = pos
        self._drag_start_box = dict(self._viewer.selected_box_data() or self._viewer._overlay_boxes[oid][idx])
        self._compute_sensitivity(handle)
        self._viewer.handle_drag_started.emit()

    def _compute_sensitivity(self, handle):
        """Compute how many pixels correspond to 1 world-unit along the drag axis."""
        box = self._drag_start_box
        self._drag_state = {}

        if box.get('kind') == 'cylinder':
            self._drag_state = self._viewer._prepare_cylinder_handle_drag(box, handle, self._drag_start_pos)
            self._drag_screen_dir = self._drag_state.get('screen_dir')
            self._drag_ppu = float(self._drag_state.get('ppu', 1.0))
            return

        cx, cy = box['cx'], box['cy']
        z_mid = (box['min_z'] + box['max_z']) / 2.0

        if handle == 'move':
            # move uses unproject_screen_to_plane — no sensitivity needed
            return

        # Pick two 3D points along the drag axis
        if handle == 'top':
            p0 = (cx, cy, box['max_z'])
            p1 = (cx, cy, box['max_z'] + 1.0)
        elif handle == 'bottom':
            p0 = (cx, cy, box['min_z'])
            p1 = (cx, cy, box['min_z'] - 1.0)
        else:  # 'width'
            hw = box['width'] / 2.0
            p0 = (cx + hw, cy, z_mid)
            p1 = (cx + hw + 1.0, cy, z_mid)

        s0 = self._viewer._project_to_screen(*p0)
        s1 = self._viewer._project_to_screen(*p1)
        if s0 is None or s1 is None:
            self._drag_ppu = 1.0
            self._drag_screen_dir = (0.0, -1.0)
            return

        dx, dy = s1[0] - s0[0], s1[1] - s0[1]
        length = (dx * dx + dy * dy) ** 0.5
        self._drag_ppu = length if length > 0.5 else 1.0
        self._drag_screen_dir = (dx / self._drag_ppu, dy / self._drag_ppu)

    def _do_drag(self, pos):
        if self._drag_start_box is None:
            return

        box = dict(self._drag_start_box)
        handle = self._drag_handle

        if box.get('kind') == 'cylinder':
            updated_box = self._viewer._drag_cylinder_handle(
                box,
                handle,
                self._drag_start_pos,
                pos,
                self._drag_state,
            )
            if updated_box is None:
                return
            box = updated_box
        elif handle == 'move':
            plane_z = (box['min_z'] + box['max_z']) / 2.0
            result = self._viewer.unproject_screen_to_plane(pos.x(), pos.y(), plane_z)
            if result is not None:
                box['cx'], box['cy'] = result[0], result[1]
        else:
            dx = pos.x() - self._drag_start_pos.x()
            dy = pos.y() - self._drag_start_pos.y()
            if self._drag_screen_dir:
                delta_proj = (dx * self._drag_screen_dir[0]
                              + dy * self._drag_screen_dir[1])
                delta_units = delta_proj / self._drag_ppu
            else:
                delta_units = 0.0

            if handle == 'top':
                box['max_z'] = self._drag_start_box['max_z'] + delta_units
            elif handle == 'bottom':
                box['min_z'] = self._drag_start_box['min_z'] + delta_units
            elif handle == 'width':
                new_w = self._drag_start_box['width'] + delta_units * 2.0
                box['width'] = max(0.1, new_w)
                box['depth'] = box['width']

        # Live update in viewer
        oid = self._viewer._selected_overlay_id
        idx = self._viewer._selected_box_index
        if oid is not None and idx is not None:
            self._viewer.preview_selected_box(box)

        self.drag_update.emit(box)

    def _finish_drag(self):
        final_box = dict(self._viewer.selected_box_data() or {})
        if final_box:
            self.drag_finished.emit(final_box)

        self._dragging = False
        self._drag_handle = None
        self._drag_start_box = None
        self._drag_state = {}


# ======================================================================
# PointcloudViewer
# ======================================================================

class PointcloudViewer(QWidget):
    """Embeddable 3D point cloud viewer using pyqtgraph OpenGL."""

    # Emitted when user clicks on a box (or empty space) in the 3D view.
    box_selected = pyqtSignal(object, object, object)

    # Emitted when user clicks in 'place' mode.
    box_placement_requested = pyqtSignal(float, float, float)

    # Emitted during handle drag (viewer-coords box dict).
    handle_dragging = pyqtSignal(dict)

    # Emitted when a handle drag begins (no payload).
    handle_drag_started = pyqtSignal()

    # Emitted when handle drag ends (viewer-coords box dict).
    handle_drag_done = pyqtSignal(dict)

    # Colors
    DETECTION_COLORS = {
        'box':    (0.95, 0.85, 0.25, 1.0),
        'column': (1.0, 0.6, 0.0, 1.0),
        'point':  (0.9, 0.3, 1.0, 1.0),
        'line':   (0.2, 0.6, 1.0, 1.0),
        'cylinder': (0.0, 0.85, 0.75, 1.0),
        'strip':  (0.2, 1.0, 0.4, 1.0),
        'gap':    (1.0, 0.2, 0.2, 1.0),
    }
    DEFAULT_DETECTION_COLOR = (1.0, 1.0, 0.0, 1.0)
    SELECTED_COLOR = (1.0, 1.0, 0.5, 1.0)
    SELECTED_WIDTH = 4.0
    NORMAL_WIDTH = 2.0
    DETECTION_POINT_SIZE = 10.0
    SELECTED_POINT_SIZE = 16.0
    LINE_PICK_RADIUS = 0.35
    POINT_PICK_RADIUS = 0.35
    PICK_SCREEN_THRESHOLD = 30.0
    PICK_BVH_LEAF_SIZE = 24
    NAVIGATION_MIN_DISTANCE = DEFAULT_MINIMUM_CAMERA_DISTANCE

    # Interaction LOD: while orbiting/panning/zooming, draw at most this many
    # points; the full clouds come back LOD_RESTORE_DELAY_MS after the last
    # interaction. Keeps full-resolution display responsive.
    LOD_INTERACTION_BUDGET = 1_500_000
    LOD_RESTORE_DELAY_MS = 250

    HANDLE_COLORS = {
        'move':   (0.2, 1.0, 0.2, 1.0),   # green
        'top':    (0.2, 0.6, 1.0, 1.0),   # blue
        'bottom': (1.0, 0.3, 0.3, 1.0),   # red
        'width':  (1.0, 1.0, 0.2, 1.0),   # yellow
        'start':  (0.2, 0.8, 1.0, 1.0),
        'end':    (1.0, 0.4, 0.2, 1.0),
        'radius': (1.0, 1.0, 0.2, 1.0),
    }
    HANDLE_SIZE = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        import pyqtgraph.opengl as gl
        import pyqtgraph as pg

        viewer = self

        class _PointcloudGLViewWidget(gl.GLViewWidget):
            def mousePressEvent(self, event):
                if viewer._begin_navigation_drag(event):
                    return
                super().mousePressEvent(event)

            def mouseMoveEvent(self, event):
                if viewer._update_navigation_drag(event):
                    return
                super().mouseMoveEvent(event)

            def mouseReleaseEvent(self, event):
                if viewer._finish_navigation_drag(event):
                    return
                super().mouseReleaseEvent(event)

            def mouseDoubleClickEvent(self, event):
                if viewer._handle_navigation_double_click(event):
                    return
                super().mouseDoubleClickEvent(event)

            def wheelEvent(self, event):
                if viewer._handle_wheel_zoom(event):
                    return
                super().wheelEvent(event)

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

        self.gl_widget = _PointcloudGLViewWidget()
        self._layout.addWidget(self.gl_widget)

        self.grid = gl.GLGridItem()
        self.grid.setSize(100, 100)
        self.grid.setSpacing(10, 10)
        self.gl_widget.addItem(self.grid)

        self._point_cloud_items: dict[str, object] = {}
        self._point_cloud_layers: dict[str, dict] = {}
        self._point_cloud_bounds = None
        self._point_size = 2.0

        # Interaction LOD: decimated copies shown while orbiting/zooming so
        # full-resolution clouds stay responsive. Built lazily per display.
        self._point_cloud_lod_items: dict[str, object] = {}
        self._point_cloud_lod_indices: dict[str, object] = {}
        self._lod_active = False
        self._lod_restore_timer = QTimer(self)
        self._lod_restore_timer.setSingleShot(True)
        self._lod_restore_timer.setInterval(self.LOD_RESTORE_DELAY_MS)
        self._lod_restore_timer.timeout.connect(self._end_interaction_lod)

        # Detection overlays
        self._overlays: dict[str, list] = {}
        self._overlay_feature_ids: dict[str, list] = {}
        self._overlay_boxes: dict[str, list] = {}
        self._overlay_objects: dict[str, list] = {}
        self._overlay_feature_index: dict[str, dict] = {}
        self._overlay_detection_types: dict[str, str] = {}
        self._overlay_batch_items: dict[str, object] = {}
        self._overlay_pick_indices: dict[str, PickNode | None] = {}
        self._overlay_render_context = None
        self._selected_line_item = None
        self._selected_point_item = None
        self._selected_preview_box = None
        self._selection_state = OverlaySelectionState(overlay_id='')

        # Selection state
        self._selected_overlay_id = None
        self._selected_box_index = None

        # Drag handles: name → {'item': GLScatterPlotItem, 'pos': (x,y,z)}
        self._handles: dict = {}

        # Interaction mode
        self._interaction_mode = 'select'
        self._navigation_drag = None

        # Auto depth pivot: remembers when/where the pivot was last
        # re-anchored so streams of wheel events stay cheap.
        self._depth_pivot_clock = QElapsedTimer()
        self._depth_pivot_clock.start()
        self._last_depth_pivot: tuple | None = None

        self.gl_widget.setToolTip(
            'Linke Maustaste: drehen um den Punkt unter dem Cursor\n'
            'Rechte Maustaste: verschieben\n'
            'Mausrad: zoomen auf den Cursor\n'
            'Doppelklick: auf Objekt zentrieren'
        )

        # Interaction filter (replaces old ClickDetectorFilter)
        self._interaction_filter = _ViewerInteractionFilter(self, parent=self)
        self.gl_widget.installEventFilter(self._interaction_filter)
        self._interaction_filter.clicked.connect(self._on_viewer_click)
        self._interaction_filter.drag_update.connect(
            lambda box: self.handle_dragging.emit(box)
        )
        self._interaction_filter.drag_finished.connect(
            lambda box: self.handle_drag_done.emit(box)
        )

    # ------------------------------------------------------------------
    # Point cloud display
    # ------------------------------------------------------------------

    def set_point_cloud(self, xyz, colors, point_size=None):
        """Display a single point cloud for legacy call sites."""
        self.set_point_clouds(
            [{'layer_id': '__single__', 'xyz': xyz, 'colors': colors}],
            point_size=point_size,
        )

    def set_point_clouds(self, layers, point_size=None, fit_camera=True):
        """Display one scatter item per point-cloud layer."""
        import pyqtgraph.opengl as gl

        if point_size is not None:
            self._point_size = point_size

        self._clear_point_cloud_items()
        self._point_cloud_layers = {}
        self._point_cloud_bounds = None

        for index, layer in enumerate(layers):
            xyz = layer.get('xyz')
            colors = layer.get('colors')
            if xyz is None or len(xyz) == 0 or colors is None:
                continue

            layer_id = str(layer.get('layer_id') or f'layer-{index}')
            item = gl.GLScatterPlotItem(
                pos=xyz,
                color=colors,
                size=self._point_size,
                pxMode=True,
                glOptions='opaque',
            )
            self.gl_widget.addItem(item)
            self._point_cloud_items[layer_id] = item
            self._point_cloud_layers[layer_id] = {
                'xyz': xyz,
                'colors': colors,
            }
            self._expand_point_cloud_bounds(xyz)

        self._rebuild_lod_items()

        if self._point_cloud_bounds is None:
            return

        if fit_camera:
            self._fit_camera_to_bounds(self._point_cloud_bounds)
        self._update_grid_from_bounds(self._point_cloud_bounds)

    # ------------------------------------------------------------------
    # Interaction LOD
    # ------------------------------------------------------------------

    def _rebuild_lod_items(self):
        """Create hidden decimated scatter items for oversized clouds."""
        import pyqtgraph.opengl as gl
        from .processor import PointcloudProcessor

        self._remove_lod_items()
        counts = {
            layer_id: len(layer['xyz'])
            for layer_id, layer in self._point_cloud_layers.items()
        }
        indices_per_layer = PointcloudProcessor.build_lod_indices(
            counts, self.LOD_INTERACTION_BUDGET,
        )
        for layer_id, indices in indices_per_layer.items():
            layer = self._point_cloud_layers.get(layer_id)
            if layer is None:
                continue
            item = gl.GLScatterPlotItem(
                pos=layer['xyz'][indices],
                color=layer['colors'][indices],
                size=self._point_size,
                pxMode=True,
                glOptions='opaque',
            )
            item.setVisible(False)
            self.gl_widget.addItem(item)
            self._point_cloud_lod_items[layer_id] = item
            self._point_cloud_lod_indices[layer_id] = indices

    def _remove_lod_items(self):
        self._lod_restore_timer.stop()
        self._lod_active = False
        for item in self._point_cloud_lod_items.values():
            self.gl_widget.removeItem(item)
        self._point_cloud_lod_items = {}
        self._point_cloud_lod_indices = {}

    def _begin_interaction_lod(self):
        """Swap decimated clouds in while the camera is being manipulated."""
        self._lod_restore_timer.stop()
        if self._lod_active or not self._point_cloud_lod_items:
            return
        self._lod_active = True
        for layer_id, lod_item in self._point_cloud_lod_items.items():
            full_item = self._point_cloud_items.get(layer_id)
            if full_item is not None:
                full_item.setVisible(False)
            lod_item.setVisible(True)

    def _schedule_lod_restore(self):
        if self._lod_active:
            self._lod_restore_timer.start()

    def _end_interaction_lod(self):
        if not self._lod_active:
            return
        self._lod_active = False
        for layer_id, lod_item in self._point_cloud_lod_items.items():
            lod_item.setVisible(False)
            full_item = self._point_cloud_items.get(layer_id)
            if full_item is not None:
                full_item.setVisible(True)
        self.gl_widget.update()

    def _fit_camera(self, xyz):
        bounds = self._bounds_for_xyz(xyz)
        if bounds is None:
            return 100.0
        return self._fit_camera_to_bounds(bounds)

    def _fit_camera_to_bounds(self, bounds):
        import pyqtgraph as pg
        mins, maxs = bounds
        extent = maxs - mins
        max_ext = float(max(extent))
        distance = max_ext * 1.5 if max_ext > 0 else 100
        center = (mins + maxs) / 2.0
        self.gl_widget.setCameraPosition(distance=distance, elevation=30, azimuth=45)
        self.gl_widget.opts['center'] = pg.Vector(float(center[0]), float(center[1]), float(center[2]))
        return distance

    def set_point_size(self, size):
        self._point_size = size
        for item in self._point_cloud_items.values():
            item.setData(size=size)
        for item in self._point_cloud_lod_items.values():
            item.setData(size=size)

    def update_colors(self, colors):
        if isinstance(colors, list):
            for layer in colors:
                layer_id = str(layer.get('layer_id'))
                item = self._point_cloud_items.get(layer_id)
                layer_colors = layer.get('colors')
                if item is None or layer_colors is None:
                    continue
                self._point_cloud_layers[layer_id]['colors'] = layer_colors
                item.setData(color=layer_colors)
                self._update_lod_colors(layer_id, layer_colors)
            return

        if len(self._point_cloud_items) != 1:
            return
        layer_id = next(iter(self._point_cloud_items.keys()))
        self._point_cloud_layers[layer_id]['colors'] = colors
        self._point_cloud_items[layer_id].setData(color=colors)
        self._update_lod_colors(layer_id, colors)

    def _update_lod_colors(self, layer_id, colors):
        lod_item = self._point_cloud_lod_items.get(layer_id)
        indices = self._point_cloud_lod_indices.get(layer_id)
        if lod_item is None or indices is None:
            return
        lod_item.setData(color=colors[indices])

    # ------------------------------------------------------------------
    # Detection overlay management
    # ------------------------------------------------------------------

    # Renderer color resolution: thin delegations to viewer.overlay_styles.

    _rgba_tuple = staticmethod(overlay_styles.rgba_tuple)
    _rgba_hex = staticmethod(overlay_styles.rgba_hex)
    _symbol_rgba = staticmethod(overlay_styles.symbol_rgba)
    _renderer_method_result = staticmethod(overlay_styles.renderer_method_result)
    _feature_attribute_value = staticmethod(overlay_styles.feature_attribute_value)
    _match_renderer_value = staticmethod(overlay_styles.match_renderer_value)
    _categorized_symbol_for_feature = staticmethod(overlay_styles.categorized_symbol_for_feature)
    _graduated_symbol_for_feature = staticmethod(overlay_styles.graduated_symbol_for_feature)
    _safe_renderer_symbol_for_feature = staticmethod(overlay_styles.safe_renderer_symbol_for_feature)
    _feature_style_rgba = staticmethod(overlay_styles.feature_style_rgba)

    def _overlay_layer(self, overlay_id):
        if QgsProject is None:
            return None
        try:
            return QgsProject.instance().mapLayer(overlay_id)
        except Exception:
            return None

    def _overlay_is_visible(self, overlay_id):
        items = self._overlays.get(overlay_id, [])
        return bool(items) and items[0].visible()

    def _default_overlay_rgba(self, detection_type):
        return self.DETECTION_COLORS.get(detection_type, self.DEFAULT_DETECTION_COLOR)

    def _object_rgba(self, overlay_id, box, feature_id, fallback):
        layer = self._overlay_layer(overlay_id)
        if layer is None:
            return fallback

        feature = None
        if feature_id is not None:
            try:
                feature = layer.getFeature(feature_id)
            except Exception:
                feature = None
        if feature is not None and feature.isValid():
            rgba = self._feature_style_rgba(layer, feature, fallback)
            if rgba is not None:
                return rgba
        return fallback

    def _overlay_item_data(self, overlay_id):
        objects = self._overlay_objects.get(overlay_id, [])
        if not objects:
            return None, None, None

        kinds = {obj.kind for obj in objects}
        if len(kinds) != 1:
            return None, None, None

        kind = next(iter(kinds))
        position_arrays = []
        uniform_color = None
        for obj in objects:
            rgba = obj.style_rgba or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, ''))
            if uniform_color is None:
                uniform_color = rgba
            elif tuple(rgba) != tuple(uniform_color):
                return None, None, None
            if kind == 'line':
                positions = self._polyline_to_line_segments(obj.data.get('points'))
            elif kind == 'cylinder':
                positions = self._compute_cylinder_edges(obj.data)
            elif kind == 'point':
                positions = np.asarray(((obj.data['cx'], obj.data['cy'], obj.data['z']),), dtype=np.float32)
            else:
                positions = self._compute_box_edges(obj.data)
            if positions is None or len(positions) == 0:
                continue
            position_arrays.append(np.asarray(positions, dtype=np.float32))
        if not position_arrays:
            return None, None, None
        return kind, np.vstack(position_arrays), uniform_color

    def _apply_overlay_render_items(self, overlay_id):
        items = self._overlays.get(overlay_id, [])
        for item in items:
            self.gl_widget.removeItem(item)

        self._overlays[overlay_id] = []
        self._overlay_batch_items.pop(overlay_id, None)

        objects = self._overlay_objects.get(overlay_id, [])
        if not objects:
            return

        visible = True
        if items:
            visible = items[0].visible()

        kind, positions, color = self._overlay_item_data(overlay_id)
        if kind is not None and positions is not None and len(positions) > 0:
            import pyqtgraph.opengl as gl

            if kind == 'line':
                item = gl.GLLinePlotItem(
                    pos=positions,
                    color=color or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, '')),
                    width=self.NORMAL_WIDTH,
                    antialias=False,
                    mode='lines',
                )
            elif kind == 'cylinder':
                item = gl.GLLinePlotItem(
                    pos=positions,
                    color=color or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, '')),
                    width=self.NORMAL_WIDTH,
                    antialias=True,
                    mode='lines',
                )
            elif kind == 'point':
                item = gl.GLScatterPlotItem(
                    pos=positions,
                    color=color or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, '')),
                    size=self.DETECTION_POINT_SIZE,
                    pxMode=True,
                    glOptions='translucent',
                )
            else:
                item = gl.GLLinePlotItem(
                    pos=positions,
                    color=color or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, '')),
                    width=self.NORMAL_WIDTH,
                    antialias=True,
                    mode='lines',
                )
            self.gl_widget.addItem(item)
            item.setVisible(visible)
            self._overlays[overlay_id] = [item]
            self._overlay_batch_items[overlay_id] = item
            return

        items = []
        for obj in objects:
            color = obj.style_rgba or self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, ''))
            item = self._create_wireframe_object(obj.data, color)
            self.gl_widget.addItem(item)
            item.setVisible(visible)
            items.append(item)
        self._overlays[overlay_id] = items
        if not items:
            self._overlay_batch_items.pop(overlay_id, None)

    def _create_wireframe_object(self, box, color):
        import pyqtgraph.opengl as gl

        kind = box.get('kind', 'box')
        if kind == 'line':
            positions = self._polyline_to_line_segments(box.get('points'))
            return gl.GLLinePlotItem(
                pos=positions,
                color=color,
                width=self.NORMAL_WIDTH,
                antialias=False,
                mode='lines',
            )
        if kind == 'cylinder':
            positions = self._compute_cylinder_edges(box)
            return gl.GLLinePlotItem(
                pos=positions,
                color=color,
                width=self.NORMAL_WIDTH,
                antialias=True,
                mode='lines',
            )
        if kind == 'point':
            positions = np.asarray(((box['cx'], box['cy'], box['z']),), dtype=np.float32)
            return gl.GLScatterPlotItem(
                pos=positions,
                color=np.array([color], dtype=np.float32),
                size=self.DETECTION_POINT_SIZE,
                pxMode=True,
                glOptions='translucent',
            )
        positions = self._compute_box_edges(box)
        return gl.GLLinePlotItem(
            pos=positions,
            color=color,
            width=self.NORMAL_WIDTH,
            antialias=True,
            mode='lines',
        )

    def add_detection_boxes(self, overlay_id, boxes, detection_type='', feature_ids=None):
        if self._selected_overlay_id == overlay_id:
            self.deselect_box()

        self.remove_detection_boxes(overlay_id)
        self._overlay_feature_ids[overlay_id] = feature_ids or list(range(len(boxes)))
        self._overlay_boxes[overlay_id] = list(boxes)
        self._overlay_detection_types[overlay_id] = detection_type
        self._overlay_objects[overlay_id] = self._build_overlay_objects(
            overlay_id,
            self._overlay_boxes[overlay_id],
            self._overlay_feature_ids[overlay_id],
        )
        self._overlay_feature_index[overlay_id] = {
            obj.feature_id: obj.index
            for obj in self._overlay_objects[overlay_id]
            if obj.feature_id is not None
        }
        self._overlay_pick_indices[overlay_id] = self._build_pick_index(self._overlay_objects[overlay_id])
        self._apply_overlay_render_items(overlay_id)
        self._refresh_grid_from_scene_bounds()

    def remove_detection_boxes(self, overlay_id):
        if overlay_id not in self._overlays:
            return
        if self._selected_overlay_id == overlay_id:
            self.deselect_box()
        for item in self._overlays[overlay_id]:
            self.gl_widget.removeItem(item)
        del self._overlays[overlay_id]
        self._overlay_feature_ids.pop(overlay_id, None)
        self._overlay_boxes.pop(overlay_id, None)
        self._overlay_objects.pop(overlay_id, None)
        self._overlay_feature_index.pop(overlay_id, None)
        self._overlay_detection_types.pop(overlay_id, None)
        self._overlay_batch_items.pop(overlay_id, None)
        self._overlay_pick_indices.pop(overlay_id, None)
        self._refresh_grid_from_scene_bounds()

    def set_detection_visible(self, overlay_id, visible):
        if overlay_id not in self._overlays:
            return
        for item in self._overlays[overlay_id]:
            item.setVisible(visible)
        if self._selected_overlay_id == overlay_id and self._selected_line_item is not None:
            self._selected_line_item.setVisible(visible)
        if self._selected_overlay_id == overlay_id and self._selected_point_item is not None:
            self._selected_point_item.setVisible(visible)

    def has_overlay(self, overlay_id):
        return overlay_id in self._overlays

    # ------------------------------------------------------------------
    # Selection + handles
    # ------------------------------------------------------------------

    def select_box(self, overlay_id, box_index):
        """Highlight a specific detection object using a dedicated proxy item."""
        self.deselect_box()

        if overlay_id not in self._overlays:
            return

        data = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(data):
            return

        self._selected_overlay_id = overlay_id
        self._selected_box_index = box_index
        feature_id = None
        feature_ids = self._overlay_feature_ids.get(overlay_id, [])
        if box_index < len(feature_ids):
            feature_id = feature_ids[box_index]
        self._selection_state = OverlaySelectionState(
            overlay_id=overlay_id,
            object_index=box_index,
            feature_id=feature_id,
            edit_proxy=EditProxy(
                overlay_id=overlay_id,
                object_index=box_index,
                feature_id=feature_id,
                kind=data[box_index].get('kind', 'box'),
                data=dict(data[box_index]),
            ),
        )

        box = dict(data[box_index])
        kind = box.get('kind', 'box')
        if kind == 'line':
            self._highlight_selected_line(overlay_id, box_index)
            return
        if kind == 'cylinder':
            self._highlight_selected_cylinder(overlay_id, box_index)
            self._create_handles(box)
            return
        if kind == 'point':
            self._highlight_selected_point(overlay_id, box_index)
            return

        self._highlight_selected_box(overlay_id, box_index)
        self._create_handles(box)

    def deselect_box(self):
        """Restore normal appearance and remove handles/highlight."""
        self._remove_handles()
        self._remove_selected_line_highlight()
        self._remove_selected_point_highlight()
        self._selected_preview_box = None

        if self._selected_overlay_id is None:
            return

        self._selected_overlay_id = None
        self._selected_box_index = None
        self._selection_state = OverlaySelectionState(overlay_id='')

    def get_selected_info(self):
        if self._selected_overlay_id is None:
            return None, None, None
        fids = self._overlay_feature_ids.get(self._selected_overlay_id, [])
        fid = fids[self._selected_box_index] if self._selected_box_index < len(fids) else None
        return self._selected_overlay_id, self._selected_box_index, fid

    def selected_box_data(self):
        if self._selected_preview_box is not None:
            return dict(self._selected_preview_box)
        if self._selection_state.edit_proxy is not None:
            return dict(self._selection_state.edit_proxy.data)
        if self._selected_overlay_id is None or self._selected_box_index is None:
            return None
        boxes = self._overlay_boxes.get(self._selected_overlay_id, [])
        if self._selected_box_index < 0 or self._selected_box_index >= len(boxes):
            return None
        return dict(boxes[self._selected_box_index])

    def box_index_for_feature(self, overlay_id, feature_id):
        return self._overlay_feature_index.get(overlay_id, {}).get(feature_id)

    def refresh_overlay_feature_ids(self, overlay_id, feature_ids):
        self._overlay_feature_ids[overlay_id] = list(feature_ids)
        self._overlay_feature_index[overlay_id] = {
            feature_id: index
            for index, feature_id in enumerate(feature_ids)
        }
        boxes = self._overlay_boxes.get(overlay_id, [])
        if len(boxes) != len(feature_ids):
            return
        self._overlay_objects[overlay_id] = self._build_overlay_objects(overlay_id, boxes, feature_ids)
        self._overlay_pick_indices[overlay_id] = self._build_pick_index(self._overlay_objects[overlay_id])
        self._apply_overlay_render_items(overlay_id)
        self._refresh_grid_from_scene_bounds()

    # ------------------------------------------------------------------
    # Handle management
    # ------------------------------------------------------------------

    def _create_handles(self, box):
        """Create coloured spheres at box control points."""
        import pyqtgraph.opengl as gl
        self._remove_handles()

        positions = self._handle_positions(box)
        for name, pos in positions.items():
            color = np.array([self.HANDLE_COLORS[name]], dtype=np.float32)
            item = gl.GLScatterPlotItem(
                pos=np.array([pos], dtype=np.float32),
                color=color, size=self.HANDLE_SIZE,
                pxMode=True, glOptions='translucent',
            )
            self.gl_widget.addItem(item)
            self._handles[name] = {'item': item, 'pos': pos}

    def _remove_handles(self):
        for info in self._handles.values():
            self.gl_widget.removeItem(info['item'])
        self._handles = {}

    def _remove_selected_line_highlight(self):
        if self._selected_line_item is not None:
            self.gl_widget.removeItem(self._selected_line_item)
            self._selected_line_item = None

    def _remove_selected_point_highlight(self):
        if self._selected_point_item is not None:
            self.gl_widget.removeItem(self._selected_point_item)
            self._selected_point_item = None

    def _highlight_selected_line(self, overlay_id, box_index):
        import pyqtgraph.opengl as gl

        data = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(data):
            return
        line = data[box_index]
        points = line.get('points')
        if points is None:
            return
        self._remove_selected_line_highlight()
        self._selected_line_item = gl.GLLinePlotItem(
            pos=self._polyline_to_line_segments(points),
            color=self.SELECTED_COLOR,
            width=self.SELECTED_WIDTH,
            antialias=False,
            mode='lines',
        )
        self.gl_widget.addItem(self._selected_line_item)

    def _highlight_selected_box(self, overlay_id, box_index):
        import pyqtgraph.opengl as gl

        data = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(data):
            return
        box = data[box_index]
        self._remove_selected_line_highlight()
        self._selected_line_item = gl.GLLinePlotItem(
            pos=self._compute_box_edges(box),
            color=self.SELECTED_COLOR,
            width=self.SELECTED_WIDTH,
            antialias=True,
            mode='lines',
        )
        self.gl_widget.addItem(self._selected_line_item)

    def _highlight_selected_cylinder(self, overlay_id, box_index):
        import pyqtgraph.opengl as gl

        data = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(data):
            return
        cylinder = data[box_index]
        self._remove_selected_line_highlight()
        self._selected_line_item = gl.GLLinePlotItem(
            pos=self._compute_cylinder_edges(cylinder),
            color=self.SELECTED_COLOR,
            width=self.SELECTED_WIDTH,
            antialias=True,
            mode='lines',
        )
        self.gl_widget.addItem(self._selected_line_item)

    def _highlight_selected_point(self, overlay_id, box_index):
        import pyqtgraph.opengl as gl

        data = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(data):
            return
        point = data[box_index]
        self._remove_selected_point_highlight()
        self._selected_point_item = gl.GLScatterPlotItem(
            pos=np.asarray(((point['cx'], point['cy'], point['z']),), dtype=np.float32),
            color=np.array([self.SELECTED_COLOR], dtype=np.float32),
            size=self.SELECTED_POINT_SIZE,
            pxMode=True,
            glOptions='translucent',
        )
        self.gl_widget.addItem(self._selected_point_item)

    def preview_selected_box(self, box):
        if self._selected_overlay_id is None or self._selected_box_index is None:
            return
        preview_box = dict(box)
        self._selected_preview_box = preview_box
        if self._selection_state.edit_proxy is not None:
            self._selection_state.edit_proxy.data = dict(preview_box)
        kind = preview_box.get('kind', 'box')
        if kind == 'point':
            self._highlight_selected_point(self._selected_overlay_id, self._selected_box_index)
        elif kind == 'line':
            self._remove_selected_line_highlight()
            self._selected_line_item = None
        elif kind == 'cylinder':
            positions = self._compute_cylinder_edges(preview_box)
            if self._selected_line_item is None:
                import pyqtgraph.opengl as gl
                self._selected_line_item = gl.GLLinePlotItem(
                    pos=positions,
                    color=self.SELECTED_COLOR,
                    width=self.SELECTED_WIDTH,
                    antialias=True,
                    mode='lines',
                )
                self.gl_widget.addItem(self._selected_line_item)
            else:
                self._selected_line_item.setData(
                    pos=positions,
                    color=self.SELECTED_COLOR,
                    width=self.SELECTED_WIDTH,
                )
        else:
            positions = self._compute_box_edges(preview_box)
            if self._selected_line_item is None:
                import pyqtgraph.opengl as gl
                self._selected_line_item = gl.GLLinePlotItem(
                    pos=positions,
                    color=self.SELECTED_COLOR,
                    width=self.SELECTED_WIDTH,
                    antialias=True,
                    mode='lines',
                )
                self.gl_widget.addItem(self._selected_line_item)
            else:
                self._selected_line_item.setData(
                    pos=positions,
                    color=self.SELECTED_COLOR,
                    width=self.SELECTED_WIDTH,
                )
        self._update_handles(preview_box)

    def commit_selected_preview(self, box):
        if self._selected_overlay_id is None or self._selected_box_index is None:
            return
        self.update_single_box(self._selected_overlay_id, self._selected_box_index, box)
        self._selected_preview_box = None
        if self._selection_state.edit_proxy is not None:
            self._selection_state.edit_proxy.data = dict(box)

    def _update_handles(self, box):
        """Reposition existing handles to match updated box geometry."""
        positions = self._handle_positions(box)
        if set(positions.keys()) != set(self._handles.keys()):
            self._create_handles(box)
            return
        for name, pos in positions.items():
            self._handles[name]['pos'] = pos
            self._handles[name]['item'].setData(
                pos=np.array([pos], dtype=np.float32),
            )

    @staticmethod
    def _handle_positions(box):
        if box.get('kind') == 'cylinder':
            start = tuple(box.get('start') or (0.0, 0.0, 0.0))
            end = tuple(box.get('end') or (0.0, 0.0, 0.0))
            midpoint = (
                (start[0] + end[0]) / 2.0,
                (start[1] + end[1]) / 2.0,
                (start[2] + end[2]) / 2.0,
            )
            radius_pos = PointcloudViewer._cylinder_radius_handle_position(box)
            positions = {
                'move': midpoint,
                'start': start,
                'end': end,
            }
            if radius_pos is not None:
                positions['radius'] = radius_pos
            return positions

        cx, cy = box['cx'], box['cy']
        z_mid = (box['min_z'] + box['max_z']) / 2.0
        hw = box['width'] / 2.0
        return {
            'move':   (cx, cy, z_mid),
            'top':    (cx, cy, box['max_z']),
            'bottom': (cx, cy, box['min_z']),
            'width':  (cx + hw, cy, z_mid),
        }

    def _pick_handle_at(self, screen_x, screen_y):
        """Return the name of the handle near screen position, or None."""
        if not self._handles:
            return None

        mvp = self._build_mvp_matrix()
        if mvp is None:
            return None

        vp_w = self.gl_widget.width()
        vp_h = self.gl_widget.height()
        threshold = 20  # pixels

        best_dist = float('inf')
        best = None

        for name, info in self._handles.items():
            sx, sy = self._project_pos_to_screen(mvp, info['pos'], vp_w, vp_h)
            if sx is None:
                continue
            dist = ((sx - screen_x) ** 2 + (sy - screen_y) ** 2) ** 0.5
            if dist < threshold and dist < best_dist:
                best_dist = dist
                best = name
        return best

    def _prepare_cylinder_handle_drag(self, box, handle, drag_start_pos):
        if handle in {'move', 'start', 'end'}:
            if handle == 'move':
                plane_point = self._cylinder_midpoint(box)
            elif handle == 'start':
                plane_point = tuple(box.get('start') or (0.0, 0.0, 0.0))
            else:
                plane_point = tuple(box.get('end') or (0.0, 0.0, 0.0))
            return {
                'plane_point': plane_point,
                'plane_normal': tuple(self.camera_forward_vector()),
                'start_hit': self.unproject_screen_to_plane_point_normal(
                    drag_start_pos.x(),
                    drag_start_pos.y(),
                    plane_point,
                    self.camera_forward_vector(),
                ) if drag_start_pos is not None else None,
            }

        if handle == 'radius':
            radius_position = self._cylinder_radius_handle_position(box)
            radius_direction = self._cylinder_radius_direction(box)
            if radius_position is None or radius_direction is None:
                return {}
            p0 = np.asarray(radius_position, dtype=np.float64)
            p1 = p0 + np.asarray(radius_direction, dtype=np.float64)
            screen_dir, ppu = self._screen_direction_for_world_axis(p0, p1)
            return {
                'screen_dir': screen_dir,
                'ppu': ppu,
            }
        return {}

    def _drag_cylinder_handle(self, box, handle, drag_start_pos, pos, drag_state):
        start = np.asarray(box.get('start') or (0.0, 0.0, 0.0), dtype=np.float64)
        end = np.asarray(box.get('end') or (0.0, 0.0, 0.0), dtype=np.float64)
        radius = max(float(box.get('radius', 0.0)), 0.0001)

        if handle in {'move', 'start', 'end'}:
            plane_point = drag_state.get('plane_point')
            plane_normal = drag_state.get('plane_normal')
            if plane_point is None or plane_normal is None:
                return None
            current_hit = self.unproject_screen_to_plane_point_normal(
                pos.x(),
                pos.y(),
                plane_point,
                plane_normal,
            )
            if current_hit is None:
                return None
            current_hit = np.asarray(current_hit, dtype=np.float64)

            if handle == 'move':
                start_hit = drag_state.get('start_hit')
                if start_hit is None:
                    return None
                delta = current_hit - np.asarray(start_hit, dtype=np.float64)
                start = start + delta
                end = end + delta
            elif handle == 'start':
                start = current_hit
            else:
                end = current_hit

        elif handle == 'radius':
            screen_dir = drag_state.get('screen_dir')
            ppu = max(float(drag_state.get('ppu', 1.0)), 1e-6)
            dx = pos.x() - drag_start_pos.x()
            dy = pos.y() - drag_start_pos.y()
            delta_proj = (dx * screen_dir[0] + dy * screen_dir[1]) if screen_dir else 0.0
            radius = max(radius + delta_proj / ppu, 0.0001)
        else:
            return None

        axis_length = float(np.linalg.norm(end - start))
        if axis_length <= 1e-9:
            return None

        return {
            'kind': 'cylinder',
            'start': (float(start[0]), float(start[1]), float(start[2])),
            'end': (float(end[0]), float(end[1]), float(end[2])),
            'points': (
                (float(start[0]), float(start[1]), float(start[2])),
                (float(end[0]), float(end[1]), float(end[2])),
            ),
            'radius': float(radius),
            'diameter': float(radius * 2.0),
            'cx': float((start[0] + end[0]) / 2.0),
            'cy': float((start[1] + end[1]) / 2.0),
            'min_z': float(min(start[2], end[2])),
            'max_z': float(max(start[2], end[2])),
            'pick_z': float((start[2] + end[2]) / 2.0),
        }

    def _screen_direction_for_world_axis(self, start, end):
        start_screen = self._project_to_screen(*tuple(start))
        end_screen = self._project_to_screen(*tuple(end))
        if start_screen is None or end_screen is None:
            return (0.0, -1.0), 1.0
        dx = end_screen[0] - start_screen[0]
        dy = end_screen[1] - start_screen[1]
        length = math.hypot(dx, dy)
        if length <= 0.5:
            return (0.0, -1.0), 1.0
        return (dx / length, dy / length), length

    # ------------------------------------------------------------------
    # Per-box update
    # ------------------------------------------------------------------

    def update_single_box(self, overlay_id, box_index, new_box_data):
        if overlay_id not in self._overlays:
            return
        boxes = self._overlay_boxes.get(overlay_id, [])
        if box_index < 0 or box_index >= len(boxes):
            return
        if not self._overlays.get(overlay_id):
            return
        self._overlay_boxes[overlay_id][box_index] = dict(new_box_data)
        self._refresh_overlay_object(overlay_id, box_index)
        self._apply_overlay_render_items(overlay_id)
        self._refresh_grid_from_scene_bounds()

        if self._selected_overlay_id == overlay_id and self._selected_box_index == box_index:
            self._selected_preview_box = None
            if self._selection_state.edit_proxy is not None:
                self._selection_state.edit_proxy.data = dict(new_box_data)
            self.preview_selected_box(new_box_data)

    # ------------------------------------------------------------------
    # 3D pick
    # ------------------------------------------------------------------

    def pick_box_at_screen_pos(self, screen_x, screen_y):
        mvp = self._build_mvp_matrix()
        if mvp is None:
            return None, None, None

        ray = self._screen_ray(screen_x, screen_y)
        if ray is None:
            return None, None, None
        ray_origin, ray_direction = ray

        best_hit = None
        best_dist = float('inf')
        threshold = self.PICK_SCREEN_THRESHOLD
        vp_w = self.gl_widget.width()
        vp_h = self.gl_widget.height()

        def overlay_is_visible(layer_id):
            if layer_id in self._overlays and self._overlays[layer_id]:
                return self._overlays[layer_id][0].visible()
            return True

        for overlay_id, objects in self._overlay_objects.items():
            if not objects:
                continue
            if not overlay_is_visible(overlay_id):
                continue

            root = self._overlay_pick_indices.get(overlay_id)
            if root is None:
                continue

            for object_index in self._query_pick_index(root, ray_origin, ray_direction):
                obj = objects[object_index]
                hit_depth = self._object_hit_depth(obj, ray_origin, ray_direction)
                if hit_depth is None:
                    continue

                screen_dist = self._box_screen_distance(mvp, obj.data, screen_x, screen_y, vp_w, vp_h)
                if screen_dist is None:
                    screen_dist = 0.0
                if obj.kind in {'line', 'point', 'cylinder'} and screen_dist > threshold:
                    continue

                if (
                    best_hit is None
                    or hit_depth < best_hit[0] - 1e-6
                    or (abs(hit_depth - best_hit[0]) <= 1e-6 and screen_dist < best_dist)
                ):
                    best_hit = (hit_depth, overlay_id, object_index, obj.feature_id)
                    best_dist = screen_dist

        if best_hit is None:
            best_fallback = None
            for overlay_id, objects in self._overlay_objects.items():
                if not objects or not overlay_is_visible(overlay_id):
                    continue

                fallback = self._screen_space_fallback_hit(
                    objects,
                    lambda obj: self._box_screen_distance(
                        mvp, obj.data, screen_x, screen_y, vp_w, vp_h,
                    ),
                    threshold,
                )
                if fallback is None:
                    continue

                object_index, feature_id, screen_dist = fallback
                if best_fallback is None or screen_dist < best_fallback[0]:
                    best_fallback = (screen_dist, overlay_id, object_index, feature_id)

            if best_fallback is None:
                return None, None, None
            return best_fallback[1], best_fallback[2], best_fallback[3]
        return best_hit[1], best_hit[2], best_hit[3]

    def _has_pickable_object_at_screen_pos(self, screen_x, screen_y):
        overlay_id, box_index, _feature_id = self.pick_box_at_screen_pos(screen_x, screen_y)
        return overlay_id is not None and box_index is not None

    def fit_to_selection(self):
        if self._selected_overlay_id is None or self._selected_box_index is None:
            return
        boxes = self._overlay_boxes.get(self._selected_overlay_id, [])
        if self._selected_box_index < 0 or self._selected_box_index >= len(boxes):
            return
        self._fit_camera_to_boxes([boxes[self._selected_box_index]])

    def fit_to_overlays(self, overlay_ids=None, visible_only=True):
        boxes = []
        target_ids = overlay_ids if overlay_ids is not None else list(self._overlay_boxes.keys())
        for overlay_id in target_ids:
            if overlay_id not in self._overlay_boxes:
                continue
            if (
                visible_only
                and overlay_id in self._overlays
                and self._overlays[overlay_id]
                and not self._overlays[overlay_id][0].visible()
            ):
                continue
            boxes.extend(self._overlay_boxes.get(overlay_id, []))

        bounds = self._bounds_for_boxes(boxes)
        if bounds is None:
            return
        self._fit_camera_to_bounds(bounds)
        self._update_grid_from_bounds(bounds)

    def _overlay_bounds(self, overlay_ids=None, visible_only=False):
        boxes = []
        target_ids = overlay_ids if overlay_ids is not None else list(self._overlay_boxes.keys())
        for overlay_id in target_ids:
            overlay_boxes = self._overlay_boxes.get(overlay_id, [])
            if not overlay_boxes:
                continue
            if visible_only and not self._overlay_is_visible(overlay_id):
                continue
            boxes.extend(overlay_boxes)
        return self._bounds_for_boxes(boxes)

    def fit_to_scope(self):
        if self._point_cloud_bounds is not None:
            self._fit_camera_to_bounds(self._point_cloud_bounds)
            return
        self.fit_to_overlays()

    def reset_camera(self):
        self.fit_to_scope()

    @staticmethod
    def _event_button(event):
        button_getter = getattr(event, 'button', None)
        if callable(button_getter):
            return button_getter()
        return None

    @staticmethod
    def _event_buttons(event):
        buttons_getter = getattr(event, 'buttons', None)
        if callable(buttons_getter):
            return buttons_getter()
        return Qt.NoButton

    @staticmethod
    def _event_position_xy(event):
        position_getter = getattr(event, 'position', None)
        if callable(position_getter):
            pos = position_getter()
            return float(pos.x()), float(pos.y())
        pos_getter = getattr(event, 'pos', None)
        if callable(pos_getter):
            pos = pos_getter()
            return float(pos.x()), float(pos.y())
        return None

    @staticmethod
    def _event_wheel_delta(event):
        for delta_name in ('angleDelta', 'pixelDelta'):
            delta_getter = getattr(event, delta_name, None)
            if not callable(delta_getter):
                continue
            delta = delta_getter()
            y_value = float(delta.y()) if hasattr(delta, 'y') else 0.0
            x_value = float(delta.x()) if hasattr(delta, 'x') else 0.0
            if abs(y_value) > 0.0:
                return y_value
            if abs(x_value) > 0.0:
                return x_value
        return 0.0

    @staticmethod
    def _accept_event(event):
        accept = getattr(event, 'accept', None)
        if callable(accept):
            accept()

    def _begin_navigation_drag(self, event):
        if self._interaction_mode != 'select':
            return False

        button = self._event_button(event)
        if button not in (Qt.LeftButton, Qt.RightButton):
            return False

        event_pos = self._event_position_xy(event)
        if event_pos is None:
            return False

        object_hit = button == Qt.LeftButton and self._has_pickable_object_at_screen_pos(
            event_pos[0],
            event_pos[1],
        )
        action = interaction.mouse_press_action(
            self._interaction_mode,
            'left' if button == Qt.LeftButton else 'right',
            object_hit=object_hit,
        )
        if action == 'object_press':
            self._accept_event(event)
            return True
        if action not in {'orbit', 'pan'}:
            return False

        center = self.gl_widget.opts.get('center')
        if center is None:
            return False

        # Pivot at the structure under the cursor: rotation and panning then
        # revolve around what the user grabbed instead of a stale center.
        self._apply_depth_pivot(event_pos[0], event_pos[1])
        center = self.gl_widget.opts.get('center')

        mode = action
        self._navigation_drag = {
            'mode': mode,
            'last_pos': event_pos,
            'center': (float(center.x()), float(center.y()), float(center.z())),
            'normal': tuple(self.camera_forward_vector()),
        }
        self._begin_interaction_lod()
        self._accept_event(event)
        return True

    def _update_navigation_drag(self, event):
        drag = self._navigation_drag
        if drag is None:
            return False

        mode = drag.get('mode')
        buttons = self._event_buttons(event)
        if mode == 'orbit' and not (buttons & Qt.LeftButton):
            self._navigation_drag = None
            self._schedule_lod_restore()
            return False
        if mode == 'pan' and not (buttons & Qt.RightButton):
            self._navigation_drag = None
            self._schedule_lod_restore()
            return False

        event_pos = self._event_position_xy(event)
        if event_pos is None:
            return False

        last_x, last_y = drag['last_pos']
        dx = float(event_pos[0]) - float(last_x)
        dy = float(event_pos[1]) - float(last_y)
        if dx == 0.0 and dy == 0.0:
            self._accept_event(event)
            return True

        if mode == 'orbit':
            opts = self.gl_widget.opts
            azimuth, elevation = orbit_angles_for_drag(
                opts.get('azimuth', 45.0),
                opts.get('elevation', 30.0),
                dx,
                dy,
            )
            self.gl_widget.setCameraPosition(azimuth=azimuth, elevation=elevation)
        else:
            self._pan_camera_by_screen_drag(drag['last_pos'], event_pos)

        drag['last_pos'] = event_pos
        self._accept_event(event)
        return True

    def _finish_navigation_drag(self, event):
        if self._navigation_drag is None:
            return False

        button = self._event_button(event)
        mode = self._navigation_drag.get('mode')
        if (mode == 'orbit' and button != Qt.LeftButton) or (mode == 'pan' and button != Qt.RightButton):
            return False

        self._navigation_drag = None
        self._schedule_lod_restore()
        self._accept_event(event)
        return True

    def _pan_camera_by_screen_drag(self, start_pos, end_pos):
        center = self.gl_widget.opts.get('center')
        if center is None:
            return

        center_point = (float(center.x()), float(center.y()), float(center.z()))
        plane_normal = self.camera_forward_vector()
        start_hit = self.unproject_screen_to_plane_point_normal(
            start_pos[0], start_pos[1], center_point, plane_normal,
        )
        end_hit = self.unproject_screen_to_plane_point_normal(
            end_pos[0], end_pos[1], center_point, plane_normal,
        )
        if start_hit is None or end_hit is None:
            return

        import pyqtgraph as pg
        new_center = tuple(
            center_point[index] + float(start_hit[index]) - float(end_hit[index])
            for index in range(3)
        )
        self.gl_widget.opts['center'] = pg.Vector(*new_center)
        self.gl_widget.update()

    def _handle_navigation_double_click(self, event):
        if self._interaction_mode != 'select':
            return False
        if self._event_button(event) != Qt.LeftButton:
            return False

        event_pos = self._event_position_xy(event)
        if event_pos is None:
            return False

        focus = self._focus_target_at_screen_pos(event_pos[0], event_pos[1])
        if focus is None:
            return False

        point, radius = focus
        self._focus_camera_on_point(point, radius)
        self._navigation_drag = None
        self._accept_event(event)
        return True

    def _focus_target_at_screen_pos(self, screen_x, screen_y):
        point_focus = self._point_cloud_focus_at_screen_pos(screen_x, screen_y)
        if point_focus is not None:
            return point_focus

        overlay_id, box_index, _feature_id = self.pick_box_at_screen_pos(screen_x, screen_y)
        boxes = self._overlay_boxes.get(overlay_id, []) if overlay_id is not None else []
        if box_index is not None and 0 <= box_index < len(boxes):
            return self._box_focus_target(boxes[box_index])

        center = self.gl_widget.opts.get('center')
        if center is None:
            return None
        center_point = (float(center.x()), float(center.y()), float(center.z()))
        fallback = self.unproject_screen_to_plane_point_normal(
            screen_x,
            screen_y,
            center_point,
            self.camera_forward_vector(),
        )
        if fallback is None:
            return None
        current_distance = float(self.gl_widget.opts.get('distance', 1.0))
        return fallback, max(current_distance * 0.08, 0.05)

    def _point_cloud_focus_at_screen_pos(self, screen_x, screen_y):
        ray = self._screen_ray(screen_x, screen_y)
        if ray is None:
            return None
        ray_origin, ray_direction = ray

        distance = max(float(self.gl_widget.opts.get('distance', 1.0)), self.NAVIGATION_MIN_DISTANCE)
        fov_deg = float(self.gl_widget.opts.get('fov', 60.0))
        viewport_h = max(int(self.gl_widget.height()), 1)
        fov_rad = math.radians(max(fov_deg, 1.0) / 2.0)
        pick_radius = 2.0 * distance * math.tan(fov_rad) * (self.PICK_SCREEN_THRESHOLD / float(viewport_h))
        if pick_radius <= 0.0:
            return None

        best_point = None
        best_distance = None
        for layer in self._point_cloud_layers.values():
            xyz = layer.get('xyz')
            if xyz is None or len(xyz) == 0:
                continue
            # Subsample huge clouds: for finding a focus/pivot depth a few
            # hundred thousand candidates are plenty, and this runs on
            # every navigation-drag start.
            stride = max(1, len(xyz) // 400_000)
            points = np.asarray(xyz[::stride], dtype=np.float64)
            offsets = points - ray_origin
            depths = offsets @ ray_direction
            mask = depths > 0.0
            if not np.any(mask):
                continue

            masked_points = points[mask]
            masked_depths = depths[mask]
            closest = ray_origin + masked_depths[:, None] * ray_direction
            distances = np.linalg.norm(masked_points - closest, axis=1)
            local_index = int(np.argmin(distances))
            local_distance = float(distances[local_index])
            if local_distance > pick_radius:
                continue
            if best_distance is None or local_distance < best_distance:
                best_distance = local_distance
                best_point = tuple(float(value) for value in masked_points[local_index])

        if best_point is None:
            return None
        return best_point, max(best_distance or 0.0, 0.05)

    def _apply_depth_pivot(self, screen_x, screen_y):
        """Re-anchor orbit/pan/zoom pivot to the scene depth under the cursor.

        Shifts the look-at center along the current view axis and compensates
        the camera distance, so the rendered image does not change - but all
        subsequent rotation, panning and zooming pivot at the structure the
        cursor points at.
        """
        import pyqtgraph as pg

        opts = self.gl_widget.opts
        center = opts.get('center')
        if center is None:
            return

        focus = self._focus_target_at_screen_pos(screen_x, screen_y)
        if focus is None:
            return

        pivot = depth_anchored_pivot(
            (float(center.x()), float(center.y()), float(center.z())),
            self.camera_forward_vector(),
            focus[0],
            float(opts.get('distance', 1.0)),
            minimum_distance=self.NAVIGATION_MIN_DISTANCE,
        )
        if pivot is None:
            return
        new_center, new_distance = pivot
        opts['center'] = pg.Vector(*new_center)
        opts['distance'] = new_distance
        self._last_depth_pivot = (
            self._depth_pivot_clock.elapsed(), float(screen_x), float(screen_y),
        )

    def _apply_depth_pivot_throttled(self, screen_x, screen_y,
                                     interval_ms=400, move_threshold_px=40):
        """Depth re-anchor for event streams (wheel): skip while the cursor
        stays put and the last anchor is fresh."""
        last = self._last_depth_pivot
        if last is not None:
            elapsed_ms = self._depth_pivot_clock.elapsed() - last[0]
            if (
                elapsed_ms < interval_ms
                and abs(float(screen_x) - last[1]) < move_threshold_px
                and abs(float(screen_y) - last[2]) < move_threshold_px
            ):
                return
        self._apply_depth_pivot(screen_x, screen_y)

    def _focus_camera_on_point(self, point, radius):
        import pyqtgraph as pg

        fov_deg = float(self.gl_widget.opts.get('fov', 60.0))
        distance = focus_distance_for_radius(
            radius,
            fov_deg,
            minimum_distance=self.NAVIGATION_MIN_DISTANCE,
        )
        self.gl_widget.opts['center'] = pg.Vector(float(point[0]), float(point[1]), float(point[2]))
        self.gl_widget.setCameraPosition(distance=distance)
        self.gl_widget.update()

    def _handle_wheel_zoom(self, event):
        modifiers_getter = getattr(event, 'modifiers', None)
        modifiers = modifiers_getter() if callable(modifiers_getter) else Qt.NoModifier
        if modifiers & Qt.ControlModifier:
            return False

        delta = self._event_wheel_delta(event)
        if delta == 0.0:
            return False

        opts = self.gl_widget.opts
        event_pos = self._event_position_xy(event)
        if event_pos is not None:
            # Anchor the zoom at the real scene depth under the cursor
            # (throttled; consecutive wheel ticks reuse the anchor). Must
            # happen before the distances are read - it adjusts them.
            self._apply_depth_pivot_throttled(event_pos[0], event_pos[1])

        old_distance = float(opts.get('distance', 0.0))
        new_distance = wheel_zoom_distance(
            old_distance,
            delta,
            minimum_distance=self.NAVIGATION_MIN_DISTANCE,
        )
        if new_distance == old_distance:
            return False

        center = opts.get('center')
        if center is not None:
            old_center = (float(center.x()), float(center.y()), float(center.z()))
            if event_pos is not None:
                anchor = self.unproject_screen_to_plane_point_normal(
                    event_pos[0],
                    event_pos[1],
                    old_center,
                    self.camera_forward_vector(),
                )
                if anchor is not None:
                    import pyqtgraph as pg
                    new_center = zoom_center_for_anchor(
                        old_center,
                        anchor,
                        old_distance,
                        new_distance,
                    )
                    opts['center'] = pg.Vector(*new_center)

        self._begin_interaction_lod()
        self._schedule_lod_restore()
        opts['distance'] = new_distance
        self.gl_widget.update()
        self._accept_event(event)
        return True

    def set_top_down_view(self, center_x, center_y, width, height, center_z=None, padding=1.1):
        import pyqtgraph as pg

        if self._point_cloud_bounds is None and self._overlay_bounds() is None:
            return

        if center_z is None:
            center_z = self._default_center_z()

        viewport_w = max(int(self.gl_widget.width()), 1)
        viewport_h = max(int(self.gl_widget.height()), 1)
        fov_deg = float(self.gl_widget.opts.get('fov', 60))
        distance = camera_distance_for_extent(
            width,
            height,
            viewport_w,
            viewport_h,
            fov_deg,
            padding=padding,
            minimum_distance=self.NAVIGATION_MIN_DISTANCE,
        )

        self.gl_widget.opts['center'] = pg.Vector(float(center_x), float(center_y), float(center_z))
        self.gl_widget.setCameraPosition(distance=distance, elevation=90, azimuth=-90)

    def set_map_synced_top_down_view(
        self,
        center_x,
        center_y,
        width,
        height,
        center_z=None,
        map_rotation_deg=0.0,
        padding=1.0,
    ):
        import pyqtgraph as pg

        if self._point_cloud_bounds is None and self._overlay_bounds() is None:
            return

        if center_z is None:
            center_z = self._default_center_z()

        viewport_w = max(int(self.gl_widget.width()), 1)
        viewport_h = max(int(self.gl_widget.height()), 1)
        fov_deg = float(self.gl_widget.opts.get('fov', 60))
        distance = camera_distance_for_extent(
            width,
            height,
            viewport_w,
            viewport_h,
            fov_deg,
            padding=padding,
            minimum_distance=self.NAVIGATION_MIN_DISTANCE,
        )

        # azimuth = -90 means "north up" for the current MVP implementation.
        azimuth = -90.0 - float(map_rotation_deg)
        self.gl_widget.opts['center'] = pg.Vector(float(center_x), float(center_y), float(center_z))
        self.gl_widget.setCameraPosition(distance=distance, elevation=90, azimuth=azimuth)

    def current_camera_state(self):
        opts = self.gl_widget.opts
        center = opts.get('center')
        return {
            'distance': float(opts.get('distance', 0.0)),
            'elevation': float(opts.get('elevation', 0.0)),
            'azimuth': float(opts.get('azimuth', 0.0)),
            'fov': float(opts.get('fov', 60.0)),
            'center_x': float(center.x()) if center is not None else 0.0,
            'center_y': float(center.y()) if center is not None else 0.0,
            'center_z': float(center.z()) if center is not None else 0.0,
            'viewport_width': max(int(self.gl_widget.width()), 1),
            'viewport_height': max(int(self.gl_widget.height()), 1),
        }

    def current_top_down_extent(self):
        state = self.current_camera_state()
        elevation = abs(state['elevation'])
        if elevation < 80.0:
            return None

        fov_rad = math.radians(max(state['fov'], 1.0) / 2.0)
        aspect = float(state['viewport_width']) / float(state['viewport_height'])
        visible_width = 2.0 * state['distance'] * math.tan(fov_rad)
        visible_height = visible_width / aspect
        rotation_deg = - (state['azimuth'] + 90.0)

        return {
            'xmin': state['center_x'] - visible_width / 2.0,
            'xmax': state['center_x'] + visible_width / 2.0,
            'ymin': state['center_y'] - visible_height / 2.0,
            'ymax': state['center_y'] + visible_height / 2.0,
            'rotation_deg': rotation_deg,
            'center_z': state['center_z'],
        }

    def current_view_bounds_on_plane(self, plane_z=0.0):
        viewport_w = max(int(self.gl_widget.width()), 1)
        viewport_h = max(int(self.gl_widget.height()), 1)
        corners = (
            (0, 0),
            (viewport_w - 1, 0),
            (viewport_w - 1, viewport_h - 1),
            (0, viewport_h - 1),
        )
        hits = []
        for screen_x, screen_y in corners:
            hit = self.unproject_screen_to_plane(screen_x, screen_y, plane_z)
            if hit is not None:
                hits.append(hit)
        if len(hits) < 2:
            return None

        xs = [point[0] for point in hits]
        ys = [point[1] for point in hits]
        return (
            (float(min(xs)), float(min(ys))),
            (float(max(xs)), float(max(ys))),
        )

    # ------------------------------------------------------------------
    # Interaction mode (for box placement)
    # ------------------------------------------------------------------

    def set_interaction_mode(self, mode):
        self._interaction_mode = mode
        if mode == 'place':
            self.gl_widget.setCursor(QCursor(Qt.CrossCursor))
        else:
            self.gl_widget.setCursor(QCursor(Qt.ArrowCursor))

    # ------------------------------------------------------------------
    # Projection helpers
    # ------------------------------------------------------------------

    def _build_mvp_matrix(self):
        """Build MVP matrix from pyqtgraph camera params (version-safe)."""
        opts = self.gl_widget.opts
        distance = opts['distance']
        fov = opts.get('fov', 60)
        center = opts['center']

        vp_w = self.gl_widget.width()
        vp_h = self.gl_widget.height()
        if vp_w == 0 or vp_h == 0 or distance == 0:
            return None

        view = QMatrix4x4()
        view.translate(0.0, 0.0, -distance)
        if opts.get('rotationMethod', 'euler') == 'quaternion':
            view.rotate(opts['rotation'])
        else:
            view.rotate(opts.get('elevation', 30) - 90, 1, 0, 0)
            view.rotate(opts.get('azimuth', 45) + 90, 0, 0, -1)
        view.translate(-center.x(), -center.y(), -center.z())

        near_clip = distance * 0.001
        far_clip = distance * 1000.0
        r = near_clip * math.tan(fov * 0.5 * math.pi / 180.0)
        t = r * vp_h / vp_w

        proj = QMatrix4x4()
        proj.frustum(-r, r, -t, t, near_clip, far_clip)

        return proj * view

    @staticmethod
    def _project_pos_to_screen(mvp, pos, vp_w, vp_h):
        """Project a 3D point to screen coords.  Returns (sx, sy) or (None, None)."""
        clip = mvp.map(QVector4D(pos[0], pos[1], pos[2], 1.0))
        w = clip.w()
        if w == 0:
            return None, None
        sx = (clip.x() / w + 1.0) / 2.0 * vp_w
        sy = (1.0 - clip.y() / w) / 2.0 * vp_h
        return sx, sy

    @staticmethod
    def _distance_point_to_segment_2d(point, start, end):
        px, py = point
        x1, y1 = start
        x2, y2 = end
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5

    def _box_screen_distance(self, mvp, box, screen_x, screen_y, vp_w, vp_h):
        if box.get('kind') == 'line':
            points = box.get('points') or ()
            if len(points) < 2:
                return None
            best = None
            for idx in range(1, len(points)):
                start = self._project_pos_to_screen(mvp, points[idx - 1], vp_w, vp_h)
                end = self._project_pos_to_screen(mvp, points[idx], vp_w, vp_h)
                if start[0] is None or end[0] is None:
                    continue
                dist = self._distance_point_to_segment_2d((screen_x, screen_y), start, end)
                best = dist if best is None else min(best, dist)
            return best

        if box.get('kind') == 'cylinder':
            start = box.get('start') or (0.0, 0.0, 0.0)
            end = box.get('end') or (0.0, 0.0, 0.0)
            start_screen = self._project_pos_to_screen(mvp, start, vp_w, vp_h)
            end_screen = self._project_pos_to_screen(mvp, end, vp_w, vp_h)
            if start_screen[0] is None or end_screen[0] is None:
                return None

            radius_pos = self._cylinder_radius_handle_position(box)
            midpoint = self._cylinder_midpoint(box)
            midpoint_screen = self._project_pos_to_screen(mvp, midpoint, vp_w, vp_h)
            radius_screen = (
                self._project_pos_to_screen(mvp, radius_pos, vp_w, vp_h)
                if radius_pos is not None else (None, None)
            )

            radius_px = 0.0
            if midpoint_screen[0] is not None and radius_screen[0] is not None:
                radius_px = math.hypot(
                    radius_screen[0] - midpoint_screen[0],
                    radius_screen[1] - midpoint_screen[1],
                )

            padding = max(radius_px, 6.0)
            min_x = min(start_screen[0], end_screen[0]) - padding
            max_x = max(start_screen[0], end_screen[0]) + padding
            min_y = min(start_screen[1], end_screen[1]) - padding
            max_y = max(start_screen[1], end_screen[1]) + padding
            if screen_x < min_x or screen_x > max_x or screen_y < min_y or screen_y > max_y:
                return None

            edges = self._compute_cylinder_edges(box, side_count=8)
            best = None
            for idx in range(0, len(edges), 2):
                edge_start = self._project_pos_to_screen(mvp, edges[idx], vp_w, vp_h)
                edge_end = self._project_pos_to_screen(mvp, edges[idx + 1], vp_w, vp_h)
                if edge_start[0] is None or edge_end[0] is None:
                    continue
                dist = self._distance_point_to_segment_2d(
                    (screen_x, screen_y),
                    edge_start,
                    edge_end,
                )
                best = dist if best is None else min(best, dist)

            if best is not None:
                return best

            axis_dist = self._distance_point_to_segment_2d(
                (screen_x, screen_y),
                start_screen,
                end_screen,
            )
            return max(0.0, axis_dist - radius_px)

        if box.get('kind') == 'point':
            point = self._project_pos_to_screen(mvp, (box['cx'], box['cy'], box['z']), vp_w, vp_h)
            if point[0] is None:
                return None
            return ((point[0] - screen_x) ** 2 + (point[1] - screen_y) ** 2) ** 0.5

        edges = self._compute_box_edges(box)
        best = None
        for idx in range(0, len(edges), 2):
            start = self._project_pos_to_screen(mvp, edges[idx], vp_w, vp_h)
            end = self._project_pos_to_screen(mvp, edges[idx + 1], vp_w, vp_h)
            if start[0] is None or end[0] is None:
                continue
            dist = self._distance_point_to_segment_2d((screen_x, screen_y), start, end)
            best = dist if best is None else min(best, dist)
        return best

    def _project_to_screen(self, x, y, z):
        """Convenience: project a single 3D point to screen using current MVP."""
        mvp = self._build_mvp_matrix()
        if mvp is None:
            return None
        sx, sy = self._project_pos_to_screen(
            mvp, (x, y, z), self.gl_widget.width(), self.gl_widget.height(),
        )
        if sx is None:
            return None
        return (sx, sy)

    def _screen_ray(self, screen_x, screen_y):
        mvp = self._build_mvp_matrix()
        if mvp is None:
            return None

        mvp_inv, ok = mvp.inverted()
        if not ok:
            return None

        vp_w = self.gl_widget.width()
        vp_h = self.gl_widget.height()
        ndc_x = (2.0 * screen_x / vp_w) - 1.0
        ndc_y = 1.0 - (2.0 * screen_y / vp_h)

        near_world = mvp_inv.map(QVector4D(ndc_x, ndc_y, -1.0, 1.0))
        far_world = mvp_inv.map(QVector4D(ndc_x, ndc_y, 1.0, 1.0))
        if near_world.w() == 0 or far_world.w() == 0:
            return None

        near = np.array([near_world.x(), near_world.y(), near_world.z()], dtype=np.float64) / near_world.w()
        far = np.array([far_world.x(), far_world.y(), far_world.z()], dtype=np.float64) / far_world.w()
        direction = far - near
        direction_length = float(np.linalg.norm(direction))
        if direction_length <= 1e-10:
            return None
        return near, direction / direction_length

    def camera_forward_vector(self):
        ray = self._screen_ray(self.gl_widget.width() / 2.0, self.gl_widget.height() / 2.0)
        if ray is None:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return ray[1]

    def unproject_screen_to_plane_point_normal(self, screen_x, screen_y, plane_point, plane_normal):
        ray = self._screen_ray(screen_x, screen_y)
        if ray is None:
            return None

        ray_origin, ray_direction = ray
        plane_point = np.asarray(plane_point, dtype=np.float64)
        plane_normal = np.asarray(plane_normal, dtype=np.float64)
        normal_length = float(np.linalg.norm(plane_normal))
        if normal_length <= 1e-10:
            return None
        plane_normal = plane_normal / normal_length

        denominator = float(np.dot(ray_direction, plane_normal))
        if abs(denominator) <= 1e-10:
            return None
        t = float(np.dot(plane_point - ray_origin, plane_normal) / denominator)
        if t < 0:
            return None
        hit = ray_origin + ray_direction * t
        return float(hit[0]), float(hit[1]), float(hit[2])

    def unproject_screen_to_plane(self, screen_x, screen_y, plane_z=0.0):
        """Convert screen coords to 3D viewer coords on plane z = plane_z."""
        ray = self._screen_ray(screen_x, screen_y)
        if ray is None:
            return None
        near, direction = ray
        if abs(direction[2]) < 1e-10:
            return None
        t = (plane_z - near[2]) / direction[2]
        if t < 0:
            return None

        hit = near + t * direction
        return float(hit[0]), float(hit[1]), float(hit[2])

    # ------------------------------------------------------------------
    # Internal — click dispatch
    # ------------------------------------------------------------------

    def _on_viewer_click(self, screen_x, screen_y):
        if self._interaction_mode == 'place':
            plane_z = self._default_center_z()
            result = self.unproject_screen_to_plane(screen_x, screen_y, plane_z)
            self.set_interaction_mode('select')
            if result is not None:
                self.box_placement_requested.emit(*result)
        else:
            overlay_id, box_index, feature_id = self.pick_box_at_screen_pos(
                screen_x, screen_y,
            )
            self.box_selected.emit(overlay_id, box_index, feature_id)

    # ------------------------------------------------------------------
    # Wireframe geometry
    # ------------------------------------------------------------------

    @staticmethod
    def _polyline_to_line_segments(points):
        return box_geometry.polyline_to_line_segments(points)

    _positions_bounds = staticmethod(box_geometry.positions_bounds)

    def _build_overlay_objects(self, overlay_id, boxes, feature_ids):
        objects = []
        for index, box in enumerate(boxes):
            feature_id = feature_ids[index] if index < len(feature_ids) else None
            objects.append(self._build_overlay_object(overlay_id, index, box, feature_id))
        return objects

    def _build_overlay_object(self, overlay_id, index, box, feature_id):
        render_primitives = self._build_render_primitives(box)
        pick_primitives = self._build_pick_primitives(box)
        bounds_world = self._bounds_for_pick_primitives(pick_primitives)
        style_rgba = self._object_rgba(
            overlay_id,
            box,
            feature_id,
            self._default_overlay_rgba(self._overlay_detection_types.get(overlay_id, '')),
        )
        return OverlayObject(
            layer_id=overlay_id,
            feature_id=feature_id,
            index=index,
            kind=box.get('kind', 'box'),
            data=dict(box),
            render_primitives=tuple(render_primitives),
            pick_primitives=tuple(pick_primitives),
            bounds_world=bounds_world,
            style_rgba=style_rgba,
        )

    def _refresh_overlay_object(self, overlay_id, box_index):
        objects = self._overlay_objects.get(overlay_id)
        boxes = self._overlay_boxes.get(overlay_id)
        feature_ids = self._overlay_feature_ids.get(overlay_id, [])
        if objects is None or boxes is None or box_index < 0 or box_index >= len(boxes):
            return
        feature_id = feature_ids[box_index] if box_index < len(feature_ids) else None
        box = boxes[box_index]
        objects[box_index] = self._build_overlay_object(overlay_id, box_index, box, feature_id)
        self._overlay_pick_indices[overlay_id] = self._build_pick_index(objects)

    def _build_render_primitives(self, box):
        kind = box.get('kind', 'box')
        if kind == 'point':
            positions = np.asarray(((box['cx'], box['cy'], box['z']),), dtype=np.float32)
            return (RenderPrimitive(kind='point', positions=positions, bounds_world=self._positions_bounds(positions)),)
        if kind == 'line':
            positions = self._polyline_to_line_segments(box.get('points'))
            return (RenderPrimitive(kind='line', positions=positions, bounds_world=self._positions_bounds(positions)),)
        if kind == 'cylinder':
            positions = self._compute_cylinder_edges(box)
            return (RenderPrimitive(kind='cylinder', positions=positions, bounds_world=self._positions_bounds(positions)),)
        positions = self._compute_box_edges(box)
        return (RenderPrimitive(kind='box', positions=positions, bounds_world=self._positions_bounds(positions)),)

    # Pick pipeline: thin delegations to viewer.picking (pure, unit-tested).

    def _build_pick_primitives(self, box):
        return picking.build_pick_primitives(box, self.LINE_PICK_RADIUS, self.POINT_PICK_RADIUS)

    _bounds_for_pick_primitives = staticmethod(picking.bounds_for_pick_primitives)
    _capsule_pick_primitive = staticmethod(picking.capsule_pick_primitive)
    _box_bounds = staticmethod(box_geometry.box_bounds)
    _bounds_focus_target = staticmethod(box_geometry.bounds_focus_target)

    @classmethod
    def _box_focus_target(cls, box):
        return box_geometry.box_focus_target(box, cls.POINT_PICK_RADIUS)

    def _build_pick_index(self, objects):
        return picking.build_pick_index(objects, self.PICK_BVH_LEAF_SIZE)

    def _build_pick_node(self, objects, object_indices):
        return picking.build_pick_node(objects, object_indices, self.PICK_BVH_LEAF_SIZE)

    _query_pick_index = staticmethod(picking.query_pick_index)
    _object_hit_depth = staticmethod(picking.object_hit_depth)
    _screen_space_fallback_hit = staticmethod(picking.screen_space_fallback_hit)
    _primitive_hit_depth = staticmethod(picking.primitive_hit_depth)
    _ray_aabb_hit = staticmethod(picking.ray_aabb_hit)
    _ray_sphere_hit = staticmethod(picking.ray_sphere_hit)
    _ray_capsule_hit = staticmethod(picking.ray_capsule_hit)

    # Overlay geometry: thin delegations to viewer.box_geometry (pure).

    _build_batched_line_positions = staticmethod(box_geometry.build_batched_line_positions)
    _build_batched_box_positions = staticmethod(box_geometry.build_batched_box_positions)
    _build_batched_cylinder_positions = staticmethod(box_geometry.build_batched_cylinder_positions)
    _build_batched_point_positions = staticmethod(box_geometry.build_batched_point_positions)

    def _fit_camera_to_boxes(self, boxes):
        points = box_geometry.collect_box_outline_points(boxes)
        if points is None:
            return
        self._fit_camera(points)

    _bounds_for_boxes = staticmethod(box_geometry.bounds_for_boxes)
    _compute_box_edges = staticmethod(box_geometry.compute_box_edges)

    def _create_wireframe_box(self, box, color):
        import pyqtgraph.opengl as gl
        edges = self._compute_box_edges(box)
        return gl.GLLinePlotItem(
            pos=edges, color=color, width=self.NORMAL_WIDTH,
            antialias=True, mode='lines',
        )

    _compute_cylinder_edges = staticmethod(box_geometry.compute_cylinder_edges)
    _cylinder_midpoint = staticmethod(box_geometry.cylinder_midpoint)
    _cylinder_radius_direction = staticmethod(box_geometry.cylinder_radius_direction)
    _cylinder_radius_handle_position = staticmethod(box_geometry.cylinder_radius_handle_position)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def clear(self):
        self._remove_handles()
        self._clear_point_cloud_items()
        self._point_cloud_layers = {}
        self._point_cloud_bounds = None
        self._overlay_render_context = None
        for overlay_id in list(self._overlays.keys()):
            self.remove_detection_boxes(overlay_id)
        self._selected_overlay_id = None
        self._selected_box_index = None

    _bounds_for_xyz = staticmethod(box_geometry.bounds_for_xyz)

    def _expand_point_cloud_bounds(self, xyz):
        bounds = self._bounds_for_xyz(xyz)
        if bounds is None:
            return
        mins, maxs = bounds
        if self._point_cloud_bounds is None:
            self._point_cloud_bounds = (mins, maxs)
            return
        current_mins, current_maxs = self._point_cloud_bounds
        self._point_cloud_bounds = (
            np.minimum(current_mins, mins),
            np.maximum(current_maxs, maxs),
        )

    def _update_grid_from_bounds(self, bounds):
        mins, maxs = bounds
        extent = maxs - mins
        max_ext = float(max(extent[0], extent[1]))
        if max_ext > 0:
            self.grid.setSize(max_ext * 1.2, max_ext * 1.2)
            self.grid.setSpacing(max(max_ext / 10.0, 1.0), max(max_ext / 10.0, 1.0))
        self.grid.resetTransform()
        self.grid.translate(0, 0, float(mins[2]))

    def _refresh_grid_from_scene_bounds(self):
        bounds = self._point_cloud_bounds
        if bounds is None:
            bounds = self._overlay_bounds()
        if bounds is not None:
            self._update_grid_from_bounds(bounds)

    def _default_center_z(self):
        if self._point_cloud_bounds is None:
            overlay_bounds = self._overlay_bounds()
            if overlay_bounds is None:
                return 0.0
            mins, maxs = overlay_bounds
            return float((mins[2] + maxs[2]) / 2.0)
        mins, maxs = self._point_cloud_bounds
        return float((mins[2] + maxs[2]) / 2.0)

    def _clear_point_cloud_items(self):
        self._remove_lod_items()
        for item in self._point_cloud_items.values():
            self.gl_widget.removeItem(item)
        self._point_cloud_items = {}

