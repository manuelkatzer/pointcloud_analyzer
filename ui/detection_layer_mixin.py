import math

from qgis.PyQt.QtCore import QTimer
from qgis.core import Qgis, QgsFeature, QgsMessageLog, QgsProject, QgsVectorLayer, QgsWkbTypes
from qgis.gui import QgsAttributeDialog

from .detection_form import configure_detection_form
from ..viewer.models import ViewerSelection


class DetectionLayerMixin:
    DETECTION_FIELD_SIGNATURES = {
        'column': {'slenderness', 'diameter', 'min_z', 'max_z', 'height', 'axis_drift'},
        'line': {'linearity', 'length', 'band_idx', 'cell_x', 'cell_y', 'min_z', 'max_z'},
        'line_chain': {'chain_id', 'segment_count', 'vertex_count', 'total_length', 'min_z', 'max_z'},
        'cylinder': {'radius', 'diameter', 'length', 'start_x', 'start_y', 'start_z', 'end_x', 'end_y', 'end_z'},
        'plane': {'planarity', 'plane_rms', 'normal_x', 'normal_y', 'normal_z', 'area_estimate', 'min_z', 'max_z'},
    }

    def _on_layers_added(self, layers):
        if self._centroid is None:
            self._overlay_origin = None
        for layer in layers:
            if self._is_detection_layer(layer):
                self._register_detection_layer(layer)

        QTimer.singleShot(500, self._check_for_new_detection_layers)
        self._update_add_box_button()

    def _check_for_new_detection_layers(self):
        if self._centroid is None:
            self._overlay_origin = None
        for layer in QgsProject.instance().mapLayers().values():
            if self._is_detection_layer(layer):
                layer_id = layer.id()
                if layer_id not in self._detection_visibility_connections:
                    self._register_detection_layer(layer)
                self._configure_detection_form(layer)

        self._refresh_layer_list()

    def _on_layers_removed(self, layer_ids):
        for layer_id in layer_ids:
            self._unregister_detection_layer(layer_id)
        if self._centroid is None:
            self._overlay_origin = None
        self._update_add_box_button()

    def _on_map_tool_set(self, new_tool, old_tool=None):
        connected_map_tool = getattr(self, '_connected_map_tool', None)
        if connected_map_tool is not None and hasattr(connected_map_tool, 'featureIdentified'):
            try:
                connected_map_tool.featureIdentified.disconnect(self._on_map_tool_feature_identified)
            except Exception:
                pass

        self._connected_map_tool = new_tool
        if new_tool is not None and hasattr(new_tool, 'featureIdentified'):
            try:
                new_tool.featureIdentified.connect(self._on_map_tool_feature_identified)
            except Exception:
                pass

    def _extract_identified_layer_and_feature(self, *args):
        layer = next((arg for arg in args if isinstance(arg, QgsVectorLayer)), None)
        feature = next((arg for arg in args if isinstance(arg, QgsFeature)), None)

        for arg in args:
            if layer is None and hasattr(arg, 'layer') and callable(getattr(arg, 'layer')):
                try:
                    candidate_layer = arg.layer()
                except Exception:
                    candidate_layer = None
                if self._is_detection_layer(candidate_layer):
                    layer = candidate_layer

            if feature is None and hasattr(arg, 'feature') and callable(getattr(arg, 'feature')):
                try:
                    candidate_feature = arg.feature()
                except Exception:
                    candidate_feature = None
                if isinstance(candidate_feature, QgsFeature) and candidate_feature.isValid():
                    feature = candidate_feature

            if layer is None and hasattr(arg, 'mLayer'):
                candidate_layer = getattr(arg, 'mLayer', None)
                if self._is_detection_layer(candidate_layer):
                    layer = candidate_layer

            if feature is None and hasattr(arg, 'mFeature'):
                candidate_feature = getattr(arg, 'mFeature', None)
                if isinstance(candidate_feature, QgsFeature) and candidate_feature.isValid():
                    feature = candidate_feature

        return layer, feature

    def _feature_matches_identified(self, candidate, feature):
        if candidate is None or feature is None:
            return False
        if not candidate.isValid() or not feature.isValid():
            return False

        candidate_geometry = candidate.geometry()
        feature_geometry = feature.geometry()
        if candidate_geometry is not None and feature_geometry is not None:
            if not candidate_geometry.isEmpty() and not feature_geometry.isEmpty():
                try:
                    if candidate_geometry.asWkb() == feature_geometry.asWkb():
                        return True
                except Exception:
                    pass

        if candidate.id() != feature.id():
            return False

        for field_name in ('id', 'category', 'type', 'min_z', 'max_z', 'diameter'):
            try:
                if candidate[field_name] != feature[field_name]:
                    return False
            except Exception:
                continue

        return True

    def _resolve_identified_feature_layer(self, feature):
        candidates = []
        if self._iface is not None:
            active_layer = self._iface.activeLayer()
            if self._is_detection_layer(active_layer):
                candidates.append(active_layer)

        for layer in QgsProject.instance().mapLayers().values():
            if self._is_detection_layer(layer) and layer not in candidates:
                candidates.append(layer)

        for layer in candidates:
            try:
                candidate = layer.getFeature(feature.id())
            except Exception:
                candidate = None
            if self._feature_matches_identified(candidate, feature):
                return layer

        for layer in candidates:
            try:
                for candidate in layer.getFeatures():
                    if self._feature_matches_identified(candidate, feature):
                        return layer
            except Exception:
                continue

        return None

    def _request_layer_selection(self, layer, feature_id):
        if layer is None:
            return

        with self._selection_guard():
            if self._iface is not None and self._iface.activeLayer() != layer:
                self._iface.setActiveLayer(layer)

            if self._selected_layer_id is not None and self._selected_layer_id != layer.id():
                previous_layer = QgsProject.instance().mapLayer(self._selected_layer_id)
                if previous_layer is not None and previous_layer.selectedFeatureIds():
                    previous_layer.removeSelection()

            selected_ids = layer.selectedFeatureIds()
            if len(selected_ids) == 1 and selected_ids[0] == feature_id:
                self._on_layer_feature_selection_changed(layer.id())
                return

            layer.selectByIds([feature_id])

    def _on_map_tool_feature_identified(self, *args):
        layer, feature = self._extract_identified_layer_and_feature(*args)
        if feature is None or not feature.isValid():
            return

        if layer is None or not self._is_detection_layer(layer):
            layer = self._resolve_identified_feature_layer(feature)
        if layer is None:
            return

        self._request_layer_selection(layer, feature.id())

    def _find_parent_attribute_dialog(self, widget):
        while widget is not None:
            if isinstance(widget, QgsAttributeDialog):
                return widget
            widget = widget.parentWidget() if hasattr(widget, 'parentWidget') else None
        return None

    def _on_focus_changed(self, old_widget, new_widget):
        dialog = self._find_parent_attribute_dialog(new_widget)
        if dialog is None:
            return

        form = dialog.attributeForm()
        if form is None:
            return

        layer = form.layer()
        feature = dialog.feature() or form.feature()
        if layer is None or feature is None or not feature.isValid():
            return
        if not self._is_detection_layer(layer):
            return

        self._request_layer_selection(layer, feature.id())

    def _open_detection_attribute_form(self, layer, feature_id):
        if layer is None or feature_id is None:
            return

        feature = layer.getFeature(feature_id)
        if not feature.isValid():
            return

        if self._iface is not None:
            opener = getattr(self._iface, 'openFeatureForm', None)
            if callable(opener):
                for args in (
                    (layer, feature),
                    (layer, feature, False),
                    (layer, feature, False, self._iface.mainWindow() if hasattr(self._iface, 'mainWindow') else None),
                ):
                    try:
                        opener(*args)
                        return
                    except TypeError:
                        continue
                    except Exception:
                        break

        try:
            from qgis.gui import QgsAttributeDialog
        except Exception:
            return

        parent = self._iface.mainWindow() if self._iface is not None and hasattr(self._iface, 'mainWindow') else None
        dialog = None
        for args in (
            (layer, feature, False, parent),
            (layer, feature, parent),
            (layer, feature),
        ):
            try:
                dialog = QgsAttributeDialog(*args)
                break
            except TypeError:
                continue
            except Exception:
                dialog = None
                break

        if dialog is None:
            return

        dialogs = getattr(self, '_attribute_dialogs', None)
        if dialogs is None:
            dialogs = []
            self._attribute_dialogs = dialogs
        dialogs.append(dialog)

        def _cleanup(*_args, dlg=dialog):
            if dlg in dialogs:
                dialogs.remove(dlg)

        for signal_name in ('finished', 'rejected', 'destroyed'):
            signal = getattr(dialog, signal_name, None)
            if signal is None:
                continue
            try:
                signal.connect(_cleanup)
            except Exception:
                continue

        shown = False
        for method_name in ('open', 'show', 'exec_'):
            method = getattr(dialog, method_name, None)
            if not callable(method):
                continue
            try:
                method()
                shown = True
                break
            except Exception:
                continue

        if not shown and dialog in dialogs:
            dialogs.remove(dialog)

    def _close_open_attribute_dialogs(self):
        dialogs = getattr(self, '_attribute_dialogs', None)
        if not dialogs:
            return

        for dialog in list(dialogs):
            try:
                closer = getattr(dialog, 'close', None)
                if callable(closer):
                    closer()
                    continue
                rejecter = getattr(dialog, 'reject', None)
                if callable(rejecter):
                    rejecter()
            except Exception:
                continue
        dialogs.clear()

    @classmethod
    def _is_detection_layer(cls, layer) -> bool:
        if not isinstance(layer, QgsVectorLayer):
            return False
        if layer.customProperty('detection_type', '') != '':
            return True
        return cls._get_detection_type(layer) != ''

    @staticmethod
    def _layer_geometry_kind(layer) -> str:
        if not isinstance(layer, QgsVectorLayer):
            return ''
        try:
            geometry_type = QgsWkbTypes.geometryType(layer.wkbType())
        except Exception:
            return ''
        if geometry_type == QgsWkbTypes.PointGeometry:
            return 'point'
        if geometry_type == QgsWkbTypes.LineGeometry:
            return 'line'
        return 'box'

    @classmethod
    def _layer_supports_box_editing(cls, layer) -> bool:
        return (
            cls._is_detection_layer(layer)
            and cls._get_detection_type(layer) != 'line'
            and cls._layer_object_shape(layer) != 'cylinder'
            and cls._layer_geometry_kind(layer) == 'box'
        )

    @staticmethod
    def _layer_object_shape(layer) -> str:
        if not isinstance(layer, QgsVectorLayer):
            return ''
        try:
            return str(layer.customProperty('object_shape', '') or '')
        except Exception:
            return ''

    @classmethod
    def _get_detection_type(cls, layer) -> str:
        dt = layer.customProperty('detection_type', '')
        if dt:
            return dt

        field_names = {layer.fields().at(i).name() for i in range(layer.fields().count())}
        for detection_type, required in cls.DETECTION_FIELD_SIGNATURES.items():
            if required.issubset(field_names):
                return 'line' if detection_type == 'line_chain' else detection_type
        return ''

    def _register_detection_layer(self, layer):
        layer_id = layer.id()
        if layer_id in self._detection_visibility_connections:
            return

        project_layer = QgsProject.instance().mapLayer(layer_id)
        if project_layer is not None:
            layer = project_layer

        detection_type = self._get_detection_type(layer) or 'column'
        self._configure_detection_form(layer)
        self._sync_detection_layer(layer)

        resync = lambda *args, lid=layer_id: self._on_detection_data_changed(lid)
        layer.featureAdded.connect(resync)
        layer.featureDeleted.connect(resync)
        layer.geometryChanged.connect(resync)
        layer.attributeValueChanged.connect(
            lambda fid, idx, value, lid=layer_id: self._on_detection_attribute_value_changed(lid, fid, idx)
        )
        layer.afterCommitChanges.connect(resync)
        layer.afterRollBack.connect(resync)
        layer.selectionChanged.connect(
            lambda sel, desel, clear, lid=layer_id: self._on_layer_feature_selection_changed(lid)
        )

        tree_root = QgsProject.instance().layerTreeRoot()
        tree_layer = tree_root.findLayer(layer_id)
        if tree_layer:
            tree_layer.visibilityChanged.connect(
                lambda node, lid=layer_id: self._on_detection_visibility_changed(lid)
            )

        self._detection_visibility_connections[layer_id] = detection_type

    @staticmethod
    def _configure_detection_form(layer):
        if layer is None:
            return
        if layer.customProperty('detection_type', '') in {'line', 'cylinder', 'ifc'}:
            return
        configure_detection_form(layer)

    def _unregister_detection_layer(self, layer_id):
        self.viewer.remove_detection_boxes(layer_id)
        self._detection_visibility_connections.pop(layer_id, None)

    def _refresh_selected_feature_form(self, layer):
        if self._selected_layer_id != layer.id() or self._selected_feature_id is None:
            return
        if self._edit_panel is None:
            return
        if not self._layer_supports_box_editing(layer):
            return

        feature = layer.getFeature(self._selected_feature_id)
        if not feature.isValid():
            return

        self._edit_panel.set_geometry_values(self._feature_geometry_values(layer, self._selected_feature_id))

    def _on_detection_attribute_value_changed(self, layer_id, feature_id, field_idx):
        if self._suppress_sync > 0:
            return

        layer = QgsProject.instance().mapLayer(layer_id)
        if layer is None or not self._is_detection_layer(layer):
            return

        if 0 <= field_idx < layer.fields().count():
            field_name = layer.fields().at(field_idx).name()
            if self._layer_supports_box_editing(layer) and field_name in {'min_z', 'max_z', 'diameter'}:
                self._sync_feature_geometry_from_attributes(layer, feature_id)
            elif (
                (self._get_detection_type(layer) == 'cylinder' or self._layer_object_shape(layer) == 'cylinder')
                and field_name in {
                    'radius',
                    'diameter',
                    'min_z',
                    'max_z',
                    'start_x',
                    'start_y',
                    'start_z',
                    'end_x',
                    'end_y',
                    'end_z',
                }
            ):
                self._sync_cylinder_geometry_from_attributes(layer, feature_id)

        self._on_detection_data_changed(layer_id)

    def _on_detection_data_changed(self, layer_id):
        if self._suppress_sync > 0:
            return
        checked_ids = set(self._get_checked_layer_ids('detection'))
        if layer_id not in checked_ids and layer_id != self._selected_layer_id:
            return
        layer = QgsProject.instance().mapLayer(layer_id)
        if layer and self._is_detection_layer(layer):
            self._sync_detection_layer(layer)
            self._refresh_selected_feature_form(layer)

    def _on_detection_visibility_changed(self, layer_id):
        tree_root = QgsProject.instance().layerTreeRoot()
        tree_layer = tree_root.findLayer(layer_id)
        if tree_layer:
            visible = tree_layer.isVisible()
            self.viewer.set_detection_visible(layer_id, visible)
            self._viewer_checked_states[layer_id] = bool(visible)
            self._layer_tree_bridge.set_checked_state(layer_id, visible)

    def _sync_detection_layer(self, layer):
        layer_id = layer.id()
        detection_type = self._get_detection_type(layer) or 'column'
        selected_feature_id = None
        if self._selected_layer_id == layer_id:
            selected_feature_id = self._selected_feature_id
        boxes, feature_ids = self._extract_boxes_from_layer(layer, detection_type)
        self.viewer.add_detection_boxes(
            layer_id,
            boxes,
            detection_type,
            feature_ids=feature_ids,
        )
        if selected_feature_id is None:
            return

        box_index = self.viewer.box_index_for_feature(layer_id, selected_feature_id)
        if box_index is None:
            if getattr(self.viewer, '_selected_overlay_id', None) == layer_id:
                self.viewer.deselect_box()
            return

        self.viewer.select_box(layer_id, box_index)
        self._selection = ViewerSelection(
            layer_id=layer_id,
            feature_id=selected_feature_id,
            overlay_id=layer_id,
            object_kind=detection_type,
            box_index=box_index,
        )

    def _extract_boxes_from_layer(self, layer, detection_type=None):
        boxes = []
        feature_ids = []
        origin = self._ensure_overlay_origin()
        if origin is None:
            return boxes, feature_ids

        detection_type = detection_type or self._get_detection_type(layer) or 'column'
        geometry_kind = self._layer_geometry_kind(layer)
        object_shape = self._layer_object_shape(layer)
        cx_offset, cy_offset, cz_offset = origin

        for feature in layer.getFeatures():
            geom = feature.geometry()
            if geom.isEmpty():
                continue

            if detection_type == 'cylinder' or object_shape == 'cylinder':
                try:
                    start = (
                        float(feature['start_x']) - cx_offset,
                        float(feature['start_y']) - cy_offset,
                        float(feature['start_z']) - cz_offset,
                    )
                    end = (
                        float(feature['end_x']) - cx_offset,
                        float(feature['end_y']) - cy_offset,
                        float(feature['end_z']) - cz_offset,
                    )
                except Exception as exc:
                    QgsMessageLog.logMessage(
                        'Objekt {0} im Layer "{1}" wird nicht angezeigt: '
                        'Zylinderfelder unvollständig ({2})'.format(
                            feature.id(), layer.name(), exc,
                        ),
                        'Pointcloud Analyzer',
                        Qgis.Warning,
                    )
                    continue

                radius = feature['radius'] if feature.fieldNameIndex('radius') >= 0 else None
                diameter = feature['diameter'] if feature.fieldNameIndex('diameter') >= 0 else None
                if radius is None:
                    radius = float(diameter) / 2.0 if diameter is not None else 0.5
                radius = max(float(radius), 0.0001)

                min_z = feature['min_z'] if feature.fieldNameIndex('min_z') >= 0 else min(start[2], end[2]) + cz_offset
                max_z = feature['max_z'] if feature.fieldNameIndex('max_z') >= 0 else max(start[2], end[2]) + cz_offset

                boxes.append({
                    'kind': 'cylinder',
                    'start': start,
                    'end': end,
                    'points': (start, end),
                    'radius': radius,
                    'diameter': radius * 2.0,
                    'cx': (start[0] + end[0]) / 2.0,
                    'cy': (start[1] + end[1]) / 2.0,
                    'min_z': float(min_z) - cz_offset,
                    'max_z': float(max_z) - cz_offset,
                    'pick_z': (start[2] + end[2]) / 2.0,
                })
                feature_ids.append(feature.id())
                continue

            if detection_type == 'line' or geometry_kind == 'line':
                vertices = list(geom.vertices())
                if len(vertices) < 2:
                    continue
                points = []
                for vertex in vertices:
                    z_value = float(vertex.z())
                    if math.isnan(z_value):
                        z_value = 0.0
                    points.append((
                        float(vertex.x()) - cx_offset,
                        float(vertex.y()) - cy_offset,
                        z_value - cz_offset,
                    ))
                min_z = (
                    feature['min_z']
                    if feature.fieldNameIndex('min_z') >= 0
                    else min(point[2] for point in points) + cz_offset
                )
                max_z = (
                    feature['max_z']
                    if feature.fieldNameIndex('max_z') >= 0
                    else max(point[2] for point in points) + cz_offset
                )
                boxes.append({
                    'kind': 'line',
                    'points': tuple(points),
                    'cx': sum(point[0] for point in points) / len(points),
                    'cy': sum(point[1] for point in points) / len(points),
                    'min_z': float(min_z) - cz_offset,
                    'max_z': float(max_z) - cz_offset,
                    'pick_z': sum(point[2] for point in points) / len(points),
                })
                feature_ids.append(feature.id())
                continue

            if geometry_kind == 'point':
                vertices = list(geom.vertices())
                if not vertices:
                    continue

                valid_z_values = []
                x_values = []
                y_values = []
                for vertex in vertices:
                    x_values.append(float(vertex.x()))
                    y_values.append(float(vertex.y()))
                    z_value = float(vertex.z())
                    if not math.isnan(z_value):
                        valid_z_values.append(z_value)

                min_z = feature['min_z'] if feature.fieldNameIndex('min_z') >= 0 else None
                max_z = feature['max_z'] if feature.fieldNameIndex('max_z') >= 0 else None
                if valid_z_values:
                    z_value = sum(valid_z_values) / len(valid_z_values)
                elif min_z is not None and max_z is not None:
                    z_value = (float(min_z) + float(max_z)) / 2.0
                elif min_z is not None:
                    z_value = float(min_z)
                elif max_z is not None:
                    z_value = float(max_z)
                else:
                    z_value = 0.0

                boxes.append({
                    'kind': 'point',
                    'cx': sum(x_values) / len(x_values) - cx_offset,
                    'cy': sum(y_values) / len(y_values) - cy_offset,
                    'z': z_value - cz_offset,
                    'min_z': z_value - cz_offset,
                    'max_z': z_value - cz_offset,
                })
                feature_ids.append(feature.id())
                continue

            min_z = feature['min_z'] if feature.fieldNameIndex('min_z') >= 0 else 0
            max_z = feature['max_z'] if feature.fieldNameIndex('max_z') >= 0 else 0
            centroid = geom.centroid().asPoint()
            if detection_type in {'plane', 'box'}:
                bbox = geom.boundingBox()
                width = float(bbox.width()) if bbox is not None else 1.0
                depth = float(bbox.height()) if bbox is not None else 1.0
            else:
                diameter = feature['diameter'] if feature.fieldNameIndex('diameter') >= 0 else 1.0
                width = float(diameter)
                depth = float(diameter)

            boxes.append({
                'kind': 'box',
                'cx': centroid.x() - cx_offset,
                'cy': centroid.y() - cy_offset,
                'min_z': min_z - cz_offset,
                'max_z': max_z - cz_offset,
                'width': width,
                'depth': depth,
            })
            feature_ids.append(feature.id())

        return boxes, feature_ids

    def _sync_all_detection_layers(self):
        self._ensure_overlay_origin()
        visible_ids = set(self._get_checked_layer_ids('detection'))
        if self._selected_layer_id is not None:
            visible_ids.add(self._selected_layer_id)
        for layer_id in visible_ids:
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer is not None and self._is_detection_layer(layer):
                self._sync_detection_layer(layer)
