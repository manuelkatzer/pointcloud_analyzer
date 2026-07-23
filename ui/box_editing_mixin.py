import math

from qgis.PyQt.QtWidgets import QMessageBox
from qgis.core import Qgis, QgsFeature, QgsGeometry, QgsMessageLog, QgsProject

from ..processing.framework.edit_session import LayerEditSession
from ..viewer.models import ViewerSelection


class BoxEditingMixin:
    _CYLINDER_CAP_SEGMENTS = 8

    def _start_edit_session(self):
        if self._edit_session is not None and self._edit_session.active:
            return
        if self._selected_layer_id is None:
            return

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None:
            return

        self._edit_session = LayerEditSession(
            layer,
            'Edit detection box',
            commit_policy='if_started',
            rollback_policy='if_started',
        )
        self._edit_session.begin()

    def _commit_edit_session(self):
        session = self._edit_session
        if session is None or not session.active:
            return

        self._edit_session = None

        with self._sync_guard():
            session.commit()

        if getattr(self, '_canvas_preview', None) is not None:
            self._canvas_preview.clear()

    def _rollback_edit_session(self):
        session = self._edit_session
        if session is None or not session.active:
            return

        self._edit_session = None
        layer = session.layer

        with self._sync_guard():
            session.rollback()

        if layer is not None:
            self._sync_detection_layer(layer)
        if getattr(self, '_canvas_preview', None) is not None:
            self._canvas_preview.clear()

    def _normalize_geometry_values(self, values):
        normalized = dict(values)
        normalized['diameter'] = max(float(normalized.get('diameter', 1.0)), 0.01)
        normalized['min_z'] = float(normalized.get('min_z', 0.0))
        normalized['max_z'] = float(normalized.get('max_z', normalized['min_z']))
        if normalized['max_z'] < normalized['min_z']:
            normalized['max_z'] = normalized['min_z']
        normalized['x'] = float(normalized.get('x', 0.0))
        normalized['y'] = float(normalized.get('y', 0.0))
        return normalized

    def _box_geometry_from_values(self, values):
        values = self._normalize_geometry_values(values)
        x = values['x']
        y = values['y']
        min_z = values['min_z']
        half_w = values['diameter'] / 2.0
        wkt = (
            f'PolygonZ (('
            f'{x - half_w} {y - half_w} {min_z}, '
            f'{x + half_w} {y - half_w} {min_z}, '
            f'{x + half_w} {y + half_w} {min_z}, '
            f'{x - half_w} {y + half_w} {min_z}, '
            f'{x - half_w} {y - half_w} {min_z}'
            f'))'
        )
        return QgsGeometry.fromWkt(wkt)

    def _apply_values_to_layer(self, values):
        if self._selected_layer_id is None or self._selected_feature_id is None:
            return

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None or not layer.isEditable():
            return

        values = self._normalize_geometry_values(values)
        fid = self._selected_feature_id

        with self._sync_guard():
            layer.changeGeometry(fid, self._box_geometry_from_values(values))
            fields = layer.fields()

            def _set(field_name, value):
                idx = fields.lookupField(field_name)
                if idx >= 0:
                    layer.changeAttributeValue(fid, idx, value)

            _set('min_z', float(values['min_z']))
            _set('max_z', float(values['max_z']))
            _set('height', float(values['max_z'] - values['min_z']))
            _set('diameter', float(values['diameter']))
            if 'category' in values:
                _set('category', str(values['category']))
            if 'type' in values:
                _set('type', str(values['type']))

            layer.triggerRepaint()

        if self._edit_panel is not None:
            self._edit_panel.set_geometry_values(values)

    @staticmethod
    def _cylinder_length(start, end):
        return math.sqrt(
            (float(end[0]) - float(start[0])) ** 2
            + (float(end[1]) - float(start[1])) ** 2
            + (float(end[2]) - float(start[2])) ** 2
        )

    @classmethod
    def _cylinder_footprint_vertices(cls, start, end, radius, cap_segments=None):
        cap_segments = cap_segments or cls._CYLINDER_CAP_SEGMENTS
        start_x, start_y = float(start[0]), float(start[1])
        end_x, end_y = float(end[0]), float(end[1])
        dx = end_x - start_x
        dy = end_y - start_y
        length_xy = math.hypot(dx, dy)

        if length_xy <= 1e-9:
            vertices = []
            total_segments = max(12, cap_segments * 2)
            for index in range(total_segments):
                angle = (2.0 * math.pi * index) / float(total_segments)
                vertices.append((
                    start_x + math.cos(angle) * radius,
                    start_y + math.sin(angle) * radius,
                ))
            return tuple(vertices)

        base_angle = math.atan2(dy, dx)
        vertices = []

        for index in range(cap_segments + 1):
            angle = base_angle + (math.pi / 2.0) + (math.pi * index / float(cap_segments))
            vertices.append((
                start_x + math.cos(angle) * radius,
                start_y + math.sin(angle) * radius,
            ))

        for index in range(cap_segments + 1):
            angle = base_angle - (math.pi / 2.0) + (math.pi * index / float(cap_segments))
            vertices.append((
                end_x + math.cos(angle) * radius,
                end_y + math.sin(angle) * radius,
            ))

        return tuple(vertices)

    @staticmethod
    def _cylinder_polygon_wkt(vertices, z_value):
        coords = [f'{x} {y} {z_value}' for x, y in vertices]
        if coords:
            coords.append(coords[0])
        return 'PolygonZ ((' + ', '.join(coords) + '))'

    @classmethod
    def _cylinder_geometry_from_values(cls, values):
        radius = max(float(values.get('radius', 0.5)), 0.0001)
        start = values.get('start') or (0.0, 0.0, 0.0)
        end = values.get('end') or start
        z_value = min(float(start[2]), float(end[2]))
        vertices = cls._cylinder_footprint_vertices(start, end, radius)
        return QgsGeometry.fromWkt(cls._cylinder_polygon_wkt(vertices, z_value))

    @staticmethod
    def _set_layer_attribute(layer, fid, fields, field_name, value):
        idx = fields.lookupField(field_name)
        if idx >= 0:
            layer.changeAttributeValue(fid, idx, value)

    def _selected_overlay_box_kind(self):
        if self._selected_layer_id is None:
            return None
        box_index = self.viewer._selected_box_index
        boxes = self.viewer._overlay_boxes.get(self._selected_layer_id, [])
        if box_index is None or box_index < 0 or box_index >= len(boxes):
            return None
        return boxes[box_index].get('kind', 'box')

    def _ensure_drag_sync_state(self):
        if not hasattr(self, '_pending_drag_viewer_box'):
            self._pending_drag_viewer_box = None

    def _reset_drag_sync_state(self):
        self._ensure_drag_sync_state()
        self._pending_drag_viewer_box = None

    def _feature_cylinder_values(self, layer, feature_id):
        feature = layer.getFeature(feature_id)
        if not feature.isValid():
            return None

        try:
            start = (
                float(feature['start_x']),
                float(feature['start_y']),
                float(feature['start_z']),
            )
            end = (
                float(feature['end_x']),
                float(feature['end_y']),
                float(feature['end_z']),
            )
        except Exception:
            return None

        radius = feature['radius'] if feature.fieldNameIndex('radius') >= 0 else None
        diameter = feature['diameter'] if feature.fieldNameIndex('diameter') >= 0 else None
        if radius is None:
            radius = float(diameter) / 2.0 if diameter is not None else 0.5
        radius = max(float(radius), 0.0001)

        min_z = feature['min_z'] if feature.fieldNameIndex('min_z') >= 0 else min(start[2], end[2])
        max_z = feature['max_z'] if feature.fieldNameIndex('max_z') >= 0 else max(start[2], end[2])
        length = feature['length'] if feature.fieldNameIndex('length') >= 0 else self._cylinder_length(start, end)

        return {
            'start': start,
            'end': end,
            'radius': radius,
            'diameter': float(radius * 2.0),
            'length': float(length),
            'min_z': float(min_z),
            'max_z': float(max_z),
        }

    def _apply_cylinder_values_to_layer(self, values):
        if self._selected_layer_id is None or self._selected_feature_id is None:
            return

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None or not layer.isEditable():
            return

        start = tuple(float(value) for value in (values.get('start') or (0.0, 0.0, 0.0)))
        end = tuple(float(value) for value in (values.get('end') or start))
        radius = max(float(values.get('radius', 0.5)), 0.0001)
        diameter = float(values.get('diameter', radius * 2.0))
        length = float(values.get('length', self._cylinder_length(start, end)))
        min_z = float(values.get('min_z', min(start[2], end[2])))
        max_z = float(values.get('max_z', max(start[2], end[2])))
        fid = self._selected_feature_id
        fields = layer.fields()

        with self._sync_guard():
            layer.changeGeometry(fid, self._cylinder_geometry_from_values({
                'start': start,
                'end': end,
                'radius': radius,
            }))
            self._set_layer_attribute(layer, fid, fields, 'radius', float(radius))
            self._set_layer_attribute(layer, fid, fields, 'diameter', float(diameter))
            self._set_layer_attribute(layer, fid, fields, 'length', float(length))
            self._set_layer_attribute(layer, fid, fields, 'min_z', float(min_z))
            self._set_layer_attribute(layer, fid, fields, 'max_z', float(max_z))
            self._set_layer_attribute(layer, fid, fields, 'start_x', float(start[0]))
            self._set_layer_attribute(layer, fid, fields, 'start_y', float(start[1]))
            self._set_layer_attribute(layer, fid, fields, 'start_z', float(start[2]))
            self._set_layer_attribute(layer, fid, fields, 'end_x', float(end[0]))
            self._set_layer_attribute(layer, fid, fields, 'end_y', float(end[1]))
            self._set_layer_attribute(layer, fid, fields, 'end_z', float(end[2]))
            layer.triggerRepaint()

    def _sync_cylinder_geometry_from_attributes(self, layer, feature_id):
        if layer is None or not layer.isEditable():
            return

        values = self._feature_cylinder_values(layer, feature_id)
        if values is None:
            return

        geometry = self._cylinder_geometry_from_values(values)
        fields = layer.fields()
        with self._sync_guard():
            layer.changeGeometry(feature_id, geometry)
            self._set_layer_attribute(layer, feature_id, fields, 'radius', float(values['radius']))
            self._set_layer_attribute(layer, feature_id, fields, 'diameter', float(values['diameter']))
            self._set_layer_attribute(layer, feature_id, fields, 'length', float(self._cylinder_length(values['start'], values['end'])))
            self._set_layer_attribute(layer, feature_id, fields, 'min_z', float(min(values['start'][2], values['end'][2])))
            self._set_layer_attribute(layer, feature_id, fields, 'max_z', float(max(values['start'][2], values['end'][2])))
            layer.triggerRepaint()

    def _preview_geometry_for_viewer_box(self, viewer_box, origin):
        cx_off, cy_off, cz_off = origin
        if viewer_box.get('kind') == 'cylinder' or self._selected_overlay_box_kind() == 'cylinder':
            start = viewer_box.get('start') or (0.0, 0.0, 0.0)
            end = viewer_box.get('end') or start
            return self._cylinder_geometry_from_values({
                'start': (
                    float(start[0]) + cx_off,
                    float(start[1]) + cy_off,
                    float(start[2]) + cz_off,
                ),
                'end': (
                    float(end[0]) + cx_off,
                    float(end[1]) + cy_off,
                    float(end[2]) + cz_off,
                ),
                'radius': max(float(viewer_box.get('radius', 0.5)), 0.0001),
            })

        return self._box_geometry_from_values({
            'x': float(viewer_box['cx']) + cx_off,
            'y': float(viewer_box['cy']) + cy_off,
            'min_z': float(viewer_box['min_z']) + cz_off,
            'max_z': float(viewer_box['max_z']) + cz_off,
            'diameter': float(viewer_box['width']),
        })

    def _update_canvas_preview_for_viewer_box(self, viewer_box):
        origin = self._current_overlay_origin()
        if origin is None or self._canvas_preview is None:
            return
        self._canvas_preview.update_polygon_geometry(
            self._preview_geometry_for_viewer_box(viewer_box, origin)
        )

    def _update_add_box_button(self):
        self.btnAddBox.setEnabled(self._has_detection_layers())

    def _set_viewer_click_mode(self, mode):
        if mode not in {'select', 'identify'}:
            return

        self._viewer_click_mode = mode
        if hasattr(self, 'btnViewerSelect'):
            self.btnViewerSelect.blockSignals(True)
            self.btnViewerSelect.setChecked(mode == 'select')
            self.btnViewerSelect.blockSignals(False)
        if hasattr(self, 'btnViewerIdentify'):
            self.btnViewerIdentify.blockSignals(True)
            self.btnViewerIdentify.setChecked(mode == 'identify')
            self.btnViewerIdentify.blockSignals(False)

    def _on_viewer_select_mode_requested(self):
        self._set_viewer_click_mode('select')

    def _on_viewer_identify_mode_requested(self):
        self._set_viewer_click_mode('identify')

    def _viewer_click_mode_is_identify(self):
        return getattr(self, '_viewer_click_mode', 'select') == 'identify'

    def _has_detection_layers(self):
        for layer in QgsProject.instance().mapLayers().values():
            if self._layer_supports_box_editing(layer):
                return True
        return False

    def _find_active_detection_layer(self):
        if self._active_target_layer_id:
            layer = QgsProject.instance().mapLayer(self._active_target_layer_id)
            if self._layer_supports_box_editing(layer):
                return layer

        active_layer = self._iface.activeLayer() if self._iface is not None else None
        if self._layer_supports_box_editing(active_layer):
            self._set_active_target_layer(active_layer.id())
            return active_layer

        for layer_id in self._get_checked_layer_ids('detection'):
            layer = QgsProject.instance().mapLayer(layer_id)
            if self._layer_supports_box_editing(layer):
                self._set_active_target_layer(layer.id())
                return layer
        for layer in QgsProject.instance().mapLayers().values():
            if self._layer_supports_box_editing(layer):
                self._set_active_target_layer(layer.id())
                return layer
        return None

    def _on_add_box(self):
        target_layer = self._find_active_detection_layer()
        if target_layer is None:
            QMessageBox.warning(
                self,
                'Kein Detektionslayer',
                'Kein Detektionslayer vorhanden. Bitte zuerst eine Detektion durchführen.',
            )
            return

        self._commit_edit_session()
        self._placement_action = 'add'
        self.viewer.set_interaction_mode('place')
        self.labelStatus.setText('Klick in den 3D-Viewer um Box zu platzieren...')

    def _on_viewer_placement(self, vx, vy, vz):
        self.labelStatus.setText('')

        if self._ensure_overlay_origin() is None:
            return

        try:
            if self._placement_action == 'add':
                self._create_box_at_viewer_point(vx, vy, vz)
            elif self._placement_action == 'reposition':
                self._reposition_to_viewer_point(vx, vy, vz)
        except Exception as exc:
            QgsMessageLog.logMessage(
                f'ERROR in viewer placement handler: {exc}',
                'PointcloudAnalyzer',
                Qgis.Critical,
            )
            import traceback
            QgsMessageLog.logMessage(
                traceback.format_exc(),
                'PointcloudAnalyzer',
                Qgis.Critical,
            )
        finally:
            self._placement_action = None
            self.viewer.set_interaction_mode('select')

    def _create_box_at_viewer_point(self, vx, vy, vz):
        from ..detection.categories import OL_MastenTyp, ObjectCategory

        layer = self._find_active_detection_layer()
        if layer is None:
            return

        cx_off, cy_off, cz_off = self._ensure_overlay_origin()
        x = vx + cx_off
        y = vy + cy_off
        center_z = vz + cz_off

        min_z = center_z - 5.0
        max_z = center_z + 5.0
        diameter = 1.0
        height = max_z - min_z

        half_w = diameter / 2.0
        wkt = (
            f'PolygonZ (('
            f'{x - half_w} {y - half_w} {min_z}, '
            f'{x + half_w} {y - half_w} {min_z}, '
            f'{x + half_w} {y + half_w} {min_z}, '
            f'{x - half_w} {y + half_w} {min_z}, '
            f'{x - half_w} {y - half_w} {min_z}'
            f'))'
        )

        next_id = layer.featureCount() + 1

        feature = QgsFeature(layer.fields())
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(next_id))
        feature.setAttribute('category', ObjectCategory.DEFAULT)
        feature.setAttribute('type', OL_MastenTyp.DEFAULT)
        feature.setAttribute('height', float(height))
        feature.setAttribute('min_z', float(min_z))
        feature.setAttribute('max_z', float(max_z))
        feature.setAttribute('diameter', float(diameter))
        feature.setAttribute('slenderness', 0.0)
        feature.setAttribute('max_z_gap', 0.0)
        feature.setAttribute('axis_drift', 0.0)
        feature.setAttribute('radius_var', 0.0)
        feature.setAttribute('surround_occ', -1.0)
        feature.setAttribute('point_count', 0)

        with self._sync_guard():
            with LayerEditSession(
                layer,
                'Add detection box',
                commit_policy='if_started',
                rollback_policy='if_started',
            ):
                ok = layer.addFeature(feature)

        self._sync_detection_layer(layer)

        if ok:
            layer.selectByIds([feature.id()])

    def _find_box_index(self, layer_id, feature_id):
        return self.viewer.box_index_for_feature(layer_id, feature_id)

    def _select_detection_feature(self, layer, feature_id, box_index=None, open_form=False):
        if layer is None:
            return

        layer_id = layer.id()
        detection_type = self._get_detection_type(layer) or 'column'
        if box_index is None:
            box_index = self._find_box_index(layer_id, feature_id)
        if box_index is None:
            return

        if self._selected_layer_id == layer_id and self._selected_feature_id == feature_id:
            self.viewer.select_box(layer_id, box_index)
            if open_form:
                self._open_detection_attribute_form(layer, feature_id)
            return

        self._commit_edit_session()

        self._selected_layer_id = layer_id
        self._selected_feature_id = feature_id
        self._selection = ViewerSelection(
            layer_id=layer_id,
            feature_id=feature_id,
            overlay_id=layer_id,
            object_kind=detection_type,
            box_index=box_index,
        )
        self._set_active_target_layer(layer_id)
        self.viewer.select_box(layer_id, box_index)
        if open_form:
            self._open_detection_attribute_form(layer, feature_id)

    def _on_viewer_box_selected(self, overlay_id, box_index, feature_id):
        if feature_id is None:
            if self._viewer_click_mode_is_identify():
                return
            if self._selected_layer_id is not None:
                layer = QgsProject.instance().mapLayer(self._selected_layer_id)
                if layer is not None:
                    with self._selection_guard():
                        layer.removeSelection()
                    return
            self._deselect_current()
            return

        layer = QgsProject.instance().mapLayer(overlay_id)
        if layer is None:
            return

        if self._viewer_click_mode_is_identify():
            self._request_layer_selection(layer, feature_id)
            self._open_detection_attribute_form(layer, feature_id)
            return

        self._request_layer_selection(layer, feature_id)

    def _on_layer_feature_selection_changed(self, layer_id):
        layer = QgsProject.instance().mapLayer(layer_id)
        if layer is None:
            return

        selected_ids = layer.selectedFeatureIds()
        if not selected_ids:
            if self._selected_layer_id == layer_id:
                self._deselect_current()
            return

        if self._selected_layer_id is not None and self._selected_layer_id != layer_id:
            previous_layer = QgsProject.instance().mapLayer(self._selected_layer_id)
            if previous_layer is not None and previous_layer.selectedFeatureIds():
                with self._selection_guard():
                    previous_layer.removeSelection()

        feature_id = selected_ids[0]
        self._select_detection_feature(layer, feature_id)

    def _on_panel_geometry_changed(self, values):
        if self._selected_layer_id is None or self._selected_feature_id is None:
            return
        origin = self._current_overlay_origin()
        if origin is None:
            return

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None:
            return

        self._start_edit_session()
        self._apply_values_to_layer(values)

        box_index = self._find_box_index(self._selected_layer_id, self._selected_feature_id)
        if box_index is None:
            return

        cx_off, cy_off, cz_off = origin
        normalized = self._normalize_geometry_values(values)
        viewer_box = {
            'cx': normalized['x'] - cx_off,
            'cy': normalized['y'] - cy_off,
            'min_z': normalized['min_z'] - cz_off,
            'max_z': normalized['max_z'] - cz_off,
            'width': normalized['diameter'],
            'depth': normalized['diameter'],
        }
        self.viewer.update_single_box(self._selected_layer_id, box_index, viewer_box)
        self.viewer._update_handles(viewer_box)

    def _feature_geometry_values(self, layer, feature_id):
        """Read x/y/min_z/max_z/diameter of a feature for the edit panel.

        Degrades to neutral defaults when the feature, its geometry or a
        field is missing (e.g. mid-delete), so panel updates never crash.
        """
        feature = layer.getFeature(feature_id)
        if not feature.isValid():
            return self._normalize_geometry_values({})

        geom = feature.geometry()
        if geom is None or geom.isEmpty():
            x_value = y_value = 0.0
        else:
            centroid = geom.centroid().asPoint()
            x_value, y_value = centroid.x(), centroid.y()

        def field_value(name, default):
            try:
                value = feature[name]
            except Exception:
                return default
            return float(value) if value is not None else default

        return self._normalize_geometry_values({
            'x': x_value,
            'y': y_value,
            'min_z': field_value('min_z', 0.0),
            'max_z': field_value('max_z', 0.0),
            'diameter': field_value('diameter', 1.0),
        })

    def _sync_feature_geometry_from_attributes(self, layer, feature_id):
        if layer is None or not layer.isEditable():
            return

        feature = layer.getFeature(feature_id)
        if not feature.isValid():
            return

        values = self._feature_geometry_values(layer, feature_id)
        fields = layer.fields()
        with self._sync_guard():
            layer.changeGeometry(feature_id, self._box_geometry_from_values(values))
            height_idx = fields.lookupField('height')
            if height_idx >= 0:
                layer.changeAttributeValue(feature_id, height_idx, float(values['max_z'] - values['min_z']))
            min_z_idx = fields.lookupField('min_z')
            if min_z_idx >= 0:
                layer.changeAttributeValue(feature_id, min_z_idx, float(values['min_z']))
            max_z_idx = fields.lookupField('max_z')
            if max_z_idx >= 0:
                layer.changeAttributeValue(feature_id, max_z_idx, float(values['max_z']))
            diameter_idx = fields.lookupField('diameter')
            if diameter_idx >= 0:
                layer.changeAttributeValue(feature_id, diameter_idx, float(values['diameter']))
            layer.triggerRepaint()

    def _show_edit_panel(self, layer, feature_id):
        feature = layer.getFeature(feature_id)
        if not feature.isValid():
            return

        self._edit_panel.set_geometry_values(self._feature_geometry_values(layer, feature_id))
        self._edit_panel.show()

    def _deselect_current(self):
        if self._selected_layer_id is not None:
            self._commit_edit_session()
            self.viewer.deselect_box()
            if self._canvas_preview is not None:
                self._canvas_preview.clear()
            if self._edit_panel is not None:
                self._edit_panel.hide()
        self._selected_layer_id = None
        self._selected_feature_id = None
        self._selection = ViewerSelection()

    def _on_handle_drag_started(self):
        self._reset_drag_sync_state()
        with self._sync_guard():
            self._start_edit_session()
        current_box = self.viewer.selected_box_data()
        if current_box is not None:
            self._update_canvas_preview_for_viewer_box(current_box)

    def _apply_drag_update_to_layer(self, viewer_box):
        origin = self._current_overlay_origin()
        if origin is None or self._selected_layer_id is None or self._selected_feature_id is None:
            return
        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None:
            return

        cx_off, cy_off, cz_off = origin
        if viewer_box.get('kind') == 'cylinder' or self._selected_overlay_box_kind() == 'cylinder':
            start = viewer_box.get('start') or (0.0, 0.0, 0.0)
            end = viewer_box.get('end') or start
            values = {
                'start': (
                    float(start[0]) + cx_off,
                    float(start[1]) + cy_off,
                    float(start[2]) + cz_off,
                ),
                'end': (
                    float(end[0]) + cx_off,
                    float(end[1]) + cy_off,
                    float(end[2]) + cz_off,
                ),
                'radius': max(float(viewer_box.get('radius', 0.5)), 0.0001),
            }
            values['diameter'] = float(values['radius'] * 2.0)
            values['length'] = float(self._cylinder_length(values['start'], values['end']))
            values['min_z'] = float(min(values['start'][2], values['end'][2]))
            values['max_z'] = float(max(values['start'][2], values['end'][2]))

            with self._sync_guard():
                self._apply_cylinder_values_to_layer(values)
            return

        values = self._feature_geometry_values(layer, self._selected_feature_id)
        values['x'] = viewer_box['cx'] + cx_off
        values['y'] = viewer_box['cy'] + cy_off
        values['min_z'] = viewer_box['min_z'] + cz_off
        values['max_z'] = viewer_box['max_z'] + cz_off
        values['diameter'] = viewer_box['width']

        if self._edit_panel is not None:
            self._edit_panel.set_geometry_values(values)

        with self._sync_guard():
            self._apply_values_to_layer(values)

    def _on_handle_drag_update(self, viewer_box):
        self._ensure_drag_sync_state()
        self._pending_drag_viewer_box = dict(viewer_box)
        self.viewer.preview_selected_box(viewer_box)
        self._update_canvas_preview_for_viewer_box(viewer_box)

        if viewer_box.get('kind') != 'cylinder' and self._edit_panel is not None:
            origin = self._current_overlay_origin()
            if origin is not None:
                cx_off, cy_off, cz_off = origin
                values = self._normalize_geometry_values({
                    'x': float(viewer_box['cx']) + cx_off,
                    'y': float(viewer_box['cy']) + cy_off,
                    'min_z': float(viewer_box['min_z']) + cz_off,
                    'max_z': float(viewer_box['max_z']) + cz_off,
                    'diameter': float(viewer_box['width']),
                })
                self._edit_panel.set_geometry_values(values)

    def _on_handle_drag_finished(self, viewer_box):
        self._ensure_drag_sync_state()
        pending_box = self._pending_drag_viewer_box or dict(viewer_box)
        self._pending_drag_viewer_box = None
        self._apply_drag_update_to_layer(pending_box)
        self.viewer.commit_selected_preview(pending_box)
        if self._canvas_preview is not None:
            self._canvas_preview.clear()
        self._reset_drag_sync_state()
        self._commit_edit_session()

    def _on_panel_commit(self):
        if self._selected_layer_id is None or self._selected_feature_id is None:
            return

        self._commit_edit_session()

    def _refresh_overlay_feature_ids(self, layer):
        layer_id = layer.id()
        if layer_id not in self.viewer._overlay_feature_ids:
            return

        old_count = len(self.viewer._overlay_feature_ids[layer_id])
        _, new_fids = self._extract_boxes_from_layer(layer)

        if len(new_fids) == old_count:
            self.viewer.refresh_overlay_feature_ids(layer_id, new_fids)
            if self._selected_layer_id == layer_id:
                selected_feature_id = self._selected_feature_id
                box_idx = None
                if selected_feature_id in new_fids:
                    box_idx = new_fids.index(selected_feature_id)
                else:
                    current_box_idx = self.viewer._selected_box_index
                    if current_box_idx is not None and current_box_idx < len(new_fids):
                        box_idx = current_box_idx
                        selected_feature_id = new_fids[current_box_idx]

                if box_idx is not None and selected_feature_id is not None:
                    self._selected_feature_id = selected_feature_id
                    self._selection = ViewerSelection(
                        layer_id=layer_id,
                        feature_id=selected_feature_id,
                        overlay_id=layer_id,
                        object_kind=self._get_detection_type(layer) or 'column',
                        box_index=box_idx,
                    )
                    self.viewer.select_box(layer_id, box_idx)
        else:
            self._sync_detection_layer(layer)

    def _on_reposition_requested(self):
        if self._selected_feature_id is None:
            return

        self._placement_action = 'reposition'
        self.viewer.set_interaction_mode('place')
        self.labelStatus.setText('Klick in den 3D-Viewer um Box zu verschieben...')

    def _reposition_to_viewer_point(self, vx, vy, vz):
        origin = self._current_overlay_origin()
        if origin is None or self._selected_layer_id is None or self._selected_feature_id is None:
            return

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None:
            return

        cx_off, cy_off, cz_off = origin
        values = self._feature_geometry_values(layer, self._selected_feature_id)
        values['x'] = vx + cx_off
        values['y'] = vy + cy_off

        viewer_box = {
            'cx': vx,
            'cy': vy,
            'min_z': values['min_z'] - cz_off,
            'max_z': values['max_z'] - cz_off,
            'width': values['diameter'],
            'depth': values['diameter'],
        }
        feature_ids = self.viewer._overlay_feature_ids.get(self._selected_layer_id, [])
        try:
            box_index = feature_ids.index(self._selected_feature_id)
        except ValueError:
            return
        self.viewer.update_single_box(self._selected_layer_id, box_index, viewer_box)
        self.viewer._update_handles(viewer_box)

        self._start_edit_session()
        self._apply_values_to_layer(values)
        if self._edit_panel is not None:
            self._edit_panel.set_geometry_values(values)
        self._on_panel_commit()

    def _on_delete_requested(self):
        if self._selected_layer_id is None or self._selected_feature_id is None:
            return

        self._rollback_edit_session()

        layer = QgsProject.instance().mapLayer(self._selected_layer_id)
        if layer is None:
            return

        with self._sync_guard():
            with LayerEditSession(
                layer,
                'Delete detection box',
                commit_policy='if_started',
                rollback_policy='if_started',
            ):
                layer.deleteFeature(self._selected_feature_id)

        self.viewer.deselect_box()
        if self._canvas_preview is not None:
            self._canvas_preview.clear()
        if self._edit_panel is not None:
            self._edit_panel.hide()
        self._selected_layer_id = None
        self._selected_feature_id = None
        self._selection = ViewerSelection()
        self._sync_detection_layer(layer)
