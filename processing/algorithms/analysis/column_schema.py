# -*- coding: utf-8 -*-
from qgis.PyQt.QtCore import QVariant
from qgis.core import QgsFeature, QgsField, QgsFields, QgsGeometry

from ....detection.categories import ObjectCategory, OL_MastenTyp
from ....ui.detection_form import configure_detection_form
from ...framework.detection_schema import DetectionDebugWriter, DetectionSchema


class ColumnDetectionSchema(DetectionSchema):
    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('category', QVariant.String))
        fields.append(QgsField('type', QVariant.String))
        fields.append(QgsField('height', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('diameter', QVariant.Double))
        fields.append(QgsField('slenderness', QVariant.Double))
        fields.append(QgsField('max_z_gap', QVariant.Double))
        fields.append(QgsField('axis_drift', QVariant.Double))
        fields.append(QgsField('radius_var', QVariant.Double))
        fields.append(QgsField('surround_occ', QVariant.Double))
        fields.append(QgsField('point_count', QVariant.Int))
        return fields

    def result_to_feature(self, result, fields):
        attributes = result.attributes
        half_w = result.bbox_width / 2.0
        half_d = result.bbox_depth / 2.0
        cx, cy = result.center_x, result.center_y
        z = result.min_z

        wkt = (
            f'PolygonZ (('
            f'{cx - half_w} {cy - half_d} {z}, '
            f'{cx + half_w} {cy - half_d} {z}, '
            f'{cx + half_w} {cy + half_d} {z}, '
            f'{cx - half_w} {cy + half_d} {z}, '
            f'{cx - half_w} {cy - half_d} {z}'
            f'))'
        )

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(result.object_id))
        feature.setAttribute('category', ObjectCategory.DEFAULT)
        feature.setAttribute('type', OL_MastenTyp.DEFAULT)
        feature.setAttribute('height', float(result.height))
        feature.setAttribute('min_z', float(result.min_z))
        feature.setAttribute('max_z', float(result.max_z))
        feature.setAttribute('diameter', float(attributes.diameter if attributes is not None else 0.0))
        feature.setAttribute('slenderness', float(attributes.slenderness if attributes is not None else 0.0))
        feature.setAttribute('max_z_gap', float(attributes.max_z_gap if attributes is not None else 0.0))
        feature.setAttribute('axis_drift', float(attributes.axis_drift if attributes is not None else 0.0))
        feature.setAttribute('radius_var', float(attributes.radius_variation if attributes is not None else 0.0))
        feature.setAttribute(
            'surround_occ',
            float(attributes.surrounding_occupancy if attributes is not None else -1.0),
        )
        feature.setAttribute('point_count', int(result.point_count))
        return feature

    def configure_loaded_layer(self, layer) -> None:
        layer.setCustomProperty('detection_type', 'column')
        configure_detection_form(layer)


class ColumnCandidateDebugWriter(DetectionDebugWriter):
    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('cell_x', QVariant.Int))
        fields.append(QgsField('cell_y', QVariant.Int))
        fields.append(QgsField('point_count', QVariant.Int))
        fields.append(QgsField('is_candidate', QVariant.Bool))
        return fields

    def write(self, xyz, options, sink, fields, feedback):
        from ....detection.detectors.column.column_detector import ColumnDetector
        from ....detection.grid import PointCloudGrid

        grid = PointCloudGrid(xyz, options.grid_size)
        detector = ColumnDetector(options)
        candidates = detector._analyze_cells(grid)

        for key in grid.keys:
            if feedback.isCanceled():
                return

            kx, ky = key
            x0 = kx * options.grid_size
            y0 = ky * options.grid_size
            x1 = x0 + options.grid_size
            y1 = y0 + options.grid_size

            wkt = (
                f'Polygon (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))'
            )

            feature = QgsFeature(fields)
            feature.setGeometry(QgsGeometry.fromWkt(wkt))
            feature.setAttribute('cell_x', int(kx))
            feature.setAttribute('cell_y', int(ky))
            feature.setAttribute('point_count', len(grid.get_cell_indices(key)))
            feature.setAttribute('is_candidate', key in candidates)
            sink.addFeature(feature)
