# -*- coding: utf-8 -*-
from qgis.PyQt.QtCore import QVariant
from qgis.core import QgsFeature, QgsField, QgsFields, QgsGeometry, QgsProcessing, QgsWkbTypes

from ....detection.detectors.line.line_detector import LineDetector
from ....detection.grid import PointCloudGrid
from ...framework.detection_schema import DetectionDebugWriter, DetectionSchema


class LineDetectionSchema(DetectionSchema):
    GEOMETRY_TYPE = QgsWkbTypes.LineStringZ
    VECTOR_OUTPUT_TYPE = QgsProcessing.TypeVectorLine

    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('length', QVariant.Double))
        fields.append(QgsField('linearity', QVariant.Double))
        fields.append(QgsField('band_idx', QVariant.Int))
        fields.append(QgsField('cell_x', QVariant.Int))
        fields.append(QgsField('cell_y', QVariant.Int))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('point_count', QVariant.Int))
        return fields

    def result_to_feature(self, result, fields):
        attributes = result.attributes
        geometry_points = result.geometry_points or []
        if len(geometry_points) != 2:
            raise ValueError('Line detection result requires exactly two geometry points.')

        start, end = geometry_points
        wkt = (
            'LineStringZ ('
            f'{start[0]} {start[1]} {start[2]}, '
            f'{end[0]} {end[1]} {end[2]}'
            ')'
        )

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(result.object_id))
        feature.setAttribute('length', float(attributes.length if attributes is not None else 0.0))
        feature.setAttribute('linearity', float(attributes.linearity if attributes is not None else 0.0))
        feature.setAttribute('band_idx', int(attributes.band_index if attributes is not None else 0))
        feature.setAttribute('cell_x', int(attributes.cell_x if attributes is not None else 0))
        feature.setAttribute('cell_y', int(attributes.cell_y if attributes is not None else 0))
        feature.setAttribute('min_z', float(result.min_z))
        feature.setAttribute('max_z', float(result.max_z))
        feature.setAttribute('point_count', int(result.point_count))
        return feature

    def configure_loaded_layer(self, layer) -> None:
        layer.setCustomProperty('detection_type', 'line')


class LineCandidateDebugWriter(DetectionDebugWriter):
    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('cell_x', QVariant.Int))
        fields.append(QgsField('cell_y', QVariant.Int))
        fields.append(QgsField('point_count', QVariant.Int))
        fields.append(QgsField('line_count', QVariant.Int))
        return fields

    def write(self, xyz, options, sink, fields, feedback):
        detector = LineDetector(options)
        filtered_xyz = detector._prepare_xyz(xyz)
        grid = PointCloudGrid(filtered_xyz, detector.cell_size)

        for key in grid.keys:
            if feedback.isCanceled():
                return

            kx, ky = key
            x0 = kx * detector.cell_size
            y0 = ky * detector.cell_size
            x1 = x0 + detector.cell_size
            y1 = y0 + detector.cell_size
            cell_results = detector._build_cell_lines(key, grid)

            feature = QgsFeature(fields)
            feature.setGeometry(
                QgsGeometry.fromWkt(
                    f'Polygon (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))'
                )
            )
            feature.setAttribute('cell_x', int(kx))
            feature.setAttribute('cell_y', int(ky))
            feature.setAttribute('point_count', len(grid.get_cell_indices(key)))
            feature.setAttribute('line_count', len(cell_results))
            sink.addFeature(feature)
