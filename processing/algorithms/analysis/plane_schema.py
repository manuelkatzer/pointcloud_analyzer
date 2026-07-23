# -*- coding: utf-8 -*-
from qgis.PyQt.QtCore import QVariant
from qgis.core import QgsFeature, QgsField, QgsFields, QgsGeometry, QgsProcessing, QgsWkbTypes

from ....ui.detection_form import configure_detection_form
from ...framework.detection_schema import DetectionDebugWriter, DetectionSchema


class PlaneDetectionSchema(DetectionSchema):
    GEOMETRY_TYPE = QgsWkbTypes.PolygonZ
    VECTOR_OUTPUT_TYPE = QgsProcessing.TypeVectorPolygon

    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('id', QVariant.Int))
        fields.append(QgsField('height', QVariant.Double))
        fields.append(QgsField('min_z', QVariant.Double))
        fields.append(QgsField('max_z', QVariant.Double))
        fields.append(QgsField('planarity', QVariant.Double))
        fields.append(QgsField('plane_rms', QVariant.Double))
        fields.append(QgsField('tilt_deg', QVariant.Double))
        fields.append(QgsField('orientation', QVariant.String))
        fields.append(QgsField('normal_x', QVariant.Double))
        fields.append(QgsField('normal_y', QVariant.Double))
        fields.append(QgsField('normal_z', QVariant.Double))
        fields.append(QgsField('area_estimate', QVariant.Double))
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

        area_estimate = 0.0
        if attributes is not None:
            area_estimate = getattr(attributes, 'area_estimate', getattr(attributes, 'area', 0.0))
        if area_estimate <= 0.0:
            area_estimate = float(max(result.bbox_width, 0.0) * max(result.bbox_depth, 0.0))

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(result.object_id))
        feature.setAttribute('height', float(result.height))
        feature.setAttribute('min_z', float(result.min_z))
        feature.setAttribute('max_z', float(result.max_z))
        feature.setAttribute('planarity', float(getattr(attributes, 'planarity', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('plane_rms', float(getattr(attributes, 'plane_rms', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('tilt_deg', float(getattr(attributes, 'tilt_deg', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('orientation', str(getattr(attributes, 'orientation', '') if attributes is not None else ''))
        feature.setAttribute('normal_x', float(getattr(attributes, 'normal_x', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('normal_y', float(getattr(attributes, 'normal_y', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('normal_z', float(getattr(attributes, 'normal_z', 0.0) if attributes is not None else 0.0))
        feature.setAttribute('area_estimate', float(area_estimate))
        feature.setAttribute('point_count', int(result.point_count))
        return feature

    def configure_loaded_layer(self, layer) -> None:
        layer.setCustomProperty('detection_type', 'plane')
        configure_detection_form(layer)


class PlaneCandidateDebugWriter(DetectionDebugWriter):
    def create_fields(self):
        fields = QgsFields()
        fields.append(QgsField('cell_x', QVariant.Int))
        fields.append(QgsField('cell_y', QVariant.Int))
        fields.append(QgsField('point_count', QVariant.Int))
        fields.append(QgsField('is_candidate', QVariant.Bool))
        fields.append(QgsField('planarity', QVariant.Double))
        fields.append(QgsField('plane_rms', QVariant.Double))
        fields.append(QgsField('tilt_deg', QVariant.Double))
        fields.append(QgsField('orientation', QVariant.String))
        fields.append(QgsField('area_estimate', QVariant.Double))
        return fields

    def write(self, xyz, options, sink, fields, feedback):
        from ....detection.detectors.plane.plane_detector import PlaneDetector
        from ....detection.grid import PointCloudGrid

        grid = PointCloudGrid(xyz, options.grid_size)
        detector = PlaneDetector(options)
        candidates = detector._analyze_cells(grid)

        for key in grid.keys:
            if feedback.isCanceled():
                return

            kx, ky = key
            x0 = kx * options.grid_size
            y0 = ky * options.grid_size
            x1 = x0 + options.grid_size
            y1 = y0 + options.grid_size
            metrics = candidates.get(key)

            feature = QgsFeature(fields)
            feature.setGeometry(
                QgsGeometry.fromWkt(
                    f'Polygon (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))'
                )
            )
            feature.setAttribute('cell_x', int(kx))
            feature.setAttribute('cell_y', int(ky))
            feature.setAttribute('point_count', len(grid.get_cell_indices(key)))
            feature.setAttribute('is_candidate', metrics is not None)
            feature.setAttribute('planarity', float(metrics['planarity']) if metrics is not None else 0.0)
            feature.setAttribute('plane_rms', float(metrics['plane_rms']) if metrics is not None else 0.0)
            feature.setAttribute('tilt_deg', float(metrics['tilt_deg']) if metrics is not None else 0.0)
            feature.setAttribute('orientation', str(metrics.get('orientation', '')) if metrics is not None else '')
            feature.setAttribute('area_estimate', float(metrics['area']) if metrics is not None else 0.0)
            sink.addFeature(feature)
