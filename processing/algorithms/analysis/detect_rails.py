# -*- coding: utf-8 -*-
"""Processing algorithm: rail detection via cross-profile analysis."""

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsField,
    QgsFields,
    QgsFeature,
    QgsFeatureSink,
    QgsGeometry,
    QgsPoint,
    QgsProcessing,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterVectorLayer,
    QgsWkbTypes,
)

from ....detection.detectors.rail.rail_detector import RailDetector
from ....detection.detectors.rail.rail_options import RailOptions
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_pointcloud_layers
from ...framework.pointcloud_source import PointCloudSource, PointCloudSourceError


class DetectRailsAlgorithm(BaseProcessingAlgorithm):
    """Detects rails in point clouds and outputs track axes, rail lines and slices."""

    ALGORITHM_ID = 'detectrails'
    DISPLAY_NAME = 'Schienen erkennen (Querprofil-Analyse)'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt Gleise in LAS/LAZ-Punktwolken über Querprofil-Analyse: '
        'Schienenköpfe sind schmale Dichte-Spitzen 10-30 cm über dem lokalen '
        'Boden mit Luft darüber, gepaart im Spurweiten-Abstand (1,40-1,62 m '
        'Kopfmitte zu Kopfmitte) und über mindestens 30 m höhenkonstant '
        'verkettet. Lücken werden durch kollineares Zusammenführen, '
        'Endenwachstum und gezielte Nachsuche geschlossen (Feld "gefuellt": '
        '0 = direkt detektiert, 1 = Lückenfüllung, 2 = Endenwachstum). '
        'Ausgabe: Gleisachsen und Schienen als 3D-Linien, Gleisscheiben als '
        '3D-Punkte mit Spurweite. Optional richtet ein Achsen-Linienlayer die '
        'Analyse aus; ohne Achse wird die Hauptrichtung der Punktwolke '
        'verwendet.'
    )

    INPUT = 'INPUT'
    AXIS_LAYER = 'AXIS_LAYER'
    KORRIDOR = 'KORRIDOR'
    KETTE_MIN_M = 'KETTE_MIN_M'
    MIN_PUNKTE = 'MIN_PUNKTE'
    OUTPUT_ACHSEN = 'OUTPUT_ACHSEN'
    OUTPUT_SCHIENEN = 'OUTPUT_SCHIENEN'
    OUTPUT_SCHEIBEN = 'OUTPUT_SCHEIBEN'

    def initAlgorithm(self, config=None):
        defaults = RailOptions()
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT,
                self.tr('Punktwolken-Layer'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.AXIS_LAYER,
                self.tr('Achsen-Linienlayer für die Ausrichtung (optional)'),
                types=[QgsProcessing.TypeVectorLine],
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.KORRIDOR,
                self.tr('Korridor-Halbbreite um die Achse (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.korridor,
                minValue=2.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.KETTE_MIN_M,
                self.tr('Minimale Gleiskettenlänge (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.kette_min * defaults.scheibe,
                minValue=defaults.scheibe,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_PUNKTE,
                self.tr('Minimale Punktzahl pro Schienenkopf-Bin (geglättet)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_punkte,
                minValue=5,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_ACHSEN,
                self.tr('Gleisachsen'),
                QgsProcessing.TypeVectorLine,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_SCHIENEN,
                self.tr('Schienen'),
                QgsProcessing.TypeVectorLine,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_SCHEIBEN,
                self.tr('Gleisscheiben'),
                QgsProcessing.TypeVectorPoint,
                optional=True,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        self._registered_output_layers = []
        layers = require_pointcloud_layers(self, parameters, context, self.INPUT, 'Quell-Punktwolke')
        primary_layer = layers[0]
        crs = primary_layer.crs()

        axis = None
        axis_layer = self.parameterAsVectorLayer(parameters, self.AXIS_LAYER, context)
        if axis_layer is not None:
            axis = self._axis_from_line_layer(axis_layer)

        defaults = RailOptions()
        scheibe = defaults.scheibe
        options = RailOptions(
            korridor=float(self.parameterAsDouble(parameters, self.KORRIDOR, context)),
            kette_min=max(2, int(round(
                self.parameterAsDouble(parameters, self.KETTE_MIN_M, context) / scheibe))),
            min_punkte=int(self.parameterAsInt(parameters, self.MIN_PUNKTE, context)),
            axis=axis,
        )

        achsen_fields = QgsFields()
        achsen_fields.append(QgsField('kette', QVariant.Int))
        achsen_fields.append(QgsField('kachel', QVariant.String))
        achsen_fields.append(QgsField('n_scheiben', QVariant.Int))
        achsen_fields.append(QgsField('laenge', QVariant.Double))

        schienen_fields = QgsFields()
        schienen_fields.append(QgsField('kette', QVariant.Int))
        schienen_fields.append(QgsField('kachel', QVariant.String))
        schienen_fields.append(QgsField('seite', QVariant.String))

        scheiben_fields = QgsFields()
        scheiben_fields.append(QgsField('kette', QVariant.Int))
        scheiben_fields.append(QgsField('kachel', QVariant.String))
        scheiben_fields.append(QgsField('spurweite', QVariant.Double))
        scheiben_fields.append(QgsField('gefuellt', QVariant.Int))

        achsen_sink, achsen_id = self.create_feature_sink(
            parameters, context, self.OUTPUT_ACHSEN, achsen_fields,
            QgsWkbTypes.LineStringZ, crs,
            default_layer_name='Gleisachsen', feedback=feedback,
            suppress_child_loading=True,
            configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'line'),
        )
        schienen_sink, schienen_id = self.create_feature_sink(
            parameters, context, self.OUTPUT_SCHIENEN, schienen_fields,
            QgsWkbTypes.LineStringZ, crs,
            default_layer_name='Schienen', feedback=feedback,
            suppress_child_loading=True,
            configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'line'),
        )
        scheiben_sink = None
        scheiben_id = None
        if parameters.get(self.OUTPUT_SCHEIBEN) is not None:
            scheiben_sink, scheiben_id = self.create_feature_sink(
                parameters, context, self.OUTPUT_SCHEIBEN, scheiben_fields,
                QgsWkbTypes.PointZ, crs,
                default_layer_name='Gleisscheiben', feedback=feedback,
                suppress_child_loading=True,
                configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'point'),
            )

        detector = RailDetector(options)
        kette_id = 0
        gesamt_laenge = 0.0
        total_layers = max(len(layers), 1)
        processed = 0

        for layer_index, layer in enumerate(layers, start=1):
            if feedback.isCanceled():
                break
            file_path = layer.source()
            feedback.pushInfo(f'Lade Punktwolke {layer_index}/{len(layers)}: {file_path}')
            try:
                xyz, intensity = self._load_xyz_intensity(file_path)
            except PointCloudSourceError as exc:
                feedback.reportError(str(exc))
                continue
            feedback.pushInfo(
                f'{len(xyz)} Punkte geladen'
                + ('' if intensity is not None else ' (keine Intensity - Kontrastfilter inaktiv)')
            )
            processed += 1

            ketten = detector.detect(xyz, intensity=intensity)
            xyz = intensity = None
            laenge = sum(len(k) for k in ketten) * options.scheibe
            gesamt_laenge += laenge
            feedback.pushInfo(f'{len(ketten)} Gleisketten, {laenge:.0f} m Gleis')

            kachel = layer.name() if hasattr(layer, 'name') else file_path
            for kette in ketten:
                kette_id += 1
                if len(kette) < 2:
                    continue
                achse = QgsFeature(achsen_fields)
                achse.setGeometry(self._line_geometry(kette, 'mitte'))
                achse.setAttribute('kette', kette_id)
                achse.setAttribute('kachel', kachel)
                achse.setAttribute('n_scheiben', len(kette))
                achse.setAttribute('laenge', float(len(kette) * options.scheibe))
                achsen_sink.addFeature(achse, QgsFeatureSink.FastInsert)

                for seite in ('links', 'rechts'):
                    schiene = QgsFeature(schienen_fields)
                    schiene.setGeometry(self._line_geometry(kette, seite))
                    schiene.setAttribute('kette', kette_id)
                    schiene.setAttribute('kachel', kachel)
                    schiene.setAttribute('seite', seite)
                    schienen_sink.addFeature(schiene, QgsFeatureSink.FastInsert)

                if scheiben_sink is not None:
                    for glied in kette:
                        scheibe_f = QgsFeature(scheiben_fields)
                        scheibe_f.setGeometry(QgsGeometry(QgsPoint(
                            glied['x_mitte'], glied['y_mitte'], glied['z'])))
                        scheibe_f.setAttribute('kette', kette_id)
                        scheibe_f.setAttribute('kachel', kachel)
                        scheibe_f.setAttribute('spurweite', float(glied['spurweite']))
                        scheibe_f.setAttribute('gefuellt', int(glied['gefuellt']))
                        scheiben_sink.addFeature(scheibe_f, QgsFeatureSink.FastInsert)

            feedback.setProgress(int(layer_index * 100 / total_layers))

        if processed == 0:
            return {}

        feedback.pushInfo(f'Gesamt: {kette_id} Gleisketten, {gesamt_laenge:.0f} m Gleis')
        output = {self.OUTPUT_ACHSEN: achsen_id, self.OUTPUT_SCHIENEN: schienen_id}
        if scheiben_id is not None:
            output[self.OUTPUT_SCHEIBEN] = scheiben_id
        return output

    @staticmethod
    def _line_geometry(kette, seite: str) -> QgsGeometry:
        punkte = [QgsPoint(g[f'x_{seite}'], g[f'y_{seite}'], g['z']) for g in kette]
        return QgsGeometry.fromPolyline(punkte)

    @staticmethod
    def _load_xyz_intensity(file_path: str):
        """Load xyz plus intensity; PointCloudSource carries no intensity."""
        try:
            import laspy
            import numpy as np
        except ImportError as exc:
            raise PointCloudSourceError(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc
        try:
            las = laspy.read(file_path)
        except Exception as exc:
            raise PointCloudSourceError(f'Fehler beim Laden der Punktwolke: {exc}') from exc
        xyz = np.column_stack((np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)))
        try:
            intensity = np.asarray(las.intensity)
            if intensity is None or len(intensity) != len(xyz) or not intensity.any():
                intensity = None
        except Exception:
            intensity = None
        return xyz, intensity

    @staticmethod
    def _load_bundle(file_path: str):
        loaded = PointCloudSource.load_xyz(file_path)
        if isinstance(loaded, tuple):
            return loaded
        return loaded, None

    @staticmethod
    def _axis_from_line_layer(layer):
        """First/last vertex of the longest line feature as straight axis."""
        best = None
        best_length = 0.0
        for feature in layer.getFeatures():
            geometry = feature.geometry()
            if geometry is None or geometry.isEmpty():
                continue
            try:
                length = float(geometry.length())
            except Exception:
                continue
            if length <= best_length:
                continue
            vertices = list(geometry.vertices())
            if len(vertices) < 2:
                continue
            best_length = length
            best = (
                (float(vertices[0].x()), float(vertices[0].y())),
                (float(vertices[-1].x()), float(vertices[-1].y())),
            )
        return best
