# -*- coding: utf-8 -*-
"""Processing algorithm: PZB/HZ track-magnet detection."""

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

from ....detection.detectors.magnet.magnet_detector import MagnetDetector
from ....detection.detectors.magnet.magnet_options import MagnetOptions
from ....detection.detectors.rail.rail_detector import RailDetector
from ....detection.detectors.rail.rail_options import RailOptions
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_pointcloud_layers
from ...framework.pointcloud_source import PointCloudSourceError
from .detect_rails import DetectRailsAlgorithm


class DetectTrackMagnetsAlgorithm(BaseProcessingAlgorithm):
    """Detects PZB/HZ track magnets next to detected rails."""

    ALGORITHM_ID = 'detecttrackmagnets'
    DISPLAY_NAME = 'Gleismagnete erkennen (PZB/HZ)'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt PZB-/HZ-Gleismagnete in LAS/LAZ-Punktwolken. Zuerst werden '
        'die Schienen erkannt (Querprofil-Analyse), dann Magnetdeckel als '
        'kleine, dichte Erhebungen 6-35 cm über dem lokalen Schwellenniveau '
        'gesucht. Die Präzision kommt aus der Lage: Magnetdeckel liegen in '
        'einem Ringband 0,18-0,42 m NEBEN einem Schienenkopf (nicht '
        'dazwischen), sind horizontal, wenige cm dick und maximal 0,5 m² '
        'groß. Validiert auf Strecke 1720: 19/19 Ground-Truth-Magnete plus '
        '3 nicht modellierte reale Magnete, 0 bestätigte Falschmeldungen '
        'über 18 Kacheln, Positionsfehler Median 8,9 cm. Ohne erkannte '
        'Schienen werden keine Magnete gemeldet. Optional richtet ein '
        'Achsen-Linienlayer die Analyse aus.'
    )

    INPUT = 'INPUT'
    AXIS_LAYER = 'AXIS_LAYER'
    KORRIDOR = 'KORRIDOR'
    RING_LO = 'RING_LO'
    RING_HI = 'RING_HI'
    MIN_BAND_PUNKTE = 'MIN_BAND_PUNKTE'
    OUTPUT_MAGNETE = 'OUTPUT_MAGNETE'

    def initAlgorithm(self, config=None):
        defaults = MagnetOptions()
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
                self.RING_LO,
                self.tr('Ringband: minimaler Abstand zum Schienenkopf (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.ring_lo,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.RING_HI,
                self.tr('Ringband: maximaler Abstand zum Schienenkopf (m)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.ring_hi,
                minValue=0.05,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.MIN_BAND_PUNKTE,
                self.tr('Minimale Punktzahl des Deckel-Blobs'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=defaults.min_band_punkte,
                minValue=50,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_MAGNETE,
                self.tr('Gleismagnete'),
                QgsProcessing.TypeVectorPoint,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        self._registered_output_layers = []
        layers = require_pointcloud_layers(self, parameters, context, self.INPUT, 'Quell-Punktwolke')
        crs = layers[0].crs()

        axis = None
        axis_layer = self.parameterAsVectorLayer(parameters, self.AXIS_LAYER, context)
        if axis_layer is not None:
            axis = DetectRailsAlgorithm._axis_from_line_layer(axis_layer)

        korridor = float(self.parameterAsDouble(parameters, self.KORRIDOR, context))
        magnet_options = MagnetOptions(
            korridor=korridor,
            ring_lo=float(self.parameterAsDouble(parameters, self.RING_LO, context)),
            ring_hi=float(self.parameterAsDouble(parameters, self.RING_HI, context)),
            min_band_punkte=int(self.parameterAsInt(parameters, self.MIN_BAND_PUNKTE, context)),
            axis=axis,
        )
        rail_options = RailOptions(korridor=korridor, axis=axis)

        fields = QgsFields()
        fields.append(QgsField('kachel', QVariant.String))
        fields.append(QgsField('schienen_abstand', QVariant.Double))
        fields.append(QgsField('band_punkte', QVariant.Int))
        fields.append(QgsField('flaeche', QVariant.Double))
        fields.append(QgsField('dicke', QVariant.Double))
        fields.append(QgsField('planar', QVariant.Double))
        fields.append(QgsField('normal_z', QVariant.Double))

        sink, sink_id = self.create_feature_sink(
            parameters, context, self.OUTPUT_MAGNETE, fields,
            QgsWkbTypes.PointZ, crs,
            default_layer_name='Gleismagnete', feedback=feedback,
            suppress_child_loading=True,
            configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'point'),
        )

        rail_detector = RailDetector(rail_options)
        magnet_detector = MagnetDetector(magnet_options)
        gesamt = 0
        processed = 0
        total_layers = max(len(layers), 1)

        for layer_index, layer in enumerate(layers, start=1):
            if feedback.isCanceled():
                break
            file_path = layer.source()
            feedback.pushInfo(f'Lade Punktwolke {layer_index}/{len(layers)}: {file_path}')
            try:
                xyz, intensity = DetectRailsAlgorithm._load_xyz_intensity(file_path)
            except PointCloudSourceError as exc:
                feedback.reportError(str(exc))
                continue
            feedback.pushInfo(f'{len(xyz)} Punkte geladen')
            processed += 1

            ketten = rail_detector.detect(xyz, intensity=intensity)
            intensity = None
            if not ketten:
                feedback.pushInfo('Keine Schienen erkannt - Kachel wird übersprungen '
                                  '(das Ringband-Kriterium braucht Schienen).')
                xyz = None
                continue
            feedback.pushInfo(f'{len(ketten)} Gleisketten als Referenz')

            magnete = magnet_detector.detect(xyz, ketten)
            xyz = None
            gesamt += len(magnete)
            feedback.pushInfo(f'{len(magnete)} Gleismagnete erkannt')

            kachel = layer.name() if hasattr(layer, 'name') else file_path
            for magnet in magnete:
                feature = QgsFeature(fields)
                feature.setGeometry(QgsGeometry(QgsPoint(
                    magnet['x'], magnet['y'], magnet['z'])))
                feature.setAttribute('kachel', kachel)
                feature.setAttribute('schienen_abstand', float(magnet['schienen_abstand']))
                feature.setAttribute('band_punkte', int(magnet['band_punkte']))
                feature.setAttribute('flaeche', float(magnet['flaeche']))
                feature.setAttribute('dicke', float(magnet['dicke']))
                feature.setAttribute('planar', float(magnet['planar']))
                feature.setAttribute('normal_z', float(magnet['normal_z']))
                sink.addFeature(feature, QgsFeatureSink.FastInsert)

            feedback.setProgress(int(layer_index * 100 / total_layers))

        if processed == 0:
            return {}
        feedback.pushInfo(f'Gesamt: {gesamt} Gleismagnete')
        return {self.OUTPUT_MAGNETE: sink_id}
