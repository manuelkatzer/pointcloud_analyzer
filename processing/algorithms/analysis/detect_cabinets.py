# -*- coding: utf-8 -*-
"""Processing algorithm: switch-cabinet detection (Schaltschränke)."""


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
    QgsProcessingParameterFile,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsWkbTypes,
)

from ....detection.detectors.cabinet.cabinet_detector import CabinetDetector
from ....detection.detectors.cabinet.cabinet_options import CabinetOptions
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.bundled_models import bundled_model as _bundled_model
from ...framework.feature_source import require_pointcloud_layers
from ...framework.pointcloud_source import PointCloudSourceError
from .detect_rails import DetectRailsAlgorithm


class DetectCabinetsAlgorithm(BaseProcessingAlgorithm):
    """Two-stage cabinet pipeline: vertical-block proposal + 3D voxel CNN."""

    ALGORITHM_ID = 'detectcabinets'
    DISPLAY_NAME = 'Schaltschränke erkennen (Vertikalblock + 3D-CNN)'
    GROUP_ID, GROUP_NAME = groups.DETECTION
    SHORT_HELP = (
        'Erkennt Schaltschränke/Schaltkästen (~1,8 m hohe, freistehende '
        'Blöcke mit ~0,5 m² Grundfläche) in LAS/LAZ-Punktwolken. Stufe 1: '
        'Vertikalblock-Suche - Zellen, die vom Sockel bis ~1,6 m durchgehend '
        'belegt sind und freie Luft darüber haben (Vegetationsfilter). '
        'Stufe 2: 3D-Voxel-CNN (64³ @ 4 cm, Punktdichte + Intensity) '
        'bewertet jeden Kandidaten. Validiert auf Strecke 1720: Proposal '
        '22/23 erreichbare Ground-Truth-Schränke; CNN blind (Abschnitts-CV) '
        'Recall 86 % bei Precision 29 % (Schwelle 0,3) bzw. 67 %/47 % '
        '(0,7). Hinweis: viele "Falschmeldungen" der Validierung waren real '
        'existierende, im IFC-Modell fehlende Kästen. Ohne ONNX-Modell '
        'werden die rohen Stufe-1-Kandidaten ausgegeben (score = NULL). '
        'Ausgabe: 3D-Punkte mit Score, Oberkante, Grundfläche.'
    )

    INPUT = 'INPUT'
    MODEL_PATH = 'MODEL_PATH'
    SCORE = 'SCORE'
    OUTPUT_SCHRAENKE = 'OUTPUT_SCHRAENKE'

    def initAlgorithm(self, config=None):
        defaults = CabinetOptions()
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT,
                self.tr('Punktwolken-Layer'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.MODEL_PATH,
                self.tr('ONNX-Klassifikator (cabinet_classifier.onnx, optional)'),
                fileFilter='ONNX-Modelle (*.onnx)',
                optional=True,
                defaultValue=_bundled_model('cabinet_classifier.onnx') or None,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.SCORE,
                self.tr('CNN-Score-Schwelle (0,3 = Recall-orientiert, 0,7 = präziser)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=defaults.score_schwelle,
                minValue=0.0, maxValue=1.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT_SCHRAENKE,
                self.tr('Schaltschränke'),
                QgsProcessing.TypeVectorPoint,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        self._registered_output_layers = []
        layers = require_pointcloud_layers(self, parameters, context, self.INPUT,
                                           'Quell-Punktwolke')
        crs = layers[0].crs()
        model_path = self.parameterAsFile(parameters, self.MODEL_PATH, context) or ''
        options = CabinetOptions(
            model_path=model_path,
            score_schwelle=float(self.parameterAsDouble(parameters, self.SCORE, context)),
        )

        fields = QgsFields()
        fields.append(QgsField('kachel', QVariant.String))
        fields.append(QgsField('score', QVariant.Double))
        fields.append(QgsField('top_hoehe', QVariant.Double))
        fields.append(QgsField('flaeche', QVariant.Double))
        fields.append(QgsField('ausdehnung', QVariant.Double))
        fields.append(QgsField('kern_punkte', QVariant.Int))

        sink, sink_id = self.create_feature_sink(
            parameters, context, self.OUTPUT_SCHRAENKE, fields,
            QgsWkbTypes.PointZ, crs,
            default_layer_name='Schaltschränke', feedback=feedback,
            suppress_child_loading=True,
            configure_layer=lambda layer: layer.setCustomProperty('detection_type', 'point'),
        )

        detector = CabinetDetector(options)
        feedback.pushInfo('Klassifikator: ' + (model_path or
                          'keiner - rohe Stufe-1-Kandidaten (score = NULL)'))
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

            schraenke = detector.detect(xyz, intensity=intensity)
            xyz = intensity = None
            gesamt += len(schraenke)
            feedback.pushInfo(f'{len(schraenke)} Schaltschrank-Detektionen')

            kachel = layer.name() if hasattr(layer, 'name') else file_path
            for s in schraenke:
                feature = QgsFeature(fields)
                z_top = s['z_boden'] + s['top']
                feature.setGeometry(QgsGeometry(QgsPoint(s['x'], s['y'], z_top)))
                feature.setAttribute('kachel', kachel)
                if s.get('score') is not None:
                    feature.setAttribute('score', float(s['score']))
                feature.setAttribute('top_hoehe', float(s['top']))
                feature.setAttribute('flaeche', float(s['flaeche']))
                feature.setAttribute('ausdehnung', float(s['ausdehnung']))
                feature.setAttribute('kern_punkte', int(s['kern_punkte']))
                sink.addFeature(feature, QgsFeatureSink.FastInsert)

            feedback.setProgress(int(layer_index * 100 / total_layers))

        if processed == 0:
            return {}
        feedback.pushInfo(f'Gesamt: {gesamt} Schaltschränke')
        return {self.OUTPUT_SCHRAENKE: sink_id}
