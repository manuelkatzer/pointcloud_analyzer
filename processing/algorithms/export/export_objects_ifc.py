# -*- coding: utf-8 -*-
from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterVectorLayer,
)

from ....export.ifc import IfcDependencyMissingError, IfcExportError, export_object_layer_to_ifc
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class ExportObjectsToIfcAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'exportobjectstoifc'
    DISPLAY_NAME = 'Objekte als IFC exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_DATA
    SHORT_HELP = (
        'Exportiert einen Objekt-Layer als neue IFC-Datei. '
        'Die Objekte werden über ein Vergleichsfeld gegen eine IFC-Bibliothek gematcht '
        'und als IFC-Elemente mit Bounding-Box-Geometrie geschrieben. '
        'Falls kein Typ gematcht wird, wird ein IfcBuildingElementProxy erzeugt.'
    )

    INPUT = 'INPUT'
    IFC_LIBRARY = 'LIBRARY'
    LIBRARY = IFC_LIBRARY
    MATCH_FIELD = 'MATCH_FIELD'
    OUTPUT = 'OUTPUT'

    DEFAULT_MATCH_FIELD = 'type'
    LIBRARY_FILE_FILTER = 'IFC Dateien (*.ifc);;Alle Dateien (*.*)'
    OUTPUT_FILE_FILTER = 'IFC Dateien (*.ifc)'

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INPUT,
                self.tr('Objekt-Layer'),
                [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(
            QgsProcessingParameterFile(
                self.IFC_LIBRARY,
                self.tr('IFC-Bibliothek'),
                fileFilter=self.tr(self.LIBRARY_FILE_FILTER),
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.MATCH_FIELD,
                self.tr('Vergleichsfeld'),
                parentLayerParameterName=self.INPUT,
                defaultValue=self.DEFAULT_MATCH_FIELD,
            )
        )
        self.addParameter(
            QgsProcessingParameterFileDestination(
                self.OUTPUT,
                self.tr('IFC-Datei'),
                self.tr(self.OUTPUT_FILE_FILTER),
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        object_layer = self._resolve_object_layer(parameters, context)
        require_non_empty_features(self, object_layer, 'Objekte')

        library_path = self.parameterAsString(parameters, self.IFC_LIBRARY, context)
        match_field = (self.parameterAsString(parameters, self.MATCH_FIELD, context) or self.DEFAULT_MATCH_FIELD).strip()
        output_path = self._resolve_output_path(parameters, context)

        if not match_field:
            raise QgsProcessingException(self.tr('Vergleichsfeld ist leer.'))

        if object_layer.fields().lookupField(match_field) < 0:
            raise QgsProcessingException(self.tr(f'Vergleichsfeld "{match_field}" existiert nicht im Objekt-Layer.'))

        feedback.pushInfo(f'Lade IFC-Bibliothek: {library_path}')
        try:
            summary = export_object_layer_to_ifc(
                object_layer=object_layer,
                library_path=library_path,
                match_field=match_field,
                output_path=output_path,
                project_name=None,
                feedback=feedback,
            )
        except IfcDependencyMissingError as exc:
            raise QgsProcessingException(self.tr(str(exc))) from exc
        except IfcExportError as exc:
            raise QgsProcessingException(self.tr(str(exc))) from exc
        except OSError as exc:
            raise QgsProcessingException(self.tr(f'IFC-Datei konnte nicht geschrieben werden: {exc}')) from exc

        feedback.pushInfo(
            f'{summary.exported_features} Objekt(e) exportiert, '
            f'{summary.matched_features} gematcht, '
            f'{summary.proxy_features} als Proxy, '
            f'{summary.skipped_features} übersprungen.'
        )
        return {self.OUTPUT: summary.output_path}

    def _resolve_object_layer(self, parameters, context):
        layer = None
        try:
            layer = require_vector_layer(self, parameters, context, self.INPUT, 'Objekt-Layer')
        except QgsProcessingException:
            raw_layer = parameters.get(self.INPUT)
            if hasattr(raw_layer, 'getFeatures') and hasattr(raw_layer, 'fields'):
                layer = raw_layer
        if layer is None:
            raise QgsProcessingException(self.tr('Kein Objekt-Layer ausgewählt.'))
        return layer

    def _resolve_output_path(self, parameters, context) -> str:
        getter = getattr(self, 'parameterAsFileOutput', None)
        if callable(getter):
            output_path = getter(parameters, self.OUTPUT, context)
            if output_path:
                return output_path
        return self.parameterAsString(parameters, self.OUTPUT, context)

