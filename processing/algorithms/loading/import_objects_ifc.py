# -*- coding: utf-8 -*-
from __future__ import annotations

from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFile,
    QgsProject,
    QgsWkbTypes,
)

from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm
from ...framework.ifc_reader import (
    IfcDependencyError,
    IfcImportCancelledError,
    IfcImportError,
    read_ifc_objects,
)


class ImportObjectsFromIfcAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'importobjectsfromifc'
    DISPLAY_NAME = 'Objekte aus IFC importieren'
    GROUP_ID, GROUP_NAME = groups.LOADING
    SHORT_HELP = (
        'Liest IFC-Dateien mit ifcopenshell ein, berechnet für importierbare IfcProduct-Elemente '
        '3D-Bounding-Boxen und erzeugt daraus einen PolygonZ-Objekt-Layer inklusive IFC-Properties.'
    )

    INPUT = 'INPUT'
    INPUT_CRS = 'INPUT_CRS'
    SWAP_XY = 'SWAP_XY'
    OUTPUT = 'OUTPUT'
    DEFAULT_OUTPUT_NAME = 'Importierte IFC-Objekte'
    INPUT_FILE_FILTER = 'IFC Dateien (*.ifc *.ifczip);;Alle Dateien (*.*)'
    BASE_FIELD_TYPES = (
        ('id', QVariant.Int),
        ('category', QVariant.String),
        ('type', QVariant.String),
        ('height', QVariant.Double),
        ('min_z', QVariant.Double),
        ('max_z', QVariant.Double),
        ('diameter', QVariant.Double),
        ('ifc_guid', QVariant.String),
        ('ifc_class', QVariant.String),
        ('ifc_name', QVariant.String),
        ('ifc_type_name', QVariant.String),
        ('ifc_object_type', QVariant.String),
        ('ifc_predefined_type', QVariant.String),
        ('ifc_tag', QVariant.String),
    )

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFile(
                self.INPUT,
                self.tr('IFC-Datei'),
                fileFilter=self.tr(self.INPUT_FILE_FILTER),
            )
        )
        self.addParameter(
            QgsProcessingParameterCrs(
                self.INPUT_CRS,
                self.tr('Koordinatensystem der IFC-Koordinaten'),
                optional=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.SWAP_XY,
                self.tr('X/Y-Koordinaten vertauschen'),
                defaultValue=False,
            )
        )
        self.addParameter(
            QgsProcessingParameterFeatureSink(
                self.OUTPUT,
                self.tr(self.DEFAULT_OUTPUT_NAME),
                QgsProcessing.TypeVectorPolygon,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        file_path = self.parameterAsString(parameters, self.INPUT, context)
        feedback.pushInfo(f'Lese IFC-Datei: {file_path}')
        cancel_check = getattr(feedback, 'isCanceled', None)
        if not callable(cancel_check):
            cancel_check = lambda: False
        swap_xy = bool(self.parameterAsBool(parameters, self.SWAP_XY, context))

        try:
            import_result = read_ifc_objects(
                file_path,
                is_canceled=cancel_check,
                report_progress=lambda current, total: feedback.setProgress(int(current * 70 / max(total, 1))),
            )
        except IfcImportCancelledError as exc:
            raise QgsProcessingException(str(exc)) from exc
        except (IfcDependencyError, IfcImportError, OSError, ValueError) as exc:
            raise QgsProcessingException(f'IFC-Datei konnte nicht gelesen werden: {exc}') from exc

        fields = self._build_fields(import_result.objects)
        self._registered_output_layers = []
        sink, dest_id = self.create_feature_sink(
            parameters,
            context,
            self.OUTPUT,
            fields,
            QgsWkbTypes.PolygonZ,
            self._output_crs(parameters, context, import_result, feedback),
            default_layer_name=self.DEFAULT_OUTPUT_NAME,
            error_message='Ausgabe-Layer konnte nicht erstellt werden.',
            feedback=feedback,
            configure_layer=self._configure_loaded_layer,
        )

        if swap_xy:
            feedback.pushInfo('IFC-Import: X/Y-Koordinaten werden für den Ausgabe-Layer vertauscht.')

        total = max(len(import_result.objects), 1)
        for current, imported_object in enumerate(import_result.objects, start=1):
            if feedback.isCanceled():
                raise QgsProcessingException(self.tr('Verarbeitung abgebrochen.'))
            sink.addFeature(self._object_to_feature(imported_object, fields, swap_xy=swap_xy))
            progress = 70 + int(current * 30 / total)
            feedback.setProgress(progress)

        if import_result.skipped_products > 0:
            feedback.pushInfo(
                f'{import_result.skipped_products} IFC-Element(e) wurden übersprungen, '
                'weil keine belastbare 3D-Ausdehnung bestimmt werden konnte.'
            )
        for warning in import_result.warnings:
            feedback.pushWarning(warning)

        feedback.pushInfo(
            f'{len(import_result.objects)} IFC-Objekt(e) aus {import_result.total_products} Produkt(en) importiert.'
        )
        return {self.OUTPUT: dest_id}

    def _build_fields(self, imported_objects) -> QgsFields:
        fields = QgsFields()
        field_types = {name: variant_type for name, variant_type in self.BASE_FIELD_TYPES}

        for imported_object in imported_objects:
            for field_name, value in imported_object.attributes.items():
                if field_name in field_types:
                    field_types[field_name] = self._merge_variant_types(field_types[field_name], self._variant_for_value(value))
                    continue
                field_types[field_name] = self._variant_for_value(value)

        for field_name, variant_type in self.BASE_FIELD_TYPES:
            fields.append(QgsField(field_name, field_types[field_name]))

        dynamic_fields = [
            field_name
            for field_name in field_types
            if field_name not in {name for name, _variant_type in self.BASE_FIELD_TYPES}
        ]
        for field_name in sorted(dynamic_fields):
            fields.append(QgsField(field_name, field_types[field_name]))
        return fields

    def _object_to_feature(self, imported_object, fields, *, swap_xy: bool = False):
        bbox = self._effective_bbox(imported_object.bbox, swap_xy=swap_xy)
        wkt = (
            f'PolygonZ (('
            f'{bbox.min_x} {bbox.min_y} {bbox.min_z}, '
            f'{bbox.max_x} {bbox.min_y} {bbox.min_z}, '
            f'{bbox.max_x} {bbox.max_y} {bbox.min_z}, '
            f'{bbox.min_x} {bbox.max_y} {bbox.min_z}, '
            f'{bbox.min_x} {bbox.min_y} {bbox.min_z}'
            f'))'
        )

        feature = QgsFeature(fields)
        feature.setGeometry(QgsGeometry.fromWkt(wkt))
        feature.setAttribute('id', int(imported_object.object_id))
        feature.setAttribute('category', 'IFC')
        feature.setAttribute('type', imported_object.display_type)
        feature.setAttribute('height', float(bbox.height))
        feature.setAttribute('min_z', float(bbox.min_z))
        feature.setAttribute('max_z', float(bbox.max_z))
        feature.setAttribute('diameter', float(bbox.diameter))
        feature.setAttribute('ifc_guid', imported_object.attributes.get('ifc_guid'))
        feature.setAttribute('ifc_class', imported_object.attributes.get('ifc_class'))
        feature.setAttribute('ifc_name', imported_object.attributes.get('ifc_name'))
        feature.setAttribute('ifc_type_name', imported_object.attributes.get('ifc_type_name'))
        feature.setAttribute('ifc_object_type', imported_object.attributes.get('ifc_object_type'))
        feature.setAttribute('ifc_predefined_type', imported_object.attributes.get('ifc_predefined_type'))
        feature.setAttribute('ifc_tag', imported_object.attributes.get('ifc_tag'))

        for field_name, value in imported_object.attributes.items():
            if fields.lookupField(field_name) >= 0:
                feature.setAttribute(field_name, value)

        return feature

    @staticmethod
    def _effective_bbox(bbox, *, swap_xy: bool = False):
        if not swap_xy:
            return bbox

        return type(bbox)(
            min_x=float(bbox.min_y),
            min_y=float(bbox.min_x),
            min_z=float(bbox.min_z),
            max_x=float(bbox.max_y),
            max_y=float(bbox.max_x),
            max_z=float(bbox.max_z),
        )

    @staticmethod
    def _merge_variant_types(current_type, new_type):
        priority = {
            getattr(QVariant, 'Bool', QVariant.String): 0,
            QVariant.Int: 1,
            getattr(QVariant, 'LongLong', QVariant.Int): 1,
            QVariant.Double: 2,
            QVariant.String: 3,
        }
        current_priority = priority.get(current_type, 3)
        new_priority = priority.get(new_type, 3)
        return current_type if current_priority >= new_priority else new_type

    @staticmethod
    def _variant_for_value(value):
        if isinstance(value, bool):
            return getattr(QVariant, 'Bool', QVariant.String)
        if isinstance(value, int) and not isinstance(value, bool):
            return getattr(QVariant, 'LongLong', QVariant.Int)
        if isinstance(value, float):
            return QVariant.Double
        return QVariant.String

    @staticmethod
    def _configure_loaded_layer(layer) -> None:
        layer.setCustomProperty('detection_type', 'ifc')
        layer.setCustomProperty('object_shape', 'box')

    def _output_crs(self, parameters, context, import_result, feedback):
        crs = None
        parameter_as_crs = getattr(self, 'parameterAsCrs', None)
        if callable(parameter_as_crs):
            try:
                candidate = parameter_as_crs(parameters, self.INPUT_CRS, context)
            except Exception:
                candidate = None
            if self._is_valid_crs(candidate):
                crs = candidate
                crs_label = self._crs_label(candidate)
                if crs_label:
                    feedback.pushInfo(f'Verwende explizit gesetztes IFC-Koordinatensystem: {crs_label}')

        project = context.project() or QgsProject.instance()
        if crs is None and project is not None and hasattr(project, 'crs'):
            try:
                candidate = project.crs()
            except Exception:
                candidate = None
            if self._is_valid_crs(candidate):
                crs = candidate

        georeferencing = getattr(import_result, 'georeferencing', None) or {}
        self._report_georeferencing(feedback, georeferencing, crs)
        return crs or QgsCoordinateReferenceSystem()

    @staticmethod
    def _is_valid_crs(crs) -> bool:
        if crs is None:
            return False
        is_valid = getattr(crs, 'isValid', None)
        if callable(is_valid):
            try:
                return bool(is_valid())
            except Exception:
                return False
        authid = getattr(crs, 'authid', None)
        if callable(authid):
            try:
                return bool(authid())
            except Exception:
                return False
        return True

    @staticmethod
    def _crs_label(crs) -> str:
        authid = getattr(crs, 'authid', None)
        if callable(authid):
            try:
                value = authid()
            except Exception:
                value = ''
            if value:
                return value
        description = getattr(crs, 'description', None)
        if callable(description):
            try:
                value = description()
            except Exception:
                value = ''
            if value:
                return value
        return ''

    def _report_georeferencing(self, feedback, georeferencing, crs) -> None:
        if not georeferencing:
            feedback.pushWarning(
                'IFC-Georeferenzierung konnte nicht ausgelesen werden. '
                'Prüfe das Ziel-CRS des importierten Layers manuell.'
            )
            return

        schema = georeferencing.get('schema')
        projected_name = georeferencing.get('projected_crs_name')
        has_map_conversion = bool(georeferencing.get('has_map_conversion'))
        site_origin = georeferencing.get('site_local_origin')
        ref_lat = georeferencing.get('site_ref_latitude')
        ref_lon = georeferencing.get('site_ref_longitude')

        hints = []
        if schema:
            hints.append(f'Schema {schema}')
        if projected_name:
            hints.append(f'ProjectedCRS "{projected_name}"')
        if has_map_conversion:
            hints.append('IfcMapConversion vorhanden')
        if site_origin is not None:
            hints.append(f'Site-Ursprung ({site_origin[0]:.3f}, {site_origin[1]:.3f}, {site_origin[2]:.3f})')
        if ref_lat is not None and ref_lon is not None:
            hints.append(f'Site-Referenz {ref_lat:.6f}, {ref_lon:.6f}')
        if hints:
            feedback.pushInfo('IFC-Georeferenzierung: ' + '; '.join(hints))

        if projected_name or has_map_conversion:
            return

        crs_label = self._crs_label(crs)
        if crs_label:
            feedback.pushWarning(
                'Die IFC enthält kein eindeutig zuordenbares projiziertes CRS '
                '(kein IfcProjectedCRS/IfcMapConversion). '
                f'Der Layer wird deshalb mit {crs_label} angelegt.'
            )
        else:
            feedback.pushWarning(
                'Die IFC enthält kein eindeutig zuordenbares projiziertes CRS '
                '(kein IfcProjectedCRS/IfcMapConversion). '
                'Lege das richtige CRS für den Layer nach dem Import manuell fest.'
            )
