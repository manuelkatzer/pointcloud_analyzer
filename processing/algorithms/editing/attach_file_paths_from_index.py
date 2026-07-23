# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsFeature,
    QgsField,
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorLayer,
)

from ....export.attachments import configure_attachment_widget, normalize_attachment_path
from ...framework import groups
from ...framework.vector_transform_algorithm import BaseVectorTransformAlgorithm
from ...framework.feature_source import require_vector_layer


class AttachFilePathsFromIndexAlgorithm(BaseVectorTransformAlgorithm):
    ALGORITHM_ID = 'attachfilepathsfromindex'
    DISPLAY_NAME = 'Dateipfade aus Export-Index an Objektlayer anhängen'
    GROUP_ID, GROUP_NAME = groups.EDITING
    SHORT_HELP = (
        'Übernimmt Dateipfade aus einem Export-Index in einen neuen Objekt-Layer. '
        'Der Zielpfad kann absolut oder relativ zum QGIS-Projekt gespeichert werden.'
    )

    INPUT_LABEL = 'Objekt-Layer'
    OUTPUT_LABEL = 'Objekt-Layer mit Dateipfaden'
    DEFAULT_OUTPUT_NAME = 'Objektpfade angehängt'

    INDEX_INPUT = 'INDEX_INPUT'
    TARGET_FIELD = 'TARGET_FIELD'
    STORE_RELATIVE_PATHS = 'STORE_RELATIVE_PATHS'

    def build_parameters(self):
        self.addParameter(
            QgsProcessingParameterVectorLayer(
                self.INDEX_INPUT,
                self.tr('Export-Index'),
                self.index_input_types(),
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.TARGET_FIELD,
                self.tr('Zielfeld für Dateipfad'),
                defaultValue='attachment_path',
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.STORE_RELATIVE_PATHS,
                self.tr('Dateipfade relativ zum QGIS-Projekt speichern'),
                defaultValue=False,
            )
        )

    def prepare_transform(self, parameters, context, layer, feedback):
        index_layer = require_vector_layer(self, parameters, context, self.INDEX_INPUT, 'Export-Index')
        self._target_field = (self.parameterAsString(parameters, self.TARGET_FIELD, context) or '').strip()
        if not self._target_field:
            raise QgsProcessingException(self.tr('Zielfeld für Dateipfad ist leer.'))

        self._store_relative_paths = self.parameterAsBool(parameters, self.STORE_RELATIVE_PATHS, context)
        self._relative_root = self._resolve_project_relative_root(context) if self._store_relative_paths else ''
        self._path_by_feature_id = self._build_index_map(index_layer, layer, feedback)

    def output_fields(self, layer):
        fields = self.clone_fields(layer.fields())
        if fields.lookupField(self._target_field) < 0:
            fields.append(QgsField(self._target_field, self._string_variant()))
        return fields

    def transform_features(self, feature, layer, fields, context, feedback):
        out_feature = QgsFeature(fields)
        out_feature.setGeometry(feature.geometry())
        self._copy_attributes(feature, out_feature)

        file_path = self._path_by_feature_id.get(int(feature.id()))
        out_feature.setAttribute(self._target_field, file_path if file_path else None)
        return out_feature

    def after_transform(self, layer, created_count: int, feedback):
        attached = sum(1 for value in self._path_by_feature_id.values() if value)
        feedback.pushInfo(f'{attached} Dateipfad/Pfade vorbereitet.')
        feedback.pushInfo(f'{created_count} Objekt(e) in Ausgabe-Layer geschrieben.')

    def configure_output_layer(self, layer):
        field_idx = layer.fields().lookupField(self._target_field)
        if field_idx >= 0:
            configure_attachment_widget(
                layer,
                field_idx,
                default_root=self._relative_root,
                use_relative_storage=self._store_relative_paths,
            )

        try:
            from ....ui.detection_form import configure_detection_form
        except ImportError:
            return

        if all(layer.fields().lookupField(name) >= 0 for name in ('category', 'type', 'min_z', 'max_z', 'diameter')):
            configure_detection_form(layer)

    @staticmethod
    def _copy_attributes(source_feature, target_feature):
        fields = source_feature.fields()
        for index in range(fields.count()):
            field_name = fields.at(index).name()
            target_feature.setAttribute(field_name, source_feature[field_name])

    def _build_index_map(self, index_layer, input_layer, feedback):
        source_layer_idx = self._require_index_field(index_layer, 'source_layer')
        source_fid_idx = self._require_index_field(index_layer, 'source_fid')
        file_path_idx = self._require_index_field(index_layer, 'file_path')

        rows = []
        distinct_source_layers = set()
        for row in index_layer.getFeatures():
            source_layer = self._feature_string(row, source_layer_idx)
            file_path = self._feature_string(row, file_path_idx)
            if not file_path:
                continue
            try:
                source_fid = int(row[source_fid_idx])
            except Exception:
                continue
            rows.append((source_layer, source_fid, file_path))
            if source_layer:
                distinct_source_layers.add(source_layer)

        if not rows:
            raise QgsProcessingException(self.tr('Der Export-Index enthält keine gültigen Dateipfade.'))

        if len(distinct_source_layers) > 1:
            if input_layer.name() not in distinct_source_layers:
                raise QgsProcessingException(
                    self.tr('Der Export-Index enthält mehrere Quell-Layer und kann nicht eindeutig zugeordnet werden.')
                )
            rows = [row for row in rows if row[0] in ('', input_layer.name())]
        elif len(distinct_source_layers) == 1 and input_layer.name() not in distinct_source_layers:
            feedback.pushWarning(
                self.tr(
                    f"Export-Index verweist auf Layer '{next(iter(distinct_source_layers))}', "
                    f"verwende ihn dennoch für Eingabe-Layer '{input_layer.name()}'."
                )
            )

        path_by_feature_id = {}
        for _source_layer, source_fid, file_path in rows:
            normalized_path = normalize_attachment_path(file_path)
            if self._store_relative_paths:
                normalized_path = os.path.normpath(os.path.relpath(normalized_path, self._relative_root))
            path_by_feature_id[source_fid] = normalized_path
        return path_by_feature_id

    @staticmethod
    def _feature_string(feature, field_idx: int) -> str:
        try:
            value = feature[field_idx]
        except Exception:
            return ''
        if value is None:
            return ''
        return str(value).strip()

    def _require_index_field(self, layer, field_name: str) -> int:
        field_idx = layer.fields().lookupField(field_name)
        if field_idx < 0:
            raise QgsProcessingException(self.tr(f"Export-Index-Feld '{field_name}' fehlt."))
        return field_idx

    @staticmethod
    def _string_variant():
        from qgis.PyQt.QtCore import QVariant

        return QVariant.String

    @staticmethod
    def _resolve_project_relative_root(context) -> str:
        project = context.project() if context is not None and hasattr(context, 'project') else None
        file_name = ''
        if project is not None and hasattr(project, 'fileName'):
            try:
                file_name = project.fileName() or ''
            except Exception:
                file_name = ''
        if not file_name:
            raise QgsProcessingException('Relative Dateipfade erfordern ein gespeichertes QGIS-Projekt.')
        return os.path.normpath(os.path.abspath(os.path.dirname(file_name)))

    @staticmethod
    def index_input_types():
        return [
            getattr(
                QgsProcessing,
                'TypeVector',
                getattr(QgsProcessing, 'TypeVectorAnyGeometry', 0),
            )
        ]
