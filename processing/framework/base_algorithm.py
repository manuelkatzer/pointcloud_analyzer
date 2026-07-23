# -*- coding: utf-8 -*-
"""Common base class for all processing algorithms of the plugin.

Provides shared metadata boilerplate plus helpers for output sinks,
temporary layers, and output layer naming/post-processing.
"""
import os
import tempfile

from qgis.PyQt.QtCore import QCoreApplication
from qgis.core import (
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingContext,
    QgsProcessingException,
    QgsFields,
    QgsProject,
    QgsVectorLayer,
    QgsVectorFileWriter,
    QgsWkbTypes,
)


class BaseProcessingAlgorithm(QgsProcessingAlgorithm):
    """Shared metadata boilerplate for processing algorithms."""

    ALGORITHM_ID = ''
    DISPLAY_NAME = ''
    GROUP_ID = ''
    GROUP_NAME = ''
    SHORT_HELP = ''

    def tr(self, string):
        return QCoreApplication.translate('Processing', string)

    def createInstance(self):
        return type(self)()

    def name(self):
        return self.ALGORITHM_ID

    def displayName(self):
        return self.tr(self.DISPLAY_NAME)

    def group(self):
        return self.tr(self.GROUP_NAME)

    def groupId(self):
        return self.GROUP_ID

    def shortHelpString(self):
        return self.tr(self.SHORT_HELP)

    def postProcessAlgorithm(self, context, feedback):
        """Apply registered output layer renames/configuration after the run."""
        self.postprocess_registered_output_layers(context)
        return {}

    @staticmethod
    def uses_temporary_output(parameters, output_name):
        """Return True if the output parameter resolves to a temporary layer.

        Handles plain string values as well as destination wrappers exposing
        ``sink`` or ``staticValue``; returns False for missing parameters.
        """
        value = parameters.get(output_name)
        if value == QgsProcessing.TEMPORARY_OUTPUT:
            return True

        sink = getattr(value, 'sink', None)
        if sink == QgsProcessing.TEMPORARY_OUTPUT:
            return True

        if hasattr(sink, 'staticValue'):
            try:
                if sink.staticValue() == QgsProcessing.TEMPORARY_OUTPUT:
                    return True
            except Exception:
                pass

        return False

    @staticmethod
    def suppress_temporary_child_output_loading(parameters, context, feedback, output_name, layer_id):
        """Keep a temporary child-algorithm output from auto-loading into the project.

        Only acts when the output is temporary and the algorithm runs as a child
        step (detected via QgsProcessingMultiStepFeedback); otherwise it is a
        silent no-op. Tries several context APIs to stay compatible across QGIS
        versions and test doubles.
        """
        if not layer_id:
            return

        if not BaseProcessingAlgorithm.uses_temporary_output(parameters, output_name):
            return

        if feedback.__class__.__name__ != 'QgsProcessingMultiStepFeedback':
            return

        if hasattr(context, 'removeLayerToLoadOnCompletion'):
            try:
                context.removeLayerToLoadOnCompletion(layer_id)
                return
            except Exception:
                pass

        if hasattr(context, 'layersToLoadOnCompletion'):
            try:
                layers_to_load = context.layersToLoadOnCompletion()
                if hasattr(layers_to_load, 'pop'):
                    layers_to_load.pop(layer_id, None)
                    return
            except Exception:
                pass

        layers_to_load = getattr(context, 'layers_to_load', None)
        if hasattr(layers_to_load, 'pop'):
            layers_to_load.pop(layer_id, None)

    @classmethod
    def require_temporary_output(cls, parameters, output_name, when_enabled: bool, message: str):
        """Raise QgsProcessingException(message) if when_enabled is True but the output is not temporary."""
        if when_enabled and not cls.uses_temporary_output(parameters, output_name):
            raise QgsProcessingException(message)

    @staticmethod
    def create_temporary_vector_layer(context, layer_name, output_name, fields, geometry_type, crs):
        """Create a GeoPackage-backed scratch layer and register it for loading.

        The layer is added directly to the context's project when available,
        otherwise to the temporary layer store with load-on-completion details.
        Raises QgsProcessingException when the layer cannot be written or loaded.
        """
        field_list = BaseProcessingAlgorithm._field_list(fields)
        writer_fields = BaseProcessingAlgorithm._writer_fields(fields, field_list)
        layer_path = BaseProcessingAlgorithm._create_temp_vector_path(layer_name)
        writer = QgsVectorFileWriter(
            layer_path,
            'UTF-8',
            writer_fields,
            geometry_type,
            crs,
            'GPKG',
        )
        error_code = getattr(writer, 'hasError', lambda: None)()
        no_error = getattr(QgsVectorFileWriter, 'NoError', 0)
        if error_code not in (None, no_error):
            error_message_getter = getattr(writer, 'errorMessage', None)
            error_message = error_message_getter() if callable(error_message_getter) else ''
            del writer
            raise QgsProcessingException(
                f'Temporaerer Layer konnte nicht erstellt werden: {layer_name}'
                + (f' ({error_message})' if error_message else '')
            )
        del writer

        layer = QgsVectorLayer(layer_path, layer_name, 'ogr')
        if layer is None or not layer.isValid():
            raise QgsProcessingException(f'Temporaerer Layer konnte nicht geladen werden: {layer_name}')
        if hasattr(layer, 'updateFields'):
            try:
                layer.updateFields()
            except Exception:
                pass

        project = context.project()
        if project is not None and hasattr(project, 'addMapLayer'):
            project.addMapLayer(layer)
        else:
            context.temporaryLayerStore().addMapLayer(layer)
            context.addLayerToLoadOnCompletion(
                layer.id(),
                QgsProcessingContext.LayerDetails(
                    layer_name,
                    project,
                    output_name,
                ),
            )
        return layer

    @staticmethod
    def finalize_temporary_output_layer(layer):
        """Reload a layer and refresh its extents after features were written. Safe no-op for None."""
        if layer is None:
            return

        if hasattr(layer, 'reload'):
            try:
                layer.reload()
            except Exception:
                pass

        if hasattr(layer, 'updateExtents'):
            try:
                layer.updateExtents()
            except Exception:
                pass

    @staticmethod
    def make_unique_layer_name(project, base_name: str) -> str:
        """Return base_name, suffixed with ' [n]' if needed, so it is unique in the project.

        Returns base_name unchanged when project is None.
        """
        if project is None:
            return base_name

        existing_names = {layer.name() for layer in project.mapLayers().values()}
        if base_name not in existing_names:
            return base_name

        suffix = 1
        while f'{base_name} [{suffix}]' in existing_names:
            suffix += 1
        return f'{base_name} [{suffix}]'

    @staticmethod
    def make_input_layer_output_name(project, base_name: str, input_layer_name: str) -> str:
        """Build a unique output name of the form '<base> - <input layer>'.

        Falls back to the plain base name when the input layer name is empty.
        """
        suffix = input_layer_name.strip() if input_layer_name else ''
        if not suffix:
            return BaseProcessingAlgorithm.make_unique_layer_name(project, base_name)
        return BaseProcessingAlgorithm.make_unique_layer_name(project, f'{base_name} - {suffix}')

    @staticmethod
    def set_layer_load_name(context, layer_id: str, layer_name: str) -> None:
        """Set the display name used when the layer is loaded on completion. No-op if the layer is not scheduled for loading."""
        if not layer_id:
            return

        if not context.willLoadLayerOnCompletion(layer_id):
            return

        details = context.layerToLoadOnCompletionDetails(layer_id)
        details.name = layer_name

    @staticmethod
    def get_layer_load_name(context, layer_id: str) -> str | None:
        """Return the display name the layer will get on load completion, or None if it is not scheduled."""
        if not layer_id:
            return None

        if not context.willLoadLayerOnCompletion(layer_id):
            return None

        details = context.layerToLoadOnCompletionDetails(layer_id)
        return getattr(details, 'name', None)

    def resolve_output_layer_name(
        self,
        parameters,
        context,
        output_name: str,
        dest_id: str | None,
        *,
        default_layer_name: str | None = None,
        input_layer_name: str | None = None,
    ) -> str | None:
        """Determine the final display name for a temporary output layer.

        Prefers an explicit name from the destination parameter, then a
        meaningful name already registered in the context, then a generated
        default based on default_layer_name/input_layer_name. Returns None for
        non-temporary outputs or when no candidate name is found.
        """
        if not self.uses_temporary_output(parameters, output_name):
            return None

        default_name = None
        if default_layer_name:
            if input_layer_name:
                default_name = self.make_input_layer_output_name(
                    context.project(),
                    default_layer_name,
                    input_layer_name,
                )
            else:
                default_name = self.make_unique_layer_name(
                    context.project(),
                    default_layer_name,
                )

        parameter_name = self._extract_parameter_output_layer_name(parameters.get(output_name))
        if self._is_meaningful_output_layer_name(
            parameter_name,
            placeholders=(QgsProcessing.TEMPORARY_OUTPUT, output_name),
        ):
            return parameter_name

        existing_name = self.get_layer_load_name(context, dest_id)
        if self._is_meaningful_output_layer_name(
            existing_name,
            placeholders=(QgsProcessing.TEMPORARY_OUTPUT, output_name, default_layer_name, default_name),
        ):
            return existing_name

        return default_name

    def create_feature_sink(
        self,
        parameters,
        context,
        output_name: str,
        fields,
        geometry_type,
        crs,
        *,
        default_layer_name: str | None = None,
        input_layer_name: str | None = None,
        error_message: str = 'Ausgabe-Sink konnte nicht erstellt werden.',
        feedback=None,
        suppress_child_loading: bool = False,
        configure_layer=None,
    ):
        """Create an output feature sink with naming and post-processing wired up.

        Resolves a display name for temporary outputs, optionally suppresses
        auto-loading of temporary child outputs, and registers the layer for
        renaming/configuration in postProcessAlgorithm. Returns (sink, dest_id);
        raises QgsProcessingException with error_message when the sink cannot
        be created.
        """
        sink, dest_id = self.parameterAsSink(
            parameters,
            output_name,
            context,
            fields,
            geometry_type,
            crs,
        )
        if sink is None:
            raise QgsProcessingException(self.tr(error_message))

        layer_name = self.resolve_output_layer_name(
            parameters,
            context,
            output_name,
            dest_id,
            default_layer_name=default_layer_name,
            input_layer_name=input_layer_name,
        )
        if layer_name:
            self.set_layer_load_name(context, dest_id, layer_name)

        if feedback is not None and (suppress_child_loading or self.uses_temporary_output(parameters, output_name)):
            self.suppress_temporary_child_output_loading(parameters, context, feedback, output_name, dest_id)

        self.register_output_layer_postprocessor(
            dest_id,
            layer_name=layer_name,
            configure_layer=configure_layer,
        )
        return sink, dest_id

    def register_output_layer_postprocessor(self, dest_id: str | None, layer_name: str | None = None, configure_layer=None) -> None:
        """Remember an output layer so postProcessAlgorithm can rename and configure it. No-op for empty dest_id."""
        if not dest_id:
            return
        registrations = getattr(self, '_registered_output_layers', None)
        if registrations is None:
            registrations = []
            self._registered_output_layers = registrations
        registrations.append(
            {
                'dest_id': dest_id,
                'layer_name': layer_name,
                'configure_layer': configure_layer,
            }
        )

    def postprocess_registered_output_layers(self, context) -> None:
        """Rename and configure all output layers recorded via register_output_layer_postprocessor.

        Layers that cannot be resolved from the context or project are skipped.
        """
        registrations = getattr(self, '_registered_output_layers', None) or []
        for registration in registrations:
            dest_id = registration.get('dest_id')
            if not dest_id:
                continue

            layer = self.resolve_layer(context, dest_id)
            if layer is None:
                continue

            layer_name = registration.get('layer_name')
            if layer_name:
                try:
                    layer.setName(layer_name)
                except Exception:
                    pass

            configure_layer = registration.get('configure_layer')
            if callable(configure_layer):
                configure_layer(layer)

    @staticmethod
    def clone_fields(fields):
        """Return a new QgsFields object containing copies of the given fields."""
        field_list = BaseProcessingAlgorithm._field_list(fields)
        writer_fields = QgsFields()
        for field in field_list:
            writer_fields.append(field)
        return writer_fields

    @staticmethod
    def pointcloud_input_type():
        """Return the parameter type for point cloud layers, with a fallback for QGIS builds without TypePointCloud."""
        return getattr(
            QgsProcessing,
            'TypePointCloud',
            getattr(QgsProcessing, 'TypeMapLayer', 0),
        )

    @staticmethod
    def resolve_layer(context, layer_id: str):
        """Look up a layer by id in the context's temporary store, then in the current project."""
        layer = context.temporaryLayerStore().mapLayer(layer_id)
        if layer is None:
            layer = QgsProject.instance().mapLayer(layer_id)
        return layer

    @staticmethod
    def layer_fields(layer, fallback_fields=None):
        """Return layer.fields() if available, otherwise fallback_fields."""
        if layer is not None and hasattr(layer, 'fields'):
            try:
                return layer.fields()
            except Exception:
                pass
        return fallback_fields

    @staticmethod
    def _field_list(fields):
        """Normalize various field containers (QgsFields, list, test doubles) into a plain list of fields."""
        if fields is None:
            return []
        if isinstance(fields, list):
            return list(fields)
        if hasattr(fields, 'count') and hasattr(fields, 'at'):
            return [fields.at(index) for index in range(fields.count())]
        if hasattr(fields, 'field'):
            try:
                return [fields.field(index) for index in range(len(fields))]
            except Exception:
                pass
            if hasattr(fields, '_fields'):
                return [fields.field(index) for index in range(len(fields._fields))]
        return list(fields)

    @staticmethod
    def _memory_geometry_name(geometry_type) -> str:
        """Return a WKB geometry type name usable in memory-layer URIs, falling back to str(geometry_type)."""
        if hasattr(QgsWkbTypes, 'displayString'):
            try:
                name = QgsWkbTypes.displayString(geometry_type)
                if name:
                    return name
            except Exception:
                pass

        geometry_names = {
            getattr(QgsWkbTypes, 'Polygon', None): 'Polygon',
            getattr(QgsWkbTypes, 'PolygonZ', None): 'PolygonZ',
            getattr(QgsWkbTypes, 'MultiPolygon', None): 'MultiPolygon',
            getattr(QgsWkbTypes, 'MultiPolygonZ', None): 'MultiPolygonZ',
            getattr(QgsWkbTypes, 'LineString', None): 'LineString',
            getattr(QgsWkbTypes, 'LineStringZ', None): 'LineStringZ',
            getattr(QgsWkbTypes, 'MultiLineString', None): 'MultiLineString',
            getattr(QgsWkbTypes, 'MultiLineStringZ', None): 'MultiLineStringZ',
        }
        geometry_name = geometry_names.get(geometry_type)
        if geometry_name:
            return geometry_name
        return str(geometry_type)

    @staticmethod
    def _writer_fields(fields, field_list):
        """Return a QgsFields-compatible container suitable for QgsVectorFileWriter."""
        if isinstance(fields, QgsFields):
            return fields

        if hasattr(fields, 'count') and hasattr(fields, 'at'):
            return fields

        writer_fields = QgsFields()
        for field in field_list:
            writer_fields.append(field)
        return writer_fields

    @staticmethod
    def _create_temp_vector_path(layer_name: str) -> str:
        """Reserve a unique temporary .gpkg path; the file itself is removed so the writer can create it."""
        safe_name = ''.join(char if char.isalnum() or char in ('-', '_') else '_' for char in (layer_name or 'layer'))
        fd, path = tempfile.mkstemp(prefix=f'pointcloud_analyzer_{safe_name}_', suffix='.gpkg')
        os.close(fd)
        try:
            os.remove(path)
        except OSError:
            pass
        return path

    @staticmethod
    def _is_meaningful_output_layer_name(name, placeholders=()) -> bool:
        """Return True if name is a non-empty string that does not equal any placeholder value."""
        if name is None:
            return False
        text = str(name).strip()
        if not text:
            return False
        for placeholder in placeholders:
            if placeholder is None:
                continue
            if text == str(placeholder).strip():
                return False
        return True

    @classmethod
    def _extract_parameter_output_layer_name(cls, value) -> str | None:
        """Extract a user-specified layer name from a destination parameter value.

        Follows ``sink``/``staticValue`` wrappers breadth-first (cycle-safe) and
        returns the first non-empty name found, or None.
        """
        if value is None:
            return None

        candidates = [value]
        seen = set()

        while candidates:
            candidate = candidates.pop(0)
            candidate_id = id(candidate)
            if candidate_id in seen:
                continue
            seen.add(candidate_id)

            if isinstance(candidate, str):
                text = candidate.strip()
                if text:
                    return text
                continue

            for attr_name in ('destinationName', 'destination_name', 'layerName', 'layer_name'):
                attr_value = getattr(candidate, attr_name, None)
                if callable(attr_value):
                    try:
                        attr_value = attr_value()
                    except Exception:
                        continue
                if isinstance(attr_value, str) and attr_value.strip():
                    return attr_value.strip()

            sink = getattr(candidate, 'sink', None)
            if sink is not None:
                candidates.append(sink)

            static_value = getattr(candidate, 'staticValue', None)
            if callable(static_value):
                try:
                    candidates.append(static_value())
                except Exception:
                    pass

        return None
