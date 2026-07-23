# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterString,
)

from ....export.naming import EXPORT_KIND_2D_PROJECTION
from ...framework import groups
from ...framework.export_algorithm import BasePointCloudObjectExportAlgorithm
from ...framework.feature_source import pair_layers, require_non_empty_features, require_pointcloud_layers, require_vector_layers
from ...framework.pointcloud_image_export import ImageExportProcessError, build_image_export_tasks, run_image_export_tasks


class ExportObjectImagesAlgorithm(BasePointCloudObjectExportAlgorithm):
    ALGORITHM_ID = 'exportobjectimages'
    DISPLAY_NAME = '3D Objekte als 2D Projektionen exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Exportiert für jedes 3D-Objekt eine zylindrische 2D-Projektion als PNG-Bild '
        'und erzeugt optional einen verkettbaren Export-Index.'
    )

    INPUT = 'INPUT'
    POINT_CLOUD = 'POINT_CLOUD'
    OUTPUT = 'OUTPUT'
    PREFIX = 'PREFIX'

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.INPUT,
                self.tr('Objekt-Layer'),
                QgsProcessing.TypeVectorPolygon,
            )
        )
        self.addParameter(
            QgsProcessingParameterMultipleLayers(
                self.POINT_CLOUD,
                self.tr('Quell-Punktwolken'),
                self.pointcloud_input_type(),
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT,
                self.tr('Ausgabeordner'),
            )
        )
        self.addParameter(
            QgsProcessingParameterString(
                self.PREFIX,
                self.tr('Dateipräfix (optional)'),
                defaultValue='',
                optional=True,
            )
        )
        self.add_index_output_parameter()

    def processAlgorithm(self, parameters, context, feedback):
        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        prefix = (self.parameterAsString(parameters, self.PREFIX, context) or '').strip()
        os.makedirs(output_folder, exist_ok=True)

        object_layers = require_vector_layers(self, parameters, context, self.INPUT, 'Objekt-Layer')
        pointcloud_layers = require_pointcloud_layers(self, parameters, context, self.POINT_CLOUD, 'Quell-Punktwolke')
        layer_pairs = pair_layers(self, object_layers, pointcloud_layers, 'Objekt-Layer', 'Quell-Punktwolken')
        if len(object_layers) > 1 and len(pointcloud_layers) > 1 and len(object_layers) != len(pointcloud_layers):
            feedback.pushWarning(
                f'Ungleiche Anzahl Objekt-Layer ({len(object_layers)}) und Punktwolken ({len(pointcloud_layers)}): '
                f'exportiere {len(layer_pairs)} zugeordnete Layer-Paar(e), keine Kreuzkombinationen.'
            )

        index_crs = object_layers[0].crs() if object_layers else None
        index_fields, index_sink, index_dest_id = self.create_index_sink(
            parameters,
            context,
            index_crs,
            feedback=feedback,
        )

        total_exported = 0
        total_pairs = max(len(layer_pairs), 1)
        pair_rows = []
        feature_groups = []
        feature_groups_by_layer = {}
        for pair_index, (object_layer, pointcloud_layer) in enumerate(layer_pairs, start=1):
            layer_key = self._object_layer_key(object_layer)
            if layer_key not in feature_groups_by_layer:
                features = require_non_empty_features(self, object_layer, 'Objekte zum Exportieren')
                feature_groups_by_layer[layer_key] = features
                feature_groups.append((layer_key, object_layer.name(), features))
            pair_rows.append((pair_index, layer_key, object_layer, pointcloud_layer))
        merged_items = self.build_export_items_for_feature_groups(feature_groups)
        items_by_layer = {}
        for item in merged_items:
            items_by_layer.setdefault(item.source_key, []).append(item)

        for pair_index, layer_key, object_layer, pointcloud_layer in pair_rows:
            if feedback.isCanceled():
                break

            items = items_by_layer.get(layer_key, [])
            pointcloud_name = os.path.basename(pointcloud_layer.source()) or pointcloud_layer.name() or 'pointcloud'
            pair_output_folder = output_folder
            os.makedirs(pair_output_folder, exist_ok=True)
            feedback.pushInfo(
                f"Exportiere {len(items)} Objekt(e) aus Layer '{object_layer.name()}' mit Punktwolke '{pointcloud_name}'."
            )

            chunks = self.build_pointcloud_chunks(items)
            tasks = build_image_export_tasks(
                pointcloud_layer.source(),
                chunks,
                pair_output_folder,
                prefix=prefix,
                pointcloud_name=pointcloud_name,
            )
            object_keys = {item.feature_id: item.object_key for item in items}
            try:
                chunk_results = run_image_export_tasks(
                    tasks,
                    feedback,
                    max_workers=self.pointcloud_process_worker_count(),
                )
            except ImageExportProcessError as exc:
                raise QgsProcessingException(str(exc)) from exc

            pair_exported = 0
            for result in chunk_results:
                pair_exported += result.count
                total_exported += result.count
                for feature_id, file_path in result.attachment_paths.items():
                    self.write_index_entry(
                        index_sink,
                        index_fields,
                        object_layer.name(),
                        feature_id,
                        file_path,
                        object_key=object_keys.get(feature_id),
                        export_kind=EXPORT_KIND_2D_PROJECTION,
                    )

            feedback.pushInfo(
                f"{pair_exported} PNG-Datei(en) für Layer-Paar {pair_index}/{total_pairs} geschrieben."
            )

        feedback.setProgress(100)

        if total_exported == 0:
            raise QgsProcessingException(self.tr('Keine Bilder konnten exportiert werden.'))

        feedback.pushInfo(f'{total_exported} PNG-Datei(en) geschrieben.')
        return {self.OUTPUT: output_folder, self.INDEX_OUTPUT: index_dest_id}

    @staticmethod
    def _object_layer_key(layer):
        layer_id = getattr(layer, 'id', None)
        if callable(layer_id):
            try:
                value = layer_id()
            except Exception:
                value = None
            if value:
                return ('layer_id', str(value))
        return ('layer_object', id(layer))
