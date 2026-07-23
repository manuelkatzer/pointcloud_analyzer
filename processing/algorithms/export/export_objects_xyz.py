# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsProcessingException,
    QgsProcessingParameterFolderDestination,
)

from ....export.naming import EXPORT_KIND_POINT_SUBSET
from ....export.xyz import build_xyz_file_path, subset_points_and_rgb, write_xyz_points
from ...framework import groups
from ...framework.export_algorithm import BasePointCloudObjectExportAlgorithm
from ...framework.feature_source import require_non_empty_features


class ExportObjectsToXyzAlgorithm(BasePointCloudObjectExportAlgorithm):
    ALGORITHM_ID = 'exportobjectstoxyz'
    DISPLAY_NAME = 'Objekte als XYZ-Punktwolken exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_DATA
    SHORT_HELP = (
        'Exportiert für jedes Objekt die Punkte innerhalb seiner Bounding Box '
        'als eigene XYZ-Datei.'
    )

    INPUT = 'INPUT'
    POINT_CLOUD = 'POINT_CLOUD'
    OUTPUT = 'OUTPUT'

    def initAlgorithm(self, config=None):
        self.add_object_and_pointcloud_parameters()
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT,
                self.tr('Ausgabeordner'),
            )
        )
        self.add_index_output_parameter()

    def processAlgorithm(self, parameters, context, feedback):
        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        os.makedirs(output_folder, exist_ok=True)

        object_layer, pointcloud_layer = self.resolve_input_layers(
            parameters,
            context,
            self.INPUT,
            'Objekt-Layer',
        )
        index_fields, index_sink, index_dest_id = self.create_index_sink(
            parameters,
            context,
            object_layer.crs(),
            feedback=feedback,
        )

        features = require_non_empty_features(self, object_layer, 'Objekte zum Exportieren')
        items = self.build_export_items(features)
        pointcloud_name = os.path.basename(pointcloud_layer.source()) or pointcloud_layer.name() or 'pointcloud'

        def export_chunk(chunk, _pointcloud_data, point_index):
            chunk_count = 0
            chunk_paths = []
            for item in chunk.items:
                subset_xyz, _, _ = subset_points_and_rgb(point_index, item.export_object)
                if len(subset_xyz) == 0:
                    continue

                file_path = build_xyz_file_path(output_folder, item.export_object, pointcloud_name)
                write_xyz_points(file_path, subset_xyz)
                chunk_count += 1
                chunk_paths.append((item.feature_id, file_path, item.object_key))
            return chunk_count, chunk_paths

        chunk_results = self.execute_pointcloud_chunks(
            pointcloud_layer,
            items,
            feedback,
            include_rgb=False,
            worker=export_chunk,
        )
        exported_count = 0
        for chunk_count, chunk_paths in chunk_results:
            exported_count += chunk_count
            for feature_id, file_path, object_key in chunk_paths:
                self.write_index_entry(
                    index_sink,
                    index_fields,
                    object_layer.name(),
                    feature_id,
                    file_path,
                    object_key=object_key,
                    export_kind=EXPORT_KIND_POINT_SUBSET,
                )
        feedback.setProgress(100)

        if exported_count == 0:
            raise QgsProcessingException(self.tr('Keine Punkte in den Objekt-Boxen gefunden.'))

        feedback.pushInfo(f'{exported_count} XYZ-Datei(en) geschrieben.')
        return {self.OUTPUT: output_folder, self.INDEX_OUTPUT: index_dest_id}
