# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsProcessingException,
    QgsProcessingParameterFolderDestination,
)

from ....export.io import write_manifest_json
from ....export.model import ExportSource, IMAGES_FOLDER_NAME, MANIFEST_FILE_NAME, SceneObjectManifest
from ....export.naming import EXPORT_KIND_TRAINING_2D_PROJECTION
from ...framework import groups
from ...framework.export_algorithm import BasePointCloudObjectExportAlgorithm
from ...framework.feature_source import require_non_empty_features
from ...framework.pointcloud_image_export import ImageExportProcessError, build_image_export_tasks, run_image_export_tasks


class ExportTrainingDatasetAlgorithm(BasePointCloudObjectExportAlgorithm):
    ALGORITHM_ID = 'exporttrainingdataset'
    DISPLAY_NAME = 'Trainings-Datenset exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Exportiert ein Trainings-Datenset mit manifest.json und einem images-Ordner '
        'mit zylindrisch projizierten Objektbildern.'
    )

    INPUT = 'INPUT'
    POINT_CLOUD = 'POINT_CLOUD'
    OUTPUT = 'OUTPUT'

    def initAlgorithm(self, config=None):
        self.add_object_and_pointcloud_parameters()
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT,
                self.tr('Zielordner'),
            )
        )
        self.add_index_output_parameter()

    def processAlgorithm(self, parameters, context, feedback):
        base_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        os.makedirs(base_folder, exist_ok=True)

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

        pointcloud_source_name = os.path.basename(pointcloud_layer.source())
        manifest = SceneObjectManifest(
            source=ExportSource(file=pointcloud_source_name),
            objects=[item.export_object for item in items],
        )

        dataset_name = os.path.splitext(pointcloud_source_name)[0] or 'training_export'
        export_folder = os.path.join(base_folder, dataset_name)
        images_folder = os.path.join(export_folder, IMAGES_FOLDER_NAME)
        os.makedirs(images_folder, exist_ok=True)
        feature_map = {item.feature_id: item.export_object for item in items}

        chunks = self.build_pointcloud_chunks(items)
        tasks = build_image_export_tasks(
            pointcloud_layer.source(),
            chunks,
            images_folder,
            training_mode=True,
            pointcloud_name=pointcloud_source_name or 'pointcloud',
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

        exported_count = 0
        for result in chunk_results:
            exported_count += result.count
            for feature_id, image_name in result.object_images.items():
                feature_map[feature_id].image = image_name
            for feature_id, file_path in result.attachment_paths.items():
                self.write_index_entry(
                    index_sink,
                    index_fields,
                    object_layer.name(),
                    feature_id,
                    file_path,
                    object_key=object_keys.get(feature_id),
                    export_kind=EXPORT_KIND_TRAINING_2D_PROJECTION,
                )

        manifest.objects = [obj for obj in manifest.objects if obj.image is not None]
        if manifest.objects:
            write_manifest_json(manifest, os.path.join(export_folder, MANIFEST_FILE_NAME))
        feedback.setProgress(100)

        if exported_count == 0:
            raise QgsProcessingException(self.tr('Keine Trainingsbilder konnten exportiert werden.'))

        feedback.pushInfo(f'{exported_count} Trainingsbild(er) geschrieben.')
        return {self.OUTPUT: export_folder, self.INDEX_OUTPUT: index_dest_id}
