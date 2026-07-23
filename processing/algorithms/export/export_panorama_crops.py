# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterVectorLayer,
)

from ....export.naming import EXPORT_KIND_PANORAMA_CROP, build_object_key
from ....export.panorama import PanoramaExportContext, build_panorama_crop_groups, export_panorama_crop
from ...framework import groups
from ...framework.export_algorithm import BaseObjectExportAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class ExportPanoramaCropsAlgorithm(BaseObjectExportAlgorithm):
    ALGORITHM_ID = 'exportpanoramacrops'
    DISPLAY_NAME = 'Panorama-Crops exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Exportiert pro Objekt einen rectilinearen Crop aus dem nächsten Panoramabild '
        'und erzeugt optional einen verkettbaren Export-Index.'
    )

    INPUT = 'INPUT'
    PANORAMA_FOLDER = 'PANORAMA_FOLDER'
    OUTPUT = 'OUTPUT'
    OUTPUT_SIZE = 'OUTPUT_SIZE'
    PADDING = 'PADDING'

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
                self.PANORAMA_FOLDER,
                self.tr('Panorama-Ordner'),
                behavior=QgsProcessingParameterFile.Folder,
            )
        )
        self.addParameter(
            QgsProcessingParameterFolderDestination(
                self.OUTPUT,
                self.tr('Ausgabeordner'),
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.OUTPUT_SIZE,
                self.tr('Crop-Größe (Pixel)'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=640,
                minValue=64,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PADDING,
                self.tr('Padding-Faktor'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.15,
                minValue=0.0,
            )
        )
        self.add_index_output_parameter()

    def processAlgorithm(self, parameters, context, feedback):
        object_layer = require_vector_layer(self, parameters, context, self.INPUT, 'Objekt-Layer')

        panorama_folder = self.parameterAsString(parameters, self.PANORAMA_FOLDER, context)
        if not panorama_folder or not os.path.isdir(panorama_folder):
            raise QgsProcessingException(self.tr('Der Panorama-Ordner ist ungültig.'))

        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        os.makedirs(output_folder, exist_ok=True)

        output_size = self.parameterAsInt(parameters, self.OUTPUT_SIZE, context)
        padding = self.parameterAsDouble(parameters, self.PADDING, context)

        try:
            panorama_context = PanoramaExportContext(panorama_folder)
        except (FileNotFoundError, ValueError) as exc:
            raise QgsProcessingException(str(exc)) from exc

        features = require_non_empty_features(self, object_layer, 'Objekte zum Exportieren')
        items = self.build_export_items(features)
        total_items = len(items)
        total_progress_units = max(total_items * 2, 1)
        progress_units = 0
        exported_count = 0
        index_fields, index_sink, index_dest_id = self.create_index_sink(
            parameters,
            context,
            object_layer.crs(),
            feedback=feedback,
        )

        feedback.pushInfo(f'Ordne {total_items} Objekt(e) Panorama-Bildern zu...')
        item_pairs = []
        for item in items:
            if feedback.isCanceled():
                break
            item_pairs.append((item.feature_id, item.export_object))
            progress_units += 1
            self.update_progress(progress_units, total_progress_units, feedback)

        panorama_groups = build_panorama_crop_groups(item_pairs, panorama_context)

        if feedback.isCanceled():
            feedback.pushInfo(self.tr('Panorama-Crop-Export wurde abgebrochen.'))
            return {self.OUTPUT: output_folder, self.INDEX_OUTPUT: index_dest_id}

        feedback.pushInfo('Exportiere gruppiert nach Panorama-Bild...')
        feedback.pushInfo(
            f"Layer '{object_layer.name()}': {total_items} Objekt(e), {len(panorama_groups)} Panorama-Gruppe(n)."
        )

        for panorama_reference, assignments in panorama_groups:
            if feedback.isCanceled():
                break

            panorama = panorama_context.load_panorama(panorama_reference.file_name)
            if panorama is None:
                feedback.pushWarning(
                    self.tr(
                        f"Panorama '{panorama_reference.file_name}' konnte nicht geladen werden; "
                        f'{len(assignments)} Objekt(e) werden übersprungen.'
                    )
                )
                progress_units += len(assignments)
                self.update_progress(progress_units, total_progress_units, feedback)
                continue

            feedback.pushInfo(
                f"Panorama '{panorama_reference.file_name}': {len(assignments)} Objekt(e)."
            )
            for assignment in assignments:
                if feedback.isCanceled():
                    break

                file_name = export_panorama_crop(
                    assignment.export_object,
                    panorama_folder,
                    output_folder,
                    output_size=output_size,
                    padding_factor=padding,
                    export_context=panorama_context,
                    panorama_reference=panorama_reference,
                    loaded_panorama=panorama,
                )
                progress_units += 1
                self.update_progress(progress_units, total_progress_units, feedback)

                if file_name is None:
                    continue

                exported_count += 1
                self.write_index_entry(
                    index_sink,
                    index_fields,
                    object_layer.name(),
                    assignment.item_key,
                    os.path.join(output_folder, file_name),
                    object_key=build_object_key(assignment.export_object),
                    export_kind=EXPORT_KIND_PANORAMA_CROP,
                )

        if feedback.isCanceled():
            feedback.pushInfo(self.tr('Panorama-Crop-Export wurde abgebrochen.'))
            return {self.OUTPUT: output_folder, self.INDEX_OUTPUT: index_dest_id}

        if exported_count == 0:
            raise QgsProcessingException(self.tr('Keine Panorama-Crops konnten exportiert werden.'))

        feedback.pushInfo(f'{exported_count} Panorama-Crop(s) geschrieben.')
        return {self.OUTPUT: output_folder, self.INDEX_OUTPUT: index_dest_id}
