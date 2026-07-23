# -*- coding: utf-8 -*-
import json
import os

from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
)

from ....export.annotation_crops import (
    AnnotationCropOptions,
    build_annotation_object_groups,
    export_annotation_object_crops,
    write_annotation_crop_manifest,
)
from ....reconstruction.bbox3d import load_coco_document, read_reference_csv
from ...framework import groups
from ...framework.base_algorithm import BaseProcessingAlgorithm


class ExportAnnotationObjectCropsAlgorithm(BaseProcessingAlgorithm):
    ALGORITHM_ID = 'exportannotationobjectcrops'
    DISPLAY_NAME = 'Annotation-Crops nach Objektgruppen exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Liest COCO-Panorama-Annotationen, gruppiert zusammengehörige Bounding-Boxes '
        'über mehrere Panoramen zu Objektgruppen und exportiert direkt die originalen '
        '2D-Annotationsausschnitte. Es wird kein QGIS-Layer erzeugt oder bearbeitet.'
    )

    COCO_JSON = 'COCO_JSON'
    PANORAMA_FOLDER = 'PANORAMA_FOLDER'
    OUTPUT = 'OUTPUT'
    MIN_OBSERVATIONS = 'MIN_OBSERVATIONS'
    INCLUDE_SINGLETONS = 'INCLUDE_SINGLETONS'
    PADDING = 'PADDING'
    OUTPUT_FORMAT = 'OUTPUT_FORMAT'
    OUTPUT_FORMAT_PNG = 0
    OUTPUT_FORMAT_JPEG = 1
    OUTPUT_FORMAT_OPTIONS = ['PNG (verlustfrei)', 'JPEG (komprimiert)']

    def initAlgorithm(self, config=None):
        self.addParameter(
            QgsProcessingParameterFile(
                self.COCO_JSON,
                self.tr('COCO-Annotationen (JSON)'),
                fileFilter=self.tr('JSON Dateien (*.json);;Alle Dateien (*.*)'),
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
                self.MIN_OBSERVATIONS,
                self.tr('Minimale Beobachtungen pro Objektgruppe'),
                type=QgsProcessingParameterNumber.Integer,
                defaultValue=2,
                minValue=1,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.INCLUDE_SINGLETONS,
                self.tr('Nicht gruppierte Annotationen als Einzelobjekte exportieren'),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PADDING,
                self.tr('BBox-Padding-Faktor'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.OUTPUT_FORMAT,
                self.tr('Crop-Bildformat'),
                options=self.OUTPUT_FORMAT_OPTIONS,
                defaultValue=self.OUTPUT_FORMAT_PNG,
            )
        )

    def processAlgorithm(self, parameters, context, feedback):
        coco_path = self.parameterAsString(parameters, self.COCO_JSON, context)
        if not coco_path or not os.path.isfile(coco_path):
            raise QgsProcessingException(self.tr('COCO-JSON ist ungültig.'))

        panorama_folder = self.parameterAsString(parameters, self.PANORAMA_FOLDER, context)
        if not panorama_folder or not os.path.isdir(panorama_folder):
            raise QgsProcessingException(self.tr('Der Panorama-Ordner ist ungültig.'))

        reference_csv = os.path.join(panorama_folder, 'reference.csv')
        if not os.path.isfile(reference_csv):
            raise QgsProcessingException(self.tr('reference.csv nicht im Panorama-Ordner gefunden.'))

        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        os.makedirs(output_folder, exist_ok=True)

        options = AnnotationCropOptions(
            min_observations=self.parameterAsInt(parameters, self.MIN_OBSERVATIONS, context),
            include_singletons=self.parameterAsBool(parameters, self.INCLUDE_SINGLETONS, context),
            padding_factor=self.parameterAsDouble(parameters, self.PADDING, context),
            image_format='JPG' if self.parameterAsEnum(parameters, self.OUTPUT_FORMAT, context) == self.OUTPUT_FORMAT_JPEG else 'PNG',
        )

        try:
            coco = load_coco_document(coco_path)
            references = read_reference_csv(reference_csv)
            groups = build_annotation_object_groups(coco, references, options)
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise QgsProcessingException(f'Annotation-Crop-Gruppierung fehlgeschlagen: {exc}') from exc

        if not groups:
            raise QgsProcessingException(self.tr('Keine gültigen Annotationen gefunden.'))

        annotation_count = sum(len(group.annotations) for group in groups)
        feedback.pushInfo(
            f'{len(groups)} Objektgruppe(n) aus {annotation_count} Annotation(en) gebildet.'
        )

        try:
            results = self._export_groups(coco, groups, panorama_folder, output_folder, options, feedback)
            manifest_path = write_annotation_crop_manifest(output_folder, groups, results)
        except OSError as exc:
            raise QgsProcessingException(f'Annotation-Crop-Export fehlgeschlagen: {exc}') from exc

        if feedback.isCanceled():
            feedback.pushInfo(self.tr('Annotation-Crop-Export wurde abgebrochen.'))
            return {self.OUTPUT: output_folder}

        if not results:
            raise QgsProcessingException(self.tr('Keine Annotation-Crops konnten exportiert werden.'))

        feedback.pushInfo(f'{len(results)} Annotation-Crop(s) geschrieben.')
        feedback.pushInfo(f'Manifest geschrieben: {manifest_path}')
        return {self.OUTPUT: output_folder}

    def _export_groups(self, coco, groups, panorama_folder, output_folder, options, feedback):
        if not groups:
            return []

        if feedback.isCanceled():
            return []

        results = export_annotation_object_crops(
            coco,
            groups,
            panorama_folder,
            output_folder,
            options,
        )
        feedback.setProgress(100)
        result_group_ids = {int(result.object_id) for result in results}
        for group in groups:
            if int(group.object_id) in result_group_ids:
                continue
            feedback.pushWarning(
                self.tr(
                    f"Objektgruppe {group.object_id} ({group.category_name}) erzeugte keine Crops."
                )
            )
        return results
