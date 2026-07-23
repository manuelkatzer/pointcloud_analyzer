# -*- coding: utf-8 -*-
import os

from qgis.core import (
    QgsProcessing,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterField,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorLayer,
)

from ....export.naming import EXPORT_KIND_PANORAMA_ANNOTATION
from ....export.panorama import (
    PanoramaExportContext,
    build_panorama_annotation_result,
    build_panorama_annotation_groups,
    export_annotated_panorama,
    write_coco_annotation_file,
)
from ...framework import groups
from ...framework.export_algorithm import BaseObjectExportAlgorithm
from ...framework.feature_source import require_non_empty_features, require_vector_layer


class ExportAnnotatedPanoramasYoloAlgorithm(BaseObjectExportAlgorithm):
    ALGORITHM_ID = 'exportannotatedpanoramasyolo'
    DISPLAY_NAME = 'Panoramen mit Bounding Boxes exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_IMAGES
    SHORT_HELP = (
        'Exportiert vollständige Panoramabilder mit eingezeichneten Bounding-Boxes '
        'und Annotationen im YOLO- oder COCO-Format. Jedes Panorama aus reference.csv wird '
        'geprüft; Objekte im konfigurierten Umkreis werden auf dieses Panorama '
        'projiziert und gemeinsam annotiert.'
    )

    INPUT = 'INPUT'
    PANORAMA_FOLDER = 'PANORAMA_FOLDER'
    OUTPUT = 'OUTPUT'
    OUTPUT_MODE = 'OUTPUT_MODE'
    LABEL_FIELD = 'LABEL_FIELD'
    LABEL_FORMAT = 'LABEL_FORMAT'
    RADIUS_METERS = 'RADIUS_METERS'
    DRAW_BOXES = 'DRAW_BOXES'
    PADDING = 'PADDING'
    PREFIX = 'PREFIX'
    LABEL_FORMAT_YOLO = 0
    LABEL_FORMAT_COCO = 1
    LABEL_FORMAT_OPTIONS = ['YOLO', 'COCO']
    OUTPUT_MODE_IMAGES = 0
    OUTPUT_MODE_COCO_JSON_ONLY = 1
    OUTPUT_MODE_OPTIONS = ['Panorama-Bilder und Annotationen', 'Nur COCO-JSON']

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
            QgsProcessingParameterEnum(
                self.OUTPUT_MODE,
                self.tr('Ausgabeart'),
                options=self.OUTPUT_MODE_OPTIONS,
                defaultValue=self.OUTPUT_MODE_IMAGES,
            )
        )
        self.addParameter(
            QgsProcessingParameterField(
                self.LABEL_FIELD,
                self.tr('Attributfeld für Klasse und Beschriftung'),
                parentLayerParameterName=self.INPUT,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.LABEL_FORMAT,
                self.tr('Annotationsformat'),
                options=self.LABEL_FORMAT_OPTIONS,
                defaultValue=self.LABEL_FORMAT_YOLO,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.RADIUS_METERS,
                self.tr('Umkreis pro Panorama (Meter)'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=30.0,
                minValue=0.0,
            )
        )
        self.addParameter(
            QgsProcessingParameterBoolean(
                self.DRAW_BOXES,
                self.tr('Bounding Boxes ins Bild zeichnen'),
                defaultValue=True,
            )
        )
        self.addParameter(
            QgsProcessingParameterNumber(
                self.PADDING,
                self.tr('Box-Padding-Faktor'),
                type=QgsProcessingParameterNumber.Double,
                defaultValue=0.0,
                minValue=0.0,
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
        object_layer = require_vector_layer(self, parameters, context, self.INPUT, 'Objekt-Layer')

        panorama_folder = self.parameterAsString(parameters, self.PANORAMA_FOLDER, context)
        if not panorama_folder or not os.path.isdir(panorama_folder):
            raise QgsProcessingException(self.tr('Der Panorama-Ordner ist ungültig.'))

        output_folder = self.parameterAsString(parameters, self.OUTPUT, context)
        os.makedirs(output_folder, exist_ok=True)

        label_field = (self.parameterAsString(parameters, self.LABEL_FIELD, context) or '').strip()
        if not label_field:
            raise QgsProcessingException(self.tr('Ein Attributfeld für Klasse und Beschriftung muss ausgewählt werden.'))
        output_mode = self.parameterAsEnum(parameters, self.OUTPUT_MODE, context)
        json_only = int(output_mode) == self.OUTPUT_MODE_COCO_JSON_ONLY
        label_format = self.parameterAsEnum(parameters, self.LABEL_FORMAT, context)
        radius_meters = self.parameterAsDouble(parameters, self.RADIUS_METERS, context)
        draw_boxes = self.parameterAsBool(parameters, self.DRAW_BOXES, context)
        padding = self.parameterAsDouble(parameters, self.PADDING, context)
        prefix = (self.parameterAsString(parameters, self.PREFIX, context) or '').strip()

        try:
            panorama_context = PanoramaExportContext(panorama_folder)
        except (FileNotFoundError, ValueError) as exc:
            raise QgsProcessingException(str(exc)) from exc

        features = require_non_empty_features(self, object_layer, 'Objekte zum Exportieren')
        items = self.build_export_items(features)
        class_by_label = self._apply_annotation_classes(items, label_field)
        class_count = len(class_by_label)
        write_yolo_labels = not json_only and int(label_format) == self.LABEL_FORMAT_YOLO
        coco_results = []
        item_pairs = [(item.feature_id, item.export_object) for item in items]
        object_keys = {item.feature_id: item.object_key for item in items}

        feedback.pushInfo(
            f'Prüfe {len(panorama_context.references)} Panorama-Bild(er) gegen '
            f'{len(items)} Objekt(e) und {class_count} Klasse(n) im Umkreis von {max(0.0, radius_meters):.2f} m...'
        )
        panorama_groups = build_panorama_annotation_groups(
            item_pairs,
            panorama_context,
            radius_meters=max(0.0, radius_meters),
        )

        index_fields = index_sink = index_dest_id = None
        if not json_only:
            index_fields, index_sink, index_dest_id = self.create_index_sink(
                parameters,
                context,
                object_layer.crs(),
                feedback=feedback,
            )

        exported_images = 0
        exported_boxes = 0
        total_groups = max(len(panorama_groups), 1)
        feedback.pushInfo(
            f"Layer '{object_layer.name()}': {len(items)} Objekt(e), {len(panorama_groups)} Panorama-Gruppe(n)."
        )

        for group_index, (panorama_reference, assignments) in enumerate(panorama_groups, start=1):
            if feedback.isCanceled():
                break

            if json_only:
                panorama_info = panorama_context.read_panorama_info(panorama_reference.file_name)
                panorama = None
            else:
                panorama = panorama_context.load_panorama(panorama_reference.file_name)
                panorama_info = panorama

            if panorama_info is None:
                feedback.pushWarning(
                    self.tr(
                        f"Panorama '{panorama_reference.file_name}' konnte nicht geladen werden; "
                        f'{len(assignments)} Objekt-Zuordnung(en) werden übersprungen.'
                    )
                )
                self.update_progress(group_index, total_groups, feedback)
                continue

            if json_only:
                result = build_panorama_annotation_result(
                    panorama_reference,
                    assignments,
                    panorama_info.width,
                    panorama_info.height,
                    image_name=os.path.basename(panorama_info.file_path),
                    padding_factor=padding,
                )
            else:
                result = export_annotated_panorama(
                    panorama_reference,
                    assignments,
                    panorama_folder,
                    output_folder,
                    padding_factor=padding,
                    export_context=panorama_context,
                    loaded_panorama=panorama,
                    prefix=prefix,
                    draw_boxes=draw_boxes,
                    write_yolo_labels=write_yolo_labels,
                )
            self.update_progress(group_index, total_groups, feedback)
            if result is None:
                feedback.pushWarning(
                    self.tr(
                        f"Panorama '{panorama_reference.file_name}' erzeugte keine gültigen Bounding-Boxes."
                    )
                )
                continue

            image_name, _label_name, box_count = result
            if json_only or not write_yolo_labels:
                coco_results.append(result)
            exported_boxes += int(box_count)
            if not json_only:
                image_path = os.path.join(output_folder, image_name)
                exported_images += 1
                for assignment in assignments:
                    self.write_index_entry(
                        index_sink,
                        index_fields,
                        object_layer.name(),
                        assignment.item_key,
                        image_path,
                        object_key=object_keys.get(assignment.item_key),
                        export_kind=EXPORT_KIND_PANORAMA_ANNOTATION,
                    )

            feedback.pushInfo(
                f"Panorama '{panorama_reference.file_name}': {len(assignments)} Objekt(e), "
                f'{box_count} Bounding-Box(en).'
            )

        if feedback.isCanceled():
            feedback.pushInfo(self.tr('Panorama-Bounding-Box-Export wurde abgebrochen.'))
            result_map = {self.OUTPUT: output_folder}
            if index_dest_id is not None:
                result_map[self.INDEX_OUTPUT] = index_dest_id
            return result_map

        if json_only and not coco_results:
            raise QgsProcessingException(self.tr('Keine COCO-Annotationen konnten erzeugt werden.'))
        if not json_only and exported_images == 0:
            raise QgsProcessingException(self.tr('Keine annotierten Panoramen konnten exportiert werden.'))

        if json_only or not write_yolo_labels:
            coco_path = write_coco_annotation_file(output_folder, coco_results, class_by_label)
            feedback.pushInfo(f'COCO-Annotationen geschrieben: {coco_path}')

        if json_only:
            feedback.pushInfo(
                f'COCO-JSON für {len(coco_results)} Panorama-Bild(er) '
                f'und {exported_boxes} Bounding-Box(en) geschrieben.'
            )
        else:
            feedback.pushInfo(
                f'{exported_images} Panorama-Bild(er) und {exported_boxes} Bounding-Box(en) geschrieben.'
            )

        result_map = {self.OUTPUT: output_folder}
        if index_dest_id is not None:
            result_map[self.INDEX_OUTPUT] = index_dest_id
        return result_map

    @staticmethod
    def _apply_annotation_classes(items, label_field: str) -> dict[str, int]:
        labels = []
        for item in items:
            value = item.feature.attribute(label_field)
            labels.append(ExportAnnotatedPanoramasYoloAlgorithm._annotation_label_value(value))

        unique_labels = sorted(set(labels), key=lambda value: value.casefold())
        class_by_label = {label: class_id for class_id, label in enumerate(unique_labels)}
        color_by_label = {
            label: ExportAnnotatedPanoramasYoloAlgorithm._class_color(class_id)
            for label, class_id in class_by_label.items()
        }

        for item, label in zip(items, labels):
            setattr(item.export_object, 'annotation_label', label)
            setattr(item.export_object, 'yolo_class_id', class_by_label[label])
            setattr(item.export_object, 'annotation_color_rgb', color_by_label[label])

        return class_by_label

    @staticmethod
    def _annotation_label_value(value) -> str:
        text = str(value).strip() if value is not None else ''
        return text or 'Unbestimmt'

    @staticmethod
    def _class_color(class_id: int):
        palette = (
            (230, 25, 75),
            (60, 180, 75),
            (0, 130, 200),
            (245, 130, 48),
            (145, 30, 180),
            (70, 240, 240),
            (240, 50, 230),
            (210, 245, 60),
            (250, 190, 190),
            (0, 128, 128),
        )
        return palette[int(class_id) % len(palette)]
