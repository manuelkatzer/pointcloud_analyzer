# -*- coding: utf-8 -*-
"""Export original COCO annotation boxes grouped as multi-panorama objects."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from ..reconstruction.bbox3d import (
    ReconstructionOptions,
    build_observations_from_coco,
    reconstruct_boxes_from_coco,
)


SUPPORTED_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')


@dataclass(frozen=True)
class AnnotationCropOptions:
    min_observations: int = 2
    include_singletons: bool = True
    padding_factor: float = 0.0
    image_format: str = 'PNG'
    image_quality: int = 100
    max_camera_distance: float = 35.0
    max_pair_index_delta: int = 45
    reprojection_tolerance_pixels: float = 80.0


@dataclass(frozen=True)
class AnnotationCrop:
    annotation_id: int
    image_id: int
    image_name: str
    category_id: int
    category_name: str
    bbox: tuple[float, float, float, float]
    image_width: int
    image_height: int
    sequence_index: int = 0


@dataclass(frozen=True)
class AnnotationObjectGroup:
    object_id: int
    category_id: int
    category_name: str
    annotations: tuple[AnnotationCrop, ...]


@dataclass(frozen=True)
class AnnotationCropExportResult:
    object_id: int
    object_folder: str
    annotation_id: int
    image_name: str
    category_id: int
    category_name: str
    file_path: str


def build_annotation_object_groups(coco, references, options: AnnotationCropOptions | None = None):
    options = options or AnnotationCropOptions()
    crops_by_id = _build_annotation_crops(coco, references)
    if not crops_by_id:
        return []

    reconstruction_options = _to_reconstruction_options(options)
    boxes = reconstruct_boxes_from_coco(coco, references, reconstruction_options) if references else []

    used_ids = set()
    groups = []
    for box in boxes:
        annotation_ids = [
            annotation_id
            for annotation_id in sorted(box.observation_ids, key=lambda value: _crop_sort_key(crops_by_id.get(value)))
            if annotation_id in crops_by_id
        ]
        if len(annotation_ids) < max(1, int(options.min_observations)):
            continue

        annotations = tuple(crops_by_id[annotation_id] for annotation_id in annotation_ids)
        groups.append(
            AnnotationObjectGroup(
                object_id=len(groups) + 1,
                category_id=int(box.category_id),
                category_name=str(box.category_name),
                annotations=annotations,
            )
        )
        used_ids.update(annotation_ids)

    if options.include_singletons:
        for crop in sorted(crops_by_id.values(), key=_crop_sort_key):
            if crop.annotation_id in used_ids:
                continue
            groups.append(
                AnnotationObjectGroup(
                    object_id=len(groups) + 1,
                    category_id=int(crop.category_id),
                    category_name=str(crop.category_name),
                    annotations=(crop,),
                )
            )

    return groups


def export_annotation_object_crops(
    coco,
    groups,
    panorama_folder: str,
    output_folder: str,
    options: AnnotationCropOptions | None = None,
):
    del coco
    options = options or AnnotationCropOptions()
    os.makedirs(output_folder, exist_ok=True)
    results = []
    label_counts = {}
    image_cache = {}

    for group in groups:
        label = _safe_path_part(group.category_name)
        label_counts[label] = label_counts.get(label, 0) + 1
        object_folder_base_name = f'{label}_{label_counts[label]}'
        object_folder_name = f'{label}/{object_folder_base_name}'
        object_folder = os.path.join(output_folder, label, object_folder_base_name)
        os.makedirs(object_folder, exist_ok=True)

        for crop in group.annotations:
            source_path = _resolve_image_path(panorama_folder, crop.image_name)
            if source_path is None:
                continue

            image = image_cache.get(source_path)
            if image is None:
                image = _load_image(source_path)
                if image is None:
                    continue
                image_cache[source_path] = image

            rect = _crop_rect(crop.bbox, image.width(), image.height(), options.padding_factor)
            if rect is None:
                continue

            x_value, y_value, width, height = rect
            cropped = image.copy(x_value, y_value, width, height)
            if cropped is None or cropped.isNull():
                continue

            output_format = _normalized_output_format(options.image_format)
            file_name = _crop_file_name(crop, output_format)
            output_path = os.path.join(object_folder, file_name)
            save_quality = int(options.image_quality) if output_format in ('JPG', 'JPEG') else -1
            if not cropped.save(output_path, output_format, save_quality):
                continue

            results.append(
                AnnotationCropExportResult(
                    object_id=int(group.object_id),
                    object_folder=object_folder_name,
                    annotation_id=int(crop.annotation_id),
                    image_name=str(crop.image_name),
                    category_id=int(crop.category_id),
                    category_name=str(crop.category_name),
                    file_path=output_path,
                )
            )

    return results


def write_annotation_crop_manifest(output_folder: str, groups, results, file_name: str = 'annotation_crops_manifest.json'):
    result_by_annotation_id = {int(result.annotation_id): result for result in results}
    objects = []
    for group in groups:
        exported = []
        for crop in group.annotations:
            result = result_by_annotation_id.get(int(crop.annotation_id))
            if result is None:
                continue
            exported.append(
                {
                    'annotation_id': int(crop.annotation_id),
                    'image_id': int(crop.image_id),
                    'image_name': str(crop.image_name),
                    'bbox': [float(value) for value in crop.bbox],
                    'crop_path': os.path.relpath(result.file_path, output_folder),
                }
            )
        if not exported:
            continue
        first_result = result_by_annotation_id[int(exported[0]['annotation_id'])]
        objects.append(
            {
                'object_id': int(group.object_id),
                'object_folder': first_result.object_folder,
                'category_id': int(group.category_id),
                'category_name': str(group.category_name),
                'annotation_count': len(group.annotations),
                'exported_crop_count': len(exported),
                'annotations': exported,
            }
        )

    manifest = {
        'object_count': len(objects),
        'crop_count': len(results),
        'objects': objects,
    }
    output_path = os.path.join(output_folder, file_name)
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    return output_path


def _build_annotation_crops(coco, references):
    images = {
        int(image.get('id')): image
        for image in coco.get('images', [])
        if image.get('id') is not None
    }
    categories = {
        int(category.get('id')): str(category.get('name', category.get('id')))
        for category in coco.get('categories', [])
        if category.get('id') is not None
    }
    sequence_by_annotation_id = {
        int(observation.annotation_id): int(observation.sequence_index)
        for observation in build_observations_from_coco(coco, references)
    } if references else {}
    image_sequence_by_id = {
        int(image_id): index
        for index, image_id in enumerate(images.keys())
    }

    crops = {}
    for annotation in coco.get('annotations', []):
        if annotation.get('id') is None:
            annotation_id = len(crops) + 1
        else:
            annotation_id = int(annotation.get('id'))
        image_id = int(annotation.get('image_id', -1))
        image = images.get(image_id)
        if image is None:
            continue

        bbox = annotation.get('bbox') or []
        if len(bbox) < 4:
            continue
        x_value, y_value, width, height = [float(value) for value in bbox[:4]]
        if width <= 0.0 or height <= 0.0:
            continue

        category_id = int(annotation.get('category_id', 0))
        crops[annotation_id] = AnnotationCrop(
            annotation_id=annotation_id,
            image_id=image_id,
            image_name=str(image.get('file_name', '')),
            category_id=category_id,
            category_name=categories.get(category_id, str(category_id)),
            bbox=(x_value, y_value, width, height),
            image_width=int(image.get('width', 0) or 0),
            image_height=int(image.get('height', 0) or 0),
            sequence_index=sequence_by_annotation_id.get(annotation_id, image_sequence_by_id.get(image_id, 0)),
        )
    return crops


def _to_reconstruction_options(options: AnnotationCropOptions):
    return ReconstructionOptions(
        min_observations=max(1, int(options.min_observations)),
        max_camera_distance=max(0.0, float(options.max_camera_distance)),
        max_pair_index_delta=max(1, int(options.max_pair_index_delta)),
        reprojection_tolerance_pixels=max(0.0, float(options.reprojection_tolerance_pixels)),
        max_result_height=100.0,
        min_result_height=0.0,
        max_result_diameter=100.0,
    )


def _crop_sort_key(crop):
    if crop is None:
        return (10**9, 10**9, 10**9)
    return (int(crop.sequence_index), int(crop.image_id), int(crop.annotation_id))


def _resolve_image_path(panorama_folder: str, image_name: str):
    if not image_name:
        return None

    normalized = image_name.replace('\\', os.sep).replace('/', os.sep)
    candidates = [normalized, os.path.basename(normalized)]
    for candidate in candidates:
        candidate_path = os.path.join(panorama_folder, candidate)
        if os.path.isfile(candidate_path):
            return candidate_path

        stem, extension = os.path.splitext(candidate_path)
        if extension:
            continue
        for supported_extension in SUPPORTED_IMAGE_EXTENSIONS:
            extended_path = stem + supported_extension
            if os.path.isfile(extended_path):
                return extended_path

    return None


def _load_image(path: str):
    from qgis.PyQt.QtGui import QImage

    image = QImage(path)
    if image.isNull():
        return None
    return image


def _crop_rect(bbox, image_width: int, image_height: int, padding_factor: float):
    x_value, y_value, width, height = [float(value) for value in bbox[:4]]
    if width <= 0.0 or height <= 0.0 or image_width <= 0 or image_height <= 0:
        return None

    padding = max(0.0, float(padding_factor or 0.0))
    pad_x = width * padding / 2.0
    pad_y = height * padding / 2.0
    min_x = max(0.0, x_value - pad_x)
    min_y = max(0.0, y_value - pad_y)
    max_x = min(float(image_width), x_value + width + pad_x)
    max_y = min(float(image_height), y_value + height + pad_y)
    if max_x <= min_x or max_y <= min_y:
        return None

    x0 = int(math.floor(min_x))
    y0 = int(math.floor(min_y))
    x1 = int(math.ceil(max_x))
    y1 = int(math.ceil(max_y))
    x1 = min(int(image_width), max(x0 + 1, x1))
    y1 = min(int(image_height), max(y0 + 1, y1))
    return x0, y0, x1 - x0, y1 - y0


def _crop_file_name(crop: AnnotationCrop, output_format: str):
    stem = _safe_path_part(Path(crop.image_name).stem)
    extension = 'jpg' if output_format in ('JPG', 'JPEG') else 'png'
    return f'ann_{int(crop.annotation_id):04d}__{stem}.{extension}'


def _normalized_output_format(value: str):
    text = str(value or '').strip().upper()
    if text in ('JPG', 'JPEG'):
        return 'JPG'
    return 'PNG'


def _safe_path_part(value: str):
    text = str(value or '').strip() or 'Unbestimmt'
    cleaned = ''.join(char if char.isalnum() or char in ('-', '_') else '_' for char in text)
    cleaned = '_'.join(part for part in cleaned.split('_') if part)
    return cleaned or 'Unbestimmt'
