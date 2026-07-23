# -*- coding: utf-8 -*-
from collections import OrderedDict
import json
import math
import os
from dataclasses import dataclass

import numpy as np
from qgis.PyQt.QtGui import QImage, QImageReader

from ..reconstruction.camera_projection import (
    angles_to_panorama_pixel,
    project_to_angles,
    read_camera_reference_rows,
)
from .naming import (
    EXPORT_KIND_PANORAMA_ANNOTATION,
    EXPORT_KIND_PANORAMA_CROP,
    build_object_export_file_name,
    build_object_key,
    build_panorama_export_file_name,
)


SUPPORTED_PANORAMA_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')


@dataclass(frozen=True)
class PanoramaReference:
    file_name: str
    roll: float
    pitch: float
    heading: float
    projected_x: float
    projected_y: float
    projected_z: float

    def distance_xy(self, x: float, y: float) -> float:
        dx = self.projected_x - x
        dy = self.projected_y - y
        return math.sqrt(dx * dx + dy * dy)


@dataclass(frozen=True)
class LoadedPanorama:
    file_path: str
    image: QImage
    width: int
    height: int
    rgb_pixels: np.ndarray


@dataclass(frozen=True)
class PanoramaImageInfo:
    file_path: str
    width: int
    height: int


@dataclass(frozen=True)
class PanoramaCropAssignment:
    item_key: int
    export_object: object
    panorama_reference: PanoramaReference


@dataclass(frozen=True)
class PanoramaAnnotationAssignment:
    item_key: int
    export_object: object
    panorama_reference: PanoramaReference


@dataclass(frozen=True)
class PanoramaYoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    pixel_min_x: float
    pixel_min_y: float
    pixel_max_x: float
    pixel_max_y: float
    item_key: int | None = None
    export_object: object | None = None
    label: str = ''
    color_rgb: tuple[int, int, int] = (255, 0, 0)

    def to_yolo_line(self) -> str:
        return (
            f'{int(self.class_id)} '
            f'{self.x_center:.6f} {self.y_center:.6f} '
            f'{self.width:.6f} {self.height:.6f}'
        )


@dataclass(frozen=True)
class PanoramaAnnotationExportResult:
    image_name: str
    label_name: str | None
    box_count: int
    yolo_boxes: list
    image_width: int
    image_height: int

    def __iter__(self):
        yield self.image_name
        yield self.label_name
        yield self.box_count


@dataclass(frozen=True)
class PanoramaKdNode:
    axis: int
    split_value: float
    reference: PanoramaReference
    left: object = None
    right: object = None


class PanoramaExportContext:
    def __init__(self, panorama_folder: str, max_cached_images: int = 4):
        self.panorama_folder = panorama_folder
        self.csv_path = os.path.join(panorama_folder, 'reference.csv')
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError('reference.csv nicht im Panorama-Ordner gefunden.')

        self.references = read_panorama_references(self.csv_path)
        if not self.references:
            raise ValueError('Keine Panorama-Referenzen in reference.csv gefunden.')

        self._reference_index = build_panorama_kd_tree(self.references)
        self._resolved_paths = {}
        self._loaded_images = OrderedDict()
        self._image_infos = {}
        self._max_cached_images = max(1, int(max_cached_images))

    def find_nearest_panorama(self, x: float, y: float):
        return find_nearest_panorama_indexed(self._reference_index, x, y)

    def find_panorama_path(self, file_name: str):
        if not file_name:
            return None

        cached = self._resolved_paths.get(file_name)
        if file_name in self._resolved_paths:
            return cached

        candidates = [file_name]
        lowered = file_name.lower()
        if lowered != file_name:
            candidates.append(lowered)

        resolved_path = None
        for candidate in candidates:
            for ext in SUPPORTED_PANORAMA_EXTENSIONS:
                candidate_path = os.path.join(self.panorama_folder, candidate + ext)
                if os.path.exists(candidate_path):
                    resolved_path = candidate_path
                    break
            if resolved_path is not None:
                break

        self._resolved_paths[file_name] = resolved_path
        if lowered != file_name:
            self._resolved_paths[lowered] = resolved_path
        return resolved_path

    def load_panorama(self, file_name: str):
        cached = self._loaded_images.get(file_name)
        if cached is not None:
            self._loaded_images.move_to_end(file_name)
            return cached

        panorama_path = self.find_panorama_path(file_name)
        if panorama_path is None:
            return None

        loaded = load_panorama_pixels(panorama_path)
        if loaded is None:
            return None

        self._loaded_images[file_name] = loaded
        if len(self._loaded_images) > self._max_cached_images:
            self._loaded_images.popitem(last=False)
        return loaded

    def read_panorama_info(self, file_name: str):
        cached = self._image_infos.get(file_name)
        if cached is not None:
            return cached

        panorama_path = self.find_panorama_path(file_name)
        if panorama_path is None:
            return None

        info = read_panorama_image_info(panorama_path)
        if info is None:
            return None

        self._image_infos[file_name] = info
        return info


def read_panorama_references(csv_path: str) -> list[PanoramaReference]:
    """Read panorama references from the shared tab-separated reference.csv."""
    return [PanoramaReference(**row) for row in read_camera_reference_rows(csv_path)]


def build_panorama_kd_tree(references, depth: int = 0):
    if not references:
        return None

    axis = depth % 2
    ordered = sorted(
        references,
        key=lambda ref: ref.projected_x if axis == 0 else ref.projected_y,
    )
    middle = len(ordered) // 2
    reference = ordered[middle]
    split_value = reference.projected_x if axis == 0 else reference.projected_y
    return PanoramaKdNode(
        axis=axis,
        split_value=split_value,
        reference=reference,
        left=build_panorama_kd_tree(ordered[:middle], depth + 1),
        right=build_panorama_kd_tree(ordered[middle + 1:], depth + 1),
    )


def find_nearest_panorama_indexed(index_root, x: float, y: float):
    if index_root is None:
        return None
    best_reference, _best_distance_sq = _find_nearest_panorama_node(index_root, x, y, None, float('inf'))
    return best_reference


def _find_nearest_panorama_node(node, x: float, y: float, best_reference, best_distance_sq: float):
    if node is None:
        return best_reference, best_distance_sq

    dx = node.reference.projected_x - x
    dy = node.reference.projected_y - y
    distance_sq = dx * dx + dy * dy
    if distance_sq < best_distance_sq:
        best_reference = node.reference
        best_distance_sq = distance_sq

    axis_value = x if node.axis == 0 else y
    delta = axis_value - node.split_value
    near_branch = node.left if delta <= 0 else node.right
    far_branch = node.right if delta <= 0 else node.left

    best_reference, best_distance_sq = _find_nearest_panorama_node(
        near_branch,
        x,
        y,
        best_reference,
        best_distance_sq,
    )

    if delta * delta < best_distance_sq:
        best_reference, best_distance_sq = _find_nearest_panorama_node(
            far_branch,
            x,
            y,
            best_reference,
            best_distance_sq,
        )

    return best_reference, best_distance_sq


def find_nearest_panorama(references: list[PanoramaReference], x: float, y: float):
    if not references:
        return None
    return min(references, key=lambda ref: ref.distance_xy(x, y))


def resolve_panorama_reference(export_object, export_context: PanoramaExportContext):
    center_x = (export_object.box.min.x + export_object.box.max.x) / 2.0
    center_y = (export_object.box.min.y + export_object.box.max.y) / 2.0
    return export_context.find_nearest_panorama(center_x, center_y)


def build_panorama_crop_groups(item_pairs, export_context: PanoramaExportContext):
    grouped = OrderedDict()
    for item_key, export_object in item_pairs:
        panorama_reference = resolve_panorama_reference(export_object, export_context)
        if panorama_reference is None:
            continue

        group = grouped.setdefault(
            panorama_reference.file_name,
            {
                'reference': panorama_reference,
                'assignments': [],
            },
        )
        group['assignments'].append(
            PanoramaCropAssignment(
                item_key=int(item_key),
                export_object=export_object,
                panorama_reference=panorama_reference,
            )
        )

    return [
        (group['reference'], group['assignments'])
        for group in grouped.values()
    ]


def build_panorama_annotation_groups(item_pairs, export_context: PanoramaExportContext, radius_meters: float = 30.0):
    grouped = OrderedDict()
    radius = max(0.0, float(radius_meters))
    for panorama_reference in export_context.references:
        for item_key, export_object in item_pairs:
            center_x, center_y = object_center_xy(export_object)
            if panorama_reference.distance_xy(center_x, center_y) > radius:
                continue

            group = grouped.setdefault(
                panorama_reference.file_name,
                {
                    'reference': panorama_reference,
                    'assignments': [],
                },
            )
            group['assignments'].append(
                PanoramaAnnotationAssignment(
                    item_key=int(item_key),
                    export_object=export_object,
                    panorama_reference=panorama_reference,
                )
            )

    return [
        (group['reference'], group['assignments'])
        for group in grouped.values()
    ]


def object_center_xy(export_object):
    return (
        (export_object.box.min.x + export_object.box.max.x) / 2.0,
        (export_object.box.min.y + export_object.box.max.y) / 2.0,
    )


def find_panorama_file(folder: str, file_name: str):
    context = PanoramaExportContext(folder)
    return context.find_panorama_path(file_name)


def export_panorama_crop(
    export_object,
    panorama_folder: str,
    output_folder: str,
    output_size: int = 640,
    padding_factor: float = 0.15,
    export_context: PanoramaExportContext | None = None,
    panorama_reference: PanoramaReference | None = None,
    loaded_panorama: LoadedPanorama | None = None,
):
    context = export_context or PanoramaExportContext(panorama_folder)
    nearest = panorama_reference or resolve_panorama_reference(export_object, context)
    if nearest is None:
        return None

    panorama = loaded_panorama or context.load_panorama(nearest.file_name)
    if panorama is None:
        return None

    params = compute_view_parameters(export_object, nearest, panorama.width, panorama.height, padding_factor)
    if params is None:
        return None

    center_az, center_el, fov_h, fov_v = params
    crop = extract_rectilinear_crop(panorama.rgb_pixels, center_az, center_el, fov_h, fov_v, output_size)

    file_name = build_object_export_file_name(
        export_object,
        EXPORT_KIND_PANORAMA_CROP,
        'jpg',
        source_name=nearest.file_name,
    )
    output_path = os.path.join(output_folder, file_name)
    if not crop.save(output_path, 'JPG', 90):
        return None

    return file_name


def build_panorama_annotation_result(
    panorama_reference: PanoramaReference,
    assignments,
    image_width: int,
    image_height: int,
    image_name: str,
    label_name: str | None = None,
    class_id: int = 0,
    padding_factor: float = 0.0,
):
    yolo_boxes = []
    for assignment in assignments:
        boxes = project_object_to_panorama_boxes(
            assignment.export_object,
            panorama_reference,
            image_width,
            image_height,
            class_id=class_id,
            padding_factor=padding_factor,
            item_key=assignment.item_key,
        )
        yolo_boxes.extend(boxes)

    if not yolo_boxes:
        return None

    return PanoramaAnnotationExportResult(
        image_name=image_name,
        label_name=label_name,
        box_count=len(yolo_boxes),
        yolo_boxes=yolo_boxes,
        image_width=image_width,
        image_height=image_height,
    )


def export_annotated_panorama(
    panorama_reference: PanoramaReference,
    assignments,
    panorama_folder: str,
    output_folder: str,
    class_id: int = 0,
    padding_factor: float = 0.0,
    export_context: PanoramaExportContext | None = None,
    loaded_panorama: LoadedPanorama | None = None,
    prefix: str | None = None,
    draw_boxes: bool = True,
    write_yolo_labels: bool = True,
):
    context = export_context or PanoramaExportContext(panorama_folder)
    panorama = loaded_panorama or context.load_panorama(panorama_reference.file_name)
    if panorama is None:
        return None

    image_name = build_panorama_export_file_name(
        EXPORT_KIND_PANORAMA_ANNOTATION,
        'jpg',
        source_name=panorama_reference.file_name,
        prefix=prefix,
    )
    label_name = build_panorama_export_file_name(
        EXPORT_KIND_PANORAMA_ANNOTATION,
        'txt',
        source_name=panorama_reference.file_name,
        prefix=prefix,
    ) if write_yolo_labels else None

    result = build_panorama_annotation_result(
        panorama_reference,
        assignments,
        panorama.width,
        panorama.height,
        image_name=image_name,
        label_name=label_name,
        class_id=class_id,
        padding_factor=padding_factor,
    )
    if result is None:
        return None

    image = draw_panorama_boxes(panorama.image, result.yolo_boxes) if draw_boxes else panorama.image
    image_path = os.path.join(output_folder, image_name)
    if not image.save(image_path, 'JPG', 90):
        return None

    if label_name is not None:
        label_path = os.path.join(output_folder, label_name)
        with open(label_path, 'w', encoding='utf-8', newline='\n') as handle:
            for yolo_box in result.yolo_boxes:
                handle.write(yolo_box.to_yolo_line() + '\n')

    return result


def build_coco_annotation_document(results, class_by_label: dict[str, int]):
    images = []
    annotations = []
    annotation_id = 1

    for image_id, result in enumerate(results, start=1):
        images.append(
            {
                'id': image_id,
                'file_name': result.image_name,
                'width': int(result.image_width),
                'height': int(result.image_height),
            }
        )
        for yolo_box in result.yolo_boxes:
            x_min = float(yolo_box.pixel_min_x)
            y_min = float(yolo_box.pixel_min_y)
            width = float(yolo_box.pixel_max_x - yolo_box.pixel_min_x)
            height = float(yolo_box.pixel_max_y - yolo_box.pixel_min_y)
            annotations.append(
                {
                    'id': annotation_id,
                    'image_id': image_id,
                    'category_id': int(yolo_box.class_id),
                    'bbox': [x_min, y_min, width, height],
                    'area': width * height,
                    'iscrowd': 0,
                }
            )
            annotation_id += 1

    categories = [
        {'id': int(class_id), 'name': str(label)}
        for label, class_id in sorted(class_by_label.items(), key=lambda item: item[1])
    ]
    return {
        'images': images,
        'annotations': annotations,
        'categories': categories,
    }


def write_coco_annotation_file(output_folder: str, results, class_by_label: dict[str, int], file_name: str = 'annotations.json'):
    output_path = os.path.join(output_folder, file_name)
    document = build_coco_annotation_document(results, class_by_label)
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(document, handle, indent=2, ensure_ascii=False)
    return output_path


def project_object_to_panorama_boxes(
    export_object,
    camera: PanoramaReference,
    image_width: int,
    image_height: int,
    class_id: int = 0,
    padding_factor: float = 0.0,
    item_key: int | None = None,
):
    corners = box_corners(export_object)
    pixels = []
    label = build_visual_annotation_label(export_object)
    effective_class_id = int(getattr(export_object, 'yolo_class_id', class_id))
    color_rgb = getattr(export_object, 'annotation_color_rgb', None)
    if color_rgb is None:
        color_rgb = build_annotation_color(effective_class_id, export_object)
    for corner in corners:
        projected = project_to_angles(corner, camera)
        if projected is None:
            continue
        pixels.append(angles_to_panorama_pixel(projected[0], projected[1], image_width, image_height))

    if len(pixels) < 2:
        return []

    y_values = [pixel[1] for pixel in pixels]
    min_y = max(0.0, min(y_values))
    max_y = min(float(image_height), max(y_values))
    if max_y <= min_y:
        return []

    x_values = [pixel[0] for pixel in pixels]
    intervals = _minimal_circular_x_intervals(x_values, float(image_width))
    boxes = []
    for min_x, max_x in intervals:
        box = _build_yolo_box(
            min_x,
            min_y,
            max_x,
            max_y,
            image_width,
            image_height,
            class_id=effective_class_id,
            padding_factor=padding_factor,
            item_key=item_key,
            export_object=export_object,
            label=label,
            color_rgb=tuple(color_rgb),
        )
        if box is not None:
            boxes.append(box)
    return boxes


def draw_panorama_boxes(image: QImage, yolo_boxes) -> QImage:
    output = qimage_to_rgb_array(image).copy()
    height, width = output.shape[:2]
    line_width = max(2, min(width, height) // 360)

    for yolo_box in yolo_boxes:
        color = np.array(getattr(yolo_box, 'color_rgb', (255, 0, 0)), dtype=np.uint8)
        x0 = _clamp_int(round(yolo_box.pixel_min_x), 0, max(width - 1, 0))
        y0 = _clamp_int(round(yolo_box.pixel_min_y), 0, max(height - 1, 0))
        x1 = _clamp_int(round(yolo_box.pixel_max_x), 0, width)
        y1 = _clamp_int(round(yolo_box.pixel_max_y), 0, height)
        if x1 <= x0 or y1 <= y0:
            continue

        output[y0:min(y0 + line_width, height), x0:x1] = color
        output[max(y1 - line_width, 0):y1, x0:x1] = color
        output[y0:y1, x0:min(x0 + line_width, width)] = color
        output[y0:y1, max(x1 - line_width, 0):x1] = color
        _draw_box_label(output, yolo_box, color, x0, y0)

    return rgb_array_to_qimage(output)


def _draw_box_label(output: np.ndarray, yolo_box: PanoramaYoloBox, color: np.ndarray, box_x: int, box_y: int):
    label = str(getattr(yolo_box, 'label', '') or '').strip().upper()
    if not label:
        return

    image_height, image_width = output.shape[:2]
    scale = max(1, min(image_width, image_height) // 360)
    char_width = 3 * scale
    char_height = 5 * scale
    spacing = scale
    margin = 2 * scale
    max_chars = max(1, (image_width - box_x - 2 * margin) // max(char_width + spacing, 1))
    label = label[:max_chars]
    text_width = len(label) * char_width + max(0, len(label) - 1) * spacing
    label_width = min(image_width - box_x, text_width + 2 * margin)
    label_height = char_height + 2 * margin
    label_y = box_y - label_height
    if label_y < 0:
        label_y = box_y
    label_y = _clamp_int(label_y, 0, max(image_height - label_height, 0))

    output[label_y:label_y + label_height, box_x:box_x + label_width] = color
    cursor_x = box_x + margin
    cursor_y = label_y + margin
    for char in label:
        _draw_glyph(output, char, cursor_x, cursor_y, scale)
        cursor_x += char_width + spacing


def _draw_glyph(output: np.ndarray, char: str, x_value: int, y_value: int, scale: int):
    glyph = _TINY_FONT.get(char, _TINY_FONT.get('?'))
    if glyph is None:
        return
    image_height, image_width = output.shape[:2]
    for row_index, row in enumerate(glyph):
        for col_index, value in enumerate(row):
            if value != '1':
                continue
            x0 = x_value + col_index * scale
            y0 = y_value + row_index * scale
            if x0 >= image_width or y0 >= image_height:
                continue
            output[y0:min(y0 + scale, image_height), x0:min(x0 + scale, image_width)] = 255


def _clamp_int(value: float, min_value: int, max_value: int) -> int:
    return int(max(min_value, min(max_value, value)))


_TINY_FONT = {
    ' ': ('000', '000', '000', '000', '000'),
    '-': ('000', '000', '111', '000', '000'),
    '_': ('000', '000', '000', '000', '111'),
    '?': ('111', '001', '011', '000', '010'),
    '0': ('111', '101', '101', '101', '111'),
    '1': ('010', '110', '010', '010', '111'),
    '2': ('111', '001', '111', '100', '111'),
    '3': ('111', '001', '111', '001', '111'),
    '4': ('101', '101', '111', '001', '001'),
    '5': ('111', '100', '111', '001', '111'),
    '6': ('111', '100', '111', '101', '111'),
    '7': ('111', '001', '010', '010', '010'),
    '8': ('111', '101', '111', '101', '111'),
    '9': ('111', '101', '111', '001', '111'),
    'A': ('010', '101', '111', '101', '101'),
    'B': ('110', '101', '110', '101', '110'),
    'C': ('111', '100', '100', '100', '111'),
    'D': ('110', '101', '101', '101', '110'),
    'E': ('111', '100', '110', '100', '111'),
    'F': ('111', '100', '110', '100', '100'),
    'G': ('111', '100', '101', '101', '111'),
    'H': ('101', '101', '111', '101', '101'),
    'I': ('111', '010', '010', '010', '111'),
    'J': ('001', '001', '001', '101', '111'),
    'K': ('101', '101', '110', '101', '101'),
    'L': ('100', '100', '100', '100', '111'),
    'M': ('101', '111', '111', '101', '101'),
    'N': ('101', '111', '111', '111', '101'),
    'O': ('111', '101', '101', '101', '111'),
    'P': ('111', '101', '111', '100', '100'),
    'Q': ('111', '101', '101', '111', '001'),
    'R': ('111', '101', '111', '110', '101'),
    'S': ('111', '100', '111', '001', '111'),
    'T': ('111', '010', '010', '010', '010'),
    'U': ('101', '101', '101', '101', '111'),
    'V': ('101', '101', '101', '101', '010'),
    'W': ('101', '101', '111', '111', '101'),
    'X': ('101', '101', '010', '101', '101'),
    'Y': ('101', '101', '010', '010', '010'),
    'Z': ('111', '001', '010', '100', '111'),
}


def _minimal_circular_x_intervals(x_values, image_width: float):
    if image_width <= 0:
        return []

    values = sorted(math.fmod(float(value), image_width) for value in x_values)
    values = [value + image_width if value < 0.0 else value for value in values]
    if not values:
        return []
    if len(values) == 1:
        return [(values[0], values[0])]

    largest_gap = -1.0
    largest_gap_index = 0
    for index, value in enumerate(values):
        next_value = values[(index + 1) % len(values)]
        if index == len(values) - 1:
            next_value += image_width
        gap = next_value - value
        if gap > largest_gap:
            largest_gap = gap
            largest_gap_index = index

    start_index = (largest_gap_index + 1) % len(values)
    start = values[start_index]
    end = values[largest_gap_index]
    if start <= end:
        return [(start, end)]
    return [(0.0, end), (start, image_width)]


def _build_yolo_box(
    min_x: float,
    min_y: float,
    max_x: float,
    max_y: float,
    image_width: int,
    image_height: int,
    class_id: int,
    padding_factor: float,
    item_key: int | None,
    export_object,
    label: str,
    color_rgb: tuple[int, int, int],
):
    min_x, min_y, max_x, max_y = _apply_box_padding(min_x, min_y, max_x, max_y, padding_factor)
    min_x = max(0.0, min(float(image_width), min_x))
    max_x = max(0.0, min(float(image_width), max_x))
    min_y = max(0.0, min(float(image_height), min_y))
    max_y = max(0.0, min(float(image_height), max_y))

    if max_x <= min_x or max_y <= min_y:
        return None

    width = (max_x - min_x) / float(image_width)
    height = (max_y - min_y) / float(image_height)
    x_center = ((min_x + max_x) / 2.0) / float(image_width)
    y_center = ((min_y + max_y) / 2.0) / float(image_height)
    return PanoramaYoloBox(
        class_id=int(class_id),
        x_center=max(0.0, min(1.0, x_center)),
        y_center=max(0.0, min(1.0, y_center)),
        width=max(0.0, min(1.0, width)),
        height=max(0.0, min(1.0, height)),
        pixel_min_x=min_x,
        pixel_min_y=min_y,
        pixel_max_x=max_x,
        pixel_max_y=max_y,
        item_key=item_key,
        export_object=export_object,
        label=label,
        color_rgb=color_rgb,
    )


def build_visual_annotation_label(export_object) -> str:
    annotation_label = str(getattr(export_object, 'annotation_label', '') or '').strip()
    if annotation_label:
        return annotation_label

    object_key = getattr(export_object, 'object_key', None) or build_object_key(export_object)
    type_name = str(getattr(export_object, 'type_name', '') or '').strip()
    if type_name:
        return f'{object_key} {type_name}'
    return str(object_key)


def build_annotation_color(item_key: int | None, export_object) -> tuple[int, int, int]:
    seed = item_key
    if seed is None:
        seed = getattr(export_object, 'export_id', None)
    if seed is None:
        seed = getattr(export_object, 'object_id', 0)
    seed = int(seed or 0)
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
    return palette[seed % len(palette)]


def _apply_box_padding(min_x: float, min_y: float, max_x: float, max_y: float, padding_factor: float):
    padding = max(0.0, float(padding_factor or 0.0))
    if padding == 0.0:
        return min_x, min_y, max_x, max_y

    width = max_x - min_x
    height = max_y - min_y
    pad_x = width * padding / 2.0
    pad_y = height * padding / 2.0
    return min_x - pad_x, min_y - pad_y, max_x + pad_x, max_y + pad_y


def compute_view_parameters(export_object, camera: PanoramaReference, image_width: int, image_height: int, padding_factor: float = 0.15):
    corners = box_corners(export_object)
    angles = []
    for corner in corners:
        projected = project_to_angles(corner, camera)
        if projected is not None:
            angles.append(projected)

    if len(angles) < 2:
        return None

    sum_sin = sum(math.sin(az) for az, _ in angles)
    sum_cos = sum(math.cos(az) for az, _ in angles)
    sum_el = sum(el for _, el in angles)

    center_az = math.atan2(sum_sin / len(angles), sum_cos / len(angles))
    center_el = sum_el / len(angles)

    cos_el0 = math.cos(center_el)
    sin_el0 = math.sin(center_el)
    cos_az0 = math.cos(center_az)
    sin_az0 = math.sin(center_az)

    max_tan_x = 0.0
    max_tan_y = 0.0

    for az, el in angles:
        cos_e = math.cos(el)
        px = math.sin(az) * cos_e
        py = math.cos(az) * cos_e
        pz = math.sin(el)

        ax = cos_az0 * px - sin_az0 * py
        ay = sin_az0 * px + cos_az0 * py
        az2 = pz

        cx = ax
        cy = cos_el0 * ay + sin_el0 * az2
        cz = -sin_el0 * ay + cos_el0 * az2

        if cy <= 1e-10:
            continue

        max_tan_x = max(max_tan_x, abs(cx / cy))
        max_tan_y = max(max_tan_y, abs(cz / cy))

    if max_tan_x == 0.0 and max_tan_y == 0.0:
        return None

    min_fov = math.radians(5.0)
    max_fov = math.radians(120.0)
    fov_h = 2.0 * math.atan(max_tan_x * (1.0 + padding_factor))
    fov_v = 2.0 * math.atan(max_tan_y * (1.0 + padding_factor))
    fov_h = max(min_fov, min(max_fov, fov_h))
    fov_v = max(min_fov, min(max_fov, fov_v))

    return center_az, center_el, fov_h, fov_v


def extract_rectilinear_crop(
    panorama,
    center_azimuth: float,
    center_elevation: float,
    fov_horizontal_rad: float,
    fov_vertical_rad: float,
    output_size: int = 640,
):
    width = int(output_size)
    height = int(output_size)
    panorama_rgb = _panorama_to_rgb_array(panorama)
    src_h, src_w = panorama_rgb.shape[:2]

    tan_half_fov_h = math.tan(fov_horizontal_rad / 2.0)
    tan_half_fov_v = math.tan(fov_vertical_rad / 2.0)
    cos_el0 = math.cos(center_elevation)
    sin_el0 = math.sin(center_elevation)
    cos_az0 = math.cos(center_azimuth)
    sin_az0 = math.sin(center_azimuth)

    aspect_h = tan_half_fov_h
    aspect_v = tan_half_fov_v

    if aspect_h >= aspect_v:
        render_w = width
        render_h = max(1, int(height * aspect_v / aspect_h))
        offset_x = 0
        offset_y = (height - render_h) // 2
    else:
        render_h = height
        render_w = max(1, int(width * aspect_h / aspect_v))
        offset_x = (width - render_w) // 2
        offset_y = 0

    output = np.zeros((height, width, 3), dtype=np.uint8)

    rv = np.arange(render_h, dtype=np.float32)
    ru = np.arange(render_w, dtype=np.float32)
    ny = (1.0 - 2.0 * rv / float(render_h)) * tan_half_fov_v
    nx = (2.0 * ru / float(render_w) - 1.0) * tan_half_fov_h

    ex = nx[None, :]
    ey = (cos_el0 - sin_el0 * ny)[:, None]
    ez = (sin_el0 + cos_el0 * ny)[:, None]

    px = cos_az0 * ex + sin_az0 * ey
    py = -sin_az0 * ex + cos_az0 * ey
    pz = ez

    dist = np.sqrt(px * px + py * py)
    azimuth = np.arctan2(px, py)
    elevation = np.arctan2(pz, dist)

    src_x = (azimuth / (2.0 * math.pi) + 0.5) * float(src_w)
    src_y = (0.5 - elevation / math.pi) * float(src_h)

    sampled = bilinear_sample_rgb(panorama_rgb, src_x, src_y)
    output[offset_y:offset_y + render_h, offset_x:offset_x + render_w] = sampled
    return rgb_array_to_qimage(output)


def bilinear_sample_rgb(image: np.ndarray, src_x, src_y) -> np.ndarray:
    src_h, src_w = image.shape[:2]

    src_x = np.mod(src_x, float(src_w))
    src_y = np.clip(src_y, 0.0, max(float(src_h) - 1.001, 0.0))

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = (x0 + 1) % src_w
    y1 = np.minimum(y0 + 1, src_h - 1)

    fx = (src_x - x0).astype(np.float32)[..., None]
    fy = (src_y - y0).astype(np.float32)[..., None]
    one_minus_fx = 1.0 - fx
    one_minus_fy = 1.0 - fy

    c00 = image[y0, x0].astype(np.float32)
    c10 = image[y0, x1].astype(np.float32)
    c01 = image[y1, x0].astype(np.float32)
    c11 = image[y1, x1].astype(np.float32)

    top = c00 * one_minus_fx + c10 * fx
    bottom = c01 * one_minus_fx + c11 * fx
    sampled = top * one_minus_fy + bottom * fy
    return np.clip(sampled + 0.5, 0.0, 255.0).astype(np.uint8)


def load_panorama_pixels(file_path: str):
    panorama = QImage(file_path)
    if panorama.isNull():
        return None

    panorama = panorama.convertToFormat(QImage.Format_RGB888)
    rgb_pixels = qimage_to_rgb_array(panorama)
    return LoadedPanorama(
        file_path=file_path,
        image=panorama,
        width=panorama.width(),
        height=panorama.height(),
        rgb_pixels=rgb_pixels,
    )


def read_panorama_image_info(file_path: str):
    reader = QImageReader(file_path)
    size = reader.size()
    if size.isValid():
        return PanoramaImageInfo(
            file_path=file_path,
            width=int(size.width()),
            height=int(size.height()),
        )

    image = QImage(file_path)
    if image.isNull():
        return None
    return PanoramaImageInfo(
        file_path=file_path,
        width=int(image.width()),
        height=int(image.height()),
    )


def _panorama_to_rgb_array(panorama) -> np.ndarray:
    if isinstance(panorama, LoadedPanorama):
        return panorama.rgb_pixels

    if isinstance(panorama, QImage):
        return qimage_to_rgb_array(panorama)

    array = np.asarray(panorama)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError('Panorama muss ein RGB-Bild mit drei Kanaelen sein.')
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def qimage_to_rgb_array(image: QImage) -> np.ndarray:
    if image.format() != QImage.Format_RGB888:
        image = image.convertToFormat(QImage.Format_RGB888)

    bytes_per_line = image.bytesPerLine()
    total_bytes = bytes_per_line * image.height()
    buffer = image.bits()
    buffer.setsize(total_bytes)
    raw = np.frombuffer(bytes(buffer), dtype=np.uint8)
    raw = raw.reshape((image.height(), bytes_per_line))
    rgb = raw[:, : image.width() * 3]
    return np.ascontiguousarray(rgb.reshape((image.height(), image.width(), 3)))


def rgb_array_to_qimage(rgb_array: np.ndarray) -> QImage:
    array = np.asarray(rgb_array)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError('RGB-Array fuer QImage muss die Form (height, width, 3) haben.')
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    contiguous = np.ascontiguousarray(array)
    height, width = contiguous.shape[:2]
    image = QImage(contiguous.data, width, height, int(contiguous.strides[0]), QImage.Format_RGB888)
    return image.copy()


def box_corners(export_object):
    b = export_object.box
    x0, y0, z0 = b.min.x, b.min.y, b.min.z
    x1, y1, z1 = b.max.x, b.max.y, b.max.z
    return [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
