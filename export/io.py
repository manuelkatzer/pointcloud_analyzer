# -*- coding: utf-8 -*-
import ast
import csv
import json
import math
import re

from .model import (
    ExportBox,
    ExportBoxPoint,
    ExportSource,
    ExportedObject,
    ObjectDimensions,
    SceneObjectManifest,
)


def write_manifest_json(manifest: SceneObjectManifest, file_path: str):
    with open(file_path, 'w', encoding='utf-8') as handle:
        json.dump(manifest.to_dict(), handle, indent=2, ensure_ascii=False)


def read_manifest_json(file_path: str) -> SceneObjectManifest:
    with open(file_path, 'r', encoding='utf-8') as handle:
        return parse_manifest_json(handle.read(), source_name=file_path)


def parse_manifest_json(text: str, source_name: str = '') -> SceneObjectManifest:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = json.loads(_normalize_json_like_text(text))

    if _looks_like_scene_object_manifest(payload):
        return manifest_from_dict(payload)
    if _looks_like_potree_project(payload):
        return manifest_from_potree_dict(payload, source_name=source_name)

    raise ValueError('Datei ist weder ein Szenenobjekt-Manifest noch ein unterstuetztes Potree-Projekt.')


def manifest_from_dict(payload: dict) -> SceneObjectManifest:
    if not isinstance(payload, dict):
        raise ValueError('Manifest muss ein JSON-Objekt sein.')

    source_payload = payload.get('source') or {}
    objects_payload = payload.get('objects') or []

    if not isinstance(source_payload, dict):
        raise ValueError('Manifest-Feld source ist ungueltig.')
    if not isinstance(objects_payload, list):
        raise ValueError('Manifest-Feld objects ist ungueltig.')

    return SceneObjectManifest(
        version=str(payload.get('version') or ''),
        source=ExportSource(
            file=str(source_payload.get('file') or ''),
        ),
        objects=[_manifest_object_from_dict(item, index) for index, item in enumerate(objects_payload, start=1)],
    )


def manifest_from_potree_dict(payload: dict, source_name: str = '') -> SceneObjectManifest:
    if not isinstance(payload, dict):
        raise ValueError('Potree-Projekt muss ein JSON-Objekt sein.')

    volumes = payload.get('volumes') or []
    if not isinstance(volumes, list):
        raise ValueError('Potree-Feld volumes ist ungueltig.')

    objects = []
    for index, volume in enumerate(volumes, start=1):
        if not isinstance(volume, dict):
            continue
        if str(volume.get('type') or '') != 'BoxVolume':
            continue
        objects.append(_potree_volume_to_object(volume, index))

    if not objects:
        raise ValueError('Potree-Projekt enthaelt keine BoxVolume-Eintraege.')

    return SceneObjectManifest(
        version='potree-1.7',
        source=ExportSource(file=source_name or str(payload.get('type') or 'Potree')),
        objects=objects,
    )


def write_manifest_csv(manifest: SceneObjectManifest, file_path: str):
    with open(file_path, 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle, delimiter=';')
        writer.writerow([
            'ObjectId', 'BoxId', 'Category', 'SubType', 'Type',
            'Height', 'Width', 'Depth',
            'MinX', 'MinY', 'MinZ', 'MaxX', 'MaxY', 'MaxZ',
        ])

        for obj in manifest.objects:
            writer.writerow([
                obj.object_id,
                obj.box_id,
                obj.category or '',
                obj.sub_type or '',
                obj.type_name or '',
                obj.dimensions.height,
                obj.dimensions.width,
                obj.dimensions.depth,
                obj.box.min.x,
                obj.box.min.y,
                obj.box.min.z,
                obj.box.max.x,
                obj.box.max.y,
                obj.box.max.z,
            ])


def _looks_like_scene_object_manifest(payload: dict) -> bool:
    return isinstance(payload, dict) and isinstance(payload.get('objects'), list)


def _looks_like_potree_project(payload: dict) -> bool:
    return isinstance(payload, dict) and str(payload.get('type') or '') == 'Potree' and isinstance(payload.get('volumes'), list)


def _normalize_json_like_text(text: str) -> str:
    normalized = _strip_json_comments(text)
    normalized = _replace_single_quoted_strings(normalized)
    normalized = _quote_unquoted_keys(normalized)
    normalized = re.sub(r'\bundefined\b', 'null', normalized)
    normalized = re.sub(r',(?=\s*[}\]])', '', normalized)
    return normalized


def _strip_json_comments(text: str) -> str:
    result = []
    in_string = False
    string_delim = ''
    escaped = False
    i = 0
    length = len(text)

    while i < length:
        char = text[i]
        next_char = text[i + 1] if i + 1 < length else ''

        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == string_delim:
                in_string = False
            i += 1
            continue

        if char in ('"', "'"):
            in_string = True
            string_delim = char
            result.append(char)
            i += 1
            continue

        if char == '/' and next_char == '/':
            i += 2
            while i < length and text[i] not in '\r\n':
                i += 1
            continue

        if char == '/' and next_char == '*':
            i += 2
            while i + 1 < length and not (text[i] == '*' and text[i + 1] == '/'):
                i += 1
            i += 2
            continue

        result.append(char)
        i += 1

    return ''.join(result)


def _replace_single_quoted_strings(text: str) -> str:
    pattern = re.compile(r"'([^'\\]*(?:\\.[^'\\]*)*)'")

    def repl(match):
        literal = match.group(0)
        return json.dumps(ast.literal_eval(literal), ensure_ascii=False)

    return pattern.sub(repl, text)


def _quote_unquoted_keys(text: str) -> str:
    pattern = re.compile(r'([\{,]\s*)([A-Za-z_$][A-Za-z0-9_$-]*)(\s*:)')
    return pattern.sub(r'\1"\2"\3', text)


def _manifest_object_from_dict(payload: dict, index: int) -> ExportedObject:
    if not isinstance(payload, dict):
        raise ValueError(f'Objekt #{index} ist ungueltig.')

    box_payload = payload.get('box') or {}
    dimensions_payload = payload.get('dimensions') or {}

    if not isinstance(box_payload, dict):
        raise ValueError(f'Objekt #{index}: box ist ungueltig.')
    if not isinstance(dimensions_payload, dict):
        raise ValueError(f'Objekt #{index}: dimensions ist ungueltig.')

    category = _optional_str(payload.get('category'))
    sub_type = _optional_str(payload.get('subType'))
    type_name = _optional_str(payload.get('type')) or sub_type or category or 'Unbestimmt'

    export_object = ExportedObject(
        object_id=_required_int(payload, 'objectId', index),
        box_id=_required_int(payload, 'boxId', index),
        category=category,
        sub_type=sub_type,
        type_name=type_name,
        box=ExportBox(
            min=_box_point_from_dict(box_payload.get('min'), index, 'min'),
            max=_box_point_from_dict(box_payload.get('max'), index, 'max'),
        ),
        dimensions=ObjectDimensions(
            height=_required_float(dimensions_payload, 'height', index, 'dimensions'),
            width=_required_float(dimensions_payload, 'width', index, 'dimensions'),
            depth=_required_float(dimensions_payload, 'depth', index, 'dimensions'),
        ),
        image=_optional_str(payload.get('image')),
        predicted_category=_optional_str(payload.get('predictedCategory')),
        predicted_sub_type=_optional_str(payload.get('predictedSubType')),
        confidence=_optional_float(payload.get('confidence'), index, 'confidence'),
    )
    export_id = _optional_int(payload.get('exportId'), index, 'exportId')
    if export_id is not None:
        export_object.export_id = export_id
    return export_object


def _potree_volume_to_object(payload: dict, index: int) -> ExportedObject:
    position = _require_float_list(payload.get('position'), 3, index, 'position')
    scale = _require_float_list(payload.get('scale'), 3, index, 'scale')
    rotation = _require_float_list(payload.get('rotation'), 3, index, 'rotation')

    center_x, center_y, center_z = position
    width, depth, height = [abs(value) for value in scale]
    angle = rotation[2]

    half_w = width / 2.0
    half_d = depth / 2.0
    corners = [
        _rotate_xy(-half_w, -half_d, angle, center_x, center_y),
        _rotate_xy(half_w, -half_d, angle, center_x, center_y),
        _rotate_xy(half_w, half_d, angle, center_x, center_y),
        _rotate_xy(-half_w, half_d, angle, center_x, center_y),
    ]

    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    min_z = center_z - height / 2.0
    max_z = center_z + height / 2.0
    name = _optional_str(payload.get('name')) or 'Volume'
    uuid = _optional_str(payload.get('uuid'))

    return ExportedObject(
        object_id=index,
        box_id=index,
        category='Unbestimmt',
        sub_type=name,
        type_name=name,
        box=ExportBox(
            min=ExportBoxPoint(min(xs), min(ys), min_z),
            max=ExportBoxPoint(max(xs), max(ys), max_z),
        ),
        dimensions=ObjectDimensions(
            height=height,
            width=width,
            depth=depth,
        ),
        image=None,
        predicted_category=None,
        predicted_sub_type=uuid,
        confidence=None,
    )


def _rotate_xy(local_x: float, local_y: float, angle: float, center_x: float, center_y: float):
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return (
        center_x + local_x * cos_a - local_y * sin_a,
        center_y + local_x * sin_a + local_y * cos_a,
    )


def _require_float_list(value, expected_len: int, index: int, field_name: str):
    if not isinstance(value, list) or len(value) < expected_len:
        raise ValueError(f'Objekt #{index}: Feld {field_name} ist ungueltig.')
    try:
        return [float(value[pos]) for pos in range(expected_len)]
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Objekt #{index}: Feld {field_name} enthaelt keine Zahlen.') from exc


def _box_point_from_dict(payload: dict, index: int, name: str) -> ExportBoxPoint:
    if not isinstance(payload, dict):
        raise ValueError(f'Objekt #{index}: box.{name} ist ungueltig.')
    return ExportBoxPoint(
        x=_required_float(payload, 'x', index, f'box.{name}'),
        y=_required_float(payload, 'y', index, f'box.{name}'),
        z=_required_float(payload, 'z', index, f'box.{name}'),
    )


def _required_int(payload: dict, key: str, index: int) -> int:
    value = payload.get(key)
    if value in (None, ''):
        raise ValueError(f'Objekt #{index}: Pflichtfeld {key} fehlt.')
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Objekt #{index}: Feld {key} ist keine ganze Zahl.') from exc


def _required_float(payload: dict, key: str, index: int, scope: str) -> float:
    value = payload.get(key)
    if value in (None, ''):
        raise ValueError(f'Objekt #{index}: Pflichtfeld {scope}.{key} fehlt.')
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Objekt #{index}: Feld {scope}.{key} ist keine Zahl.') from exc


def _optional_float(value, index: int, field_name: str):
    if value in (None, ''):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Objekt #{index}: Feld {field_name} ist keine Zahl.') from exc


def _optional_int(value, index: int, field_name: str):
    if value in (None, ''):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Objekt #{index}: Feld {field_name} ist keine ganze Zahl.') from exc


def _optional_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None
