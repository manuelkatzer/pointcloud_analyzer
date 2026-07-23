# -*- coding: utf-8 -*-
import os
import re

from qgis.core import QgsFeature, QgsFeatureSource

from .model import ExportBox, ExportBoxPoint, ExportSource, ExportedObject, ObjectDimensions, SceneObjectManifest


UNSPECIFIED_VALUES = {'', 'Unbestimmt', 'None', None}


def sanitize_file_name(name: str) -> str:
    sanitized = re.sub(r'[<>:"/\\|?*]+', '_', (name or '').strip())
    return sanitized[:80] or 'unnamed'


def build_manifest(features, source_name: str) -> SceneObjectManifest:
    export_objects = [feature_to_export_object(feature) for feature in features]
    return SceneObjectManifest(
        source=ExportSource(file=source_name),
        objects=export_objects,
    )


def feature_source_name(source: QgsFeatureSource) -> str:
    source_name = _call_if_present(source, 'sourceName')
    source_path = _call_if_present(source, 'source')

    if source_path:
        return os.path.basename(source_path)
    if source_name:
        return source_name

    fields = _call_if_present(source, 'fields')
    if fields is not None and hasattr(fields, 'lookupField') and fields.lookupField('id') >= 0:
        return 'detection_objects'

    return 'objects'


def feature_to_export_object(feature: QgsFeature) -> ExportedObject:
    geometry = feature.geometry()
    if geometry is None or geometry.isEmpty():
        raise ValueError('Feature hat keine Geometrie.')

    bbox = geometry.boundingBox()
    min_z = _coerce_float(feature, 'min_z')
    max_z = _coerce_float(feature, 'max_z')
    if max_z is None:
        height = _coerce_float(feature, 'height')
        max_z = min_z + height if min_z is not None and height is not None else None

    if min_z is None or max_z is None:
        raise ValueError('Feature benoetigt Attribute min_z und max_z oder height.')

    width = float(bbox.width())
    depth = float(bbox.height())
    height = float(max_z - min_z)

    object_id = _coerce_int(feature, 'id', fallback=int(feature.id()))
    box_id = _coerce_int(feature, 'box_id', fallback=object_id)
    category = _coerce_str(feature, 'category')
    sub_type_raw = _coerce_str(feature, 'type')
    sub_type = None if sub_type_raw in UNSPECIFIED_VALUES else sub_type_raw
    type_name = sub_type or category or 'Unbestimmt'

    return ExportedObject(
        object_id=object_id,
        box_id=box_id,
        category=category,
        sub_type=sub_type,
        type_name=type_name,
        box=ExportBox(
            min=ExportBoxPoint(float(bbox.xMinimum()), float(bbox.yMinimum()), float(min_z)),
            max=ExportBoxPoint(float(bbox.xMaximum()), float(bbox.yMaximum()), float(max_z)),
        ),
        dimensions=ObjectDimensions(
            height=height,
            width=width,
            depth=depth,
        ),
    )


def _call_if_present(obj, method_name: str):
    method = getattr(obj, method_name, None)
    if callable(method):
        return method()
    return None


def _coerce_float(feature: QgsFeature, field_name: str):
    idx = feature.fields().lookupField(field_name)
    if idx < 0:
        return None

    value = feature.attribute(idx)
    if value in (None, ''):
        return None
    return float(value)


def _coerce_int(feature: QgsFeature, field_name: str, fallback: int):
    idx = feature.fields().lookupField(field_name)
    if idx < 0:
        return fallback

    value = feature.attribute(idx)
    if value in (None, ''):
        return fallback
    return int(value)


def _coerce_str(feature: QgsFeature, field_name: str):
    idx = feature.fields().lookupField(field_name)
    if idx < 0:
        return None

    value = feature.attribute(idx)
    if value is None:
        return None

    value = str(value).strip()
    return value or None
