# -*- coding: utf-8 -*-
import os
import re
import unicodedata


EXPORT_KIND_2D_PROJECTION = '2d_projection'
EXPORT_KIND_PANORAMA_ANNOTATION = 'panorama_annotation'
EXPORT_KIND_PANORAMA_CROP = 'panorama_crop'
EXPORT_KIND_TRAINING_2D_PROJECTION = 'training_2d_projection'
EXPORT_KIND_POINT_SUBSET = 'point_subset'
EXPORT_KIND_POINTCLOUD_PROJECTION_VIEWS = 'pointcloud_projection_views'
EXPORT_KIND_POINTCLOUD_LOCAL_COORDINATES = 'pointcloud_local_coordinates'


def build_object_key(export_object=None, export_id: int | None = None) -> str:
    if export_id is None:
        if isinstance(export_object, int):
            export_id = export_object
        else:
            export_id = getattr(export_object, 'export_id', None)
    if export_id is None:
        export_id = getattr(export_object, 'object_id')
    return f'obj_{int(export_id):04d}'


def build_object_export_file_name(
    export_object,
    export_kind: str,
    extension: str,
    source_name: str | None = None,
    prefix: str | None = None,
) -> str:
    parts = []
    prefix_part = _sanitize_name_part(prefix, fallback='')
    if prefix_part:
        parts.append(prefix_part)

    parts.append(build_object_key(export_object))
    parts.append(_sanitize_name_part(export_kind, fallback='export'))

    source_stem = build_source_stem(source_name)
    if source_stem:
        parts.append(source_stem)

    return f'{"__".join(parts)}.{_normalize_extension(extension)}'


def build_object_export_file_path(
    output_folder: str,
    export_object,
    export_kind: str,
    extension: str,
    source_name: str | None = None,
    prefix: str | None = None,
) -> str:
    return os.path.join(
        output_folder,
        build_object_export_file_name(
            export_object,
            export_kind,
            extension,
            source_name=source_name,
            prefix=prefix,
        ),
    )


def build_panorama_export_file_name(
    export_kind: str,
    extension: str,
    source_name: str | None,
    prefix: str | None = None,
) -> str:
    parts = []
    prefix_part = _sanitize_name_part(prefix, fallback='')
    if prefix_part:
        parts.append(prefix_part)

    parts.append(_sanitize_name_part(export_kind, fallback='export'))

    source_stem = build_source_stem(source_name)
    if source_stem:
        parts.append(source_stem)

    return f'{"__".join(parts)}.{_normalize_extension(extension)}'


def build_source_stem(source_name: str | None) -> str:
    if not source_name:
        return ''
    stem = os.path.splitext(os.path.basename(str(source_name).strip()))[0]
    return _sanitize_name_part(stem, fallback='')


def _normalize_extension(extension: str) -> str:
    cleaned = str(extension or '').strip().lstrip('.').lower()
    return _sanitize_name_part(cleaned, fallback='dat')


def _sanitize_name_part(value, fallback: str = 'unnamed') -> str:
    text = str(value or '').strip()
    if not text:
        return fallback

    text = (
        unicodedata.normalize('NFKD', text.replace('\u00df', 'ss'))
        .encode('ascii', 'ignore')
        .decode('ascii')
    )
    sanitized = re.sub(r'[<>:"/\\|?*]+', '_', text).strip()
    sanitized = sanitized.replace(' ', '_')
    sanitized = sanitized.strip('._')
    return sanitized or fallback
