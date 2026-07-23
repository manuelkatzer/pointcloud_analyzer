# -*- coding: utf-8 -*-
import os

from qgis.PyQt.QtCore import QVariant
from qgis.core import QgsEditorWidgetSetup, QgsField


def ensure_attachment_field(layer, field_name: str) -> int:
    field_idx = layer.fields().lookupField(field_name)
    if field_idx >= 0:
        return field_idx

    provider = layer.dataProvider()
    if not provider.addAttributes([QgsField(field_name, QVariant.String)]):
        raise ValueError(f"Konnte Feld '{field_name}' nicht anlegen.")

    layer.updateFields()
    field_idx = layer.fields().lookupField(field_name)
    if field_idx < 0:
        raise ValueError(f"Feld '{field_name}' wurde angelegt, ist aber nicht verfuegbar.")
    return field_idx


def configure_attachment_widget(layer, field_idx: int, default_root: str = '', use_relative_storage: bool = False):
    config = {
        'FileWidget': True,
        'FileWidgetButton': True,
        'UseLink': False,
        'FullUrl': False,
        'DefaultRoot': default_root,
        'RelativeStorage': 1 if use_relative_storage else 0,
        'StorageMode': 0,
        'DocumentViewer': 1,
        'DocumentViewerWidth': 640,
        'DocumentViewerHeight': 480,
    }
    layer.setEditorWidgetSetup(field_idx, QgsEditorWidgetSetup('ExternalResource', config))


def _refresh_detection_form(layer):
    """Re-apply detection form setup so newly added attachment fields are visible as widgets."""
    has_detection_fields = all(
        layer.fields().lookupField(field_name) >= 0
        for field_name in ('category', 'type', 'min_z', 'max_z', 'diameter')
    )
    if not has_detection_fields:
        return

    try:
        from ..ui.detection_form import configure_detection_form
    except ImportError:
        return

    configure_detection_form(layer)


def normalize_attachment_path(file_path: str) -> str:
    normalized = os.path.expandvars(os.path.expanduser(str(file_path).strip()))
    if not normalized:
        return ''
    return os.path.normpath(os.path.abspath(normalized))


def _to_relative_attachment_path(file_path: str, root_path: str) -> str:
    try:
        return os.path.normpath(os.path.relpath(file_path, root_path))
    except ValueError as exc:
        raise ValueError(
            f"Relativer Pfad fuer '{file_path}' konnte nicht relativ zu '{root_path}' bestimmt werden."
        ) from exc


def attach_file_paths(
    layer,
    field_name: str,
    path_by_feature_id: dict[int, str],
    clear_missing: bool = False,
    store_relative: bool = False,
    relative_root: str | None = None,
):
    field_idx = ensure_attachment_field(layer, field_name)
    _refresh_detection_form(layer)

    normalized_root = ''
    if store_relative:
        normalized_root = normalize_attachment_path(relative_root or '')
        if not normalized_root:
            raise ValueError('Fuer relative Bildpfade wird ein gueltiger Basisordner benoetigt.')

    configure_attachment_widget(
        layer,
        field_idx,
        default_root=normalized_root,
        use_relative_storage=store_relative,
    )

    started_editing = False
    if not layer.isEditable():
        if not layer.startEditing():
            raise ValueError('Layer konnte nicht in den Bearbeitungsmodus versetzt werden.')
        started_editing = True

    if clear_missing:
        for feature in layer.getFeatures():
            layer.changeAttributeValue(int(feature.id()), field_idx, None)

    for feature_id, file_path in path_by_feature_id.items():
        normalized_path = normalize_attachment_path(file_path)
        if store_relative:
            normalized_path = _to_relative_attachment_path(normalized_path, normalized_root)
        layer.changeAttributeValue(int(feature_id), field_idx, normalized_path)

    if started_editing:
        if not layer.commitChanges():
            errors = '; '.join(layer.commitErrors()) if hasattr(layer, 'commitErrors') else ''
            raise ValueError(f'Layer-Aenderungen konnten nicht gespeichert werden. {errors}'.strip())

    layer.triggerRepaint()
    return field_idx
