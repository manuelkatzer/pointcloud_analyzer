# -*- coding: utf-8 -*-
from qgis.core import QgsEditorWidgetSetup

from ..detection.categories import ALL_TYPES, ObjectCategory


EDITABLE_FIELDS = {'category', 'type', 'min_z', 'max_z', 'diameter'}


def configure_detection_form(layer):
    """Configure detection layers for editable category/type dropdowns."""
    fields = layer.fields()

    form_config = layer.editFormConfig()
    for i in range(fields.count()):
        name = fields.at(i).name()
        form_config.setReadOnly(i, name not in EDITABLE_FIELDS)
    layer.setEditFormConfig(form_config)

    cat_idx = fields.lookupField('category')
    if cat_idx >= 0:
        cat_map = [{value: value} for value in ObjectCategory.ALL]
        layer.setEditorWidgetSetup(
            cat_idx,
            QgsEditorWidgetSetup('ValueMap', {'map': cat_map}),
        )

    type_idx = fields.lookupField('type')
    if type_idx >= 0:
        type_map = [{value: value} for value in ALL_TYPES]
        layer.setEditorWidgetSetup(
            type_idx,
            QgsEditorWidgetSetup('ValueMap', {'map': type_map}),
        )
