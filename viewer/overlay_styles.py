# -*- coding: utf-8 -*-
"""Resolve overlay colors from QGIS layer renderers.

Maps a feature through its layer's renderer (single symbol,
categorized or graduated) to an RGBA tuple for the 3D viewer.  All
QGIS calls are wrapped defensively because renderers and symbols are
frequently swapped or partially mocked in tests; every helper degrades
to its ``fallback``/default instead of raising.
"""

from qgis.PyQt.QtGui import QColor


def rgba_tuple(color, opacity=1.0, fallback=None):
    """Convert any QColor-compatible value to an (r, g, b, a) float tuple."""
    if color is None:
        return fallback
    if not isinstance(color, QColor):
        try:
            color = QColor(color)
        except Exception:
            return fallback
    if not color.isValid():
        return fallback
    alpha = max(0.0, min(1.0, float(color.alphaF()) * float(opacity)))
    return (
        float(color.redF()),
        float(color.greenF()),
        float(color.blueF()),
        alpha,
    )


def rgba_hex(rgba):
    """Format an (r, g, b, a) float tuple as a ``#aarrggbb`` hex string."""
    if rgba is None:
        return ''
    try:
        color = QColor.fromRgbF(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    except Exception:
        return ''
    return color.name(QColor.HexArgb)


def symbol_rgba(symbol, fallback):
    """RGBA of a QgsSymbol-like object, honouring its opacity."""
    if symbol is None:
        return fallback
    color = None
    color_getter = getattr(symbol, 'color', None)
    if callable(color_getter):
        try:
            color = color_getter()
        except Exception:
            color = None
    opacity_getter = getattr(symbol, 'opacity', None)
    if callable(opacity_getter):
        try:
            opacity = opacity_getter()
        except Exception:
            opacity = 1.0
    elif opacity_getter is None:
        opacity = 1.0
    else:
        opacity = opacity_getter
    rgba = rgba_tuple(color, opacity=opacity, fallback=None)
    return rgba if rgba is not None else fallback


def renderer_method_result(renderer, method_name, default=None):
    """Call a renderer method defensively, returning ``default`` on failure."""
    method = getattr(renderer, method_name, None)
    if not callable(method):
        return default
    try:
        return method()
    except Exception:
        return default


def feature_attribute_value(feature, field_name):
    """Attribute value of a feature, or ``None`` when missing/unreadable."""
    if feature is None or not field_name:
        return None
    try:
        fields = feature.fields()
    except Exception:
        fields = None
    if fields is not None:
        lookup = getattr(fields, 'lookupField', None)
        if callable(lookup):
            try:
                if lookup(field_name) < 0:
                    return None
            except Exception:
                pass
    attribute_getter = getattr(feature, 'attribute', None)
    if callable(attribute_getter):
        try:
            return attribute_getter(field_name)
        except Exception:
            pass
    try:
        return feature[field_name]
    except Exception:
        return None


def match_renderer_value(feature_value, renderer_value):
    """Loose comparison used by categorized renderers (lists, str-coercion)."""
    if isinstance(renderer_value, (list, tuple, set, frozenset)):
        return any(match_renderer_value(feature_value, value) for value in renderer_value)
    return feature_value == renderer_value or str(feature_value) == str(renderer_value)


def categorized_symbol_for_feature(renderer, feature):
    """Symbol of the matching category of a QgsCategorizedSymbolRenderer."""
    class_attribute = renderer_method_result(renderer, 'classAttribute', '')
    feature_value = feature_attribute_value(feature, class_attribute)
    if feature_value is None:
        return None

    for category in renderer_method_result(renderer, 'categories', []) or []:
        value_getter = getattr(category, 'value', None)
        symbol_getter = getattr(category, 'symbol', None)
        render_state_getter = getattr(category, 'renderState', None)
        try:
            render_state = render_state_getter() if callable(render_state_getter) else True
        except Exception:
            render_state = True
        if not render_state:
            continue
        try:
            category_value = value_getter() if callable(value_getter) else value_getter
        except Exception:
            continue
        if match_renderer_value(feature_value, category_value):
            try:
                return symbol_getter() if callable(symbol_getter) else symbol_getter
            except Exception:
                return None
    return None


def graduated_symbol_for_feature(renderer, feature):
    """Symbol of the matching range of a QgsGraduatedSymbolRenderer."""
    class_attribute = renderer_method_result(renderer, 'classAttribute', '')
    feature_value = feature_attribute_value(feature, class_attribute)
    if feature_value is None:
        return None
    try:
        numeric_value = float(feature_value)
    except Exception:
        return None

    for value_range in renderer_method_result(renderer, 'ranges', []) or []:
        lower_getter = getattr(value_range, 'lowerValue', None)
        upper_getter = getattr(value_range, 'upperValue', None)
        symbol_getter = getattr(value_range, 'symbol', None)
        render_state_getter = getattr(value_range, 'renderState', None)
        try:
            render_state = render_state_getter() if callable(render_state_getter) else True
        except Exception:
            render_state = True
        if not render_state:
            continue
        try:
            lower_value = float(lower_getter() if callable(lower_getter) else lower_getter)
            upper_value = float(upper_getter() if callable(upper_getter) else upper_getter)
        except Exception:
            continue
        if lower_value <= numeric_value <= upper_value:
            try:
                return symbol_getter() if callable(symbol_getter) else symbol_getter
            except Exception:
                return None
    return None


def safe_renderer_symbol_for_feature(renderer, feature):
    """Best-effort symbol lookup across all supported renderer types."""
    if renderer is None:
        return None

    renderer_type = renderer_method_result(renderer, 'type', '')
    renderer_type = str(renderer_type or '').lower()

    if renderer_type == 'categorizedsymbol':
        symbol = categorized_symbol_for_feature(renderer, feature)
        if symbol is not None:
            return symbol
    elif renderer_type == 'graduatedsymbol':
        symbol = graduated_symbol_for_feature(renderer, feature)
        if symbol is not None:
            return symbol

    symbol = renderer_method_result(renderer, 'symbol', None)
    if symbol is not None:
        return symbol

    symbols = renderer_method_result(renderer, 'symbols', None)
    if symbols:
        return symbols[0]
    return None


def feature_style_rgba(layer, feature, fallback):
    """RGBA the layer's renderer assigns to a feature, or ``fallback``."""
    renderer = getattr(layer, 'renderer', None)
    if callable(renderer):
        try:
            renderer = renderer()
        except Exception:
            renderer = None

    symbol = safe_renderer_symbol_for_feature(renderer, feature)
    rgba = symbol_rgba(symbol, fallback)
    if rgba is not None:
        return rgba

    if renderer is not None:
        rgba = symbol_rgba(getattr(renderer, 'symbol', lambda: None)(), fallback)
        if rgba is not None:
            return rgba

    return fallback
