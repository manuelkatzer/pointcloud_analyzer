# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import importlib
import json
import math
import os
import re
from typing import Any, Callable


_SANITIZE_PATTERN = re.compile(r'[^0-9A-Za-z]+')
_MAX_WARNING_COUNT = 25
_PSET_KWARGS_CACHE: dict[int, dict[str, Any] | None] = {}
_TYPE_PSET_CACHE: dict[int, dict[str, Any]] = {}
_DIMENSION_PRODUCT_ATTRS = (
    'OverallHeight',
    'OverallWidth',
    'OverallDepth',
    'Radius',
    'Diameter',
    'NominalDiameter',
    'NominalRadius',
    'Length',
    'Thickness',
    'Width',
    'Depth',
    'Height',
)
_DIMENSION_ATTRIBUTE_HINTS = {
    'radius': ('radius', 'nominalradius'),
    'diameter': (
        'diameter',
        'nominaldiameter',
        'overalldiameter',
        'ifc_pset_dimensions_diameter',
        'ifc_pset_dimensions_nominaldiameter',
    ),
    'width': (
        'overallwidth',
        'width',
        'nominalwidth',
        'ifc_bbox_width',
    ),
    'depth': (
        'overalldepth',
        'depth',
        'thickness',
        'nominaldepth',
        'ifc_bbox_depth',
    ),
    'height': (
        'overallheight',
        'height',
        'length',
        'nominalheight',
        'ifc_bbox_height',
    ),
}
_DIMENSION_HINT_NAMES = frozenset(
    name
    for values in _DIMENSION_ATTRIBUTE_HINTS.values()
    for name in values
)


class IfcDependencyError(RuntimeError):
    """Raised when the IFC runtime backend is not available."""


class IfcImportError(RuntimeError):
    """Raised when IFC content cannot be parsed into importable objects."""


class IfcImportCancelledError(IfcImportError):
    """Raised when the import is cancelled by the caller."""


@dataclass(frozen=True)
class IfcBoundingBox:
    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    @property
    def width(self) -> float:
        return max(0.0, float(self.max_x - self.min_x))

    @property
    def depth(self) -> float:
        return max(0.0, float(self.max_y - self.min_y))

    @property
    def height(self) -> float:
        return max(0.0, float(self.max_z - self.min_z))

    @property
    def diameter(self) -> float:
        return max(self.width, self.depth)

    @property
    def center_x(self) -> float:
        return float((self.min_x + self.max_x) / 2.0)

    @property
    def center_y(self) -> float:
        return float((self.min_y + self.max_y) / 2.0)


@dataclass(frozen=True)
class ImportedIfcObject:
    object_id: int
    global_id: str | None
    ifc_class: str
    display_type: str
    bbox: IfcBoundingBox
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IfcImportResult:
    file_path: str
    objects: list[ImportedIfcObject]
    total_products: int
    skipped_products: int
    warnings: tuple[str, ...] = ()
    georeferencing: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _IfcModules:
    ifcopenshell: Any
    geom: Any
    util_element: Any
    util_placement: Any


def read_ifc_objects(
    file_path: str,
    *,
    is_canceled: Callable[[], bool] | None = None,
    report_progress: Callable[[int, int], None] | None = None,
) -> IfcImportResult:
    modules = _require_ifc_modules()

    try:
        model = modules.ifcopenshell.open(file_path)
    except Exception as exc:
        raise IfcImportError(f'IFC-Datei konnte nicht geoeffnet werden: {exc}') from exc

    georeferencing = _extract_georeferencing(model, modules.util_placement)

    products = tuple(model.by_type('IfcProduct') or ())
    if not products:
        raise IfcImportError('IFC-Datei enthaelt keine IfcProduct-Elemente.')

    settings = _create_geometry_settings(modules.geom)
    precomputed_bboxes: dict[int, IfcBoundingBox] = {}
    unresolved_products = []
    total = len(products)

    for index, product in enumerate(products, start=1):
        if callable(is_canceled) and is_canceled():
            raise IfcImportCancelledError('IFC-Import wurde abgebrochen.')

        step_id = _entity_step_id(product)
        bbox = _resolve_product_bbox(
            product,
            settings,
            modules,
            _build_fast_dimension_attributes(product, modules.util_element),
            None,
            geometry_iterator_ready=False,
            allow_geometry=False,
        )
        if bbox is not None and step_id is not None:
            precomputed_bboxes[step_id] = bbox
        elif getattr(product, 'Representation', None) is not None:
            unresolved_products.append(product)

        if callable(report_progress):
            report_progress(index, total * 2)

    geometry_bboxes = _collect_geometry_bboxes(model, unresolved_products, settings, modules.geom)
    if geometry_bboxes:
        precomputed_bboxes.update(geometry_bboxes)

    imported_objects: list[ImportedIfcObject] = []
    warnings: list[str] = []
    for index, product in enumerate(products, start=1):
        if callable(is_canceled) and is_canceled():
            raise IfcImportCancelledError('IFC-Import wurde abgebrochen.')

        if callable(report_progress):
            report_progress(total + index, total * 2)

        imported = _import_single_product(
            product,
            len(imported_objects) + 1,
            file_path,
            settings,
            modules,
            precomputed_bboxes.get(_entity_step_id(product)),
            geometry_iterator_ready=bool(geometry_bboxes),
            warnings=warnings,
        )
        if imported is not None:
            imported_objects.append(imported)

    if not imported_objects:
        raise IfcImportError(
            'Es konnten keine importierbaren IFC-Objekte mit auswertbarer 3D-Ausdehnung gefunden werden.'
        )

    return IfcImportResult(
        file_path=file_path,
        objects=imported_objects,
        total_products=total,
        skipped_products=max(total - len(imported_objects), 0),
        warnings=tuple(warnings),
        georeferencing=georeferencing,
    )


def _require_ifc_modules() -> _IfcModules:
    try:
        ifcopenshell = importlib.import_module('ifcopenshell')
        geom = importlib.import_module('ifcopenshell.geom')
        util_element = importlib.import_module('ifcopenshell.util.element')
        util_placement = importlib.import_module('ifcopenshell.util.placement')
    except ModuleNotFoundError as exc:
        raise IfcDependencyError(
            'Die Python-Bibliothek ifcopenshell ist nicht verfuegbar. '
            'Installiere ifcopenshell in der QGIS/PyQGIS-Umgebung, um IFC-Dateien zu importieren.'
        ) from exc

    return _IfcModules(
        ifcopenshell=ifcopenshell,
        geom=geom,
        util_element=util_element,
        util_placement=util_placement,
    )


def _create_geometry_settings(geom_module):
    try:
        settings = geom_module.settings()
    except Exception as exc:
        raise IfcImportError(f'IFC-Geometrie-Backend konnte nicht initialisiert werden: {exc}') from exc

    _set_ifc_setting(settings, 'USE_WORLD_COORDS', True)
    _set_ifc_setting(settings, 'SEW_SHELLS', False)
    _set_ifc_setting(settings, 'DISABLE_OPENING_SUBTRACTIONS', True)
    return settings


def _extract_georeferencing(model, util_placement_module) -> dict[str, Any]:
    info: dict[str, Any] = {}

    schema = getattr(model, 'schema', None)
    if callable(schema):
        try:
            schema = schema()
        except Exception:
            schema = None
    schema_text = _optional_text(schema)
    if schema_text:
        info['schema'] = schema_text

    projected_crs = next(iter(_safe_by_type(model, 'IfcProjectedCRS')), None)
    if projected_crs is not None:
        name = _optional_text(getattr(projected_crs, 'Name', None))
        description = _optional_text(getattr(projected_crs, 'Description', None))
        map_unit = _optional_text(getattr(getattr(projected_crs, 'MapUnit', None), 'Name', None))
        if name:
            info['projected_crs_name'] = name
        if description:
            info['projected_crs_description'] = description
        if map_unit:
            info['projected_map_unit'] = map_unit

    map_conversion = next(iter(_safe_by_type(model, 'IfcMapConversion')), None)
    if map_conversion is not None:
        info['has_map_conversion'] = True
        eastings = _finite_float(getattr(map_conversion, 'Eastings', None))
        northings = _finite_float(getattr(map_conversion, 'Northings', None))
        orthogonal_height = _finite_float(getattr(map_conversion, 'OrthogonalHeight', None))
        x_axis_abscissa = _finite_float(getattr(map_conversion, 'XAxisAbscissa', None))
        x_axis_ordinate = _finite_float(getattr(map_conversion, 'XAxisOrdinate', None))
        scale = _finite_float(getattr(map_conversion, 'Scale', None))
        if eastings is not None:
            info['map_eastings'] = eastings
        if northings is not None:
            info['map_northings'] = northings
        if orthogonal_height is not None:
            info['map_height'] = orthogonal_height
        if x_axis_abscissa is not None:
            info['map_x_axis_abscissa'] = x_axis_abscissa
        if x_axis_ordinate is not None:
            info['map_x_axis_ordinate'] = x_axis_ordinate
        if scale is not None:
            info['map_scale'] = scale

    site = next(iter(_safe_by_type(model, 'IfcSite')), None)
    if site is not None:
        ref_latitude = _compound_plane_angle_to_degrees(getattr(site, 'RefLatitude', None))
        ref_longitude = _compound_plane_angle_to_degrees(getattr(site, 'RefLongitude', None))
        ref_elevation = _finite_float(getattr(site, 'RefElevation', None))
        if ref_latitude is not None:
            info['site_ref_latitude'] = ref_latitude
        if ref_longitude is not None:
            info['site_ref_longitude'] = ref_longitude
        if ref_elevation is not None:
            info['site_ref_elevation'] = ref_elevation

        getter = getattr(util_placement_module, 'get_local_placement', None)
        if callable(getter):
            try:
                matrix = getter(getattr(site, 'ObjectPlacement', None))
            except Exception:
                matrix = None
            origin = _placement_origin(matrix)
            if origin is not None:
                info['site_local_origin'] = origin

    contexts = _safe_by_type(model, 'IfcGeometricRepresentationContext')
    for context in contexts:
        true_north = _direction_tuple(getattr(context, 'TrueNorth', None))
        if true_north is not None:
            info['true_north'] = true_north
            break

    return info


def _safe_by_type(model, entity_name: str):
    try:
        return tuple(model.by_type(entity_name) or ())
    except RuntimeError:
        return ()


def _set_ifc_setting(settings, setting_name: str, value) -> None:
    option = getattr(settings, setting_name, None)
    if option is None:
        return
    try:
        settings.set(option, value)
    except Exception:
        pass


def _import_single_product(
    product,
    object_id: int,
    file_path: str,
    settings,
    modules: _IfcModules,
    precomputed_bbox: IfcBoundingBox | None,
    *,
    geometry_iterator_ready: bool,
    warnings: list[str],
):
    ifc_class = _optional_text(product.is_a()) or 'IfcProduct'
    base_attributes = _build_base_attributes(product, modules.util_element)
    pset_attributes = _build_property_attributes(product, modules.util_element)
    attributes = {}
    attributes.update(base_attributes)
    attributes.update(pset_attributes)

    bbox = _resolve_product_bbox(
        product,
        settings,
        modules,
        attributes,
        precomputed_bbox,
        geometry_iterator_ready=geometry_iterator_ready,
        allow_geometry=True,
    )

    if bbox is None:
        _append_warning(
            warnings,
            f'{ifc_class} {base_attributes.get("ifc_guid") or object_id} wurde uebersprungen: '
            'keine auswertbare 3D-Ausdehnung vorhanden.',
        )
        return None

    display_type = (
        _optional_text(base_attributes.get('ifc_type_name'))
        or _optional_text(base_attributes.get('ifc_object_type'))
        or _optional_text(base_attributes.get('ifc_name'))
        or ifc_class
    )

    attributes['ifc_bbox_width'] = float(bbox.width)
    attributes['ifc_bbox_depth'] = float(bbox.depth)
    attributes['ifc_bbox_height'] = float(bbox.height)
    attributes['ifc_center_x'] = float(bbox.center_x)
    attributes['ifc_center_y'] = float(bbox.center_y)
    attributes['ifc_source_file'] = os.path.basename(file_path)

    return ImportedIfcObject(
        object_id=object_id,
        global_id=_optional_text(base_attributes.get('ifc_guid')),
        ifc_class=ifc_class,
        display_type=display_type,
        bbox=bbox,
        attributes=attributes,
    )


def _build_base_attributes(product, util_element_module) -> dict[str, Any]:
    type_entity = _safe_get_type(product, util_element_module)
    ifc_class = _optional_text(product.is_a()) or 'IfcProduct'
    type_name = None
    if type_entity is not None:
        type_name = _optional_text(getattr(type_entity, 'Name', None)) or _optional_text(type_entity.is_a())

    return {
        'ifc_guid': _optional_text(getattr(product, 'GlobalId', None)),
        'ifc_class': ifc_class,
        'ifc_name': _optional_text(getattr(product, 'Name', None)),
        'ifc_description': _optional_text(getattr(product, 'Description', None)),
        'ifc_object_type': _optional_text(getattr(product, 'ObjectType', None)),
        'ifc_predefined_type': _optional_text(getattr(product, 'PredefinedType', None)),
        'ifc_tag': _optional_text(getattr(product, 'Tag', None)),
        'ifc_type_name': type_name,
        'ifc_type_class': _optional_text(type_entity.is_a()) if type_entity is not None else None,
    }


def _safe_get_type(product, util_element_module):
    getter = getattr(util_element_module, 'get_type', None)
    if not callable(getter):
        return None
    try:
        return getter(product)
    except Exception:
        return None


def _build_property_attributes(product, util_element_module) -> dict[str, Any]:
    type_psets = _cached_type_psets(product, util_element_module)
    occurrence_psets = _safe_get_psets_without_inheritance(product, util_element_module)
    raw_psets = _merge_pset_dicts(type_psets, occurrence_psets)
    if not raw_psets:
        raw_psets = _safe_get_psets(product, util_element_module)
    if not raw_psets:
        return {}

    return _flatten_pset_attributes(raw_psets)


def _flatten_pset_attributes(raw_psets: dict[str, Any]) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    used_names = set()
    for pset_name, value in raw_psets.items():
        if not isinstance(value, dict):
            continue
        _flatten_pset_value(
            pset_name,
            value,
            attributes,
            used_names=used_names,
            path=(),
        )
    return attributes


def _cached_type_psets(product, util_element_module) -> dict[str, Any]:
    type_entity = _safe_get_type(product, util_element_module)
    type_id = _entity_step_id(type_entity)
    if type_id is None:
        return {}

    cached = _TYPE_PSET_CACHE.get(type_id)
    if cached is not None:
        return cached

    cached = _safe_get_psets_without_inheritance(type_entity, util_element_module)
    if not cached:
        cached = {}
    _TYPE_PSET_CACHE[type_id] = cached
    return cached


def _safe_get_psets_without_inheritance(product, util_element_module):
    getter = getattr(util_element_module, 'get_psets', None)
    if not callable(getter):
        return {}

    for kwargs in (
        {'should_inherit': False, 'psets_only': False, 'qtos_only': False},
        {'should_inherit': False},
    ):
        try:
            return getter(product, **kwargs) or {}
        except TypeError:
            continue
        except Exception:
            return {}
    return {}


def _merge_pset_dicts(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    if not base and not override:
        return {}

    result = _clone_pset_payload(base or {})
    _merge_pset_payload(result, override or {})
    return result


def _clone_pset_payload(payload):
    if isinstance(payload, dict):
        return {key: _clone_pset_payload(value) for key, value in payload.items()}
    return payload


def _merge_pset_payload(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if (
            key in target
            and isinstance(target[key], dict)
            and isinstance(value, dict)
        ):
            _merge_pset_payload(target[key], value)
        else:
            target[key] = _clone_pset_payload(value)


def _safe_get_psets(product, util_element_module):
    getter = getattr(util_element_module, 'get_psets', None)
    if not callable(getter):
        return {}

    if id(getter) in _PSET_KWARGS_CACHE:
        cached_kwargs = _PSET_KWARGS_CACHE[id(getter)]
        try:
            if cached_kwargs is None:
                return getter(product) or {}
            return getter(product, **cached_kwargs) or {}
        except Exception:
            return {}

    for kwargs in (
        {'should_inherit': True, 'psets_only': False, 'qtos_only': False},
        {'should_inherit': True},
        {},
    ):
        try:
            result = getter(product, **kwargs) or {}
            _PSET_KWARGS_CACHE[id(getter)] = kwargs
            return result
        except TypeError:
            continue
        except Exception:
            return {}

    try:
        result = getter(product) or {}
        _PSET_KWARGS_CACHE[id(getter)] = None
        return result
    except Exception:
        return {}


def _build_fast_dimension_attributes(product, util_element_module) -> dict[str, Any]:
    return _extract_dimension_attributes(_cached_type_psets(product, util_element_module))


def _extract_dimension_attributes(payload) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    if not isinstance(payload, dict):
        return attributes

    for key, value in payload.items():
        if isinstance(value, dict):
            nested = _extract_dimension_attributes(value)
            for nested_key, nested_value in nested.items():
                attributes.setdefault(nested_key, nested_value)
            continue

        normalized = _sanitize_token(key)
        if normalized in _DIMENSION_HINT_NAMES and normalized not in attributes:
            attributes[normalized] = value
    return attributes


def _flatten_pset_value(
    pset_name: str,
    value: dict[str, Any],
    attributes: dict[str, Any],
    *,
    used_names: set[str],
    path: tuple[str, ...],
) -> None:
    for key, nested_value in value.items():
        if len(path) == 0 and str(key).lower() == 'id':
            continue

        new_path = (*path, str(key))
        if isinstance(nested_value, dict):
            _flatten_pset_value(
                pset_name,
                nested_value,
                attributes,
                used_names=used_names,
                path=new_path,
            )
            continue

        field_name = _unique_attribute_name(pset_name, new_path, used_names)
        attributes[field_name] = _coerce_property_value(nested_value)


def _unique_attribute_name(pset_name: str, path: tuple[str, ...], used_names: set[str]) -> str:
    parts = ['ifc_pset', pset_name, *path]
    sanitized = [_sanitize_token(part) for part in parts if _sanitize_token(part)]
    if not sanitized:
        sanitized = ['ifc_pset', 'value']

    candidate = '_'.join(sanitized)[:96].rstrip('_') or 'ifc_pset_value'
    unique_name = candidate
    suffix = 2
    while unique_name in used_names:
        base = candidate[: max(1, 96 - len(str(suffix)) - 1)].rstrip('_')
        unique_name = f'{base}_{suffix}'
        suffix += 1
    used_names.add(unique_name)
    return unique_name


@lru_cache(maxsize=4096)
def _sanitize_token(value: Any) -> str:
    text = str(value or '').strip()
    if not text:
        return ''
    ascii_text = text.encode('ascii', 'ignore').decode('ascii')
    normalized = _SANITIZE_PATTERN.sub('_', ascii_text).strip('_').lower()
    if not normalized:
        return ''
    if normalized[0].isdigit():
        normalized = f'f_{normalized}'
    return normalized


def _coerce_property_value(value: Any):
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (list, tuple, set)):
        return json.dumps(list(value), ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        text = str(value).strip()
        return text or None

    if math.isnan(numeric_value) or math.isinf(numeric_value):
        return None
    if numeric_value.is_integer():
        return int(numeric_value)
    return float(numeric_value)


def _resolve_product_bbox(
    product,
    settings,
    modules: _IfcModules,
    attributes: dict[str, Any],
    precomputed_bbox: IfcBoundingBox | None,
    *,
    geometry_iterator_ready: bool,
    allow_geometry: bool,
) -> IfcBoundingBox | None:
    if precomputed_bbox is not None:
        return precomputed_bbox

    bbox = _bbox_from_placement(product, modules.util_placement, attributes)
    if bbox is not None:
        return bbox

    if getattr(product, 'Representation', None) is None:
        return None

    if not allow_geometry:
        return None

    return _bbox_from_geometry(product, settings, modules.geom)


def _collect_geometry_bboxes(model, products, settings, geom_module) -> dict[int, IfcBoundingBox] | None:
    geometry_products = [product for product in products if getattr(product, 'Representation', None) is not None]
    if not geometry_products:
        return {}

    iterator_factory = getattr(geom_module, 'iterator', None)
    if not callable(iterator_factory):
        return None

    num_threads = min(max(os.cpu_count() or 1, 1), 8)
    try:
        iterator = iterator_factory(settings, model, num_threads, include=geometry_products)
    except TypeError:
        try:
            iterator = iterator_factory(settings, model, num_threads)
        except Exception:
            return None
    except Exception:
        return None

    initialize = getattr(iterator, 'initialize', None)
    get_shape = getattr(iterator, 'get', None)
    advance = getattr(iterator, 'next', None)
    if not callable(initialize) or not callable(get_shape) or not callable(advance):
        return None

    try:
        if not initialize():
            return None
    except Exception:
        return None

    bboxes: dict[int, IfcBoundingBox] = {}
    while True:
        try:
            shape = get_shape()
        except Exception:
            shape = None

        if shape is not None:
            step_id = getattr(shape, 'id', None)
            if callable(step_id):
                try:
                    step_id = step_id()
                except Exception:
                    step_id = None
            bbox = _bbox_from_iterator_shape(shape)
            if bbox is not None and step_id is not None:
                try:
                    bboxes[int(step_id)] = bbox
                except (TypeError, ValueError):
                    pass

        try:
            if not advance():
                break
        except Exception:
            break

    return bboxes


def _bbox_from_iterator_shape(shape) -> IfcBoundingBox | None:
    geometry = getattr(shape, 'geometry', None)
    verts = getattr(geometry, 'verts', None) if geometry is not None else getattr(shape, 'verts', None)
    return _bbox_from_vertices(verts)


def _entity_step_id(entity) -> int | None:
    identifier = getattr(entity, 'id', None)
    if callable(identifier):
        try:
            identifier = identifier()
        except Exception:
            return None
    try:
        return int(identifier)
    except (TypeError, ValueError):
        return None


def _bbox_from_geometry(product, settings, geom_module) -> IfcBoundingBox | None:
    shape = None
    try:
        shape = geom_module.create_shape(settings, inst=product)
    except TypeError:
        try:
            shape = geom_module.create_shape(settings, product)
        except Exception:
            return None
    except Exception:
        return None

    geometry = getattr(shape, 'geometry', None)
    verts = getattr(geometry, 'verts', None) if geometry is not None else getattr(shape, 'verts', None)
    return _bbox_from_vertices(verts)


def _bbox_from_vertices(verts) -> IfcBoundingBox | None:
    if not verts:
        return None

    min_x = min_y = min_z = None
    max_x = max_y = max_z = None

    try:
        vertex_values = list(verts)
    except Exception:
        return None

    if len(vertex_values) < 3:
        return None

    for index in range(0, len(vertex_values) - 2, 3):
        try:
            x = float(vertex_values[index])
            y = float(vertex_values[index + 1])
            z = float(vertex_values[index + 2])
        except (TypeError, ValueError):
            continue

        if any(math.isnan(coord) or math.isinf(coord) for coord in (x, y, z)):
            continue

        min_x = x if min_x is None else min(min_x, x)
        min_y = y if min_y is None else min(min_y, y)
        min_z = z if min_z is None else min(min_z, z)
        max_x = x if max_x is None else max(max_x, x)
        max_y = y if max_y is None else max(max_y, y)
        max_z = z if max_z is None else max(max_z, z)

    if None in (min_x, min_y, min_z, max_x, max_y, max_z):
        return None

    return IfcBoundingBox(
        min_x=float(min_x),
        min_y=float(min_y),
        min_z=float(min_z),
        max_x=float(max_x),
        max_y=float(max_y),
        max_z=float(max_z),
    )


def _bbox_from_placement(product, util_placement_module, attributes: dict[str, Any]) -> IfcBoundingBox | None:
    placement = getattr(product, 'ObjectPlacement', None)
    if placement is None:
        return None

    getter = getattr(util_placement_module, 'get_local_placement', None)
    if not callable(getter):
        return None

    try:
        matrix = getter(placement)
    except Exception:
        return None

    origin = _placement_origin(matrix)
    if origin is None:
        return None

    width, depth, height = _dimension_hints(product, attributes)
    if width is None or depth is None or height is None:
        return None

    x, y, z = origin
    half_width = float(width) / 2.0
    half_depth = float(depth) / 2.0
    return IfcBoundingBox(
        min_x=float(x - half_width),
        min_y=float(y - half_depth),
        min_z=float(z),
        max_x=float(x + half_width),
        max_y=float(y + half_depth),
        max_z=float(z + height),
    )


def _placement_origin(matrix) -> tuple[float, float, float] | None:
    try:
        x = float(matrix[0][3])
        y = float(matrix[1][3])
        z = float(matrix[2][3])
    except Exception:
        return None

    if any(math.isnan(coord) or math.isinf(coord) for coord in (x, y, z)):
        return None
    return x, y, z


def _compound_plane_angle_to_degrees(value) -> float | None:
    try:
        parts = list(value)
    except Exception:
        return None

    if not parts:
        return None

    try:
        degrees = int(parts[0])
        minutes = abs(int(parts[1])) if len(parts) > 1 else 0
        seconds = abs(int(parts[2])) if len(parts) > 2 else 0
        millionth_seconds = abs(int(parts[3])) if len(parts) > 3 else 0
    except (TypeError, ValueError):
        return None

    sign = -1.0 if degrees < 0 else 1.0
    absolute = abs(degrees) + (minutes / 60.0) + ((seconds + (millionth_seconds / 1000000.0)) / 3600.0)
    return sign * absolute


def _direction_tuple(direction) -> tuple[float, ...] | None:
    ratios = getattr(direction, 'DirectionRatios', None)
    try:
        values = tuple(float(value) for value in ratios)
    except Exception:
        return None

    if not values or any(math.isnan(value) or math.isinf(value) for value in values):
        return None
    return values


def _finite_float(value) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _dimension_hints(product, attributes: dict[str, Any]):
    radius = _dimension_value(product, attributes, 'radius')
    diameter = _dimension_value(product, attributes, 'diameter')
    if diameter is None and radius is not None:
        diameter = radius * 2.0

    width = _dimension_value(product, attributes, 'width')
    depth = _dimension_value(product, attributes, 'depth')
    height = _dimension_value(product, attributes, 'height')

    if width is None and diameter is not None:
        width = diameter
    if depth is None and diameter is not None:
        depth = diameter
    if depth is None and width is not None:
        depth = width
    if width is None and depth is not None:
        width = depth

    if width is None or depth is None or height is None:
        return None, None, None
    return abs(float(width)), abs(float(depth)), abs(float(height))


def _dimension_value(product, attributes: dict[str, Any], dimension_key: str) -> float | None:
    expected_names = _DIMENSION_ATTRIBUTE_HINTS.get(dimension_key, ())
    if not expected_names:
        return None

    expected_name_set = set(expected_names)
    for attr_name in _DIMENSION_PRODUCT_ATTRS:
        if _sanitize_token(attr_name) not in expected_name_set:
            continue
        try:
            value = getattr(product, attr_name)
        except Exception:
            continue
        numeric_value = _as_float(value)
        if numeric_value is not None:
            return numeric_value

    for name in expected_names:
        numeric_value = _as_float(attributes.get(name))
        if numeric_value is not None:
            return numeric_value
    return None


def _as_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric_value) or math.isinf(numeric_value):
        return None
    return float(numeric_value)


def _optional_text(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _append_warning(warnings: list[str], message: str) -> None:
    if message in warnings:
        return
    if len(warnings) >= _MAX_WARNING_COUNT:
        return
    warnings.append(message)
