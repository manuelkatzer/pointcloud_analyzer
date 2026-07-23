# -*- coding: utf-8 -*-
"""IFC export helpers for object layers."""

from __future__ import annotations

import importlib
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from qgis.core import QgsFeature


class IfcBackendError(RuntimeError):
    """Base error for IFC backend operations."""


class IfcDependencyMissingError(IfcBackendError):
    """Raised when ifcopenshell is not installed in the active Python environment."""


class IfcExportError(RuntimeError):
    """Raised when the IFC export cannot be completed."""


class IfcOpenShellBackend:
    """Lightweight wrapper around ifcopenshell."""

    def __init__(self, module):
        self._module = module

    @property
    def module(self):
        return self._module

    def open_file(self, file_path: str):
        return self._module.open(file_path)

    def create_file(self, schema: str):
        return self._module.file(schema=schema)

    def new_guid(self) -> str:
        guid_module = getattr(self._module, 'guid', None)
        if guid_module is not None:
            new_guid = getattr(guid_module, 'new', None)
            if callable(new_guid):
                return str(new_guid())

            compress = getattr(guid_module, 'compress', None)
            if callable(compress):
                return str(compress(uuid.uuid4().hex))

        return uuid.uuid4().hex[:22]


def load_ifcopenshell_backend() -> IfcOpenShellBackend:
    """Load ifcopenshell or raise a clear plugin-specific error."""

    try:
        module = importlib.import_module('ifcopenshell')
    except ImportError as exc:
        raise IfcDependencyMissingError(
            'ifcopenshell ist nicht installiert. Der IFC-Export benoetigt das Python-Paket '
            'ifcopenshell im QGIS-Python-Umfeld.'
        ) from exc

    return IfcOpenShellBackend(module)


class IfcTypeNameMatcher:
    """Match feature values against IFC library type names with fallbacks."""

    def __init__(self, library_type_names):
        self._library_type_names = []
        self._normalized_index = {}

        for type_name in library_type_names:
            if not type_name:
                continue

            text = str(type_name).strip()
            if not text:
                continue

            if text not in self._library_type_names:
                self._library_type_names.append(text)

            normalized = self._normalize_name(text)
            self._normalized_index.setdefault(normalized, text)

            if ':' in text:
                base_name = text.split(':', 1)[0]
                self._normalized_index.setdefault(self._normalize_name(base_name), text)

    def find_match(self, candidate):
        if candidate is None:
            return None

        text = str(candidate).strip()
        if not text:
            return None

        for value in self._library_type_names:
            if value.casefold() == text.casefold():
                return value

        doubled_name = f'{text}:{text}'
        for value in self._library_type_names:
            if value.casefold() == doubled_name.casefold():
                return value

        base_name = text.split(':', 1)[0]
        normalized_base = self._normalize_name(base_name)
        match = self._normalized_index.get(normalized_base)
        if match is not None:
            return match

        normalized_doubled = self._normalize_name(f'{base_name}:{base_name}')
        match = self._normalized_index.get(normalized_doubled)
        if match is not None:
            return match

        spaced = base_name.replace('_', ' ')
        normalized_spaced = self._normalize_name(f'{spaced}:{spaced}')
        match = self._normalized_index.get(normalized_spaced)
        if match is not None:
            return match

        for library_name in self._library_type_names:
            library_base = library_name.split(':', 1)[0]
            if self._names_match(library_name, base_name):
                return library_name
            if self._names_match(library_base, base_name):
                return library_name
            if self._names_match(library_name, f'{base_name}:{base_name}'):
                return library_name
            if self._names_match(library_name, f'{spaced}:{spaced}'):
                return library_name

        return None

    @staticmethod
    def _names_match(name1, name2):
        return name1.casefold() == name2.casefold() or IfcTypeNameMatcher._normalize_name(name1) == IfcTypeNameMatcher._normalize_name(name2)

    @staticmethod
    def _normalize_name(name):
        if not name:
            return ''

        normalized = str(name)
        for character in "_+.,;:/\\|~#@&='\"`()[]{}":
            normalized = normalized.replace(character, ' ')
        return ''.join(character for character in normalized.lower() if character.isalnum())


@dataclass(frozen=True)
class IfcExportSummary:
    """Compact export result."""

    output_path: str
    schema: str
    total_features: int
    exported_features: int
    matched_features: int
    proxy_features: int
    skipped_features: int
    unmatched_values: tuple[str, ...]


@dataclass(frozen=True)
class IfcProjectContext:
    """Key entities of the generated IFC project."""

    project: object
    site: object
    building: object
    storey: object
    body_context: object
    owner_history: object
    storey_placement: object


@dataclass(frozen=True)
class ExportBounds:
    """Axis-aligned bounds used for IFC placement and bounding boxes."""

    min_x: float
    min_y: float
    min_z: float
    max_x: float
    max_y: float
    max_z: float

    @property
    def width(self) -> float:
        return max(0.0, float(self.max_x) - float(self.min_x))

    @property
    def depth(self) -> float:
        return max(0.0, float(self.max_y) - float(self.min_y))

    @property
    def height(self) -> float:
        return max(0.0, float(self.max_z) - float(self.min_z))

    @property
    def center_x(self) -> float:
        return float(self.min_x) + (self.width * 0.5)

    @property
    def center_y(self) -> float:
        return float(self.min_y) + (self.depth * 0.5)

    @property
    def center_z(self) -> float:
        return float(self.min_z) + (self.height * 0.5)


def export_object_layer_to_ifc(object_layer, library_path: str, match_field: str, output_path: str, project_name: str | None = None, feedback=None) -> IfcExportSummary:
    """Export a polygon object layer as a new IFC file."""

    backend = load_ifcopenshell_backend()
    library = _load_library_model(backend, library_path)
    schema_name = _resolve_schema_name(library)
    library_type_names = _collect_library_type_names(library)
    matcher = IfcTypeNameMatcher(library_type_names)
    target_model = backend.create_file(schema_name)
    project_context = _build_project(target_model, backend, project_name or _default_project_name(object_layer, output_path))

    type_cache = {}
    unmatched_values = []
    total_features = 0
    exported_features = 0
    matched_features = 0
    proxy_features = 0
    skipped_features = 0

    for feature in object_layer.getFeatures():
        total_features += 1

        try:
            match_value = _feature_match_value(feature, match_field)
        except IfcExportError as exc:
            skipped_features += 1
            _report(feedback, f'Feature {feature.id()} wird uebersprungen: {exc}')
            continue

        bounds = _feature_bounds(feature)
        if bounds is None:
            skipped_features += 1
            _report(feedback, f'Feature {feature.id()} hat keine gueltige Geometrie und wird uebersprungen.')
            continue

        matched_type_name = matcher.find_match(match_value)
        if matched_type_name is not None:
            matched_features += 1
            target_type = _ensure_target_type(
                backend,
                library,
                target_model,
                matched_type_name,
                project_context.owner_history,
                project_context.body_context,
                type_cache,
            )
            product = _create_product_from_bounds(
                backend,
                target_model,
                project_context,
                bounds,
                feature,
                match_value,
                matched_type_name,
                product_class=_product_class_from_type_name(target_type.is_a() if target_type is not None else matched_type_name),
                target_type=target_type,
            )
            if target_type is not None:
                _relate_type(target_model, project_context.owner_history, product, target_type, backend)
        else:
            proxy_features += 1
            unmatched_values.append(match_value)
            product = _create_product_from_bounds(
                backend,
                target_model,
                project_context,
                bounds,
                feature,
                match_value,
                match_value,
                product_class='IfcBuildingElementProxy',
            )

        _relate_to_storey(target_model, project_context.owner_history, project_context.storey, product, backend)
        exported_features += 1

    _ensure_output_directory(output_path)
    target_model.write(output_path)

    if feedback is not None:
        feedback.pushInfo(f'IFC-Datei geschrieben: {output_path}')
        feedback.pushInfo(
            f'{exported_features} Objekt(e) exportiert, {matched_features} mit Bibliotheks-Typ, '
            f'{proxy_features} als Proxy, {skipped_features} uebersprungen.'
        )
        if unmatched_values:
            unique_values = ', '.join(sorted(set(unmatched_values)))
            feedback.pushInfo(f'Nicht gematchte Werte: {unique_values}')

    return IfcExportSummary(
        output_path=output_path,
        schema=schema_name,
        total_features=total_features,
        exported_features=exported_features,
        matched_features=matched_features,
        proxy_features=proxy_features,
        skipped_features=skipped_features,
        unmatched_values=tuple(sorted(set(unmatched_values))),
    )


def _load_library_model(backend, library_path: str):
    if not library_path:
        raise IfcExportError('Kein IFC-Bibliothekspfad angegeben.')

    if not os.path.exists(library_path):
        raise IfcExportError(f'IFC-Bibliothek nicht gefunden: {library_path}')

    try:
        return backend.open_file(library_path)
    except Exception as exc:
        raise IfcExportError(f'IFC-Bibliothek konnte nicht geladen werden: {exc}') from exc


def _resolve_schema_name(model) -> str:
    schema = getattr(model, 'schema', None)
    if callable(schema):
        try:
            schema = schema()
        except Exception:
            schema = None

    if not schema:
        schema = 'IFC4'

    return str(schema).upper()


def _collect_library_type_names(library_model):
    type_names = []
    for type_object in library_model.by_type('IfcTypeProduct'):
        name = _entity_string(type_object, 'Name')
        if name and name not in type_names:
            type_names.append(name)
    return type_names


def _build_project(target_model, backend, project_name: str):
    owner_history = _create_owner_history(target_model)
    units = _create_units(target_model)
    model_context, body_context = _create_contexts(target_model)

    project = target_model.create_entity(
        'IfcProject',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        Name=project_name,
        RepresentationContexts=[model_context],
        UnitsInContext=units,
    )

    site_placement = _create_local_placement(target_model, None, 0.0, 0.0, 0.0)
    site = target_model.create_entity(
        'IfcSite',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        Name='Site',
        ObjectPlacement=site_placement,
    )

    building_placement = _create_local_placement(target_model, site_placement, 0.0, 0.0, 0.0)
    building = target_model.create_entity(
        'IfcBuilding',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        Name='Building',
        ObjectPlacement=building_placement,
    )

    storey_placement = _create_local_placement(target_model, building_placement, 0.0, 0.0, 0.0)
    storey = target_model.create_entity(
        'IfcBuildingStorey',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        Name='Storey',
        ObjectPlacement=storey_placement,
        Elevation=0.0,
    )

    _create_aggregation(target_model, owner_history, project, site, backend)
    _create_aggregation(target_model, owner_history, site, building, backend)
    _create_aggregation(target_model, owner_history, building, storey, backend)

    return IfcProjectContext(
        project=project,
        site=site,
        building=building,
        storey=storey,
        body_context=body_context,
        owner_history=owner_history,
        storey_placement=storey_placement,
    )


def _create_owner_history(model):
    organization = model.create_entity('IfcOrganization', Name='Pointcloud Analyzer')
    application = model.create_entity(
        'IfcApplication',
        ApplicationDeveloper=organization,
        Version='1.0',
        ApplicationFullName='Pointcloud Analyzer IFC Export',
        ApplicationIdentifier='PointcloudAnalyzer',
    )
    person = model.create_entity('IfcPerson', FamilyName='User')
    person_org = model.create_entity('IfcPersonAndOrganization', ThePerson=person, TheOrganization=organization)
    return model.create_entity(
        'IfcOwnerHistory',
        OwningUser=person_org,
        OwningApplication=application,
        ChangeAction='NOCHANGE',
        CreationDate=_current_epoch_seconds(),
    )


def _create_units(model):
    length_unit = model.create_entity('IfcSIUnit', UnitType='LENGTHUNIT', Name='METRE')
    area_unit = model.create_entity('IfcSIUnit', UnitType='AREAUNIT', Name='SQUARE_METRE')
    volume_unit = model.create_entity('IfcSIUnit', UnitType='VOLUMEUNIT', Name='CUBIC_METRE')
    angle_unit = model.create_entity('IfcSIUnit', UnitType='PLANEANGLEUNIT', Name='RADIAN')
    return model.create_entity('IfcUnitAssignment', Units=[length_unit, area_unit, volume_unit, angle_unit])


def _create_contexts(model):
    origin = model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])
    z_axis = model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0])
    x_axis = model.create_entity('IfcDirection', DirectionRatios=[1.0, 0.0, 0.0])
    world = model.create_entity(
        'IfcAxis2Placement3D',
        Location=origin,
        Axis=z_axis,
        RefDirection=x_axis,
    )
    model_context = model.create_entity(
        'IfcGeometricRepresentationContext',
        ContextIdentifier='Model',
        ContextType='Model',
        CoordinateSpaceDimension=3,
        Precision=1e-5,
        WorldCoordinateSystem=world,
    )
    body_context = model.create_entity(
        'IfcGeometricRepresentationSubContext',
        ContextIdentifier='Body',
        ContextType='Model',
        ParentContext=model_context,
        TargetView='MODEL_VIEW',
    )
    return model_context, body_context


def _create_local_placement(model, relative_to, x: float, y: float, z: float):
    location = model.create_entity('IfcCartesianPoint', Coordinates=[float(x), float(y), float(z)])
    axis = model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0])
    ref = model.create_entity('IfcDirection', DirectionRatios=[1.0, 0.0, 0.0])
    axis_placement = model.create_entity('IfcAxis2Placement3D', Location=location, Axis=axis, RefDirection=ref)
    kwargs = {'RelativePlacement': axis_placement}
    if relative_to is not None:
        kwargs['PlacementRelTo'] = relative_to
    return model.create_entity('IfcLocalPlacement', **kwargs)


def _create_product_from_bounds(backend, model, project_context, bounds: ExportBounds, feature: QgsFeature, match_value: str, type_name: str, product_class: str, target_type=None):
    placement = _create_local_placement(model, project_context.storey_placement, bounds.min_x, bounds.min_y, bounds.min_z)
    product_shape = None

    if _type_representation_maps(target_type):
        product_shape = _create_mapped_shape(model, project_context.body_context, target_type)
        if product_shape is not None:
            placement = _create_local_placement(
                model,
                project_context.storey_placement,
                bounds.center_x,
                bounds.center_y,
                bounds.center_z,
            )

    if product_shape is None:
        product_shape = _create_box_shape(model, project_context.body_context, bounds)

    product_name = _product_name(feature, match_value, type_name)

    product = model.create_entity(
        product_class,
        GlobalId=backend.new_guid(),
        OwnerHistory=project_context.owner_history,
        Name=product_name,
        ObjectPlacement=placement,
        Representation=product_shape,
    )

    try:
        product.ObjectType = str(match_value)
    except Exception:
        pass

    return product


def _create_mapped_shape(model, body_context, target_type):
    representation_maps = _type_representation_maps(target_type)
    if not representation_maps:
        return None

    representations = []
    for representation_map in representation_maps:
        mapped_representation = getattr(representation_map, 'MappedRepresentation', None)
        representation_identifier = _entity_string(mapped_representation, 'RepresentationIdentifier') or 'Body'
        transform_origin = model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])
        transform = model.create_entity(
            'IfcCartesianTransformationOperator3D',
            LocalOrigin=transform_origin,
            Scale=1.0,
        )
        mapped_item = model.create_entity(
            'IfcMappedItem',
            MappingSource=representation_map,
            MappingTarget=transform,
        )
        representations.append(
            model.create_entity(
                'IfcShapeRepresentation',
                ContextOfItems=body_context,
                RepresentationIdentifier=representation_identifier,
                RepresentationType='MappedRepresentation',
                Items=[mapped_item],
            )
        )

    if not representations:
        return None

    return model.create_entity('IfcProductDefinitionShape', Representations=representations)


def _all_type_representation_maps(target_type):
    if target_type is None:
        return []

    try:
        return list(getattr(target_type, 'RepresentationMaps', None) or [])
    except Exception:
        return []


def _type_representation_maps(target_type):
    representation_maps = _all_type_representation_maps(target_type)
    if not representation_maps:
        return []

    body_maps = []
    for representation_map in representation_maps:
        mapped_representation = getattr(representation_map, 'MappedRepresentation', None)
        identifier = _entity_string(mapped_representation, 'RepresentationIdentifier')
        if identifier and identifier.casefold() == 'body':
            body_maps.append(representation_map)

    return body_maps or representation_maps


def _create_box_shape(model, body_context, bounds: ExportBounds):
    width = max(float(bounds.width), 0.001)
    depth = max(float(bounds.depth), 0.001)
    height = max(float(bounds.height), 0.001)

    profile_points = [
        model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0]),
        model.create_entity('IfcCartesianPoint', Coordinates=[width, 0.0]),
        model.create_entity('IfcCartesianPoint', Coordinates=[width, depth]),
        model.create_entity('IfcCartesianPoint', Coordinates=[0.0, depth]),
        model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0]),
    ]
    profile_curve = model.create_entity('IfcPolyline', Points=profile_points)
    profile = model.create_entity(
        'IfcArbitraryClosedProfileDef',
        ProfileType='AREA',
        OuterCurve=profile_curve,
    )

    origin = model.create_entity('IfcCartesianPoint', Coordinates=[0.0, 0.0, 0.0])
    z_axis = model.create_entity('IfcDirection', DirectionRatios=[0.0, 0.0, 1.0])
    x_axis = model.create_entity('IfcDirection', DirectionRatios=[1.0, 0.0, 0.0])
    solid_position = model.create_entity(
        'IfcAxis2Placement3D',
        Location=origin,
        Axis=z_axis,
        RefDirection=x_axis,
    )
    solid = model.create_entity(
        'IfcExtrudedAreaSolid',
        SweptArea=profile,
        Position=solid_position,
        ExtrudedDirection=z_axis,
        Depth=height,
    )
    shape_representation = model.create_entity(
        'IfcShapeRepresentation',
        ContextOfItems=body_context,
        RepresentationIdentifier='Body',
        RepresentationType='SweptSolid',
        Items=[solid],
    )
    return model.create_entity('IfcProductDefinitionShape', Representations=[shape_representation])


def _ensure_target_type(backend, library_model, target_model, type_name: str, owner_history, body_context, type_cache):
    if type_name in type_cache:
        return type_cache[type_name]

    source_type = _find_library_type(library_model, type_name)
    if source_type is None:
        return None

    target_type = None
    try:
        target_type = target_model.add(source_type)
    except Exception:
        target_type = None

    if target_type is None:
        target_type = target_model.create_entity(
            source_type.is_a(),
            GlobalId=backend.new_guid(),
            OwnerHistory=owner_history,
            Name=_entity_string(source_type, 'Name') or type_name,
            Description=_entity_string(source_type, 'Description'),
            ApplicableOccurrence=_entity_string(source_type, 'ApplicableOccurrence'),
            Tag=_entity_string(source_type, 'Tag'),
        )
    else:
        try:
            target_type.GlobalId = backend.new_guid()
        except Exception:
            pass
        try:
            target_type.OwnerHistory = owner_history
        except Exception:
            pass
        try:
            target_type.Name = _entity_string(source_type, 'Name') or type_name
        except Exception:
            pass
        try:
            target_type.Description = _entity_string(source_type, 'Description')
        except Exception:
            pass
        try:
            target_type.ApplicableOccurrence = _entity_string(source_type, 'ApplicableOccurrence')
        except Exception:
            pass
        try:
            target_type.Tag = _entity_string(source_type, 'Tag')
        except Exception:
            pass
        _remap_type_representation_contexts(target_type, body_context)

    type_cache[type_name] = target_type
    return target_type


def _remap_type_representation_contexts(target_type, body_context):
    for representation_map in _all_type_representation_maps(target_type):
        mapped_representation = getattr(representation_map, 'MappedRepresentation', None)
        if mapped_representation is None:
            continue
        try:
            mapped_representation.ContextOfItems = body_context
        except Exception:
            pass


def _find_library_type(library_model, type_name: str):
    for type_object in library_model.by_type('IfcTypeProduct'):
        if _entity_string(type_object, 'Name') == type_name:
            return type_object
    return None


def _relate_type(model, owner_history, product, target_type, backend):
    model.create_entity(
        'IfcRelDefinesByType',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        RelatingType=target_type,
        RelatedObjects=[product],
    )


def _relate_to_storey(model, owner_history, storey, product, backend):
    model.create_entity(
        'IfcRelContainedInSpatialStructure',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        RelatingStructure=storey,
        RelatedElements=[product],
    )


def _create_aggregation(model, owner_history, relating, related, backend):
    model.create_entity(
        'IfcRelAggregates',
        GlobalId=backend.new_guid(),
        OwnerHistory=owner_history,
        RelatingObject=relating,
        RelatedObjects=[related],
    )


def _product_class_from_type_name(type_name: str) -> str:
    if not type_name:
        return 'IfcBuildingElementProxy'

    candidate = str(type_name).strip()
    if candidate.endswith('Type'):
        candidate = candidate[:-4]

    if candidate in ('IfcBuildingElementProxy', 'IfcBeam', 'IfcColumn', 'IfcWall', 'IfcWallStandardCase', 'IfcSlab', 'IfcDoor', 'IfcWindow'):
        return candidate

    return 'IfcBuildingElementProxy'


def _feature_match_value(feature, field_name: str) -> str:
    if not field_name:
        raise IfcExportError('Kein Vergleichsfeld angegeben.')

    fields = feature.fields()
    if fields.lookupField(field_name) < 0:
        raise IfcExportError(f'Vergleichsfeld "{field_name}" existiert nicht im Layer.')

    value = feature[field_name]
    if value is None:
        raise IfcExportError(f'Feature {feature.id()} hat im Feld "{field_name}" keinen Wert.')

    text = str(value).strip()
    if not text:
        raise IfcExportError(f'Feature {feature.id()} hat im Feld "{field_name}" keinen gueltigen Wert.')

    return text


def _feature_bounds(feature):
    geometry = feature.geometry()
    if geometry is None or geometry.isEmpty():
        return None

    bbox = geometry.boundingBox()
    min_z, max_z = _feature_z_range(feature, geometry)
    return ExportBounds(
        min_x=float(bbox.xMinimum()),
        min_y=float(bbox.yMinimum()),
        min_z=float(min_z),
        max_x=float(bbox.xMaximum()),
        max_y=float(bbox.yMaximum()),
        max_z=float(max_z),
    )


def _feature_z_range(feature, geometry):
    min_z = _feature_float(feature, 'min_z')
    max_z = _feature_float(feature, 'max_z')
    if min_z is not None and max_z is not None:
        return min_z, max_z

    vertices = []
    try:
        for vertex in geometry.vertices():
            vertices.append(float(vertex.z()))
    except Exception:
        vertices = []

    if vertices:
        return min(vertices), max(vertices)

    height = _feature_float(feature, 'height')
    if min_z is not None and height is not None:
        return min_z, min_z + height
    if max_z is not None and height is not None:
        return max_z - height, max_z
    if height is not None:
        return 0.0, height

    return 0.0, 0.0


def _feature_float(feature, field_name: str):
    fields = feature.fields()
    if fields.lookupField(field_name) < 0:
        return None

    value = feature[field_name]
    if value in (None, ''):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _entity_string(entity, attribute_name: str):
    try:
        value = getattr(entity, attribute_name)
    except Exception:
        return None

    if value in (None, ''):
        return None

    text = str(value).strip()
    return text or None


def _product_name(feature, match_value: str, type_name: str) -> str:
    feature_id = int(feature.id())
    text = match_value or type_name or 'IFC-Objekt'
    return f'{text}_{feature_id}'


def _default_project_name(object_layer, output_path: str) -> str:
    layer_name = ''
    if object_layer is not None and hasattr(object_layer, 'name'):
        try:
            layer_name = object_layer.name() or ''
        except Exception:
            layer_name = ''

    if layer_name.strip():
        return layer_name.strip()

    file_name = os.path.splitext(os.path.basename(output_path or 'ifc_export.ifc'))[0]
    return file_name or 'IFC-Export'


def _ensure_output_directory(output_path: str):
    directory = os.path.dirname(os.path.abspath(output_path))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def _current_epoch_seconds():
    return int(datetime.now(timezone.utc).timestamp())


def _report(feedback, message: str):
    if feedback is None:
        return
    if hasattr(feedback, 'pushInfo'):
        feedback.pushInfo(message)
    elif hasattr(feedback, 'reportError'):
        feedback.reportError(message)
