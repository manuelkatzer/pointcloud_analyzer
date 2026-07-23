# -*- coding: utf-8 -*-
import os
import re

from qgis.core import QgsProcessingException, QgsVectorLayer


def require_feature_source(algorithm, parameters, context, parameter_name: str, label: str):
    source = algorithm.parameterAsSource(parameters, parameter_name, context)
    if source is None:
        raise QgsProcessingException(algorithm.tr(f'Kein {label} ausgewaehlt.'))
    return source


def require_vector_layer(algorithm, parameters, context, parameter_name: str, label: str):
    layer = algorithm.parameterAsVectorLayer(parameters, parameter_name, context)
    if layer is None or not isinstance(layer, QgsVectorLayer):
        raw_layer = parameters.get(parameter_name)
        if isinstance(raw_layer, QgsVectorLayer):
            layer = raw_layer
    if layer is None or not isinstance(layer, QgsVectorLayer):
        raise QgsProcessingException(algorithm.tr(f'Kein {label} ausgewaehlt.'))
    return layer


def require_vector_layers(algorithm, parameters, context, parameter_name: str, label: str):
    layers = algorithm.parameterAsLayerList(parameters, parameter_name, context)
    if not layers:
        raw_layer = parameters.get(parameter_name)
        if isinstance(raw_layer, QgsVectorLayer):
            layers = [raw_layer]

    vector_layers = [layer for layer in layers if isinstance(layer, QgsVectorLayer)]
    if not vector_layers:
        return [require_vector_layer(algorithm, parameters, context, parameter_name, label)]
    return vector_layers


def require_pointcloud_layer(algorithm, parameters, context, parameter_name: str, label: str):
    layer = algorithm.parameterAsLayer(parameters, parameter_name, context)
    if layer is None:
        raise QgsProcessingException(algorithm.tr(f'Keine {label} ausgewaehlt.'))
    return layer


def require_pointcloud_layers(algorithm, parameters, context, parameter_name: str, label: str):
    layers = algorithm.parameterAsLayerList(parameters, parameter_name, context)
    if not layers:
        single_layer = algorithm.parameterAsLayer(parameters, parameter_name, context)
        layers = [single_layer] if single_layer is not None else []

    valid_layers = [layer for layer in layers if layer is not None]
    if not valid_layers:
        return [require_pointcloud_layer(algorithm, parameters, context, parameter_name, label)]
    return valid_layers


def require_non_empty_features(algorithm, source_or_layer, label: str):
    features = list(source_or_layer.getFeatures())
    if not features:
        raise QgsProcessingException(algorithm.tr(f'Keine {label} vorhanden.'))
    return features


def collect_non_empty_features(algorithm, layers, label: str):
    features = []
    for layer in layers:
        features.extend(list(layer.getFeatures()))
    if not features:
        raise QgsProcessingException(algorithm.tr(f'Keine {label} vorhanden.'))
    return features


def pair_layers(algorithm, primary_layers, secondary_layers, primary_label: str, secondary_label: str):
    if len(primary_layers) == len(secondary_layers):
        return list(zip(primary_layers, secondary_layers))
    if len(primary_layers) == 1:
        return [(primary_layers[0], layer) for layer in secondary_layers]
    if len(secondary_layers) == 1:
        return [(layer, secondary_layers[0]) for layer in primary_layers]

    matched_pairs = _pair_layers_by_name(primary_layers, secondary_layers)
    if matched_pairs:
        return matched_pairs

    pair_count = min(len(primary_layers), len(secondary_layers))
    return list(zip(primary_layers[:pair_count], secondary_layers[:pair_count]))


def _pair_layers_by_name(primary_layers, secondary_layers):
    secondary_by_key = {}
    for layer in secondary_layers:
        for key in _layer_match_keys(layer):
            secondary_by_key.setdefault(key, []).append(layer)

    pairs = []
    used_secondary_ids = set()
    for primary_layer in primary_layers:
        primary_keys = _layer_match_keys(primary_layer)
        exact_matches = []
        for key in primary_keys:
            exact_matches.extend(secondary_by_key.get(key, []))

        exact_matches = [layer for layer in exact_matches if id(layer) not in used_secondary_ids]
        unique_exact = _unique_layers(exact_matches)
        if len(unique_exact) == 1:
            secondary_layer = unique_exact[0]
            pairs.append((primary_layer, secondary_layer))
            used_secondary_ids.add(id(secondary_layer))
            continue

        fuzzy_matches = [
            layer for layer in secondary_layers
            if id(layer) not in used_secondary_ids
            and _layers_have_fuzzy_name_match(primary_keys, _layer_match_keys(layer))
        ]
        unique_fuzzy = _unique_layers(fuzzy_matches)
        if len(unique_fuzzy) == 1:
            secondary_layer = unique_fuzzy[0]
            pairs.append((primary_layer, secondary_layer))
            used_secondary_ids.add(id(secondary_layer))

    return pairs


def _unique_layers(layers):
    unique = []
    seen = set()
    for layer in layers:
        layer_id = id(layer)
        if layer_id in seen:
            continue
        unique.append(layer)
        seen.add(layer_id)
    return unique


def _layers_have_fuzzy_name_match(primary_keys, secondary_keys):
    for primary_key in primary_keys:
        for secondary_key in secondary_keys:
            if len(primary_key) < 4 or len(secondary_key) < 4:
                continue
            if primary_key in secondary_key or secondary_key in primary_key:
                return True
    return False


def _layer_match_keys(layer):
    values = []
    for attr_name in ('source', 'sourceName', 'name'):
        attr = getattr(layer, attr_name, None)
        if callable(attr):
            try:
                value = attr()
            except Exception:
                continue
            if value:
                values.append(value)

    keys = []
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        basename = os.path.basename(text)
        stem = os.path.splitext(basename)[0]
        keys.extend((_normalize_match_key(text), _normalize_match_key(basename), _normalize_match_key(stem)))
    return [key for key in dict.fromkeys(keys) if key]


def _normalize_match_key(value: str) -> str:
    return re.sub(r'[^0-9a-z]+', '', str(value).lower())
