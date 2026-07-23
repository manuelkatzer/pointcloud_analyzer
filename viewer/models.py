from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ViewerScope:
    bounds_world: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    bounds_per_layer: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=dict)
    crs_authid: str = ''
    margin_m: float = 15.0
    auto_sync: bool = False
    frozen: bool = False

    def has_bounds(self) -> bool:
        return self.bounds_world is not None


@dataclass(frozen=True)
class ViewerLayerNode:
    layer_id: str
    parent_layer_id: str | None
    layer_type: str
    detection_type: str = ''
    visible: bool = True
    checked_for_viewer: bool = False
    active_target: bool = False
    editable: bool = False
    object_count: int | None = None
    load_state: str = ''
    style_rgba: tuple[float, float, float, float] | None = None
    style_label: str = ''


@dataclass(frozen=True)
class ViewerSelection:
    layer_id: str | None = None
    feature_id: int | None = None
    overlay_id: str | None = None
    object_kind: str = ''
    box_index: int | None = None

    def is_empty(self) -> bool:
        return self.layer_id is None or self.feature_id is None


@dataclass(frozen=True)
class RenderPrimitive:
    kind: str
    positions: np.ndarray
    bounds_world: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class PickPrimitive:
    kind: str
    aabb_min: tuple[float, float, float]
    aabb_max: tuple[float, float, float]
    start: tuple[float, float, float] | None = None
    end: tuple[float, float, float] | None = None
    center: tuple[float, float, float] | None = None
    radius: float = 0.0


@dataclass(frozen=True)
class OverlayObject:
    layer_id: str
    feature_id: int | None
    index: int
    kind: str
    data: dict
    render_primitives: tuple[RenderPrimitive, ...]
    pick_primitives: tuple[PickPrimitive, ...]
    bounds_world: tuple[tuple[float, float, float], tuple[float, float, float]]
    style_rgba: tuple[float, float, float, float] | None = None


@dataclass
class EditProxy:
    overlay_id: str
    object_index: int
    feature_id: int | None
    kind: str
    data: dict


@dataclass
class OverlaySelectionState:
    overlay_id: str
    object_index: int | None = None
    feature_id: int | None = None
    edit_proxy: EditProxy | None = None


@dataclass(frozen=True)
class PickNode:
    bounds_world: tuple[tuple[float, float, float], tuple[float, float, float]]
    object_indices: tuple[int, ...] = field(default_factory=tuple)
    left: PickNode | None = None
    right: PickNode | None = None
