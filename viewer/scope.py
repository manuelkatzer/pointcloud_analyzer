from __future__ import annotations

from dataclasses import replace

from .models import ViewerScope


def apply_margin_to_bounds(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    margin_m: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if bounds is None:
        return None

    mins, maxs = bounds
    margin = max(float(margin_m), 0.0)
    return (
        (mins[0] - margin, mins[1] - margin, mins[2]),
        (maxs[0] + margin, maxs[1] + margin, maxs[2]),
    )


def bounds_changed_significantly(
    old_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    new_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    threshold: float = 2.0,
) -> bool:
    if old_bounds is None or new_bounds is None:
        return old_bounds != new_bounds

    old_mins, old_maxs = old_bounds
    new_mins, new_maxs = new_bounds
    deltas = (
        abs(old_mins[0] - new_mins[0]),
        abs(old_mins[1] - new_mins[1]),
        abs(old_maxs[0] - new_maxs[0]),
        abs(old_maxs[1] - new_maxs[1]),
    )
    return max(deltas) >= float(threshold)


def update_scope(
    current: ViewerScope,
    *,
    bounds_world=None,
    bounds_per_layer=None,
    crs_authid=None,
    margin_m=None,
    auto_sync=None,
    frozen=None,
) -> ViewerScope:
    return replace(
        current,
        bounds_world=current.bounds_world if bounds_world is None else bounds_world,
        bounds_per_layer=current.bounds_per_layer if bounds_per_layer is None else dict(bounds_per_layer),
        crs_authid=current.crs_authid if crs_authid is None else crs_authid,
        margin_m=current.margin_m if margin_m is None else float(margin_m),
        auto_sync=current.auto_sync if auto_sync is None else bool(auto_sync),
        frozen=current.frozen if frozen is None else bool(frozen),
    )
