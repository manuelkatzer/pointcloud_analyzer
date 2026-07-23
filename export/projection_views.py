# -*- coding: utf-8 -*-
from dataclasses import dataclass

import numpy as np


BACKGROUND_RGB = np.array([255, 255, 255], dtype=np.uint8)
GRID_RGB = np.array([232, 236, 238], dtype=np.uint8)
REFERENCE_RGB = np.array([126, 153, 170], dtype=np.uint8)
TARGET_RGB = np.array([52, 145, 73], dtype=np.uint8)
BOUNDING_BOX_RGB = np.array([220, 64, 64], dtype=np.uint8)


@dataclass(frozen=True)
class ProjectionRenderBounds:
    mins: np.ndarray
    maxs: np.ndarray

    def normalized(self):
        mins = np.asarray(self.mins, dtype=np.float64)
        maxs = np.asarray(self.maxs, dtype=np.float64)
        if mins.shape != (3,) or maxs.shape != (3,):
            raise ValueError('Projektions-Bounds muessen jeweils drei Koordinaten enthalten.')
        maxs = np.maximum(maxs, mins + 1e-9)
        return ProjectionRenderBounds(mins=mins, maxs=maxs)


class ProjectionViewRenderer:
    """Incremental renderer for X/Y/Z-aligned point cloud projection views."""

    _VIEWS = (
        (1, 2, 'Blick entlang X-Achse (Y-Z)', 'Y', 'Z'),
        (0, 2, 'Blick entlang Y-Achse (X-Z)', 'X', 'Z'),
        (0, 1, 'Blick entlang Z-Achse (X-Y)', 'X', 'Y'),
    )
    _MAX_RENDER_POINTS = 250_000

    def __init__(
        self,
        bounds: ProjectionRenderBounds,
        *,
        view_width: int = 360,
        view_height: int = 360,
        panel_gap: int = 16,
    ):
        self.bounds = bounds.normalized()
        self.view_width = max(4, int(view_width))
        self.view_height = max(4, int(view_height))
        self.panel_gap = max(0, int(panel_gap))
        self._total_width = self.view_width * 3 + self.panel_gap * 2
        self.has_points = False
        self._xyz_parts = []
        self._point_count = 0

    def consume(self, xyz: np.ndarray, target_mask: np.ndarray | None = None):
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.size == 0:
            return
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError('Punktarray muss die Form (n, 3) haben.')

        if target_mask is None:
            target_mask = np.ones(len(xyz), dtype=bool)
        else:
            target_mask = np.asarray(target_mask, dtype=bool)
            if target_mask.shape != (len(xyz),):
                raise ValueError('target_mask muss dieselbe Laenge wie das Punktarray haben.')

        finite_mask = np.isfinite(xyz).all(axis=1)
        if not np.any(finite_mask):
            return

        xyz = xyz[finite_mask]
        target_mask = target_mask[finite_mask]
        if len(xyz) == 0:
            return

        self._append_points(xyz)
        self.has_points = True

    def canvas(self) -> np.ndarray:
        return self._render_matplotlib_canvas()

    def _append_points(self, xyz: np.ndarray):
        remaining = self._MAX_RENDER_POINTS - self._point_count
        if remaining <= 0:
            return
        if len(xyz) > remaining:
            indices = np.linspace(0, len(xyz) - 1, num=remaining, dtype=np.int64)
            xyz = xyz[indices]
        self._xyz_parts.append(np.asarray(xyz, dtype=np.float64))
        self._point_count += int(len(xyz))

    def _points(self) -> np.ndarray:
        if not self._xyz_parts:
            return np.empty((0, 3), dtype=np.float64)
        if len(self._xyz_parts) == 1:
            return self._xyz_parts[0]
        return np.concatenate(self._xyz_parts, axis=0)

    def _render_matplotlib_canvas(self) -> np.ndarray:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError as exc:
            raise RuntimeError('matplotlib ist fuer Projektionsgrafiken erforderlich.') from exc

        dpi = 100
        figure = Figure(
            figsize=(self._total_width / dpi, self.view_height / dpi),
            dpi=dpi,
            facecolor=_rgb_float(BACKGROUND_RGB),
        )
        canvas = FigureCanvasAgg(figure)
        axes = figure.subplots(1, 3)
        figure.subplots_adjust(
            left=0.055,
            right=0.985,
            bottom=0.15,
            top=0.9,
            wspace=max(0.18, self.panel_gap / max(self.view_width, 1)),
        )

        points = self._points()
        box_color = _rgb_float(BOUNDING_BOX_RGB)
        grid_color = _rgb_float(GRID_RGB)

        for axis, view in zip(axes, self._VIEWS):
            axis_x, axis_y, title, x_label, y_label = view
            self._draw_matplotlib_view(
                axis,
                axis_x,
                axis_y,
                title,
                x_label,
                y_label,
                box_color,
                grid_color,
            )

        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8).copy()
        if len(points):
            for axis, view in zip(axes, self._VIEWS):
                axis_x, axis_y = view[0], view[1]
                self._rasterize_points(rgba, axis, points, axis_x, axis_y, REFERENCE_RGB)
        return np.ascontiguousarray(rgba[:, :, :3])

    def _draw_matplotlib_view(
        self,
        axis,
        axis_x: int,
        axis_y: int,
        title: str,
        x_label: str,
        y_label: str,
        box_color,
        grid_color,
    ):
        mins = self.bounds.mins
        maxs = self.bounds.maxs
        axis.set_title(title, fontsize=7, pad=3)
        axis.set_xlabel(x_label, fontsize=7, labelpad=1)
        axis.set_ylabel(y_label, fontsize=7, labelpad=1)
        x0 = float(mins[axis_x])
        x1 = float(maxs[axis_x])
        y0 = float(mins[axis_y])
        y1 = float(maxs[axis_y])
        pad_x = max((x1 - x0) * 0.03, 1e-9)
        pad_y = max((y1 - y0) * 0.03, 1e-9)
        axis.set_xlim(x0 - pad_x, x1 + pad_x)
        axis.set_ylim(y0 - pad_y, y1 + pad_y)
        axis.grid(True, color=grid_color, linewidth=0.5, alpha=0.75)
        axis.tick_params(labelsize=6, width=0.6, length=2)

        axis.plot(
            [x0, x1, x1, x0, x0],
            [y0, y0, y1, y1, y0],
            color=box_color,
            linestyle='--',
            linewidth=0.9,
            antialiased=False,
        )

    @staticmethod
    def _rasterize_points(rgba: np.ndarray, axis, points: np.ndarray, axis_x: int, axis_y: int, color: np.ndarray):
        xy = np.column_stack((points[:, axis_x], points[:, axis_y]))
        display_xy = axis.transData.transform(xy)
        width = int(rgba.shape[1])
        height = int(rgba.shape[0])

        px = np.rint(display_xy[:, 0]).astype(np.int32)
        py = (height - 1 - np.rint(display_xy[:, 1])).astype(np.int32)

        bbox = axis.bbox
        in_axis = (
            (display_xy[:, 0] >= bbox.x0)
            & (display_xy[:, 0] <= bbox.x1)
            & (display_xy[:, 1] >= bbox.y0)
            & (display_xy[:, 1] <= bbox.y1)
            & (px >= 0)
            & (px < width)
            & (py >= 0)
            & (py < height)
        )
        if not np.any(in_axis):
            return

        px = px[in_axis]
        py = py[in_axis]
        rgba[py, px, :3] = color
        rgba[py, px, 3] = 255


def _rgb_float(rgb: np.ndarray):
    return tuple((np.asarray(rgb, dtype=np.float64) / 255.0).tolist())


def render_projection_views_canvas(
    xyz: np.ndarray,
    target_mask: np.ndarray | None,
    bounds: ProjectionRenderBounds,
    *,
    view_width: int = 360,
    view_height: int = 360,
    panel_gap: int = 16,
) -> np.ndarray:
    renderer = ProjectionViewRenderer(
        bounds,
        view_width=view_width,
        view_height=view_height,
        panel_gap=panel_gap,
    )
    renderer.consume(xyz, target_mask)
    return renderer.canvas()
