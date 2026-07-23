# -*- coding: utf-8 -*-
"""Target plate detection: intensity proposal + voxel 3D-CNN + rigid-body fit.

Port of the three-stage pipeline from the voxel-mast-detection project
(scripts/find_target_candidates.py, train_target_classifier.py,
fit_target_poses.py / train_pose_head.py):

1. Stufe 1 (Kandidaten): retroreflektierende Cluster - Punkte ueber einem
   Intensitaets-Schwellwert werden in ein 5-cm-Gitter gebinnt, Zusammenhangs-
   komponenten mit tafelaehnlicher Ausdehnung werden Kandidaten; uebergrosse
   Cluster (Tafel an groesserer reflektierender Struktur) werden nahe der
   Saettigung nachgeclustert.
2. Stufe 2 (CNN): 0,96-m-Crop um jeden Kandidaten, voxelisieren zu einem
   2-Kanal-48^3-Gitter (log1p-Punktzahl + mittlere Intensitaet), ONNX-
   Klassifikator -> P(Tafel).
3. Stufe 3 (Pose): der starre Modellkoerper (Wandplatte + halbrunder Kopf +
   elliptische Fussplatte + Passpunkt-Zylinder) wird per Nelder-Mead in den
   Crop eingepasst; Startpose liefert der ONNX-Pose-Kopf (Fallback: PCA ueber
   die L-Ecke). Ergebnis ist die vordere Passpunkt-Spitze in Weltkoordinaten.

Pure numpy + onnxruntime; kein scipy, kein torch, kein QGIS-Import -
unit-testbar ausserhalb von QGIS. Nelder-Mead ist hier selbst implementiert.
"""

import math
import os
from dataclasses import dataclass, field

import numpy as np

from .target_plate_options import TargetPlateOptions

# ── Modellkoerper (cm), identisch zum Laser-Target-Projekt ────────────────────
_H_WALL = 17.0
_R_WALL = 7.0
_T_WALL = 1.0
_B_FOOT = 7.0
_T_FOOT = 1.0
_H_TOTAL = _H_WALL + _R_WALL
_PASSPUNKT_R = 0.5
_PASSPUNKT_Z = _H_TOTAL - 16.0
_PASSPUNKT_LEN = 3.0
PASSPUNKT_LOCAL_CM = np.array([0.0, -_PASSPUNKT_LEN, _PASSPUNKT_Z])

_NEIGHBOR_OFFSETS = [(dx, dy, dz)
                     for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                     if (dx, dy, dz) != (0, 0, 0)]


class TargetPlateError(RuntimeError):
    """Raised for configuration or inference errors of the target pipeline."""


@dataclass
class TargetPlateResult:
    """One accepted target plate detection."""

    object_id: int
    center: np.ndarray            #: Kandidaten-Schwerpunkt (Welt, m)
    probability: float
    n_bright_points: int
    n_crop_points: int
    intensity_max: int
    extent: tuple                 #: (dx, dy, dz) des hellen Clusters in m
    fitted: bool = False
    alpha_deg: float = 0.0
    inside_count: int = 0
    inside_ratio: float = 0.0
    passpoint: np.ndarray | None = None          #: gefittete Passpunkt-Spitze (Welt, m)
    body_outlines: list = field(default_factory=list)  #: Liste von (N,3)-Polylinien (Welt, m)
    cnn_fit_disagree_cm: float | None = None     #: Diskrepanz CNN-Tip vs. Fit-Tip [cm]; None ohne Pose-Kopf
    needs_review: bool = False                   #: Ampel: Diskrepanz >= review_disagree_cm -> manuell pruefen


# ── Implizite Koerperfunktion und Pose-Mathematik (cm) ────────────────────────

def _g_wall(x, y, z):
    z_top = _H_WALL + np.sqrt(np.maximum(_R_WALL**2 - x**2, 0.0))
    return np.maximum.reduce([np.abs(x) - _R_WALL,
                              np.maximum(-y, y - _T_WALL),
                              np.maximum(-z, z - z_top)])


def _g_foot(x, y, z):
    return np.maximum.reduce([x**2 / _R_WALL**2 + y**2 / _B_FOOT**2 - 1,
                              y,
                              np.maximum(-z, z - _T_FOOT)])


def _g_pin(x, y, z):
    r = np.sqrt(x**2 + (z - _PASSPUNKT_Z)**2)
    return np.maximum.reduce([r - _PASSPUNKT_R,
                              np.maximum(-_PASSPUNKT_LEN - y, y - _T_WALL)])


def g_body(x, y, z):
    """Signed implicit function of the full body; <= 0 means inside."""
    return np.minimum.reduce([_g_wall(x, y, z), _g_foot(x, y, z), _g_pin(x, y, z)])


def _to_local(points, theta):
    x0, y0, z0, alpha = theta
    d = points - np.array([x0, y0, z0])
    c, s = np.cos(alpha), np.sin(alpha)
    return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]


def count_inside(points, theta) -> int:
    xl, yl, zl = _to_local(points, theta)
    return int(np.count_nonzero(g_body(xl, yl, zl) <= 0.0))


def soft_score(points, theta, eps=1.0) -> float:
    xl, yl, zl = _to_local(points, theta)
    g = g_body(xl, yl, zl)
    return float(np.sum(1.0 / (1.0 + np.exp(np.clip(g / eps, -50, 50)))))


def apply_pose(theta, pts_local):
    x0, y0, z0, alpha = theta
    c, s = np.cos(alpha), np.sin(alpha)
    pts = np.atleast_2d(pts_local)
    return np.column_stack([x0 + c * pts[:, 0] - s * pts[:, 1],
                            y0 + s * pts[:, 0] + c * pts[:, 1],
                            z0 + pts[:, 2]])


def nelder_mead(objective, x0, *, step, xatol, fatol, max_iter):
    """Minimal pure-numpy Nelder-Mead (keine scipy-Abhaengigkeit in QGIS)."""
    n = len(x0)
    simplex = [np.asarray(x0, dtype=float)]
    for i in range(n):
        vertex = simplex[0].copy()
        vertex[i] += step[i]
        simplex.append(vertex)
    values = [objective(v) for v in simplex]

    for _ in range(max_iter):
        order = np.argsort(values)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if (np.max([np.linalg.norm(v - simplex[0]) for v in simplex[1:]]) < xatol
                and abs(values[-1] - values[0]) < fatol):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        reflected = centroid + (centroid - worst)
        f_reflected = objective(reflected)
        if f_reflected < values[0]:
            expanded = centroid + 2.0 * (centroid - worst)
            f_expanded = objective(expanded)
            if f_expanded < f_reflected:
                simplex[-1], values[-1] = expanded, f_expanded
            else:
                simplex[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-2]:
            simplex[-1], values[-1] = reflected, f_reflected
        else:
            contracted = centroid + 0.5 * (worst - centroid)
            f_contracted = objective(contracted)
            if f_contracted < values[-1]:
                simplex[-1], values[-1] = contracted, f_contracted
            else:
                best = simplex[0]
                simplex = [best] + [best + 0.5 * (v - best) for v in simplex[1:]]
                values = [values[0]] + [objective(v) for v in simplex[1:]]
    order = np.argsort(values)
    return simplex[order[0]]


def _fit_pose(points_cm, theta0, anchor_z0=None, anchor_lambda=0.0):
    """Two-stage Nelder-Mead refinement on the soft score (coarse then sharp).

    With a vertical anchor (anchor_z0 from the CNN pose head), a penalty
    ``anchor_lambda * (z0 - anchor_z0)**2`` keeps the body from sliding along
    a mast: the plates hang on masts (foot plate in the air), so the soft
    score alone is weakly constrained vertically while the CNN height is
    robust.
    """
    if anchor_z0 is not None and anchor_lambda > 0.0:
        def penalty(t):
            return anchor_lambda * (t[2] - anchor_z0) ** 2
    else:
        def penalty(t):
            return 0.0
    step = np.array([2.0, 2.0, 2.0, 0.2])
    theta = nelder_mead(lambda t: -soft_score(points_cm, t, 1.0) + penalty(t), theta0,
                        step=step, xatol=1e-2, fatol=1e-2, max_iter=2000)
    theta = nelder_mead(lambda t: -soft_score(points_cm, t, 0.3) + penalty(t), theta,
                        step=step * 0.25, xatol=1e-3, fatol=1e-3, max_iter=4000)
    theta = np.asarray(theta, dtype=float)
    theta[3] %= 2 * np.pi
    return theta


def _pca_init_L(points_cm, foot_band=2.5, z_floor_pct=1.0):
    """Fallback start pose from the L corner (wall + foot), like the notebook."""
    z = points_cm[:, 2]
    z_floor = np.percentile(z, z_floor_pct)
    foot_mask = z < z_floor + foot_band
    wall_pts = points_cm[~foot_mask]
    if len(wall_pts) < 20:
        wall_pts = points_cm
    wc = wall_pts.mean(axis=0)
    cov = np.cov((wall_pts - wc).T)
    _, evecs = np.linalg.eigh(cov)
    in_plane = [evecs[:, 2], evecs[:, 1]]
    width = min(in_plane, key=lambda v: abs(v[2]))
    width = width / np.linalg.norm(width)
    alpha = math.atan2(width[1], width[0])
    foot_pts = points_cm[foot_mask]
    z0 = float(np.median(foot_pts[:, 2]) - _T_FOOT) if len(foot_pts) >= 10 else float(z_floor)
    return np.array([wc[0], wc[1], z0, alpha])


def body_outlines_local_cm():
    """Outline polylines of the body in its local frame (cm): wall front/back + foot."""
    n = 60
    arc = np.linspace(np.pi, 0, n)
    wall_x = np.concatenate([[-_R_WALL, -_R_WALL], _R_WALL * np.cos(arc), [_R_WALL, _R_WALL, -_R_WALL]])
    wall_z = np.concatenate([[0, _H_WALL], _H_WALL + _R_WALL * np.sin(arc), [_H_WALL, 0, 0]])
    ellipse = np.linspace(np.pi, 2 * np.pi, n)
    foot_x = np.concatenate([[-_R_WALL], _R_WALL * np.cos(ellipse), [_R_WALL, -_R_WALL]])
    foot_y = np.concatenate([[0], _B_FOOT * np.sin(ellipse), [0, 0]])
    return [
        np.column_stack([wall_x, np.zeros_like(wall_x), wall_z]),                # Wand vorn
        np.column_stack([wall_x, np.full_like(wall_x, _T_WALL), wall_z]),        # Wand hinten
        np.column_stack([foot_x, foot_y, np.zeros_like(foot_x)]),                # Fuss unten
        np.column_stack([foot_x, foot_y, np.full_like(foot_x, _T_FOOT)]),        # Fuss oben
    ]


# ── ONNX-Sessions ─────────────────────────────────────────────────────────────

class _OnnxSession:
    """Minimal onnxruntime wrapper returning raw outputs."""

    def __init__(self, model_path: str, label: str):
        if not model_path:
            raise TargetPlateError(f'Keine ONNX-Modelldatei fuer {label} angegeben.')
        if not os.path.isfile(model_path):
            raise TargetPlateError(f'ONNX-Modelldatei nicht gefunden: {model_path}')
        try:
            import onnxruntime
        except ImportError as exc:
            raise TargetPlateError(
                'onnxruntime ist nicht installiert. Bitte installieren: pip install onnxruntime'
            ) from exc
        try:
            self._session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        except Exception as exc:
            raise TargetPlateError(f'ONNX-Modell ({label}) konnte nicht geladen werden: {exc}') from exc
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def run(self, batch: np.ndarray) -> np.ndarray:
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        return np.asarray(self._session.run([self._output_name], {self._input_name: batch})[0])


# ── Detektor ──────────────────────────────────────────────────────────────────

class TargetPlateDetector:
    """Three-stage target plate pipeline over one LAS/LAZ file (streaming)."""

    wants_file_input = True

    def __init__(self, options: TargetPlateOptions):
        self.options = options
        self.last_run_stats: dict = {}
        self._classifier = _OnnxSession(options.classifier_path, 'Klassifikator')
        self._pose_model = (_OnnxSession(options.pose_model_path, 'Pose-Kopf')
                            if options.pose_model_path else None)

    # -- Stufe 1 ---------------------------------------------------------------

    def _iter_chunks(self, file_path: str):
        try:
            import laspy
        except ImportError as exc:
            raise TargetPlateError('laspy ist nicht installiert.') from exc
        with laspy.open(file_path) as reader:
            for chunk in reader.chunk_iterator(self.options.chunk_size):
                try:
                    intensity = np.asarray(chunk.intensity)
                except (AttributeError, ValueError) as exc:
                    raise TargetPlateError(
                        'Die Punktwolke hat kein Intensitaets-Attribut - die '
                        'Zieltafel-Detektion braucht Intensitaeten.'
                    ) from exc
                yield (np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.z), intensity)

    def _collect_bright(self, file_path: str):
        parts = {'x': [], 'y': [], 'z': [], 'i': []}
        for x, y, z, intensity in self._iter_chunks(file_path):
            mask = intensity >= self.options.bright_threshold
            if not mask.any():
                continue
            parts['x'].append(x[mask])
            parts['y'].append(y[mask])
            parts['z'].append(z[mask])
            parts['i'].append(intensity[mask])
        if not parts['x']:
            return np.empty((0, 3)), np.empty(0, dtype=np.int64)
        xyz = np.column_stack([np.concatenate(parts['x']),
                               np.concatenate(parts['y']),
                               np.concatenate(parts['z'])])
        return xyz, np.concatenate(parts['i']).astype(np.int64)

    @staticmethod
    def _cluster_cells(keys: np.ndarray) -> list:
        """Connected components (26er) over occupied cells; packed-int64 keys."""
        base = keys.min(axis=0) - 1
        span = keys.max(axis=0) - base + 2
        packed = ((keys[:, 0] - base[0]) * span[1] + (keys[:, 1] - base[1])) * span[2] + (keys[:, 2] - base[2])
        cells, inverse = np.unique(packed, return_inverse=True)
        cell_ids = {int(cell): index for index, cell in enumerate(cells)}
        packed_offsets = [int((dx * span[1] + dy) * span[2] + dz) for dx, dy, dz in _NEIGHBOR_OFFSETS]
        labels = np.full(len(cells), -1)
        current = 0
        for start in range(len(cells)):
            if labels[start] >= 0:
                continue
            labels[start] = current
            queue = [start]
            while queue:
                cell = int(cells[queue.pop()])
                for off in packed_offsets:
                    neighbor = cell_ids.get(cell + off)
                    if neighbor is not None and labels[neighbor] < 0:
                        labels[neighbor] = current
                        queue.append(neighbor)
            current += 1
        point_labels = labels[inverse]
        order = np.argsort(point_labels, kind='stable')
        boundaries = np.searchsorted(point_labels[order], np.arange(1, current))
        return np.split(order, boundaries)

    def _find_candidates(self, xyz: np.ndarray, intensity: np.ndarray) -> list:
        opts = self.options
        keys = np.floor(xyz / opts.cell_size).astype(np.int64)
        accepted = []
        for indices in self._cluster_cells(keys):
            if indices.size < opts.min_points:
                continue
            if intensity[indices].max() < opts.peak_threshold:
                continue
            points = xyz[indices]
            extent = points.max(axis=0) - points.min(axis=0)
            if max(extent[0], extent[1]) > opts.max_extent_xy or extent[2] > opts.max_extent_z:
                # Tafel mit groesserer reflektierender Struktur verschmolzen:
                # nahe der Saettigung nach-clustern, tafelgrosse Teile behalten
                hot = indices[intensity[indices] >= opts.split_threshold]
                if hot.size < opts.split_min_points:
                    continue
                for sub in self._cluster_cells(np.floor(xyz[hot] / opts.cell_size).astype(np.int64)):
                    sub_indices = hot[sub]
                    if sub_indices.size < opts.split_min_points:
                        continue
                    sub_extent = xyz[sub_indices].max(axis=0) - xyz[sub_indices].min(axis=0)
                    if max(sub_extent[0], sub_extent[1]) <= opts.max_extent_xy and sub_extent[2] <= opts.max_extent_z:
                        accepted.append(sub_indices)
                continue
            accepted.append(indices)
        return accepted

    # -- Stufe 2 ---------------------------------------------------------------

    def _collect_crops(self, file_path: str, centers: np.ndarray) -> list:
        """Second streaming pass: full point cloud +- half crop around each center."""
        half = self.options.grid_size * self.options.voxel_size / 2.0
        crops = [{'p': [], 'i': []} for _ in range(len(centers))]
        # Grobfilter: 1-m-Zellen, die ein Crop ueberlappt
        wanted: dict[tuple, list] = {}
        for index, center in enumerate(centers):
            for dx in (-half, half):
                for dy in (-half, half):
                    wanted.setdefault((math.floor(center[0] + dx), math.floor(center[1] + dy)), []).append(index)
        for x, y, z, intensity in self._iter_chunks(file_path):
            cell_x = np.floor(x).astype(np.int64)
            cell_y = np.floor(y).astype(np.int64)
            for (cx, cy), candidate_indices in wanted.items():
                cell_mask = (cell_x == cx) & (cell_y == cy)
                if not cell_mask.any():
                    continue
                sub_x, sub_y, sub_z, sub_i = x[cell_mask], y[cell_mask], z[cell_mask], intensity[cell_mask]
                for index in set(candidate_indices):
                    center = centers[index]
                    mask = ((np.abs(sub_x - center[0]) <= half)
                            & (np.abs(sub_y - center[1]) <= half)
                            & (np.abs(sub_z - center[2]) <= half))
                    if not mask.any():
                        continue
                    crops[index]['p'].append(np.column_stack([sub_x[mask] - center[0],
                                                              sub_y[mask] - center[1],
                                                              sub_z[mask] - center[2]]))
                    crops[index]['i'].append(sub_i[mask])
        merged = []
        for crop in crops:
            if crop['p']:
                merged.append((np.concatenate(crop['p']), np.concatenate(crop['i']).astype(np.float32)))
            else:
                merged.append((np.empty((0, 3)), np.empty(0, dtype=np.float32)))
        return merged

    def _voxelize(self, points: np.ndarray, intensity: np.ndarray) -> np.ndarray:
        """3-channel voxel grid: log1p point count, mean intensity, max intensity
        (saturation). The classifier uses the first two channels, the pose head
        all three - the saturation channel makes the retro-reflective plate a
        crisp signal instead of washing it out in the mean."""
        grid = self.options.grid_size
        voxel = self.options.voxel_size
        half = grid * voxel / 2.0
        indices = np.clip(((points + half) / voxel).astype(np.int64), 0, grid - 1)
        flat = (indices[:, 0] * grid + indices[:, 1]) * grid + indices[:, 2]
        counts = np.bincount(flat, minlength=grid**3).astype(np.float32)
        intensity_sum = np.bincount(flat, weights=intensity, minlength=grid**3).astype(np.float32)
        mean_intensity = np.divide(intensity_sum, counts, out=np.zeros_like(counts), where=counts > 0)
        max_intensity = np.zeros(grid**3, dtype=np.float32)
        np.maximum.at(max_intensity, flat, intensity)
        return np.stack([np.log1p(counts.reshape(grid, grid, grid)),
                         (mean_intensity / 65535.0).reshape(grid, grid, grid),
                         (max_intensity / 65535.0).reshape(grid, grid, grid)])

    # -- Stufe 3 ---------------------------------------------------------------

    def _fit_body(self, result: TargetPlateResult, points: np.ndarray, intensity: np.ndarray, grid: np.ndarray):
        opts = self.options
        points_cm = points * 100.0
        box = ((np.abs(points_cm[:, 0]) <= opts.fit_box_xy * 100.0)
               & (np.abs(points_cm[:, 1]) <= opts.fit_box_xy * 100.0)
               & (np.abs(points_cm[:, 2]) <= opts.fit_box_z * 100.0))
        fit_points = points_cm[box]
        if len(fit_points) < 50:
            return

        anchor_z0 = None
        cnn_tip_cm = None
        if self._pose_model is not None:
            out = self._pose_model.run(grid[None].astype(np.float32))[0]
            tip, alpha0 = out[:3], float(math.atan2(out[3], out[4]))
            cnn_tip_cm = np.asarray(tip, dtype=float)
            c, s = np.cos(alpha0), np.sin(alpha0)
            tip_rot = np.array([c * PASSPUNKT_LOCAL_CM[0] - s * PASSPUNKT_LOCAL_CM[1],
                                s * PASSPUNKT_LOCAL_CM[0] + c * PASSPUNKT_LOCAL_CM[1],
                                PASSPUNKT_LOCAL_CM[2]])
            theta0 = np.array([tip[0] - tip_rot[0], tip[1] - tip_rot[1], tip[2] - tip_rot[2], alpha0])
            anchor_z0 = theta0[2]   # CNN-Hoehe als vertikaler Anker gegen Mast-Drift
        else:
            theta0 = _pca_init_L(fit_points)

        theta = _fit_pose(fit_points, theta0, anchor_z0=anchor_z0, anchor_lambda=opts.anchor_lambda)
        inside = count_inside(fit_points, theta)
        tip_fit_cm = apply_pose(theta, PASSPUNKT_LOCAL_CM)[0]
        tip_world = result.center + tip_fit_cm / 100.0
        if cnn_tip_cm is not None:
            # Ampel: CNN-Vorhersage und Modellkoerper-Fit sind zwei unabhaengige
            # Positionsschaetzer - grosse Diskrepanz heisst, mindestens einer
            # liegt daneben (Typ-Abweichler, Fit in falscher Ecke, ...).
            result.cnn_fit_disagree_cm = float(np.linalg.norm(cnn_tip_cm - tip_fit_cm))
            if opts.review_disagree_cm > 0.0:
                result.needs_review = result.cnn_fit_disagree_cm >= opts.review_disagree_cm
        result.fitted = True
        result.alpha_deg = float(np.degrees(theta[3]))
        result.inside_count = inside
        result.inside_ratio = inside / len(fit_points)
        result.passpoint = tip_world
        result.body_outlines = [result.center + apply_pose(theta, outline) / 100.0
                                for outline in body_outlines_local_cm()]

    # -- Pipeline ----------------------------------------------------------------

    def detect_file(self, file_path: str, feedback=None) -> list:
        def info(message):
            if feedback is not None:
                feedback.pushInfo(message)

        opts = self.options
        xyz, intensity = self._collect_bright(file_path)
        info(f'Stufe 1: {len(xyz)} helle Punkte (Intensitaet >= {opts.bright_threshold})')
        if not len(xyz):
            self.last_run_stats = {'bright_points': 0, 'candidates': 0, 'results': 0}
            return []

        groups = self._find_candidates(xyz, intensity)
        info(f'Stufe 1: {len(groups)} Kandidaten')
        if not groups:
            self.last_run_stats = {'bright_points': len(xyz), 'candidates': 0, 'results': 0}
            return []
        centers = np.array([xyz[indices].mean(axis=0) for indices in groups])

        crops = self._collect_crops(file_path, centers)
        grids = np.stack([self._voxelize(points, crop_intensity)
                          for points, crop_intensity in crops])
        probabilities = np.empty(len(grids), dtype=np.float32)
        for start in range(0, len(grids), opts.batch_size):
            # Klassifikator nutzt die ersten 2 Kanaele (Punktzahl + mittlere Intensitaet)
            logits = self._classifier.run(grids[start:start + opts.batch_size, :2])
            probabilities[start:start + len(logits)] = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
        accepted = np.flatnonzero(probabilities >= opts.probability_threshold)
        info(f'Stufe 2: {len(accepted)} von {len(groups)} Kandidaten als Tafel akzeptiert')

        results = []
        for object_id, index in enumerate(accepted, start=1):
            indices = groups[index]
            extent = xyz[indices].max(axis=0) - xyz[indices].min(axis=0)
            result = TargetPlateResult(
                object_id=object_id,
                center=centers[index],
                probability=float(probabilities[index]),
                n_bright_points=int(indices.size),
                n_crop_points=int(len(crops[index][0])),
                intensity_max=int(intensity[indices].max()),
                extent=(float(extent[0]), float(extent[1]), float(extent[2])),
            )
            if opts.fit_enabled:
                self._fit_body(result, crops[index][0], crops[index][1], grids[index])
            results.append(result)
        fitted = sum(1 for r in results if r.fitted)
        flagged = sum(1 for r in results if r.needs_review)
        info(f'Stufe 3: {fitted} von {len(results)} Detektionen gefittet')
        if opts.review_disagree_cm > 0.0 and self._pose_model is not None:
            info(f'Ampel: {flagged} Detektion(en) zur manuellen Pruefung geflaggt '
                 f'(CNN-vs-Fit-Diskrepanz >= {opts.review_disagree_cm:g} cm)')
        self.last_run_stats = {'bright_points': int(len(xyz)), 'candidates': len(groups),
                               'results': len(results), 'fitted': fitted, 'flagged': flagged}
        return results
