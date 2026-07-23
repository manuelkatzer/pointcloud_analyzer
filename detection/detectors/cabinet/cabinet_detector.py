# -*- coding: utf-8 -*-
"""Switch-cabinet detection (port of the voxel-mast-detection pipeline).

Schaltschraenke/Schaltkaesten are remarkably uniform: ~1.8 m tall boxes
with 0.45-0.5 m^2 footprint, free-standing next to the track. Two stages:

1. Vertical-block proposal: per 25 cm cell a vertical occupancy profile
   over the local ground (neighbourhood median of cell minima). Cabinet
   cells are continuously occupied from ~0.2 to ~1.6 m and have AIR above
   2.3 m (bushes and trees continue upwards - the main vegetation filter).
   Connected cell groups with compact extent (<= 2.2 m, walls are longer)
   and a plausible top height become candidates. Recall-oriented.
2. 3D CNN on a 2.56 m voxel cube (64^3 @ 4 cm, point count + intensity),
   aligned to the candidate's own principal axis. The ONNX model was
   trained on the Strecke-1720 ground truth with instance transplantation
   augmentation; section-CV blind: PR-AUC 0.462.

Pure numpy + onnxruntime; unit-testable without QGIS (stage 1 alone when
no model path is configured).
"""

import warnings

import numpy as np

from .cabinet_options import CabinetOptions


def _nachbarschafts_median(werte: np.ndarray, radius: int) -> np.ndarray:
    """NaN-tolerant median over the (2r+1)^2 window, chunked along axis 0."""
    n_s = werte.shape[0]
    ergebnis = np.empty_like(werte, dtype=np.float32)
    fenster = (2 * radius + 1) ** 2
    chunk = max(32, int(3_000_000 / max(1, werte.shape[1] * fenster)))
    for start in range(0, n_s, chunk):
        ende = min(n_s, start + chunk)
        lo, hi = max(0, start - radius), min(n_s, ende + radius)
        block = werte[lo:hi]
        stapel = []
        for ds in range(-radius, radius + 1):
            vs = np.roll(block, ds, axis=0)
            if ds > 0:
                vs[:ds] = np.nan
            elif ds < 0:
                vs[ds:] = np.nan
            for dq in range(-radius, radius + 1):
                vq = np.roll(vs, dq, axis=1)
                if dq > 0:
                    vq[:, :dq] = np.nan
                elif dq < 0:
                    vq[:, dq:] = np.nan
                stapel.append(vq)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(np.stack(stapel).astype(np.float32), axis=0)
        ergebnis[start:ende] = med[start - lo:start - lo + (ende - start)]
    return ergebnis


def _connected_components(maske: np.ndarray) -> list:
    """8-connected components of a boolean grid as lists of (row, col)."""
    besucht = np.zeros_like(maske, dtype=bool)
    n_r, n_c = maske.shape
    komponenten = []
    for r0, c0 in zip(*np.nonzero(maske)):
        if besucht[r0, c0]:
            continue
        stapel = [(int(r0), int(c0))]
        besucht[r0, c0] = True
        zellen = []
        while stapel:
            r, c = stapel.pop()
            zellen.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n_r and 0 <= cc < n_c and maske[rr, cc] \
                        and not besucht[rr, cc]:
                    besucht[rr, cc] = True
                    stapel.append((rr, cc))
        komponenten.append(zellen)
    return komponenten


class CabinetDetector:
    """Detects switch cabinets; returns world-coordinate candidates."""

    def __init__(self, options: CabinetOptions | None = None):
        self.options = options or CabinetOptions()
        self._session = None

    # ------------------------------------------------------------------
    def detect(self, xyz: np.ndarray, intensity: np.ndarray | None = None) -> list[dict]:
        """Return cabinet detections as dicts with world coordinates.

        Each dict has: x, y, z_boden, top (height above local ground),
        flaeche, ausdehnung, kern_punkte and - when an ONNX model is
        configured - score. Without a model all proposals are returned
        with score None (recall-oriented raw candidates).
        """
        o = self.options
        kandidaten = self._vertikalblock_proposal(xyz)
        if not kandidaten:
            return []
        if not o.model_path:
            for k in kandidaten:
                k['score'] = None
            return kandidaten

        inten = (np.asarray(intensity, dtype=np.float32) if intensity is not None
                 else np.zeros(len(xyz), dtype=np.float32))
        ordnung = np.argsort(xyz[:, 0])
        xs = xyz[ordnung, 0]
        ys = xyz[ordnung, 1]
        zs = xyz[ordnung, 2]
        ins = inten[ordnung]

        ergebnis = []
        for k in kandidaten:
            grid = self._klassifikations_grid(k, xs, ys, zs, ins)
            if grid is None:
                continue
            score = float(self._score(grid))
            if score >= o.score_schwelle:
                k['score'] = round(score, 4)
                ergebnis.append(k)
        return ergebnis

    # ------------------------------------------------------------------
    def _vertikalblock_proposal(self, xyz: np.ndarray) -> list[dict]:
        o = self.options
        if len(xyz) < 1000:
            return []
        x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        x0, y0 = float(x.min()), float(y.min())
        n_r = int((x.max() - x0) / o.zelle) + 1
        n_c = int((y.max() - y0) / o.zelle) + 1
        ir = ((x - x0) / o.zelle).astype(np.int64)
        ic = ((y - y0) / o.zelle).astype(np.int64)
        flat = ir * n_c + ic

        ordnung = np.argsort(flat, kind='stable')
        flat_s = flat[ordnung]
        starts = np.r_[0, np.flatnonzero(np.diff(flat_s)) + 1]
        boden_grid = np.full(n_r * n_c, np.nan, dtype=np.float32)
        boden_grid[flat_s[starts]] = np.minimum.reduceat(z[ordnung], starts)
        boden = _nachbarschafts_median(boden_grid.reshape(n_r, n_c),
                                       o.boden_radius).reshape(-1)

        h = z - boden[flat]
        gueltig = np.isfinite(h)
        n_kern_schichten = int((o.kern_hi - o.kern_lo) / o.schicht)

        im_kern = gueltig & (h >= o.kern_lo) & (h < o.kern_hi)
        n_kern = np.bincount(flat[im_kern], minlength=n_r * n_c)
        im_stoer = gueltig & (h >= o.stoer_lo) & (h < o.stoer_hi)
        n_stoer = np.bincount(flat[im_stoer], minlength=n_r * n_c)
        schicht_idx = ((h[im_kern] - o.kern_lo) / o.schicht).astype(np.int64)
        paare = np.unique(flat[im_kern] * n_kern_schichten + schicht_idx)
        n_schichten = np.bincount(paare // n_kern_schichten, minlength=n_r * n_c)

        im_top = gueltig & (h >= 0.2) & (h < 3.0)
        top_h = np.zeros(n_r * n_c)
        if im_top.any():
            o2 = np.argsort(flat[im_top], kind='stable')
            f2 = flat[im_top][o2]
            s2 = np.r_[0, np.flatnonzero(np.diff(f2)) + 1]
            top_h[f2[s2]] = np.maximum.reduceat(h[im_top][o2], s2)

        maske = ((n_schichten >= o.min_schichten)
                 & (n_kern >= o.min_kern_punkte)
                 & (n_stoer <= o.max_stoer_anteil * np.maximum(n_kern, 1))
                 ).reshape(n_r, n_c)

        kandidaten = []
        for zellen in _connected_components(maske):
            if not (o.min_zellen <= len(zellen) <= o.max_zellen):
                continue
            arr = np.array(zellen)
            ausdehnung = (arr.max(axis=0) - arr.min(axis=0) + 1) * o.zelle
            if not (o.min_ausdehnung <= ausdehnung.max() <= o.max_ausdehnung):
                continue
            ids = arr[:, 0] * n_c + arr[:, 1]
            gruppe_top = float(top_h[ids].max())
            if not (o.top_lo <= gruppe_top <= o.top_hi):
                continue
            gewichte = n_kern[ids].astype(float)
            cx = x0 + float(np.average(arr[:, 0] + 0.5, weights=gewichte)) * o.zelle
            cy = y0 + float(np.average(arr[:, 1] + 0.5, weights=gewichte)) * o.zelle
            zc = ids[int(np.argmax(gewichte))]
            kandidaten.append(dict(
                x=round(cx, 3), y=round(cy, 3),
                z_boden=round(float(boden[zc]), 3),
                top=round(gruppe_top, 2),
                flaeche=round(len(zellen) * o.zelle * o.zelle, 3),
                ausdehnung=round(float(ausdehnung.max()), 2),
                kern_punkte=int(gewichte.sum()),
            ))
        return kandidaten

    # ------------------------------------------------------------------
    def _klassifikations_grid(self, k: dict, xs, ys, zs, ins):
        """PCA-aligned 64^3 @ 4 cm voxel grid around the candidate."""
        o = self.options
        rad = o.crop_half * 1.45
        lo = np.searchsorted(xs, k['x'] - rad)
        hi = np.searchsorted(xs, k['x'] + rad)
        nah = np.abs(ys[lo:hi] - k['y']) <= rad
        if nah.sum() < 80:
            return None
        dx = xs[lo:hi][nah] - k['x']
        dy = ys[lo:hi][nah] - k['y']
        zz = zs[lo:hi][nah]
        zi = ins[lo:hi][nah]
        h = zz - k['z_boden']

        kern = (h >= 0.2) & (h < 1.6) & (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
        if kern.sum() >= 30:
            m = np.column_stack([dx[kern], dy[kern]])
            m = m - m.mean(axis=0)
            cov = m.T @ m / len(m)
            _, ev = np.linalg.eigh(cov)
            yaw = float(np.arctan2(ev[1, -1], ev[0, -1]))
        else:
            yaw = 0.0
        c, s = np.cos(-yaw), np.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        z_mitte = k['z_boden'] + o.z_mitte_ueber_boden
        im_wuerfel = ((np.abs(lx) <= o.crop_half) & (np.abs(ly) <= o.crop_half)
                      & (np.abs(zz - z_mitte) <= o.crop_half))
        if im_wuerfel.sum() < 80:
            return None
        return self._voxelize(lx[im_wuerfel], ly[im_wuerfel],
                              zz[im_wuerfel] - z_mitte, zi[im_wuerfel])

    def _voxelize(self, x, y, z, intensity) -> np.ndarray:
        o = self.options
        g = o.grid
        halb = g * o.voxel / 2
        ix = np.clip(((x + halb) / o.voxel).astype(np.int64), 0, g - 1)
        iy = np.clip(((y + halb) / o.voxel).astype(np.int64), 0, g - 1)
        iz = np.clip(((z + halb) / o.voxel).astype(np.int64), 0, g - 1)
        flat = (ix * g + iy) * g + iz
        counts = np.bincount(flat, minlength=g ** 3).astype(np.float32)
        isum = np.bincount(flat, weights=intensity, minlength=g ** 3).astype(np.float32)
        imean = np.where(counts > 0, isum / np.maximum(counts, 1), 0.0)
        return np.stack([np.log1p(counts.reshape(g, g, g)),
                         (imean / 65535.0).reshape(g, g, g)])

    def _score(self, grid: np.ndarray) -> float:
        if self._session is None:
            import onnxruntime
            self._session = onnxruntime.InferenceSession(
                self.options.model_path, providers=['CPUExecutionProvider'])
        eingabe = grid[np.newaxis].astype(np.float32)
        name = self._session.get_inputs()[0].name
        logit = float(self._session.run(None, {name: eingabe})[0].reshape(-1)[0])
        return 1.0 / (1.0 + np.exp(-logit))
