# -*- coding: utf-8 -*-
"""Track-magnet detection (port of the voxel-mast-detection magnet pipeline).

PZB/HZ track magnets are only 7-18 cm high - far below any vertical object
search - but they are extremely point-dense, form-stable lids in a defined
position relative to the track. The pipeline therefore works on surfaces,
not on heights above ground:

1. Per 25 cm cell the p90 surface height; the neighbourhood median of these
   surfaces is the local sleeper/ground level. A magnet is a small cluster
   of cells 6-35 cm ABOVE that level (height bands over the ground minimum
   fail: the whole track bed sits 5-40 cm above the lowest ballast).
2. Rail heads share that elevation but are linear along the axis - a
   longitudinal occupancy window erodes them.
3. Each remaining blob gets lid features from a PCA plane fit of its point
   crop: thickness, planarity, area, horizontality.
4. Precision rule against the detected rails: magnet lids sit in a ring
   band 0.18-0.42 m beside a rail head (validated: all 19 ground-truth
   magnets at 0.22-0.38 m), while the false-positive modes live ON the rail
   or at track centre. Plus plausibility: horizontal, <= 0.5 m^2, thin.

Pure numpy; unit-testable without QGIS.
"""

import warnings

import numpy as np

from ..rail.rail_detector import axis_from_cloud
from ..voxelmast.voxel_mast_detector import StraightAxis2D
from .magnet_options import MagnetOptions


def rail_segments_from_chains(ketten: list) -> np.ndarray:
    """Rail-head segments (x1, y1, x2, y2) from RailDetector chains.

    Both rails of every chain become polylines; consecutive slices are
    connected (RailDetector slices are 2 m apart within a chain).
    """
    segs = []
    for kette in ketten:
        for seite in ('links', 'rechts'):
            xs = np.array([g[f'x_{seite}'] for g in kette])
            ys = np.array([g[f'y_{seite}'] for g in kette])
            if len(xs) >= 2:
                segs.append(np.column_stack([xs[:-1], ys[:-1], xs[1:], ys[1:]]))
    if not segs:
        return np.zeros((0, 4))
    return np.vstack(segs)


def _distance_to_segments(px: float, py: float, segs: np.ndarray) -> float:
    ax, ay, bx, by = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    abx, aby = bx - ax, by - ay
    laenge2 = np.maximum(abx * abx + aby * aby, 1e-12)
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / laenge2, 0.0, 1.0)
    dx, dy = px - (ax + t * abx), py - (ay + t * aby)
    return float(np.sqrt(np.min(dx * dx + dy * dy)))


def _nachbarschafts_median(werte: np.ndarray, radius: int) -> np.ndarray:
    """NaN-tolerant median over the (2r+1)^2 window, chunked along axis 0.

    The naive stack of (2r+1)^2 shifted copies would need
    cells * 121 * 4 bytes at radius 5 - chunking bounds that to the chunk.
    """
    n_s = werte.shape[0]
    ergebnis = np.empty_like(werte, dtype=np.float32)
    chunk = max(64, int(4_000_000 / max(1, werte.shape[1] * (2 * radius + 1) ** 2)))
    for start in range(0, n_s, chunk):
        ende = min(n_s, start + chunk)
        lo = max(0, start - radius)
        hi = min(n_s, ende + radius)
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
    """4-connected components of a boolean grid as lists of (row, col)."""
    besucht = np.zeros_like(maske, dtype=bool)
    n_s, n_q = maske.shape
    komponenten = []
    rs, cs = np.nonzero(maske)
    for r0, c0 in zip(rs, cs):
        if besucht[r0, c0]:
            continue
        stapel = [(int(r0), int(c0))]
        besucht[r0, c0] = True
        zellen = []
        while stapel:
            r, c = stapel.pop()
            zellen.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n_s and 0 <= cc < n_q and maske[rr, cc] and not besucht[rr, cc]:
                    besucht[rr, cc] = True
                    stapel.append((rr, cc))
        komponenten.append(zellen)
    return komponenten


class MagnetDetector:
    """Detects PZB/HZ track magnets; needs the rail chains for the ring rule."""

    def __init__(self, options: MagnetOptions | None = None):
        self.options = options or MagnetOptions()

    def detect(self, xyz: np.ndarray, rail_ketten: list) -> list[dict]:
        """Return magnet detections as dicts with world coordinates.

        ``rail_ketten`` is the RailDetector result for the SAME cloud. The
        ring-band rule is the core precision criterion - without any
        detected rail no detection is emitted.

        Each dict has: x, y, z (lid top), schienen_abstand, band_punkte,
        n_zellen, flaeche, dicke, planar, normal_z.
        """
        o = self.options
        segs = rail_segments_from_chains(rail_ketten)
        if len(segs) == 0 or len(xyz) == 0:
            return []

        if o.axis is not None:
            achse = StraightAxis2D.from_points(o.axis[0], o.axis[1])
        else:
            achse = axis_from_cloud(xyz)

        s_alle, q_alle = achse.project(xyz[:, 0], xyz[:, 1])
        drin = np.abs(q_alle) < o.korridor
        s = s_alle[drin]
        if len(s) == 0:
            return []
        q = q_alle[drin]
        z = xyz[drin, 2]
        s_offset = float(s.min())
        s = s - s_offset

        n_s = max(1, int(np.ceil((float(s.max()) + 1e-6) / o.zelle)))
        n_q = int(2 * o.korridor / o.zelle)
        si = np.minimum((s / o.zelle).astype(np.int64), n_s - 1)
        qi = np.minimum(((q + o.korridor) / o.zelle).astype(np.int64), n_q - 1)
        flat = si * n_q + qi

        # Zell-Minimum und z-Histogramm (hist_bins x hist_bin ueber Minimum)
        min_z = np.full(n_s * n_q, np.inf)
        np.minimum.at(min_z, flat, z)
        h = z - min_z[flat]
        b = np.clip((h / o.hist_bin).astype(np.int64), 0, o.hist_bins - 1)
        hist = np.bincount(flat * o.hist_bins + b,
                           minlength=n_s * n_q * o.hist_bins
                           ).reshape(n_s * n_q, o.hist_bins).astype(np.uint32)

        counts = hist.sum(axis=1)
        kum = np.cumsum(hist, axis=1)
        ziel = (0.9 * counts).astype(np.uint32)[:, None]
        p90_bin = np.argmax(kum >= np.maximum(ziel, 1), axis=1)
        with np.errstate(all='ignore'):
            top = np.where(counts >= 10, min_z + (p90_bin + 0.5) * o.hist_bin, np.nan)
        top_grid = top.reshape(n_s, n_q).astype(np.float32)

        referenz = _nachbarschafts_median(top_grid, o.referenz_radius)
        eleva = top_grid - referenz

        # Punkte oberhalb Referenz+0.05 je Zelle (aus dem Histogramm)
        schwellen_hoehe = np.nan_to_num(referenz.reshape(-1) + 0.05 - min_z, nan=0.0,
                                        posinf=0.0, neginf=0.0)
        schwellen_bin = np.clip((schwellen_hoehe / o.hist_bin).astype(np.int64),
                                0, o.hist_bins - 1)
        unterhalb = np.take_along_axis(kum, schwellen_bin[:, None], axis=1)[:, 0]
        top_punkte = (kum[:, -1] - unterhalb).reshape(n_s, n_q)

        maske = (np.nan_to_num(eleva, nan=-1) >= o.elev_lo) \
            & (np.nan_to_num(eleva, nan=99) <= o.elev_hi) \
            & (top_punkte >= o.min_top_punkte)

        # Schienen-Erosion: linear laengs belegte Zellen im Magnet-Band
        belegt = ((np.nan_to_num(eleva, nan=-1) >= 0.08)
                  & (np.nan_to_num(eleva, nan=99) <= 0.35)
                  & (top_punkte >= o.rail_min_punkte)).astype(np.int32)
        kum_s = np.cumsum(np.vstack([np.zeros((1, n_q), np.int32), belegt]), axis=0)
        halb = o.rail_fenster // 2
        fenster_summe = np.empty_like(belegt)
        for zeile in range(n_s):
            lo, hi = max(0, zeile - halb), min(n_s, zeile + halb + 1)
            fenster_summe[zeile] = kum_s[hi] - kum_s[lo]
        maske &= ~(fenster_summe >= o.rail_min_belegt)

        # Blobs
        blobs = []
        for komponente in _connected_components(maske):
            if not (o.min_zellen <= len(komponente) <= o.max_zellen):
                continue
            zellen = np.array(komponente, dtype=float)
            ausdehnung = (zellen.max(axis=0) - zellen.min(axis=0) + 1) * o.zelle
            if ausdehnung.max() > o.max_ausdehnung:
                continue
            gewichte = np.array([top_punkte[r, c] for r, c in komponente], dtype=float)
            band_punkte = int(gewichte.sum())
            if band_punkte < o.min_band_punkte:
                continue
            s_zentrum = float(np.average((zellen[:, 0] + 0.5) * o.zelle, weights=gewichte))
            q_zentrum = float(np.average((zellen[:, 1] + 0.5) * o.zelle - o.korridor,
                                         weights=gewichte))
            zr = min(int(s_zentrum / o.zelle), n_s - 1)
            zc = min(int((q_zentrum + o.korridor) / o.zelle), n_q - 1)
            blobs.append(dict(s=s_zentrum, q=q_zentrum,
                              boden=float(referenz[zr, zc]),
                              deckel_z=float(top_grid[zr, zc]),
                              band_punkte=band_punkte, n_zellen=len(komponente)))
        if not blobs:
            return []

        # Ringband gegen die Schienenkopf-Linien (Weltkoordinaten)
        kandidaten = []
        for blob in blobs:
            x_welt, y_welt = achse.to_world(blob['s'] + s_offset, blob['q'])
            abstand = _distance_to_segments(float(x_welt), float(y_welt), segs)
            if o.ring_lo <= abstand <= o.ring_hi:
                blob['x'], blob['y'] = float(x_welt), float(y_welt)
                blob['schienen_abstand'] = abstand
                kandidaten.append(blob)
        if not kandidaten:
            return []

        # Deckel-Merkmale aus dem Punkt-Crop (Punkte nach s sortiert, Fenster
        # per searchsorted - vermeidet einen Voll-Scan je Blob)
        reihenfolge = np.argsort(s)
        s_sort, q_sort, z_sort = s[reihenfolge], q[reihenfolge], z[reihenfolge]
        detektionen = []
        for blob in kandidaten:
            lo = np.searchsorted(s_sort, blob['s'] - o.crop_radius)
            hi = np.searchsorted(s_sort, blob['s'] + o.crop_radius)
            nah = np.abs(q_sort[lo:hi] - blob['q']) < o.crop_radius
            rel_z = z_sort[lo:hi][nah] - blob['boden']
            ok = (rel_z > -0.05) & (rel_z < 0.7)
            crop = np.column_stack([s_sort[lo:hi][nah][ok], q_sort[lo:hi][nah][ok], rel_z[ok]])
            merkmale = self._deckel_merkmale(crop)
            if merkmale is None:
                continue
            if (merkmale['normal_z'] < o.min_normal_z
                    or merkmale['flaeche'] > o.max_flaeche
                    or merkmale['dicke'] > o.max_dicke):
                continue
            detektionen.append(dict(
                x=round(blob['x'], 3), y=round(blob['y'], 3),
                z=round(blob['deckel_z'], 3),
                schienen_abstand=round(blob['schienen_abstand'], 3),
                band_punkte=blob['band_punkte'], n_zellen=blob['n_zellen'],
                **merkmale))
        return detektionen

    # ------------------------------------------------------------------
    def _deckel_merkmale(self, crop: np.ndarray) -> dict | None:
        """PCA plane fit of the lid points: thickness, planarity, area,
        horizontality. Returns None when the crop has no usable lid."""
        o = self.options
        obj = crop[crop[:, 2] >= o.elev_lo]
        if len(obj) < o.crop_min_punkte:
            return None
        if len(obj) > 1500:
            schritt = len(obj) // 1500 + 1
            obj = obj[::schritt]
        zentriert = obj - obj.mean(axis=0)
        cov = zentriert.T @ zentriert / len(obj)
        ew, ev = np.linalg.eigh(cov)
        normale = ev[:, 0]
        abstand = np.abs(zentriert @ normale)
        eben = obj[abstand < 0.03]
        zellen = {(int(p[0] / 0.05), int(p[1] / 0.05)) for p in eben}
        return dict(
            dicke=round(float(np.percentile(abstand, 80)), 3),
            planar=round(float((abstand < 0.03).mean()), 3),
            flaeche=round(len(zellen) * 0.0025, 3),
            normal_z=round(float(abs(normale[2])), 3),
        )
