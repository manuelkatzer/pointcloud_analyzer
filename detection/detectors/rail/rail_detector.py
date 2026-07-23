# -*- coding: utf-8 -*-
"""Cross-profile rail detection (port of voxel-mast-detection detect_rails v8).

A rail head in an MLS cloud is, within a 2 m slice across the track, a
~7 cm narrow ridge 10-30 cm above the local ground that shows three
combined properties:

1. a DENSITY SPIKE (>= 1.8x the track-bed continuum next to it),
2. AIR above it (vegetation continues upwards, a rail does not),
3. narrow half-maximum WIDTH (cable duct lids are 0.3-0.5 m plateaus).

Two such peaks at gauge distance (1.40-1.62 m head-center to head-center)
with a populated sleeper bed between them form a track slice; slices are
chained along the axis, collinear chains merged across gaps, chain ends
grown and interior gaps refilled with relaxed thresholds. Only chains of
>= 30 m span with constant height survive.

Pure numpy; unit-testable without QGIS.
"""

import numpy as np

from ..voxelmast.voxel_mast_detector import StraightAxis2D
from .rail_options import RailOptions


def axis_from_cloud(xyz: np.ndarray, max_sample: int = 200_000) -> StraightAxis2D:
    """Principal direction of the cloud footprint as straight axis.

    MLS tiles are corridor strips along the track, so the first principal
    component of the XY footprint is a good track direction estimate.
    """
    if len(xyz) < 2:
        raise ValueError('Punktwolke ist leer')
    if len(xyz) > max_sample:
        schritt = len(xyz) // max_sample
        xy = xyz[::schritt, :2]
    else:
        xy = xyz[:, :2]
    mitte = xy.mean(axis=0)
    zentriert = xy - mitte
    cov = zentriert.T @ zentriert / len(xy)
    eigenwerte, eigenvektoren = np.linalg.eigh(cov)
    richtung = eigenvektoren[:, int(np.argmax(eigenwerte))]
    start = mitte + float((zentriert @ richtung).min()) * richtung
    ende = mitte + float((zentriert @ richtung).max()) * richtung
    return StraightAxis2D.from_points(start, ende)


class RailDetector:
    """Detects rail chains in a point cloud; returns world-coordinate slices."""

    def __init__(self, options: RailOptions | None = None):
        self.options = options or RailOptions()

    def detect(self, xyz: np.ndarray, intensity: np.ndarray | None = None) -> list[list[dict]]:
        """Return chains as lists of slice dicts with world coordinates.

        Each slice dict has: s, spurweite, gefuellt (0 detected / 1 gap
        rescue / 2 end growth), x/y/z for links, mitte, rechts.

        When ``intensity`` is given, rail heads must additionally be darker
        than their surroundings (polished steel); the line-specific
        interior-bed check is skipped in that case.
        """
        o = self.options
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
        inten = (np.asarray(intensity, dtype=np.float64)[drin]
                 if intensity is not None else None)
        s_offset = float(s.min())
        s = s - s_offset
        laenge = float(s.max()) + 1e-6

        n_scheiben = max(1, int(np.ceil(laenge / o.scheibe)))
        n_qbins = int(2 * o.korridor / o.qbin)
        n_grob = int(2 * o.korridor / o.grob_qbin)
        si_alle = np.minimum((s / o.scheibe).astype(np.int64), n_scheiben - 1)
        gi_alle = np.minimum(((q + o.korridor) / o.grob_qbin).astype(np.int64), n_grob - 1)
        qi_alle = np.minimum(((q + o.korridor) / o.qbin).astype(np.int64), n_qbins - 1)

        # Bodenmodell: Zell-Minimum, quer gemittelt (Median ueber +-1 m)
        min_z = np.full((n_scheiben, n_grob), np.inf)
        np.minimum.at(min_z, (si_alle, gi_alle), z)
        boden = np.full_like(min_z, np.nan)
        for gi in range(n_grob):
            lo, hi = max(0, gi - 2), min(n_grob, gi + 3)
            fenster = min_z[:, lo:hi].copy()
            fenster[~np.isfinite(fenster)] = np.nan
            hat_boden = np.any(np.isfinite(fenster), axis=1)
            if np.any(hat_boden):
                boden[hat_boden, gi] = np.nanmedian(fenster[hat_boden], axis=1)

        # Band-/Luft-Statistik je (Scheibe, Querbin)
        h = z - boden[si_alle, gi_alle]
        n_band = np.zeros((n_scheiben, n_qbins), dtype=np.int32)
        h_summe = np.zeros((n_scheiben, n_qbins), dtype=np.float64)
        h2_summe = np.zeros((n_scheiben, n_qbins), dtype=np.float64)
        n_oben = np.zeros((n_scheiben, n_qbins), dtype=np.int32)
        raster_size = n_scheiben * n_qbins
        im_band = np.isfinite(h) & (h >= o.band_lo) & (h <= o.band_hi)
        band_index = si_alle[im_band] * n_qbins + qi_alle[im_band]
        if len(band_index):
            h_band = h[im_band]
            n_band = np.bincount(
                band_index,
                minlength=raster_size,
            ).reshape(n_scheiben, n_qbins).astype(np.int32)
            h_summe = np.bincount(
                band_index,
                weights=h_band,
                minlength=raster_size,
            ).reshape(n_scheiben, n_qbins)
            h2_summe = np.bincount(
                band_index,
                weights=h_band * h_band,
                minlength=raster_size,
            ).reshape(n_scheiben, n_qbins)
        oben = np.isfinite(h) & (h >= o.oben_lo) & (h <= o.oben_hi)
        oben_index = si_alle[oben] * n_qbins + qi_alle[oben]
        if len(oben_index):
            n_oben = np.bincount(
                oben_index,
                minlength=raster_size,
            ).reshape(n_scheiben, n_qbins).astype(np.int32)

        # Mittlere Band-Intensity je Bin (roh, ungeglaettet: der 1-2 Bins
        # schmale Kopf wuerde durch Glaettung mit dem Umfeld verschmieren)
        i_mittel = None
        if inten is not None and len(band_index):
            i_summe = np.bincount(
                band_index,
                weights=inten[im_band],
                minlength=raster_size,
            ).reshape(n_scheiben, n_qbins)
            with np.errstate(all='ignore'):
                i_mittel = np.where(n_band > 0, i_summe / np.maximum(n_band, 1), np.nan)

        # 3-Bin-Glaettung: der 7-cm-Kopf splittet sonst an Bin-Grenzen
        def glatt(a):
            return a + np.roll(a, 1, axis=1) + np.roll(a, -1, axis=1)

        n3 = glatt(n_band.astype(np.float64))
        oben3 = glatt(n_oben.astype(np.float64))
        h_summe3 = glatt(h_summe)
        h2_summe3 = glatt(h2_summe)
        n3_safe = np.maximum(n3, 1)
        with np.errstate(all='ignore'):
            h_mittel = np.where(n3 >= o.min_punkte, h_summe3 / n3_safe, np.nan)
            h_var = h2_summe3 / n3_safe - (h_summe3 / n3_safe) ** 2
            h_std = np.sqrt(np.maximum(h_var, 0.0))

        gleise = self._finde_gleisscheiben(n_band, n3, oben3, h_mittel, h_std,
                                           n_scheiben, n_qbins, i_mittel)
        ketten = self._verkette(gleise, n3, oben3, h_mittel, n_scheiben, n_qbins)

        # Weltkoordinaten (z = lokaler Boden + Kopfhoehe)
        ergebnis: list[list[dict]] = []
        for kette in ketten:
            glieder = []
            for g in kette:
                # s_frame liegt im verschobenen Scheiben-Frame; fuer to_world
                # muss der Korridor-Offset wieder drauf
                s_achse = g['s_frame'] + s_offset
                gi = min(int((g['q_mitte'] + o.korridor) / o.grob_qbin), n_grob - 1)
                z_boden = boden[min(g['si'], n_scheiben - 1), gi]
                z_kopf = float(z_boden + g['h']) if np.isfinite(z_boden) else 0.0
                glied = dict(s=round(s_achse, 2),
                             spurweite=round(g['q_rechts'] - g['q_links'], 3),
                             gefuellt=int(g.get('gefuellt', 0)))
                for name, q_wert in (('links', g['q_links']), ('mitte', g['q_mitte']),
                                     ('rechts', g['q_rechts'])):
                    x_welt, y_welt = achse.to_world(s_achse, q_wert)
                    glied[f'x_{name}'] = round(float(x_welt), 3)
                    glied[f'y_{name}'] = round(float(y_welt), 3)
                glied['z'] = round(z_kopf, 3)
                glieder.append(glied)
            ergebnis.append(glieder)
        return ergebnis

    # ------------------------------------------------------------------
    def _finde_gleisscheiben(self, n_band, n3, oben3, h_mittel, h_std,
                             n_scheiben, n_qbins, i_mittel=None) -> list[dict]:
        o = self.options
        gleise: list[dict] = []
        for si in range(n_scheiben):
            profil = h_mittel[si]
            gueltig = np.isfinite(profil)
            if gueltig.sum() < 4:
                continue
            peaks = []
            for qi in np.nonzero(gueltig)[0]:
                if h_std[si, qi] > o.max_h_std:
                    continue
                if oben3[si, qi] > o.max_oben_anteil * n3[si, qi]:
                    continue
                lo4, hi4 = max(0, qi - 8), min(n_qbins, qi + 9)
                nachbarn = np.concatenate([n3[si, lo4:max(lo4, qi - 3)],
                                           n3[si, qi + 4:hi4]])
                if len(nachbarn) >= 3 and n3[si, qi] < o.min_dichte_faktor * np.median(nachbarn):
                    continue
                # Halbwertsbreite auf dem ROHEN Profil
                roh_peak = float(n_band[si, max(0, qi - 1):qi + 2].max())
                schwelle_n = 0.6 * roh_peak
                breite = 1
                qq = qi - 1
                while qq >= 0 and n_band[si, qq] >= schwelle_n:
                    breite += 1
                    qq -= 1
                qq = qi + 1
                while qq < n_qbins and n_band[si, qq] >= schwelle_n:
                    breite += 1
                    qq += 1
                if breite > o.max_kopf_breite:
                    continue
                # Intensity-Kontrast: die blanke Stahllauffläche ist dunkler
                # als das Umfeld (spiegelnde Reflexion vom Scanner weg);
                # Betondeckel/Bordsteine sind es nicht
                if i_mittel is not None:
                    kopf_i = i_mittel[si, max(0, qi - 1):qi + 2]
                    kopf_i = kopf_i[np.isfinite(kopf_i)]
                    lo12, hi12 = max(0, qi - 12), min(n_qbins, qi + 13)
                    umfeld_i = np.concatenate([i_mittel[si, lo12:max(lo12, qi - 3)],
                                               i_mittel[si, qi + 4:hi12]])
                    umfeld_i = umfeld_i[np.isfinite(umfeld_i)]
                    if (len(kopf_i) and len(umfeld_i) >= 5
                            and np.median(kopf_i) > o.intensity_kontrast_max * np.median(umfeld_i)):
                        continue
                lo, hi = max(0, qi - 10), min(n_qbins, qi + 11)
                umfeld = np.concatenate([profil[lo:max(lo, qi - 2)],
                                         profil[min(hi, qi + 3):hi]])
                umfeld = umfeld[np.isfinite(umfeld)]
                basis = np.median(umfeld) if len(umfeld) >= 3 else 0.0
                prom = profil[qi] - max(basis, 0.0)
                if prom >= o.min_prominenz:
                    peaks.append((qi, float(prom), float(profil[qi])))

            peaks.sort(key=lambda p: -p[1])
            gewaehlt: list[tuple[int, float, float]] = []
            for qi, prom, kopf_h in peaks:
                if all(abs(qi - g) > 3 for g, _, _ in gewaehlt):
                    gewaehlt.append((qi, prom, kopf_h))
            gewaehlt.sort()
            vergeben: set[int] = set()
            for i in range(len(gewaehlt)):
                if i in vergeben:
                    continue
                qi_l, prom_l, h_l = gewaehlt[i]
                beste = None
                for j in range(i + 1, len(gewaehlt)):
                    if j in vergeben:
                        continue
                    dq = (gewaehlt[j][0] - qi_l) * o.qbin
                    if o.spur_lo <= dq <= o.spur_hi and abs(gewaehlt[j][2] - h_l) <= o.max_kopf_diff:
                        # Innenfeld-Check nur OHNE Intensity: die Bett-Geometrie
                        # zwischen den Koepfen ist streckenabhaengig (Linke
                        # Rheinstrecke: Bett unterhalb des Bands -> 49/74 echte
                        # Paare scheiterten); mit Intensity uebernimmt der
                        # Kontrast-Filter die Kanaldeckel-Trennung am Peak
                        if i_mittel is None:
                            innen = n3[si, qi_l + 5:gewaehlt[j][0] - 4]
                            kopf_mittel = (n3[si, qi_l] + n3[si, gewaehlt[j][0]]) / 2
                            if len(innen) >= 5 and np.median(innen) < max(
                                    8, o.innenfeld_faktor * kopf_mittel):
                                continue
                        if beste is None or gewaehlt[j][1] > gewaehlt[beste][1]:
                            beste = j
                    if dq > o.spur_hi:
                        break
                if beste is not None:
                    vergeben.update((i, beste))
                    q_l = qi_l * o.qbin - o.korridor + o.qbin / 2
                    q_r = gewaehlt[beste][0] * o.qbin - o.korridor + o.qbin / 2
                    gleise.append(dict(si=si, s_frame=(si + 0.5) * o.scheibe,
                                       q_links=q_l, q_rechts=q_r,
                                       q_mitte=(q_l + q_r) / 2,
                                       h=(h_l + gewaehlt[beste][2]) / 2, gefuellt=0))
        return gleise

    # ------------------------------------------------------------------
    def _verkette(self, gleise, n3, oben3, h_mittel, n_scheiben, n_qbins) -> list[list[dict]]:
        o = self.options

        gleise.sort(key=lambda g: (g['si'], g['q_mitte']))
        ketten: list[list[dict]] = []
        for g in gleise:
            beste_kette = None
            beste_d = np.inf
            for kette in ketten:
                letzte = kette[-1]
                luecke = g['si'] - letzte['si']
                if 1 <= luecke <= o.kette_luecke:
                    d = abs(g['q_mitte'] - letzte['q_mitte'])
                    if d <= o.kette_toleranz * luecke and d < beste_d:
                        beste_kette, beste_d = kette, d
            if beste_kette is not None:
                beste_kette.append(g)
            else:
                ketten.append([g])
        ketten = [k for k in ketten if len(k) >= o.fragment_min]

        def q_extrapolation(kette, si_ziel):
            stuetz = kette[-min(5, len(kette)):]
            if len(stuetz) < 2 or stuetz[-1]['si'] == stuetz[0]['si']:
                return kette[-1]['q_mitte']
            steigung = ((stuetz[-1]['q_mitte'] - stuetz[0]['q_mitte'])
                        / (stuetz[-1]['si'] - stuetz[0]['si']))
            return kette[-1]['q_mitte'] + steigung * (si_ziel - kette[-1]['si'])

        def merge_ketten():
            verbunden = True
            while verbunden:
                verbunden = False
                ketten.sort(key=lambda k: k[0]['si'])
                for i in range(len(ketten)):
                    for j in range(len(ketten)):
                        if i == j:
                            continue
                        a, b = ketten[i], ketten[j]
                        luecke = b[0]['si'] - a[-1]['si']
                        if not (1 <= luecke <= o.merge_luecke):
                            continue
                        if abs(q_extrapolation(a, b[0]['si']) - b[0]['q_mitte']) > o.merge_q_toleranz:
                            continue
                        if abs(np.median([g['h'] for g in a]) - np.median([g['h'] for g in b])) > 0.10:
                            continue
                        a.extend(b)
                        del ketten[j]
                        verbunden = True
                        break
                    if verbunden:
                        break

        merge_ketten()

        def suche_kopf(si, q_erwartet, h_erwartet):
            qi0 = int((q_erwartet + o.korridor) / o.qbin)
            beste = None
            for qi in range(max(1, qi0 - o.rescue_q_fenster),
                            min(n_qbins - 1, qi0 + o.rescue_q_fenster + 1)):
                n = n3[si, qi]
                if n < o.rescue_min_punkte or not np.isfinite(h_mittel[si, qi]):
                    continue
                if abs(h_mittel[si, qi] - h_erwartet) > 0.10:
                    continue
                if oben3[si, qi] > 0.25 * n:
                    continue
                lo4, hi4 = max(0, qi - 8), min(n_qbins, qi + 9)
                nachbarn = np.concatenate([n3[si, lo4:max(lo4, qi - 3)], n3[si, qi + 4:hi4]])
                if len(nachbarn) >= 3 and n < o.rescue_dichte * np.median(nachbarn):
                    continue
                if beste is None or n > beste[1]:
                    beste = (qi, n)
            if beste is None:
                return None
            qi = beste[0]
            return qi * o.qbin - o.korridor + o.qbin / 2, float(h_mittel[si, qi])

        # Endenwachstum
        for kette in ketten:
            kette.sort(key=lambda g: g['si'])
            h_med = float(np.median([g['h'] for g in kette]))
            spur_med = float(np.median([g['q_rechts'] - g['q_links'] for g in kette]))
            for richtung in (1, -1):
                fehler = 0
                while fehler <= o.wachstum_fehler:
                    kette.sort(key=lambda g: g['si'])
                    rand = kette[-1] if richtung > 0 else kette[0]
                    si = rand['si'] + richtung * (fehler + 1)
                    if not (0 <= si < n_scheiben):
                        break
                    stuetz = kette[-min(5, len(kette)):] if richtung > 0 else kette[:min(5, len(kette))]
                    if len(stuetz) >= 2 and stuetz[-1]['si'] != stuetz[0]['si']:
                        steigung = ((stuetz[-1]['q_mitte'] - stuetz[0]['q_mitte'])
                                    / (stuetz[-1]['si'] - stuetz[0]['si']))
                    else:
                        steigung = 0.0
                    q_erwartet = rand['q_mitte'] + steigung * (si - rand['si'])
                    links = suche_kopf(si, q_erwartet - spur_med / 2, h_med)
                    rechts = suche_kopf(si, q_erwartet + spur_med / 2, h_med)
                    if (links is None or rechts is None
                            or not (o.spur_lo <= rechts[0] - links[0] <= o.spur_hi)):
                        fehler += 1
                        continue
                    kette.append(dict(si=si, s_frame=(si + 0.5) * o.scheibe,
                                      q_links=links[0], q_rechts=rechts[0],
                                      q_mitte=(links[0] + rechts[0]) / 2,
                                      h=(links[1] + rechts[1]) / 2, gefuellt=2))
                    fehler = 0
        merge_ketten()

        # Luecken-Rescue innerhalb der Ketten
        for kette in ketten:
            kette.sort(key=lambda g: g['si'])
            h_med = float(np.median([g['h'] for g in kette]))
            spur_med = float(np.median([g['q_rechts'] - g['q_links'] for g in kette]))
            vorhanden = {g['si'] for g in kette}
            neu = []
            for idx in range(len(kette) - 1):
                a, b = kette[idx], kette[idx + 1]
                for si in range(a['si'] + 1, b['si']):
                    if si in vorhanden:
                        continue
                    anteil = (si - a['si']) / (b['si'] - a['si'])
                    q_mitte = a['q_mitte'] + anteil * (b['q_mitte'] - a['q_mitte'])
                    links = suche_kopf(si, q_mitte - spur_med / 2, h_med)
                    rechts = suche_kopf(si, q_mitte + spur_med / 2, h_med)
                    if links is None or rechts is None:
                        continue
                    if not (o.spur_lo <= rechts[0] - links[0] <= o.spur_hi):
                        continue
                    neu.append(dict(si=si, s_frame=(si + 0.5) * o.scheibe,
                                    q_links=links[0], q_rechts=rechts[0],
                                    q_mitte=(links[0] + rechts[0]) / 2,
                                    h=(links[1] + rechts[1]) / 2, gefuellt=1))
            kette.extend(neu)
            kette.sort(key=lambda g: g['si'])

        return [kette for kette in ketten
                if kette[-1]['si'] - kette[0]['si'] + 1 >= o.kette_min
                and float(np.std([g['h'] for g in kette])) <= o.kette_max_h_std]
