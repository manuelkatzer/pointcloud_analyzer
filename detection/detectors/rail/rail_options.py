# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class RailOptions:
    """Options for the cross-profile rail detector.

    Defaults are the tuned v8 values from the voxel-mast-detection project
    (scripts/detect_rails.py), validated against PZB magnet ground truth on
    Strecke 1720 (23/24 magnets within 1 m of a detected rail).
    """

    # Frame: slices along the track axis, fine bins across it.
    korridor: float = 20.0          # m half-width around the axis
    scheibe: float = 2.0            # m slice length along the axis
    qbin: float = 0.05              # m cross bin width
    grob_qbin: float = 0.5          # m cross bin of the ground model

    # Rail head fingerprint per (slice, cross bin).
    band_lo: float = 0.08           # m band above local ground
    band_hi: float = 0.35
    oben_lo: float = 0.45           # m "air above the head" window
    oben_hi: float = 2.5
    min_punkte: int = 45            # points in the smoothed 3-bin window
    min_prominenz: float = 0.05     # m head above the sleeper plateau
    max_h_std: float = 0.10         # m z spread (head + web + foot)
    max_oben_anteil: float = 0.15   # points above / points in band
    min_dichte_faktor: float = 1.8  # density spike vs. track bed continuum
    max_kopf_breite: int = 6        # raw bins (30 cm) half-maximum width

    # Intensity contrast (used when an intensity array is passed to detect):
    # the polished steel running surface reflects the beam away, so rail
    # heads are consistently DARKER than their direct surroundings
    # (measured: ratio ~0.64 Linke Rheinstrecke, ~0.73 Uelzen).
    intensity_kontrast_max: float = 0.90

    # Pairing to a track.
    spur_lo: float = 1.40           # m head-center to head-center
    spur_hi: float = 1.62
    max_kopf_diff: float = 0.20     # m height difference (cant in curves)
    innenfeld_faktor: float = 0.12  # bed density between heads vs. head mean.
                                    # Only applied WITHOUT intensity: the bed
                                    # geometry differs per line (fails on the
                                    # Linke Rheinstrecke), the intensity
                                    # contrast separates duct lids instead.

    # Chaining, merging, growth, rescue.
    kette_toleranz: float = 0.35    # m center jump per slice of gap
    kette_luecke: int = 5           # slices bridged directly
    fragment_min: int = 3           # slices; smaller fragments are dropped
    merge_luecke: int = 30          # slices (60 m) for collinear merging
    merge_q_toleranz: float = 0.6   # m lateral extrapolation error
    wachstum_fehler: int = 4        # consecutive missing slices ending growth
    kette_min: int = 15             # slices (30 m) minimum final span
    kette_max_h_std: float = 0.06   # m height constancy over the chain
    rescue_min_punkte: int = 15     # relaxed thresholds at predicted gaps
    rescue_dichte: float = 1.25
    rescue_q_fenster: int = 8       # bins searched around the prediction

    # Optional straight axis ((x1, y1), (x2, y2)); when None the principal
    # direction of the point cloud is used.
    axis: tuple | None = None
