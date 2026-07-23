# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class MagnetOptions:
    """Options for the track-magnet detector.

    Defaults are the validated values from the voxel-mast-detection project
    (build_track_magnet_candidates.py + filter_magnet_candidates_by_rails.py):
    19/19 HZ magnets on Strecke 1720 ground truth plus 3 real magnets missing
    from the IFC model, 0 confirmed false positives over 18 tiles, median
    position error 8.9 cm.
    """

    # Surface grid in axis coordinates.
    korridor: float = 20.0        # m half-width around the axis
    zelle: float = 0.25           # m cell size
    hist_bins: int = 16           # z histogram bins per cell...
    hist_bin: float = 0.05        # ...of this height (covers 0-0.8 m)
    referenz_radius: int = 5      # cells: neighbourhood median = sleeper level

    # Blob proposal: cells whose p90 surface sits above the sleeper level.
    elev_lo: float = 0.06         # m surface above reference level
    elev_hi: float = 0.35
    min_top_punkte: int = 40      # points above reference+0.05 per cell
    min_zellen: int = 2
    max_zellen: int = 24
    max_ausdehnung: float = 1.3   # m; rails and sleeper runs are longer

    # Rail-cell erosion: rail heads also sit ~15 cm above the sleepers but
    # are linear along the axis (a more sensitive occupancy count, because
    # the 7 cm head fills little of a 25 cm cell).
    rail_fenster: int = 17        # cells (+-2 m) counted along the axis
    rail_min_belegt: int = 11     # occupied cells in the window -> rail
    rail_min_punkte: int = 10     # occupancy point threshold

    # Lid features from the point crop around each blob centre.
    crop_radius: float = 0.8      # m
    crop_min_punkte: int = 150    # below this the blob has no usable lid

    # Precision rule (calibrated on 19 GT magnets, confirmed by visual
    # inspection of every open detection): PZB/HZ magnet lids sit in a ring
    # band next to a rail head - NOT between the rails - and are dense,
    # horizontal plates a few cm thick. The false-positive modes live ON the
    # rail (0-0.20 m: fastenings) and at track centre (0.65-1.0 m: sleepers,
    # cable ducts), leaving the band nearly empty.
    ring_lo: float = 0.18         # m distance blob centre to nearest rail head
    ring_hi: float = 0.42
    min_band_punkte: int = 400    # points above reference+0.05 over the blob
    min_normal_z: float = 0.7     # lid must be horizontal
    max_flaeche: float = 0.5      # m^2; cable-duct lids are larger
    max_dicke: float = 0.15       # m (p80 distance to the fitted plane)

    # Optional straight axis ((x1, y1), (x2, y2)); when None the principal
    # direction of the point cloud is used.
    axis: tuple | None = None
