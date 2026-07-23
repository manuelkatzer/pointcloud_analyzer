# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass(frozen=True)
class CabinetOptions:
    """Options for the switch-cabinet detector (Schaltschrank/Schaltkasten).

    Defaults are the validated values from the voxel-mast-detection project
    (build_schrank_candidates.py + train_schrank_cnn.py): proposal recall
    22/23 reachable ground-truth cabinets over 74 tiles; CNN section-CV
    blind PR-AUC 0.462 (R 86 % / P 29 % at score 0.3).
    """

    # Grid for the vertical-block proposal.
    zelle: float = 0.25            # m cell size
    boden_radius: int = 8          # cells (2 m) neighbourhood median = ground

    # A cabinet cell is continuously occupied from sole to top...
    schicht: float = 0.2           # m layer height
    kern_lo: float = 0.2           # m core band above ground
    kern_hi: float = 1.6
    min_schichten: int = 5         # of 7 core layers occupied
    min_kern_punkte: int = 40      # points in the core band per cell
    # ...with AIR above (bushes/trees continue upwards).
    stoer_lo: float = 2.3
    stoer_hi: float = 4.5
    max_stoer_anteil: float = 0.5  # points above <= 0.5 * core points

    # Component filters: compact block, not a wall.
    min_zellen: int = 2
    max_zellen: int = 60
    min_ausdehnung: float = 0.30   # m
    max_ausdehnung: float = 2.2
    top_lo: float = 0.9            # m top height over the MEDIAN ground
    top_hi: float = 2.6            # (the median sits above the true minimum,
                                   # which shifts heights down ~0.25 m)

    # CNN classification (48 -> 64 voxel crop @ 4 cm, 2 channels).
    crop_half: float = 1.28        # m half edge of the classification cube
    grid: int = 64
    voxel: float = 0.04
    z_mitte_ueber_boden: float = 0.9
    model_path: str = ''           # ONNX classifier; empty = proposal only
    score_schwelle: float = 0.3
