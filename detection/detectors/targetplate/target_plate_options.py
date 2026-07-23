# -*- coding: utf-8 -*-
"""Options for the target plate detection pipeline."""

from dataclasses import dataclass


@dataclass
class TargetPlateOptions:
    """Tuning parameters of the three-stage target plate pipeline.

    Defaults mirror the values calibrated on the Linker-Rhein campaign in the
    voxel-mast-detection project (notebooks/target_candidates_eval.ipynb).
    """

    classifier_path: str = ''        #: ONNX target classifier (2 x 48^3 -> 1 logit)
    pose_model_path: str = ''        #: ONNX pose head (2 x 48^3 -> dx,dy,dz,sin,cos); optional
    probability_threshold: float = 0.4  #: auf Prio-1/2-val gewaehlt (Recall-prio); der v4-
                                        #: Klassifikator ist bei echten Tafeln sehr sicher,
                                        #: tiefere Schwellen kaufen nur Falschalarme

    # Stufe 1: Intensitaets-Kandidaten
    bright_threshold: int = 25000    #: Punkte ab dieser Intensitaet bilden Cluster
    peak_threshold: int = 40000      #: Cluster braucht mindestens einen Punkt ueber dieser Schwelle
    split_threshold: int = 45000     #: Nach-Clustering uebergrosser Cluster nahe der Saettigung
    min_points: int = 20
    split_min_points: int = 10
    max_extent_xy: float = 0.6       #: m
    max_extent_z: float = 0.6        #: m
    cell_size: float = 0.05          #: m, Gitter der Zusammenhangskomponenten

    # Stufe 2: Voxel-CNN
    grid_size: int = 48
    voxel_size: float = 0.02         #: m
    batch_size: int = 32

    # Stufe 3: Modellkoerper-Fit
    fit_enabled: bool = True
    fit_box_xy: float = 0.20         #: m, Auswahlbox um den Kandidaten fuer den Fit
    fit_box_z: float = 0.25
    anchor_lambda: float = 2.0       #: vertikaler CNN-Anker (0 = aus); haelt den Fit von der Mast-Drift ab
    review_disagree_cm: float = 1.5  #: Ampel: Pruef-Flag ab dieser CNN-vs-Fit-Diskrepanz in cm (0 = aus).
                                     #: Kalibriert auf dem vollen Prio-3-Test (Linker Rhein, 113 Passpunkte):
                                     #: >= 1,5 cm fing alle 3 Positions-Ausreisser (> 5 cm) bei 17 %
                                     #: Pruefaufwand; ungeflaggter Rest blieb unter 2,1 cm.

    chunk_size: int = 5_000_000
