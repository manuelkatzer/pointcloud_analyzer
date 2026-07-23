# -*- coding: utf-8 -*-
"""Central registry of all processing algorithms exposed by the plugin provider.

The provider instantiates every class listed in ALGORITHM_CLASSES; algorithms
not registered here do not appear in the processing toolbox. The list is
ordered by toolbox group (see processing/framework/groups.py).
"""
from ..algorithms.loading.load_pointcloud import LoadPointcloudAlgorithm
from ..algorithms.loading.import_objects_json import ImportObjectsFromJsonAlgorithm
from ..algorithms.loading.import_objects_ifc import ImportObjectsFromIfcAlgorithm
from ..algorithms.analysis.detect_columns import DetectColumnsAlgorithm
from ..algorithms.analysis.detect_masts_voxel import DetectMastsVoxelOnnxAlgorithm
from ..algorithms.analysis.detect_target_plates import DetectTargetPlatesAlgorithm
from ..algorithms.analysis.detect_rails import DetectRailsAlgorithm
from ..algorithms.analysis.detect_track_magnets import DetectTrackMagnetsAlgorithm
from ..algorithms.analysis.detect_cabinets import DetectCabinetsAlgorithm
from ..algorithms.analysis.detect_lines import DetectLinesAlgorithm
from ..algorithms.analysis.detect_planes import DetectPlanesAlgorithm
from ..algorithms.analysis.detect_line_pairs import DetectLinePairsAlgorithm
from ..algorithms.analysis.build_line_chains import BuildLineChainsAlgorithm
from ..algorithms.analysis.build_line_graph_chains import BuildLineGraphChainsAlgorithm
from ..algorithms.analysis.create_cylinder_lines import CreateCylinderLinesAlgorithm
from ..algorithms.analysis.create_pointcloud_outline import CreatePointcloudOutlineAlgorithm
from ..algorithms.analysis.reconstruct_bbox3d import ReconstructBbox3DAlgorithm
from ..algorithms.analysis.score_object_linearity import ScoreObjectLinearityAlgorithm
from ..algorithms.analysis.classify_object_images_onnx import ClassifyObjectImagesOnnxAlgorithm
from ..algorithms.editing.explode_3d_lines import Explode3DLinesAlgorithm
from ..algorithms.editing.points_along_3d_lines import PointsAlong3DLinesAlgorithm
from ..algorithms.editing.points_to_3d_path import PointsTo3DPathAlgorithm
from ..algorithms.editing.xyz_attributes_to_3d_points import XyzAttributesTo3DPointsAlgorithm
from ..algorithms.editing.buffer_3d_objects import Buffer3DObjectsAlgorithm
from ..algorithms.editing.attach_file_paths_from_index import AttachFilePathsFromIndexAlgorithm
from ..algorithms.editing.sync_geometry_attributes_to_object_fields import (
    SyncGeometryAttributesToObjectFieldsAlgorithm,
)
from ..algorithms.export.export_objects_json import ExportObjectsToJsonAlgorithm
from ..algorithms.export.export_objects_csv import ExportObjectsToCsvAlgorithm
from ..algorithms.export.export_objects_ifc import ExportObjectsToIfcAlgorithm
from ..algorithms.export.export_objects_xyz import ExportObjectsToXyzAlgorithm
from ..algorithms.export.clip_pointcloud_by_objects import ClipPointcloudByObjectsAlgorithm
from ..algorithms.export.export_object_images import ExportObjectImagesAlgorithm
from ..algorithms.export.export_pointcloud_projection_views import ExportPointcloudProjectionViewsAlgorithm
from ..algorithms.export.export_training_dataset import ExportTrainingDatasetAlgorithm
from ..algorithms.export.export_panorama_crops import ExportPanoramaCropsAlgorithm
from ..algorithms.export.export_annotation_object_crops import ExportAnnotationObjectCropsAlgorithm
from ..algorithms.export.export_annotated_panoramas_yolo import ExportAnnotatedPanoramasYoloAlgorithm


ALGORITHM_CLASSES = [
    # 1 - Laden & Import
    LoadPointcloudAlgorithm,
    ImportObjectsFromJsonAlgorithm,
    ImportObjectsFromIfcAlgorithm,
    # 2 - Objekterkennung
    DetectColumnsAlgorithm,
    DetectMastsVoxelOnnxAlgorithm,
    DetectTargetPlatesAlgorithm,
    DetectRailsAlgorithm,
    DetectTrackMagnetsAlgorithm,
    DetectCabinetsAlgorithm,
    DetectLinesAlgorithm,
    DetectPlanesAlgorithm,
    DetectLinePairsAlgorithm,
    # 3 - Strukturen & Nachverarbeitung
    BuildLineChainsAlgorithm,
    BuildLineGraphChainsAlgorithm,
    CreateCylinderLinesAlgorithm,
    CreatePointcloudOutlineAlgorithm,
    ReconstructBbox3DAlgorithm,
    ScoreObjectLinearityAlgorithm,
    ClassifyObjectImagesOnnxAlgorithm,
    # 4 - Bearbeiten
    Explode3DLinesAlgorithm,
    PointsAlong3DLinesAlgorithm,
    PointsTo3DPathAlgorithm,
    XyzAttributesTo3DPointsAlgorithm,
    Buffer3DObjectsAlgorithm,
    AttachFilePathsFromIndexAlgorithm,
    SyncGeometryAttributesToObjectFieldsAlgorithm,
    # 5 - Export: Objekte & Daten
    ExportObjectsToJsonAlgorithm,
    ExportObjectsToCsvAlgorithm,
    ExportObjectsToIfcAlgorithm,
    ExportObjectsToXyzAlgorithm,
    ClipPointcloudByObjectsAlgorithm,
    # 6 - Export: Bilder & Training
    ExportObjectImagesAlgorithm,
    ExportPointcloudProjectionViewsAlgorithm,
    ExportTrainingDatasetAlgorithm,
    ExportPanoramaCropsAlgorithm,
    ExportAnnotationObjectCropsAlgorithm,
    ExportAnnotatedPanoramasYoloAlgorithm,
]
"""Manually maintained, complete list of all algorithm classes.

Every new algorithm must be imported above and appended here in its group
block, otherwise it will not be registered with the provider.
"""


def iter_algorithm_classes():
    """Return a fresh list of all registered algorithm classes from ALGORITHM_CLASSES."""
    return list(ALGORITHM_CLASSES)
