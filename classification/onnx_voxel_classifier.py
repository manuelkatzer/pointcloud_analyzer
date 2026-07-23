# -*- coding: utf-8 -*-
"""ONNX runtime wrapper for the voxel mast classifier (3D CNN).

The model is exported from the voxel-mast-detection project
(scripts/export_voxel_onnx.py) and takes a float32 batch of
log1p-normalized voxel point counts shaped (N, 1, 32, 32, 96);
it returns one logit row per class (Hintergrund, Winkelmast,
Gittermast).
"""

import os

import numpy as np

from .onnx_image_classifier import ClassifierError


class OnnxVoxelClassifier:
    """Thin onnxruntime session around the exported voxel classifier."""

    def __init__(self, model_path: str):
        if not model_path:
            raise ClassifierError('Es wurde keine ONNX-Modelldatei angegeben.')
        if not os.path.isfile(model_path):
            raise ClassifierError(f'ONNX-Modelldatei nicht gefunden: {model_path}')

        try:
            import onnxruntime
        except ImportError as exc:
            raise ClassifierError(
                'onnxruntime ist nicht installiert. Bitte installieren: pip install onnxruntime'
            ) from exc

        try:
            self._session = onnxruntime.InferenceSession(
                model_path, providers=['CPUExecutionProvider'],
            )
        except Exception as exc:
            raise ClassifierError(f'ONNX-Modell konnte nicht geladen werden: {exc}') from exc

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise ClassifierError('ONNX-Modell hat keine Ein-/Ausgaenge.')
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name

    def predict_probabilities(self, voxel_batch: np.ndarray) -> np.ndarray:
        """Softmax class probabilities for a (N, 1, S, Q, Z) float32 batch."""
        batch = np.ascontiguousarray(voxel_batch, dtype=np.float32)
        try:
            logits = self._session.run([self._output_name], {self._input_name: batch})[0]
        except Exception as exc:
            raise ClassifierError(f'ONNX-Inferenz fehlgeschlagen: {exc}') from exc
        return _softmax(np.asarray(logits, dtype=np.float64)).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)
