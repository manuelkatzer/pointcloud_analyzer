# -*- coding: utf-8 -*-
import ast
import json
import math
import os
from dataclasses import dataclass


class ClassifierError(RuntimeError):
    """Raised when an ONNX model or image cannot be processed."""


@dataclass(frozen=True)
class ClassificationResult:
    class_index: int
    label: str
    score: float


@dataclass(frozen=True)
class ClassifierMetadata:
    task: str
    image_size: tuple[int, int]
    channels: int
    class_names: tuple[str, ...]
    args: dict
    input_name: str
    output_name: str
    input_layout: str
    input_rank: int
    input_dtype: str


def parse_literal_value(value):
    if value is None:
        return None

    if isinstance(value, (list, tuple, dict, int, float, bool)):
        return value

    text = str(value).strip()
    if not text:
        return None

    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(text)
        except Exception:
            continue

    return text


def parse_class_names(value):
    """Parse class names from metadata, inline text, or a labels file."""
    if value is None:
        return None

    if isinstance(value, (list, tuple)):
        labels = [str(item).strip() for item in value if str(item).strip()]
        return labels or None

    if isinstance(value, dict):
        numeric_items = []
        try:
            numeric_items = sorted(
                ((int(key), item_value) for key, item_value in value.items()),
                key=lambda item: item[0],
            )
        except (TypeError, ValueError):
            numeric_items = []

        ordered_values = [item_value for _key, item_value in numeric_items] if numeric_items else list(value.values())
        return parse_class_names(ordered_values)

    text = str(value).strip()
    if not text:
        return None

    if os.path.isfile(text):
        with open(text, 'r', encoding='utf-8') as handle:
            return parse_class_names(handle.read())

    parsed = parse_literal_value(text)
    if parsed is not None and parsed is not text:
        labels = parse_class_names(parsed)
        if labels:
            return labels

    if '\n' in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return lines or None

    for separator in (',', ';'):
        if separator in text:
            labels = [part.strip() for part in text.split(separator) if part.strip()]
            return labels or None

    return [text]


class OnnxImageClassifier:
    """Run top-1 image classification on a local ONNX model."""

    METADATA_LABEL_KEYS = ('names', 'classes', 'labels')

    def __init__(self, model_path: str, class_names=None, input_size: int = 0):
        if not model_path or not os.path.isfile(model_path):
            raise ClassifierError(f"ONNX-Datei wurde nicht gefunden: {model_path}")

        try:
            import numpy as np
        except ImportError as exc:
            raise ClassifierError(
                "numpy ist in der QGIS-Python-Umgebung nicht verfuegbar. "
                "Bitte in derselben Python-Umgebung wie QGIS installieren."
            ) from exc

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ClassifierError(
                "onnxruntime ist nicht installiert. "
                "Bitte in der QGIS-Python-Umgebung installieren, z. B. pip install onnxruntime."
            ) from exc

        self._np = np
        self._session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self._image_backend = 'unknown'

        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs:
            raise ClassifierError('Das ONNX-Modell besitzt keinen Eingabetensor.')
        if not outputs:
            raise ClassifierError('Das ONNX-Modell besitzt keinen Ausgabetensor.')

        self._input = inputs[0]
        self._output = outputs[0]
        self._layout, inferred_height, inferred_width, channels, rank = self._infer_input_spec(self._input.shape)
        self._rank = rank
        self._channels = channels
        self._dtype = self._resolve_dtype(self._input.type)
        self._metadata = self._build_metadata(class_names, input_size, inferred_height, inferred_width)
        self._height, self._width = self._metadata.image_size
        self._class_names = list(self._metadata.class_names)

    @property
    def metadata(self) -> ClassifierMetadata:
        return self._metadata

    @property
    def image_size(self) -> tuple[int, int]:
        return self._metadata.image_size

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    @property
    def image_backend(self) -> str:
        return self._image_backend

    def classify_file(self, image_path: str) -> ClassificationResult:
        input_tensor = self._prepare_input(image_path)
        outputs = self._session.run([self._output.name], {self._input.name: input_tensor})
        if not outputs:
            raise ClassifierError('Das ONNX-Modell hat keine Ausgabe geliefert.')

        score_vector = self._extract_score_vector(outputs[0])
        if score_vector.size == 0:
            raise ClassifierError('Die Modellausgabe ist leer.')
        if not self._np.isfinite(score_vector).all():
            raise ClassifierError('Die Modellausgabe enthaelt ungueltige Werte.')

        class_index = int(self._np.argmax(score_vector))
        confidence = self._confidence(score_vector, class_index)
        label = self._label_for_index(class_index)
        return ClassificationResult(class_index=class_index, label=label, score=confidence)

    def _build_metadata(self, class_names, input_size: int, inferred_height, inferred_width):
        metadata_map = getattr(self._session.get_modelmeta(), 'custom_metadata_map', {}) or {}

        task = str(metadata_map.get('task') or '').strip().lower()
        if not task:
            raise ClassifierError(
                "Das ONNX-Modell enthaelt kein Metadatenfeld 'task'. Erwartet wird ein Ultralytics-Klassifikationsmodell."
            )
        if task != 'classify':
            raise ClassifierError(
                f"Nur ONNX-Modelle mit task=classify werden unterstuetzt (gefunden: {task})."
            )

        metadata_image_size = self._parse_image_size(metadata_map.get('imgsz'))
        image_size = self._resolve_image_size(metadata_image_size, inferred_height, inferred_width, input_size)

        metadata_channels = self._positive_int(parse_literal_value(metadata_map.get('channels')))
        if metadata_channels is not None and metadata_channels != self._channels:
            raise ClassifierError(
                'Die ONNX-Metadaten stimmen nicht mit dem Eingabetensor ueberein '
                f'(channels={metadata_channels}, tensor={self._channels}).'
            )

        resolved_class_names = parse_class_names(class_names)
        if not resolved_class_names:
            for key in self.METADATA_LABEL_KEYS:
                resolved_class_names = parse_class_names(metadata_map.get(key))
                if resolved_class_names:
                    break
        if not resolved_class_names:
            resolved_class_names = []

        args = parse_literal_value(metadata_map.get('args'))
        if not isinstance(args, dict):
            args = {}

        return ClassifierMetadata(
            task=task,
            image_size=image_size,
            channels=self._channels,
            class_names=tuple(str(name) for name in resolved_class_names),
            args=args,
            input_name=self._input.name,
            output_name=self._output.name,
            input_layout=self._layout,
            input_rank=self._rank,
            input_dtype=self._input.type,
        )

    def _prepare_input(self, image_path: str):
        image_array = self._load_image_array(image_path)

        if self._channels == 1:
            image_array = image_array.mean(axis=2, keepdims=True)
        elif self._channels != 3:
            raise ClassifierError(f'Unerwartete Kanalanzahl im ONNX-Modell: {self._channels}')

        if self._dtype in (self._np.float16, self._np.float32, self._np.float64):
            image_array = image_array.astype(self._dtype) / 255.0
        else:
            image_array = image_array.astype(self._dtype)

        if self._layout in ('nchw', 'chw'):
            image_array = self._np.transpose(image_array, (2, 0, 1))

        if self._rank == 4:
            image_array = self._np.expand_dims(image_array, axis=0)
        return image_array

    def _load_image_array(self, image_path: str):
        pil_error = None
        try:
            from PIL import Image

            with Image.open(image_path) as image:
                image = image.convert('RGB')
                image = image.resize((self._width, self._height))
                self._image_backend = 'pillow'
                return self._np.asarray(image)
        except ImportError as exc:
            pil_error = exc
        except Exception as exc:
            raise ClassifierError(f'Bild konnte nicht geladen werden: {image_path}') from exc

        qimage_error = None
        try:
            from qgis.PyQt.QtCore import Qt
            from qgis.PyQt.QtGui import QImage

            image = QImage(image_path)
            if image.isNull():
                raise ClassifierError(f'Bild konnte nicht geladen werden: {image_path}')

            image = image.convertToFormat(QImage.Format_RGB888)
            image = image.scaled(self._width, self._height, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self._image_backend = 'qimage'
            return self._qimage_to_array(image)
        except ImportError as exc:
            qimage_error = exc
        except Exception:
            raise

        raise ClassifierError(
            'Weder Pillow noch QImage konnten zum Laden von Bildern verwendet werden.'
        ) from (pil_error or qimage_error)

    def _qimage_to_array(self, image):
        bytes_per_line = image.bytesPerLine()
        total_bytes = bytes_per_line * image.height()
        buffer = image.bits()
        buffer.setsize(total_bytes)
        raw = self._np.frombuffer(bytes(buffer), dtype=self._np.uint8)
        raw = raw.reshape((image.height(), bytes_per_line))
        rgb = raw[:, : image.width() * 3]
        return rgb.reshape((image.height(), image.width(), 3))

    def _extract_score_vector(self, output_tensor):
        scores = self._np.asarray(output_tensor).astype(self._np.float32)
        dimensions = getattr(scores, 'ndim', len(getattr(scores, 'shape', [])))

        if dimensions == 1:
            vector = scores
        elif dimensions == 2:
            shape = tuple(getattr(scores, 'shape', ()))
            if len(shape) != 2:
                raise ClassifierError(f'Unerwartete ONNX-Ausgabeform: {shape}')
            if shape[0] == 1:
                vector = scores[0]
            elif shape[1] == 1:
                vector = scores[:, 0]
            else:
                raise ClassifierError(
                    f'Nur Klassifikationsausgaben mit Batchgroesse 1 werden unterstuetzt (erhalten: {shape}).'
                )
        else:
            raise ClassifierError(
                f'Nur 1D- oder 2D-Klassifikationsausgaben werden unterstuetzt (erhalten: {getattr(scores, "shape", None)}).'
            )

        return vector.reshape(-1)

    def _confidence(self, score_vector, class_index: int) -> float:
        if self._is_probability_vector(score_vector):
            return float(score_vector[class_index])

        shifted = score_vector - self._np.max(score_vector)
        exp_values = self._np.exp(shifted)
        total = float(exp_values.sum())
        if total <= 0.0 or math.isnan(total):
            raise ClassifierError('Die Modellausgabe konnte nicht in Wahrscheinlichkeiten umgerechnet werden.')
        return float(exp_values[class_index] / total)

    def _is_probability_vector(self, score_vector) -> bool:
        if not self._np.all(score_vector >= 0.0):
            return False
        if not self._np.all(score_vector <= 1.0):
            return False
        total = float(score_vector.sum())
        return abs(total - 1.0) <= 0.01

    def _label_for_index(self, class_index: int) -> str:
        if self._class_names and 0 <= class_index < len(self._class_names):
            return str(self._class_names[class_index])
        return str(class_index)

    @staticmethod
    def _positive_int(value):
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    @classmethod
    def _infer_input_spec(cls, shape):
        dimensions = list(shape or [])
        rank = len(dimensions)
        if rank not in (3, 4):
            raise ClassifierError(
                f'Nur ONNX-Bildklassifizierer mit 3D- oder 4D-Eingabetensor werden unterstuetzt (erhalten: {shape}).'
            )

        if rank == 4:
            if cls._positive_int(dimensions[1]) in (1, 3, 4):
                channels = cls._positive_int(dimensions[1]) or 3
                return 'nchw', cls._positive_int(dimensions[2]), cls._positive_int(dimensions[3]), channels, rank
            channels = cls._positive_int(dimensions[3]) or 3
            return 'nhwc', cls._positive_int(dimensions[1]), cls._positive_int(dimensions[2]), channels, rank

        if cls._positive_int(dimensions[0]) in (1, 3, 4):
            channels = cls._positive_int(dimensions[0]) or 3
            return 'chw', cls._positive_int(dimensions[1]), cls._positive_int(dimensions[2]), channels, rank

        channels = cls._positive_int(dimensions[2]) or 3
        return 'hwc', cls._positive_int(dimensions[0]), cls._positive_int(dimensions[1]), channels, rank

    @classmethod
    def _parse_image_size(cls, value):
        parsed = parse_literal_value(value)
        if parsed is None:
            return None

        if isinstance(parsed, int):
            size = cls._positive_int(parsed)
            if size:
                return size, size
            return None

        if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
            height = cls._positive_int(parsed[0])
            width = cls._positive_int(parsed[1])
            if height and width:
                return int(height), int(width)

        return None

    @staticmethod
    def _resolve_image_size(metadata_image_size, inferred_height, inferred_width, input_size):
        if input_size and input_size > 0:
            return int(input_size), int(input_size)

        if metadata_image_size:
            return int(metadata_image_size[0]), int(metadata_image_size[1])

        if inferred_height and inferred_width:
            return int(inferred_height), int(inferred_width)

        raise ClassifierError(
            'Die Eingabegroesse konnte nicht aus dem ONNX-Modell abgeleitet werden. '
            'Bitte im Processing-Algorithmus eine manuelle Bildgroesse angeben.'
        )

    def _resolve_dtype(self, input_type: str):
        tensor_type = (input_type or '').lower()
        if 'float16' in tensor_type:
            return self._np.float16
        if 'double' in tensor_type or 'float64' in tensor_type:
            return self._np.float64
        if 'float' in tensor_type:
            return self._np.float32
        if 'uint8' in tensor_type:
            return self._np.uint8
        if 'int8' in tensor_type:
            return self._np.int8
        if 'int64' in tensor_type:
            return self._np.int64
        if 'int32' in tensor_type:
            return self._np.int32
        return self._np.float32
