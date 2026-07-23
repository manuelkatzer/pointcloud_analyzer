# -*- coding: utf-8 -*-
"""Resolve ONNX models shipped with the plugin under pointcloud_analyzer/models/."""
import os


def bundled_model(name: str) -> str:
    """Absolute path to a model shipped under pointcloud_analyzer/models/ ('' if missing)."""
    # __file__: pointcloud_analyzer/processing/framework/bundled_models.py
    plugin_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    path = os.path.join(plugin_dir, 'models', name)
    return path if os.path.isfile(path) else ''
