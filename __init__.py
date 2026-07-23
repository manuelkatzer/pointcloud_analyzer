# -*- coding: utf-8 -*-
"""
Pointcloud Analyzer - A QGIS plugin for 3D point cloud visualization and analysis.
"""

import os
import site
import sys


def _add_vendor_paths():
    """Make plugin-local third party packages importable."""
    plugin_dir = os.path.dirname(__file__)
    version_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    candidates = (
        os.path.join(plugin_dir, 'vendor', version_tag),
        os.path.join(plugin_dir, 'vendor'),
    )
    for candidate in candidates:
        if os.path.isdir(candidate):
            site.addsitedir(candidate)


_add_vendor_paths()


# noinspection PyPep8Naming
def classFactory(iface):  # pylint: disable=invalid-name
    """Load PointcloudAnalyzerPlugin class.

    :param iface: A QGIS interface instance.
    :type iface: QgsInterface
    """
    from .plugin import PointcloudAnalyzerPlugin
    return PointcloudAnalyzerPlugin(iface)
