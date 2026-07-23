# -*- coding: utf-8 -*-
from ....export.io import write_manifest_json
from ...framework import groups
from ...framework.export_algorithm import BaseManifestExportAlgorithm


class ExportObjectsToJsonAlgorithm(BaseManifestExportAlgorithm):
    ALGORITHM_ID = 'exportobjectstojson'
    DISPLAY_NAME = 'Objekte als JSON exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_DATA
    SHORT_HELP = (
        'Exportiert erkannte Objekte aus einem Polygon-Layer in das gemeinsame '
        'Manifest-JSON-Format.'
    )
    OUTPUT_FILTER = 'JSON Dateien (*.json)'
    OUTPUT_LABEL = 'JSON-Datei'

    def export_format_name(self) -> str:
        return 'JSON'

    def write_manifest(self, manifest, output_path: str):
        write_manifest_json(manifest, output_path)
