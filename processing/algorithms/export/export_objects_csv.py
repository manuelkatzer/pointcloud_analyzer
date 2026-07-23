# -*- coding: utf-8 -*-
from ....export.io import write_manifest_csv
from ...framework import groups
from ...framework.export_algorithm import BaseManifestExportAlgorithm


class ExportObjectsToCsvAlgorithm(BaseManifestExportAlgorithm):
    ALGORITHM_ID = 'exportobjectstocsv'
    DISPLAY_NAME = 'Objekte als CSV exportieren'
    GROUP_ID, GROUP_NAME = groups.EXPORT_DATA
    SHORT_HELP = 'Exportiert erkannte Objekte aus einem Polygon-Layer als semikolon-getrennte CSV-Datei.'
    OUTPUT_FILTER = 'CSV Dateien (*.csv)'
    OUTPUT_LABEL = 'CSV-Datei'

    def export_format_name(self) -> str:
        return 'CSV'

    def write_manifest(self, manifest, output_path: str):
        write_manifest_csv(manifest, output_path)
