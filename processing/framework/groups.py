# -*- coding: utf-8 -*-
"""Central definition of the processing toolbox groups.

Each constant is a ``(GROUP_ID, GROUP_NAME)`` tuple. The numeric prefix in the
name forces the workflow order in the QGIS toolbox, which sorts groups
alphabetically. Group ids are internal display grouping only; QGIS models
reference algorithms by their algorithm id, so both values are safe to change.
"""

LOADING = ('loading', '1 - Laden & Import')
DETECTION = ('detection', '2 - Objekterkennung')
STRUCTURES = ('structures', '3 - Strukturen & Nachverarbeitung')
EDITING = ('editing', '4 - Bearbeiten')
EXPORT_DATA = ('export_data', '5 - Export: Objekte & Daten')
EXPORT_IMAGES = ('export_images', '6 - Export: Bilder & Training')
