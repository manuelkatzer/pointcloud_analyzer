# -*- coding: utf-8 -*-
"""Inline panel for geometry editing actions."""

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class BoxEditPanel(QWidget):
    """Inline property panel for geometry controls of a selected feature."""

    reposition_requested = pyqtSignal()
    delete_requested = pyqtSignal()
    commit_requested = pyqtSignal()
    geometry_changed = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._suppress_signals = False

        layout = QVBoxLayout(self)

        title = QLabel('Objekteigenschaften')
        title.setStyleSheet('font-weight: bold;')
        layout.addWidget(title)

        warning = QLabel(
            "Hinweis: Geänderte Geometrieattribute werden erst nach Ausführung des "
            "Verarbeitungsalgorithmus 'Geometrieattribute in Objektfelder übernehmen' "
            "vollständig in die Objektfelder des Layers übernommen."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet('color: #9a6700;')
        layout.addWidget(warning)

        algorithm_hint = QLabel(
            "Verarbeitung: Pointcloud Analyzer > Bearbeiten > Geometrieattribute in Objektfelder übernehmen"
        )
        algorithm_hint.setWordWrap(True)
        algorithm_hint.setStyleSheet('color: #666666;')
        layout.addWidget(algorithm_hint)

        geometry_group = QGroupBox('Geometrie')
        geometry_layout = QFormLayout(geometry_group)
        self.spin_x = self._create_spinbox()
        self.spin_y = self._create_spinbox()
        self.spin_min_z = self._create_spinbox()
        self.spin_max_z = self._create_spinbox()
        self.spin_diameter = self._create_spinbox(minimum=0.01)
        geometry_layout.addRow('X', self.spin_x)
        geometry_layout.addRow('Y', self.spin_y)
        geometry_layout.addRow('Min. Z', self.spin_min_z)
        geometry_layout.addRow('Max. Z', self.spin_max_z)
        geometry_layout.addRow('Durchmesser', self.spin_diameter)
        layout.addWidget(geometry_group)

        btn_layout = QHBoxLayout()
        self.btn_reposition = QPushButton('Repositionieren')
        self.btn_delete = QPushButton('Löschen')
        self.btn_delete.setStyleSheet('color: red;')
        btn_layout.addWidget(self.btn_reposition)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_delete)
        layout.addLayout(btn_layout)
        layout.addStretch()

        self.btn_reposition.clicked.connect(self.reposition_requested.emit)
        self.btn_delete.clicked.connect(self.delete_requested.emit)
        for spinbox in (
            self.spin_x,
            self.spin_y,
            self.spin_min_z,
            self.spin_max_z,
            self.spin_diameter,
        ):
            spinbox.valueChanged.connect(self._emit_geometry_changed)

    def _create_spinbox(self, minimum=-10000000.0):
        spinbox = QDoubleSpinBox()
        spinbox.setDecimals(3)
        spinbox.setRange(minimum, 10000000.0)
        spinbox.setSingleStep(0.1)
        return spinbox

    def _emit_geometry_changed(self):
        if self._suppress_signals:
            return
        self.geometry_changed.emit({
            'x': self.spin_x.value(),
            'y': self.spin_y.value(),
            'min_z': self.spin_min_z.value(),
            'max_z': self.spin_max_z.value(),
            'diameter': self.spin_diameter.value(),
        })

    def set_geometry_values(self, values):
        self._suppress_signals = True
        try:
            self.spin_x.setValue(float(values.get('x', 0.0)))
            self.spin_y.setValue(float(values.get('y', 0.0)))
            self.spin_min_z.setValue(float(values.get('min_z', 0.0)))
            self.spin_max_z.setValue(float(values.get('max_z', 0.0)))
            self.spin_diameter.setValue(float(values.get('diameter', 1.0)))
        finally:
            self._suppress_signals = False
