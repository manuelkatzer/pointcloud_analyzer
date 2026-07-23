from qgis.PyQt import QtWidgets
from qgis.PyQt.QtCore import Qt

from ..viewer.viewer_widget import PointcloudViewer
from .layer_tree_bridge import LayerTreeBridge


class UiLayoutMixin:
    def _install_internal_splitter(self):
        status_item = self.mainLayout.takeAt(self.mainLayout.count() - 1)
        viewport_item = self.mainLayout.takeAt(self.mainLayout.count() - 1)

        self._controls_container = QtWidgets.QWidget(self.dockWidgetContents)
        self._controls_container.setMinimumHeight(0)
        controls_layout = QtWidgets.QVBoxLayout(self._controls_container)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(6)

        while self.mainLayout.count():
            item = self.mainLayout.takeAt(0)
            self._append_layout_item(controls_layout, item)

        self._controls_scroll = QtWidgets.QScrollArea(self.dockWidgetContents)
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._controls_scroll.setMinimumHeight(0)
        self._controls_scroll.setWidget(self._controls_container)

        self._content_splitter = QtWidgets.QSplitter(Qt.Vertical, self.dockWidgetContents)
        self._content_splitter.setChildrenCollapsible(True)
        self._content_splitter.addWidget(self._controls_scroll)
        if viewport_item is not None and viewport_item.widget() is self.viewportContainer:
            self._content_splitter.addWidget(self.viewportContainer)
        else:
            self._content_splitter.addWidget(self.viewportContainer)
        self._content_splitter.setCollapsible(0, True)
        self._content_splitter.setCollapsible(1, False)
        self._content_splitter.setStretchFactor(0, 0)
        self._content_splitter.setStretchFactor(1, 1)
        self._content_splitter.setSizes([180, 520])

        self.mainLayout.addWidget(self._content_splitter, 1)
        self._append_layout_item(self.mainLayout, status_item)

    @staticmethod
    def _append_layout_item(target_layout, item):
        if item is None:
            return
        widget = item.widget()
        child_layout = item.layout()
        spacer = item.spacerItem()
        if widget is not None:
            target_layout.addWidget(widget)
        elif child_layout is not None:
            target_layout.addLayout(child_layout)
        elif spacer is not None:
            target_layout.addItem(spacer)

    def _controls_layout(self):
        return self._controls_container.layout()

    def _install_scope_toolbar(self):
        controls_layout = self._controls_layout()
        scope_widget = QtWidgets.QWidget(self._controls_container)
        scope_layout = QtWidgets.QHBoxLayout(scope_widget)
        scope_layout.setContentsMargins(0, 0, 0, 0)

        self.btnViewDown = QtWidgets.QPushButton('Ansicht ↓')
        self.btnViewDown.setToolTip('Übernimmt den aktuellen 2D-Kartenausschnitt als Top-Down-Ansicht im 3D-Viewer.')
        self.btnViewUp = QtWidgets.QPushButton('Ansicht ↑')
        self.btnViewUp.setToolTip('Überträgt die aktuelle 3D-Ansicht zurück auf den 2D-Kartenausschnitt.')
        self.spinScopeMargin = QtWidgets.QDoubleSpinBox()
        self.spinScopeMargin.setRange(0.0, 500.0)
        self.spinScopeMargin.setDecimals(1)
        self.spinScopeMargin.setValue(15.0)
        self.spinScopeMargin.setSuffix(' m')
        self.btnFitScope = QtWidgets.QPushButton('Ausschnitt einpassen')
        self.btnFitSelection = QtWidgets.QPushButton('Auswahl einpassen')
        self.btnResetView = QtWidgets.QPushButton('Ansicht zurücksetzen')

        for widget in (
            self.btnViewDown,
            self.btnViewUp,
            QtWidgets.QLabel('Puffer:'),
            self.spinScopeMargin,
            self.btnFitScope,
            self.btnFitSelection,
            self.btnResetView,
        ):
            scope_layout.addWidget(widget)
        scope_layout.addStretch()

        self.labelScopeInfo = QtWidgets.QLabel('Ausschnitt: noch nicht gesetzt')
        self.labelScopeInfo.setStyleSheet('color: #666666;')

        controls_layout.insertWidget(1, scope_widget)
        controls_layout.insertWidget(2, self.labelScopeInfo)

    def _install_layer_tree(self):
        controls_layout = self._controls_layout()
        display_index = controls_layout.indexOf(self.btnDisplay)
        if display_index >= 0:
            controls_layout.takeAt(display_index)
        full_resolution_index = controls_layout.indexOf(self.checkFullResolution)
        if full_resolution_index >= 0:
            controls_layout.takeAt(full_resolution_index)
        controls_index = self._layout_index(controls_layout, self.controlsLayout)
        if controls_index >= 0:
            controls_layout.takeAt(controls_index)
        tree_index = controls_layout.indexOf(self.layerList)

        self._layerActionBar = QtWidgets.QWidget(self._controls_container)
        action_layout = QtWidgets.QHBoxLayout(self._layerActionBar)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(4)

        self.btnCheckSelectedLayers = QtWidgets.QPushButton('Auswahl an')
        self.btnCheckSelectedLayers.setToolTip('Aktiviert alle mit Strg/Shift selektierten Layer für den Viewer.')
        self.btnUncheckSelectedLayers = QtWidgets.QPushButton('Auswahl aus')
        self.btnUncheckSelectedLayers.setToolTip('Deaktiviert alle mit Strg/Shift selektierten Layer für den Viewer.')
        self.btnCheckAllLayers = QtWidgets.QPushButton('Alle an')
        self.btnCheckAllLayers.setToolTip('Aktiviert alle Layer in der Liste für den Viewer.')
        self.btnUncheckAllLayers = QtWidgets.QPushButton('Alle aus')
        self.btnUncheckAllLayers.setToolTip('Deaktiviert alle Layer in der Liste für den Viewer.')
        self.btnDisplay.setText('In 3D anzeigen')
        self.btnDisplay.setToolTip('Lädt die aktivierten Layer und zeigt sie im 3D-Viewer an.')
        self.btnDisplay.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

        for widget in (
            self.btnDisplay,
            self.btnCheckSelectedLayers,
            self.btnUncheckSelectedLayers,
            self.btnCheckAllLayers,
            self.btnUncheckAllLayers,
        ):
            action_layout.addWidget(widget)
        action_layout.addStretch()

        self._viewerOptionsBar = QtWidgets.QWidget(self._controls_container)
        options_layout = QtWidgets.QHBoxLayout(self._viewerOptionsBar)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.setSpacing(6)
        self.checkFullResolution.setText('Volle Punktwolke')
        self.checkFullResolution.setToolTip('Lädt und rendert die vollständige Punktwolke ohne Sampling.')
        self.labelPointSize.setText('Punktgröße:')
        self.sliderPointSize.setMaximumWidth(120)
        self.labelColorMode.setText('Farbe:')
        for widget in (
            self.checkFullResolution,
            self.labelPointSize,
            self.sliderPointSize,
            self.labelColorMode,
            self.comboColorMode,
        ):
            self.controlsLayout.removeWidget(widget)
            options_layout.addWidget(widget)
        options_layout.addStretch()

        self.layerTree = QtWidgets.QTreeView(self._controls_container)
        self.layerTree.setMinimumHeight(120)
        if tree_index >= 0:
            controls_layout.insertWidget(tree_index, self._layerActionBar)
            controls_layout.insertWidget(tree_index + 1, self._viewerOptionsBar)
            controls_layout.insertWidget(tree_index + 2, self.layerTree)
        else:
            controls_layout.addWidget(self._layerActionBar)
            controls_layout.addWidget(self._viewerOptionsBar)
            controls_layout.addWidget(self.layerTree)
        self.layerList.hide()

        self._layer_tree_bridge = LayerTreeBridge(
            self.layerTree,
            self._is_detection_layer,
            self._get_detection_type,
            self,
        )
        self._layer_tree_bridge.viewer_check_changed.connect(self._on_viewer_layer_check_changed)
        self._layer_tree_bridge.viewer_group_check_changed.connect(self._on_viewer_group_check_changed)
        self._layer_tree_bridge.active_target_changed.connect(self._set_active_target_layer)
        self._layer_tree_bridge.isolate_layer_requested.connect(self._on_isolate_layer_requested)
        self._layer_tree_bridge.scope_layer_requested.connect(self._on_scope_layer_requested)
        self._layer_tree_bridge.show_all_layer_requested.connect(self._on_show_all_layer_requested)
        self.layerTree.setToolTip('Mehrfachauswahl mit Strg/Shift, danach Auswahl an/aus oder Checkbox für Sammelaktion.')
        self.layerTree.selectionModel().selectionChanged.connect(self._update_layer_action_buttons)
        self.btnCheckSelectedLayers.clicked.connect(lambda: self._set_selected_layers_checked(True))
        self.btnUncheckSelectedLayers.clicked.connect(lambda: self._set_selected_layers_checked(False))
        self.btnCheckAllLayers.clicked.connect(lambda: self._set_all_layers_checked(True))
        self.btnUncheckAllLayers.clicked.connect(lambda: self._set_all_layers_checked(False))
        self._update_layer_action_buttons()

    @staticmethod
    def _layout_index(parent_layout, child_layout):
        for index in range(parent_layout.count()):
            item = parent_layout.itemAt(index)
            if item is not None and item.layout() is child_layout:
                return index
        return -1

    # ------------------------------------------------------------------
    # 3D viewport area
    #
    # CHANGED: The GL viewer (PointcloudViewer, which wraps pyqtgraph's
    # GLViewWidget -- a native QOpenGLWidget) used to live nested three
    # levels deep inside this dock's own splitter, surrounded by many
    # "alien" (non-native) sibling widgets (tree view, buttons, scroll
    # area). That combination reliably crashed deep inside Qt's own
    # widget-compositing code (QWidgetPrivate::drawWidget /
    # paintSiblingsRecursive / setSystemClip) -- a known Qt fragility
    # when a native widget's siblings get force-promoted to native too.
    #
    # Fix: the GL viewer now lives in its own separate, independent
    # top-level window (no parent), so it has no problematic siblings
    # at all. The dock keeps its status label, mode buttons, and a
    # button to (re)open/focus the viewer window. All existing
    # rendering/interaction code on self.viewer is untouched --  only
    # *where* it's parented has changed.
    # ------------------------------------------------------------------

    def _install_viewport_area(self):
        viewport_layout = QtWidgets.QVBoxLayout(self.viewportContainer)
        viewport_layout.setContentsMargins(0, 0, 0, 0)

        self.labelViewerStatus = QtWidgets.QLabel('Ausschnitt: - | Quelllayer: 0 | Punkte: 0')
        self.labelViewerStatus.setStyleSheet('font-weight: bold;')
        viewport_layout.addWidget(self.labelViewerStatus)

        mode_widget = QtWidgets.QWidget(self.viewportContainer)
        mode_layout = QtWidgets.QHBoxLayout(mode_widget)
        mode_layout.setContentsMargins(0, 0, 0, 0)
        mode_layout.setSpacing(6)

        self.btnViewerSelect = QtWidgets.QPushButton('Objekt wählen')
        self.btnViewerSelect.setCheckable(True)
        self.btnViewerSelect.setToolTip('3D-Objekte im Viewer auswählen und mit der Layer-Selektion synchronisieren.')
        self.btnViewerIdentify = QtWidgets.QPushButton('Objekt abfragen')
        self.btnViewerIdentify.setCheckable(True)
        self.btnViewerIdentify.setToolTip('3D-Objekte im Viewer abfragen und das normale Attributformular öffnen.')

        mode_layout.addWidget(self.btnViewerSelect)
        mode_layout.addWidget(self.btnViewerIdentify)
        mode_layout.addStretch()
        viewport_layout.addWidget(mode_widget)

        # --- 3D viewer: separate top-level window, not embedded here ---
        self._viewer_window = QtWidgets.QWidget(None)
        self._viewer_window.setWindowTitle('Pointcloud Analyzer – 3D-Viewer')
        self._viewer_window.resize(1000, 750)

        viewer_window_layout = QtWidgets.QVBoxLayout(self._viewer_window)
        viewer_window_layout.setContentsMargins(0, 0, 0, 0)

        self.viewer = PointcloudViewer(self._viewer_window)
        viewer_window_layout.addWidget(self.viewer)

        # Closing the viewer window (the user's [X]) just hides it --
        # it keeps living, along with all its loaded overlays/state,
        # so reopening it doesn't require reloading anything.
        self._viewer_window.closeEvent = self._viewer_window_close_event

        self._btnShowViewerWindow = QtWidgets.QPushButton('3D-Viewer öffnen / in den Vordergrund holen')
        self._btnShowViewerWindow.setToolTip(
            'Öffnet das separate 3D-Viewer-Fenster oder holt es in den Vordergrund, '
            'falls es bereits offen ist.'
        )
        self._btnShowViewerWindow.clicked.connect(self.show_viewer_window)
        viewport_layout.addWidget(self._btnShowViewerWindow)
        viewport_layout.addStretch(1)

    def show_viewer_window(self):
        """Show (or bring to front) the separate 3D-viewer window."""
        if self._viewer_window.isMinimized():
            self._viewer_window.showNormal()
        self._viewer_window.show()
        self._viewer_window.raise_()
        self._viewer_window.activateWindow()

    def _viewer_window_close_event(self, event):
        # Ignore the native close request and just hide instead, so the
        # window (and everything the viewer has loaded) survives being
        # closed by the user and can be reopened via the dock's button.
        event.ignore()
        self._viewer_window.hide()

    def _destroy_viewer_window(self):
        """Actually tear down the viewer window (called on plugin unload)."""
        if getattr(self, '_viewer_window', None) is None:
            return
        # Detach the overridden closeEvent so a real close() during
        # teardown isn't itself intercepted and turned into a hide().
        self._viewer_window.closeEvent = QtWidgets.QWidget.closeEvent.__get__(
            self._viewer_window, QtWidgets.QWidget
        )
        self._viewer_window.close()
        self._viewer_window.deleteLater()
        self._viewer_window = None
