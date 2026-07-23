from __future__ import annotations

from dataclasses import dataclass, replace

from qgis.PyQt.QtCore import Qt, pyqtSignal, QObject, QPoint
from qgis.PyQt.QtGui import QStandardItem, QStandardItemModel
try:
    from qgis.PyQt import sip
except Exception:  # pragma: no cover - fallback for non-QGIS PyQt test doubles
    try:
        import sip
    except Exception:
        sip = None
try:
    from qgis.PyQt.QtGui import QBrush, QColor
except Exception:  # pragma: no cover - fallback for test doubles
    QBrush = None
    QColor = None
from qgis.PyQt.QtWidgets import QAction, QAbstractItemView, QHeaderView, QMenu, QTreeView
from qgis.core import QgsPointCloudLayer, QgsProject, QgsVectorLayer

from ..viewer.models import ViewerLayerNode


@dataclass(frozen=True)
class ViewerGroupNode:
    group_id: str
    layer_type: str
    name: str
    tree_node: object | None = None


class LayerTreeBridge(QObject):
    viewer_check_changed = pyqtSignal(str, bool, str)
    viewer_group_check_changed = pyqtSignal(object, bool, str)
    active_target_changed = pyqtSignal(str)
    isolate_layer_requested = pyqtSignal(str)
    scope_layer_requested = pyqtSignal(str)
    show_all_layer_requested = pyqtSignal(str)

    NODE_ROLE = Qt.UserRole + 100
    STYLE_COLUMN = 2
    STATUS_COLUMN = 3
    DETECTION_TYPE_LABELS = {
        'box': '3D-Objekt',
        'column': 'Mast',
        'point': '3D-Punkt',
        'line': 'Linie',
        'strip': 'Streifen',
        'gap': 'Luecke',
        'cylinder': 'Zylinder',
        'ifc': 'IFC',
    }
    LOAD_STATE_LABELS = {
        'full': 'Voll',
        'copc_subset': 'COPC-Teilbereich',
        'chunk_subset': 'Chunk-Teilbereich',
        'copc_fallback': 'COPC-Fallback',
        'display_sample': 'Reduzierte Anzeige',
        'sample': 'Reduziert',
        'subset': 'Teilbereich',
        'Cache': 'Cache',
        'Wartet': 'Wartet',
        'Lädt': 'Lädt',
        'Geladen': 'Geladen',
        'Fehler': 'Fehler',
        'Quelle fehlt': 'Quelle fehlt',
    }

    def __init__(self, tree_view: QTreeView, is_detection_layer, get_detection_type, parent=None):
        super().__init__(parent)
        self._tree_view = tree_view
        self._is_detection_layer = is_detection_layer
        self._get_detection_type = get_detection_type
        self._model = QStandardItemModel(0, 4, self)
        self._model.setHorizontalHeaderLabels(['Layer', 'Typ', 'Farbe', 'Status'])
        self._tree_view.setModel(self._model)
        self._tree_view.setRootIsDecorated(True)
        self._tree_view.setUniformRowHeights(True)
        self._tree_view.setAlternatingRowColors(True)
        self._tree_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._tree_view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._tree_view.header().setStretchLastSection(False)
        self._tree_view.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self._tree_view.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._tree_view.header().setSectionResizeMode(2, QHeaderView.Fixed)
        self._tree_view.header().resizeSection(2, 28)
        self._tree_view.header().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self._tree_view.setContextMenuPolicy(Qt.CustomContextMenu)

        self._nodes: dict[str, ViewerLayerNode] = {}
        self._project = QgsProject.instance()
        self._mutating_model = False
        self._refreshing_model = False
        self._pointcloud_root = None
        self._detection_root = None
        self._tree_view.customContextMenuRequested.connect(self._open_context_menu)
        self._model.itemChanged.connect(self._on_item_changed)

    def refresh(self, checked_states=None, active_target_id=None, load_states=None):
        checked_states = checked_states or {}
        load_states = load_states or {}

        self._nodes = {}
        self._refreshing_model = True
        self._model.blockSignals(True)
        try:
            self._pointcloud_root = None
            self._detection_root = None
            self._model.removeRows(0, self._model.rowCount())
            self._pointcloud_root = QStandardItem('Punktwolken')
            self._detection_root = QStandardItem('Objektlayer')
            self._pointcloud_root.setEditable(False)
            self._detection_root.setEditable(False)
            self._append_root(self._pointcloud_root)
            self._append_root(self._detection_root)

            self._append_project_tree_children(
                self._project.layerTreeRoot(),
                self._pointcloud_root,
                self._detection_root,
                checked_states,
                active_target_id,
                load_states,
            )
            self._sync_all_group_check_states()

            self._tree_view.expandAll()
        finally:
            self._refreshing_model = False
            self._model.blockSignals(False)

    def checked_layer_ids(self, layer_type):
        return [
            node.layer_id for node in self._nodes.values()
            if node.layer_type == layer_type and node.checked_for_viewer
        ]

    def layer_ids(self, layer_type=None):
        return [
            node.layer_id for node in self._nodes.values()
            if layer_type is None or node.layer_type == layer_type
        ]

    def selected_layer_ids(self, layer_type=None):
        selection_model = self._tree_view.selectionModel()
        if selection_model is None:
            return []

        selected_ids = []
        for index in selection_model.selectedRows(0):
            item = self._model.itemFromIndex(index)
            if item is None:
                continue
            data = self._item_data(item)
            if data is None:
                continue
            if layer_type is not None and data.layer_type != layer_type:
                continue
            if isinstance(data, ViewerLayerNode):
                selected_ids.append(data.layer_id)
            elif isinstance(data, ViewerGroupNode):
                selected_ids.extend(node.layer_id for node in self._descendant_layer_nodes(item))
        return self._deduplicated(selected_ids)

    def selected_group_nodes(self, layer_type=None):
        groups = []
        selection_model = self._tree_view.selectionModel()
        if selection_model is None:
            return groups

        for index in selection_model.selectedRows(0):
            item = self._model.itemFromIndex(index)
            if item is None:
                continue
            data = self._item_data(item)
            if not isinstance(data, ViewerGroupNode):
                continue
            if layer_type is not None and data.layer_type != layer_type:
                continue
            groups.append(data)
        return groups

    def group_nodes(self, layer_type=None):
        groups = []
        for root_item in (self._pointcloud_root, self._detection_root):
            if self._item_deleted(root_item):
                continue
            for item in self._iter_child_items(root_item):
                data = self._item_data(item)
                if not isinstance(data, ViewerGroupNode):
                    continue
                if layer_type is not None and data.layer_type != layer_type:
                    continue
                groups.append(data)
        return groups

    def layer_ids_for_group(self, group_node):
        item = self._find_group_item(group_node)
        if item is None:
            return []
        return [node.layer_id for node in self._descendant_layer_nodes(item)]

    def node(self, layer_id):
        return self._nodes.get(layer_id)

    def nodes(self):
        return dict(self._nodes)

    def set_checked_state(self, layer_id, checked):
        node = self._nodes.get(layer_id)
        if node is not None:
            self._nodes[layer_id] = replace(node, checked_for_viewer=bool(checked))
        if self._refreshing_model:
            return
        item = self._find_layer_item(layer_id)
        if item is None:
            return
        self._mutating_model = True
        try:
            self._set_layer_item_checked(item, checked, {})
            self._sync_all_group_check_states()
        finally:
            self._mutating_model = False

    def set_active_target(self, layer_id):
        if self._item_deleted(self._detection_root):
            return
        self._mutating_model = True
        try:
            for layer_item in self._iter_layer_items(self._detection_root):
                node = self._item_data(layer_item)
                if node is None:
                    continue
                updated = replace(node, active_target=node.layer_id == layer_id)
                try:
                    layer_item.setData(updated, self.NODE_ROLE)
                except RuntimeError:
                    continue
                self._nodes[updated.layer_id] = updated
                self._set_status_text(layer_item, updated)
        finally:
            self._mutating_model = False

    def _append_project_tree_children(
        self,
        tree_parent,
        pointcloud_parent_item,
        detection_parent_item,
        checked_states,
        active_target_id,
        load_states,
        path='',
    ):
        for tree_node in self._tree_children(tree_parent):
            layer = self._tree_layer(tree_node)
            if layer is not None:
                self._append_project_layer(
                    tree_node,
                    layer,
                    pointcloud_parent_item,
                    detection_parent_item,
                    checked_states,
                    active_target_id,
                    load_states,
                )
                continue

            if not self._tree_children(tree_node):
                continue

            group_name = self._tree_node_name(tree_node)
            group_path = f'{path}/{group_name}' if path else group_name
            point_group = self._append_group_row(pointcloud_parent_item, tree_node, group_path, 'pointcloud')
            detection_group = self._append_group_row(detection_parent_item, tree_node, group_path, 'detection')
            self._append_project_tree_children(
                tree_node,
                point_group,
                detection_group,
                checked_states,
                active_target_id,
                load_states,
                group_path,
            )
            self._remove_group_if_empty(pointcloud_parent_item, point_group)
            self._remove_group_if_empty(detection_parent_item, detection_group)

    def _append_project_layer(
        self,
        tree_node,
        layer,
        pointcloud_parent_item,
        detection_parent_item,
        checked_states,
        active_target_id,
        load_states,
    ):
        layer_id = layer.id()
        if layer_id in self._nodes:
            return

        visible = bool(getattr(layer, 'isValid', lambda: True)())
        tree_visible = self._tree_node_visible(tree_node)
        if isinstance(layer, QgsPointCloudLayer):
            checked = bool(checked_states.get(layer_id, False)) and tree_visible
            node = ViewerLayerNode(
                layer_id=layer_id,
                parent_layer_id=None,
                layer_type='pointcloud',
                visible=visible,
                checked_for_viewer=checked,
                editable=False,
                load_state=load_states.get(layer_id, ''),
            )
            self._nodes[layer_id] = node
            self._append_layer_row(pointcloud_parent_item, layer, node)
            return

        if self._is_detection_layer(layer):
            detection_type = self._get_detection_type(layer) or 'column'
            style_rgba, style_label = self._layer_style_data(layer)
            checked = bool(checked_states.get(layer_id, tree_visible)) and tree_visible
            node = ViewerLayerNode(
                layer_id=layer_id,
                parent_layer_id=None,
                layer_type='detection',
                detection_type=detection_type,
                visible=visible,
                checked_for_viewer=checked,
                editable=bool(getattr(layer, 'isEditable', lambda: False)()),
                active_target=layer_id == active_target_id,
                object_count=layer.featureCount() if isinstance(layer, QgsVectorLayer) else None,
                load_state=load_states.get(layer_id, ''),
                style_rgba=style_rgba,
                style_label=style_label,
            )
            self._nodes[layer_id] = node
            self._append_layer_row(detection_parent_item, layer, node)

    def _append_root(self, item):
        type_item = QStandardItem('')
        style_item = QStandardItem('')
        status_item = QStandardItem('')
        for sibling in (item, type_item, style_item, status_item):
            sibling.setEditable(False)
            sibling.setSelectable(False)
        self._model.appendRow([item, type_item, style_item, status_item])

    def _append_group_row(self, parent_item, tree_node, group_path, layer_type):
        name = self._tree_node_name(tree_node)
        group_item = QStandardItem(name)
        group_item.setEditable(False)
        group_item.setCheckable(True)
        set_tristate = getattr(group_item, 'setTristate', None)
        if callable(set_tristate):
            set_tristate(True)
        set_auto_tristate = getattr(group_item, 'setAutoTristate', None)
        if callable(set_auto_tristate):
            set_auto_tristate(True)
        group_item.setData(
            ViewerGroupNode(
                group_id=f'{layer_type}:{group_path}',
                layer_type=layer_type,
                name=name,
                tree_node=tree_node,
            ),
            self.NODE_ROLE,
        )
        type_item = QStandardItem('Gruppe')
        type_item.setEditable(False)
        style_item = QStandardItem('')
        style_item.setEditable(False)
        style_item.setSelectable(False)
        status_item = QStandardItem('')
        status_item.setEditable(False)
        status_item.setSelectable(False)
        parent_item.appendRow([group_item, type_item, style_item, status_item])
        return group_item

    @staticmethod
    def _remove_group_if_empty(parent_item, group_item):
        if LayerTreeBridge._item_deleted(parent_item) or LayerTreeBridge._item_deleted(group_item):
            return
        if group_item.rowCount() > 0:
            return
        parent_item.removeRow(group_item.row())

    def _append_layer_row(self, parent_item, layer, node):
        layer_item = QStandardItem(layer.name())
        layer_item.setEditable(False)
        layer_item.setCheckable(True)
        layer_item.setCheckState(Qt.Checked if node.checked_for_viewer else Qt.Unchecked)
        layer_item.setData(node, self.NODE_ROLE)
        layer_item.setToolTip(layer.source())

        type_text = 'Punktwolke' if node.layer_type == 'pointcloud' else self._detection_type_label(node.detection_type)
        type_item = QStandardItem(type_text)
        type_item.setEditable(False)

        style_item = self._style_item(node)
        status_item = QStandardItem(self._status_text(node))
        status_item.setEditable(False)

        parent_item.appendRow([layer_item, type_item, style_item, status_item])
        if node.layer_type == 'detection':
            self._append_legend_rows(layer_item, layer)

    def _style_item(self, node):
        item = QStandardItem('')
        item.setEditable(False)
        item.setSelectable(False)
        rgba = node.style_rgba
        if rgba is None or QColor is None or QBrush is None:
            item.setToolTip(node.style_label or '')
            return item

        try:
            color = QColor.fromRgbF(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
            item.setBackground(QBrush(color))
            item.setToolTip(node.style_label or color.name(QColor.HexArgb))
        except Exception:
            item.setText('#')
            item.setToolTip(node.style_label or '')
        return item

    def _append_legend_rows(self, parent_item, layer):
        legend_entries = self._layer_legend_entries(layer)
        if len(legend_entries) <= 1:
            return

        for label, rgba in legend_entries:
            label_item = QStandardItem(label or 'Legendeneintrag')
            label_item.setEditable(False)
            label_item.setSelectable(False)
            type_item = QStandardItem('')
            type_item.setEditable(False)
            type_item.setSelectable(False)
            style_item = self._style_item(
                ViewerLayerNode(
                    layer_id='',
                    parent_layer_id=None,
                    layer_type='legend',
                    style_rgba=rgba,
                    style_label=label or '',
                )
            )
            status_item = QStandardItem('')
            status_item.setEditable(False)
            status_item.setSelectable(False)
            parent_item.appendRow([label_item, type_item, style_item, status_item])

    @staticmethod
    def _rgba_from_symbol(symbol):
        if symbol is None or QColor is None:
            return None
        color = None
        getter = getattr(symbol, 'color', None)
        if callable(getter):
            try:
                color = getter()
            except Exception:
                color = None
        if color is None:
            return None
        if not isinstance(color, QColor):
            try:
                color = QColor(color)
            except Exception:
                return None
        if not color.isValid():
            return None
        opacity = 1.0
        opacity_getter = getattr(symbol, 'opacity', None)
        if callable(opacity_getter):
            try:
                opacity = float(opacity_getter())
            except Exception:
                opacity = 1.0
        elif opacity_getter is not None:
            try:
                opacity = float(opacity_getter)
            except Exception:
                opacity = 1.0
        return (
            float(color.redF()),
            float(color.greenF()),
            float(color.blueF()),
            max(0.0, min(1.0, float(color.alphaF()) * opacity)),
        )

    def _legend_items_from_renderer(self, renderer):
        getter = getattr(renderer, 'legendSymbolItems', None)
        if callable(getter):
            try:
                return list(getter() or [])
            except Exception:
                return []
        return []

    def _layer_legend_entries(self, layer):
        renderer = getattr(layer, 'renderer', None)
        if callable(renderer):
            try:
                renderer = renderer()
            except Exception:
                renderer = None
        if renderer is None:
            return []

        entries = []
        for item in self._legend_items_from_renderer(renderer):
            symbol_getter = getattr(item, 'symbol', None)
            label_getter = getattr(item, 'label', None)
            try:
                symbol = symbol_getter() if callable(symbol_getter) else symbol_getter
            except Exception:
                symbol = None
            try:
                label = label_getter() if callable(label_getter) else label_getter
            except Exception:
                label = ''
            rgba = self._rgba_from_symbol(symbol)
            if rgba is None:
                continue
            entries.append((str(label or ''), rgba))
        return entries

    def _layer_style_data(self, layer):
        renderer = getattr(layer, 'renderer', None)
        if callable(renderer):
            try:
                renderer = renderer()
            except Exception:
                renderer = None
        symbol = None
        if renderer is not None:
            symbol_getter = getattr(renderer, 'symbol', None)
            if callable(symbol_getter):
                try:
                    symbol = symbol_getter()
                except Exception:
                    symbol = None
            if symbol is None:
                symbols_getter = getattr(renderer, 'symbols', None)
                if callable(symbols_getter):
                    try:
                        symbols = symbols_getter()
                    except Exception:
                        symbols = None
                    if symbols:
                        symbol = symbols[0]

        rgba = self._rgba_from_symbol(symbol)
        if rgba is None:
            if renderer is not None:
                rgba = (0.6, 0.6, 0.6, 1.0)
            else:
                return None, ''

        if QColor is None:
            return None, ''

        renderer_type = ''
        if renderer is not None:
            type_getter = getattr(renderer, 'type', None)
            if callable(type_getter):
                try:
                    renderer_type = str(type_getter())
                except Exception:
                    renderer_type = ''
        label = renderer_type or 'style'
        try:
            color = QColor.fromRgbF(float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
            label = f'{label} {color.name(QColor.HexArgb)}'
        except Exception:
            pass
        return rgba, label

    def _status_text(self, node):
        status = []
        if node.active_target:
            status.append('Ziel')
        if node.object_count is not None:
            status.append(f'{int(node.object_count)} Objekte')
        if node.load_state:
            status.append(self._load_state_label(node.load_state))
        return ' | '.join(status)

    def _detection_type_label(self, detection_type):
        text = str(detection_type or '')
        return self.DETECTION_TYPE_LABELS.get(text, text.capitalize())

    def _load_state_label(self, load_state):
        text = str(load_state or '')
        return self.LOAD_STATE_LABELS.get(text, text.replace('_', ' '))

    def _set_status_text(self, layer_item, node):
        if self._item_deleted(layer_item):
            return
        try:
            parent = layer_item.parent() or self._model.invisibleRootItem()
            row = layer_item.row()
            status_item = parent.child(row, self.STATUS_COLUMN)
        except RuntimeError:
            return
        if status_item is not None and not self._item_deleted(status_item):
            try:
                status_item.setText(self._status_text(node))
            except RuntimeError:
                pass

    def _find_layer_item(self, layer_id):
        for root_item in (self._pointcloud_root, self._detection_root):
            if self._item_deleted(root_item):
                continue
            for item in self._iter_layer_items(root_item):
                node = self._item_data(item)
                if node is not None and node.layer_id == layer_id:
                    return item
        return None

    def _find_group_item(self, group_node):
        group_id = getattr(group_node, 'group_id', None)
        if group_id is None:
            return None
        for root_item in (self._pointcloud_root, self._detection_root):
            if self._item_deleted(root_item):
                continue
            for item in self._iter_child_items(root_item):
                data = self._item_data(item)
                if isinstance(data, ViewerGroupNode) and data.group_id == group_id:
                    return item
        return None

    def _iter_child_items(self, parent_item):
        if self._item_deleted(parent_item):
            return
        try:
            row_count = parent_item.rowCount()
        except RuntimeError:
            return
        for row in range(row_count):
            try:
                item = parent_item.child(row, 0)
            except RuntimeError:
                continue
            if item is None:
                continue
            yield item
            yield from self._iter_child_items(item)

    def _direct_child_items(self, parent_item):
        if self._item_deleted(parent_item):
            return
        try:
            row_count = parent_item.rowCount()
        except RuntimeError:
            return
        for row in range(row_count):
            try:
                item = parent_item.child(row, 0)
            except RuntimeError:
                continue
            if item is not None:
                yield item

    def _iter_layer_items(self, parent_item):
        for item in self._iter_child_items(parent_item):
            if isinstance(self._item_data(item), ViewerLayerNode):
                yield item

    def _descendant_layer_nodes(self, parent_item):
        return [
            self._item_data(item)
            for item in self._iter_child_items(parent_item)
            if isinstance(self._item_data(item), ViewerLayerNode)
        ]

    def _item_data(self, item):
        if self._item_deleted(item):
            return None
        try:
            return item.data(self.NODE_ROLE)
        except RuntimeError:
            return None

    @staticmethod
    def _item_deleted(item):
        if item is None:
            return True
        if sip is None:
            return False
        try:
            return bool(sip.isdeleted(item))
        except Exception:
            return False

    @staticmethod
    def _deduplicated(values):
        seen = set()
        result = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result

    @staticmethod
    def _tree_children(tree_node):
        getter = getattr(tree_node, 'children', None)
        if not callable(getter):
            return []
        try:
            return list(getter() or [])
        except Exception:
            return []

    @staticmethod
    def _tree_layer(tree_node):
        getter = getattr(tree_node, 'layer', None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception:
            return None

    @staticmethod
    def _tree_node_name(tree_node):
        getter = getattr(tree_node, 'name', None)
        if callable(getter):
            try:
                return str(getter() or 'Gruppe')
            except Exception:
                return 'Gruppe'
        return 'Gruppe'

    @staticmethod
    def _tree_node_visible(tree_node):
        getter = getattr(tree_node, 'isVisible', None)
        if callable(getter):
            try:
                return bool(getter())
            except Exception:
                pass
        getter = getattr(tree_node, 'itemVisibilityChecked', None)
        if callable(getter):
            try:
                return bool(getter())
            except Exception:
                pass
        return True

    def _selected_layer_items(self):
        items = []
        selection_model = self._tree_view.selectionModel()
        if selection_model is None:
            return items

        for index in selection_model.selectedRows(0):
            item = self._model.itemFromIndex(index)
            if item is None:
                continue
            if not isinstance(self._item_data(item), ViewerLayerNode):
                continue
            items.append(item)
        return items

    def _selected_checkable_items(self):
        items = []
        selection_model = self._tree_view.selectionModel()
        if selection_model is None:
            return items

        for index in selection_model.selectedRows(0):
            item = self._model.itemFromIndex(index)
            if item is None:
                continue
            data = self._item_data(item)
            if isinstance(data, (ViewerLayerNode, ViewerGroupNode)):
                items.append(item)
        return items

    def _set_layer_item_checked(self, item, checked, updated_by_id):
        node = self._item_data(item)
        if not isinstance(node, ViewerLayerNode):
            return
        check_state = Qt.Checked if checked else Qt.Unchecked
        try:
            if item.checkState() != check_state:
                item.setCheckState(check_state)
        except RuntimeError:
            return
        updated = replace(node, checked_for_viewer=bool(checked))
        try:
            item.setData(updated, self.NODE_ROLE)
        except RuntimeError:
            return
        self._nodes[updated.layer_id] = updated
        updated_by_id[updated.layer_id] = updated

    def _set_group_item_checked(self, item, checked, updated_by_id):
        data = self._item_data(item)
        if not isinstance(data, ViewerGroupNode):
            return
        try:
            item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        except RuntimeError:
            return
        for child_item in self._iter_layer_items(item):
            self._set_layer_item_checked(child_item, checked, updated_by_id)

    def _sync_group_check_state(self, item):
        data = self._item_data(item)
        if not isinstance(data, ViewerGroupNode):
            return None

        checked_count = 0
        unchecked_count = 0
        partial_count = 0
        for child in self._direct_child_items(item):
            child_data = self._item_data(child)
            if isinstance(child_data, ViewerGroupNode):
                state = self._sync_group_check_state(child)
                if state == Qt.Checked:
                    checked_count += 1
                elif state == Qt.Unchecked:
                    unchecked_count += 1
                else:
                    partial_count += 1
            elif isinstance(child_data, ViewerLayerNode):
                if child_data.checked_for_viewer:
                    checked_count += 1
                else:
                    unchecked_count += 1

        if partial_count or (checked_count and unchecked_count):
            state = Qt.PartiallyChecked
        elif checked_count:
            state = Qt.Checked
        else:
            state = Qt.Unchecked
        try:
            if item.checkState() != state:
                item.setCheckState(state)
        except RuntimeError:
            return None
        return state

    def _sync_all_group_check_states(self):
        for root_item in (self._pointcloud_root, self._detection_root):
            if self._item_deleted(root_item):
                continue
            for item in self._direct_child_items(root_item):
                if isinstance(self._item_data(item), ViewerGroupNode):
                    self._sync_group_check_state(item)

    def _on_item_changed(self, item):
        if self._mutating_model:
            return
        if self._item_deleted(item):
            return
        data = self._item_data(item)
        if data is None:
            return

        try:
            checked = item.checkState() == Qt.Checked
        except RuntimeError:
            return
        selected_items = self._selected_checkable_items()
        target_items = selected_items if len(selected_items) > 1 and item in selected_items else [item]
        updated_by_id = {}
        updated_groups = []
        self._mutating_model = True
        try:
            for target_item in target_items:
                target_data = self._item_data(target_item)
                if isinstance(target_data, ViewerGroupNode):
                    self._set_group_item_checked(target_item, checked, updated_by_id)
                    updated_groups.append(target_data)
                    continue
                self._set_layer_item_checked(target_item, checked, updated_by_id)
            self._sync_all_group_check_states()
        finally:
            self._mutating_model = False

        for updated_group in updated_groups:
            self.viewer_group_check_changed.emit(updated_group.tree_node, checked, updated_group.layer_type)
        for updated in updated_by_id.values():
            self.viewer_check_changed.emit(updated.layer_id, checked, updated.layer_type)

    def _open_context_menu(self, pos: QPoint):
        index = self._tree_view.indexAt(pos)
        if not index.isValid():
            return
        item = self._model.itemFromIndex(index.siblingAtColumn(0))
        if item is None:
            return
        node = self._item_data(item)
        if node is None:
            return

        menu = QMenu(self._tree_view)
        isolate_action = QAction('Nur diesen im Viewer', menu)
        isolate_action.triggered.connect(lambda: self.isolate_layer_requested.emit(node.layer_id))
        menu.addAction(isolate_action)

        if node.layer_type == 'pointcloud':
            scope_action = QAction('Mit Kartenansicht koppeln', menu)
            scope_action.triggered.connect(lambda: self.scope_layer_requested.emit(node.layer_id))
            menu.addAction(scope_action)

            show_all_action = QAction('Gesamten Layer zeigen', menu)
            show_all_action.triggered.connect(lambda: self.show_all_layer_requested.emit(node.layer_id))
            menu.addAction(show_all_action)

        if node.layer_type == 'detection':
            target_action = QAction('Als Bearbeitungsziel setzen', menu)
            target_action.triggered.connect(lambda: self.active_target_changed.emit(node.layer_id))
            menu.addAction(target_action)

        menu.exec_(self._tree_view.viewport().mapToGlobal(pos))
