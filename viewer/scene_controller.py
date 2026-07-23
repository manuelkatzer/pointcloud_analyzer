from __future__ import annotations

import os

import numpy as np
from qgis.PyQt.QtCore import QObject, QTimer, pyqtSignal
from qgis.core import QgsCoordinateTransform, QgsPointCloudLayer, QgsProject

from .loader import PointcloudLoaderThread
from .models import ViewerScope
from .processor import PointcloudProcessor
from .scope import apply_margin_to_bounds, bounds_changed_significantly, update_scope


class ViewerSceneController(QObject):
    MAX_PARALLEL_LOADERS = 2

    status_changed = pyqtSignal(str)
    progress_changed = pyqtSignal(int)
    loading_changed = pyqtSignal(bool)
    point_cloud_ready = pyqtSignal(object)
    scope_changed = pyqtSignal(object)
    load_failed = pyqtSignal(str)

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self._iface = iface
        self._project = QgsProject.instance()
        self._scope = ViewerScope(bounds_world=None)
        self._checked_layer_ids = []
        self._unscoped_layer_ids = set()
        self._temporary_unscoped_layer_ids = set()
        self._force_scope_once = False
        self._ignore_canvas_events = 0
        self._pending_layers = []
        self._loaded_chunks = []
        self._active_loaders: dict[str, PointcloudLoaderThread] = {}
        self._active_loader_requests: dict[str, dict] = {}
        self._layer_cache: dict[str, dict] = {}
        self._load_progress: dict[str, int] = {}
        self._load_errors: dict[str, str] = {}
        self._load_generation = 0
        self._display_point_budget = PointcloudProcessor.MAX_DISPLAY_POINTS
        self._show_full_resolution = False
        self._has_display = False
        self._load_states: dict[str, str] = {}

        self._scope_timer = QTimer(self)
        self._scope_timer.setSingleShot(True)
        self._scope_timer.setInterval(350)
        self._scope_timer.timeout.connect(lambda: self._sync_scope_from_canvas_now(trigger_reload=False))

        canvas = self._iface.mapCanvas() if self._iface is not None else None
        if canvas is not None:
            try:
                canvas.extentsChanged.connect(self._on_canvas_extent_changed)
            except Exception:
                pass
            if hasattr(canvas, 'destinationCrsChanged'):
                try:
                    canvas.destinationCrsChanged.connect(self._on_canvas_extent_changed)
                except Exception:
                    pass

    @property
    def scope(self):
        return self._scope

    @property
    def load_states(self):
        return dict(self._load_states)

    def set_checked_layer_ids(self, layer_ids):
        self._checked_layer_ids = list(layer_ids)

    def set_unscoped_layers(self, layer_ids):
        self._unscoped_layer_ids = set(layer_ids)

    def set_show_full_resolution(self, show_full_resolution):
        self._show_full_resolution = bool(show_full_resolution)

    def set_auto_sync(self, enabled):
        self._scope = update_scope(self._scope, auto_sync=enabled)
        self.scope_changed.emit(self._scope)

    def set_frozen(self, frozen):
        self._scope = update_scope(self._scope, frozen=frozen)
        self.scope_changed.emit(self._scope)

    def set_margin(self, margin_m):
        self._scope = update_scope(self._scope, margin_m=margin_m)
        self.scope_changed.emit(self._scope)

    def schedule_scope_sync(self, force=False):
        if force:
            self._scope_timer.stop()
            self._sync_scope_from_canvas_now()
            return
        self._scope_timer.start()

    def sync_scope_from_canvas(self, force=False):
        self.schedule_scope_sync(force=force)

    def reload(self, layer_ids=None, force_scope_refresh=False):
        if layer_ids is not None:
            self._checked_layer_ids = list(layer_ids)
        self._temporary_unscoped_layer_ids = set()
        self._force_scope_once = False
        if force_scope_refresh or self._scope.bounds_world is None:
            self._sync_scope_from_canvas_now(trigger_reload=False)
        self._begin_loading()

    def reload_scoped_once(self, layer_ids=None):
        if layer_ids is not None:
            self._checked_layer_ids = list(layer_ids)
        self._temporary_unscoped_layer_ids = set()
        self._force_scope_once = True
        self._sync_scope_from_canvas_now(trigger_reload=False)
        self._begin_loading()

    def _on_canvas_extent_changed(self, *_args):
        if self._ignore_canvas_events > 0:
            return
        if not self._scope.auto_sync or self._scope.frozen or not self._has_display:
            return
        self.schedule_scope_sync()

    def push_ignore_canvas_events(self):
        self._ignore_canvas_events += 1

    def pop_ignore_canvas_events(self):
        self._ignore_canvas_events = max(0, self._ignore_canvas_events - 1)

    def _sync_scope_from_canvas_now(self, trigger_reload=True):
        canvas = self._iface.mapCanvas() if self._iface is not None else None
        if canvas is None:
            return

        extent = canvas.extent()
        if extent is None or extent.isEmpty():
            return

        map_settings = canvas.mapSettings() if hasattr(canvas, 'mapSettings') else None
        canvas_crs = map_settings.destinationCrs() if map_settings is not None else canvas.mapSettings().destinationCrs()
        world_bounds = apply_margin_to_bounds(
            (
                (float(extent.xMinimum()), float(extent.yMinimum()), -1.0e9),
                (float(extent.xMaximum()), float(extent.yMaximum()), 1.0e9),
            ),
            self._scope.margin_m,
        )

        bounds_per_layer = {}
        transform_context = self._project.transformContext()
        for layer_id in self._checked_layer_ids:
            layer = self._project.mapLayer(layer_id)
            if layer is None or not isinstance(layer, QgsPointCloudLayer):
                continue
            try:
                transformed_extent = extent
                if layer.crs() != canvas_crs:
                    transform = QgsCoordinateTransform(canvas_crs, layer.crs(), transform_context)
                    transformed_extent = transform.transformBoundingBox(extent)
                bounds_per_layer[layer_id] = apply_margin_to_bounds(
                    (
                        (float(transformed_extent.xMinimum()), float(transformed_extent.yMinimum()), -1.0e9),
                        (float(transformed_extent.xMaximum()), float(transformed_extent.yMaximum()), 1.0e9),
                    ),
                    self._scope.margin_m,
                )
            except Exception:
                continue

        new_scope = update_scope(
            self._scope,
            bounds_world=world_bounds,
            bounds_per_layer=bounds_per_layer,
            crs_authid=canvas_crs.authid() if canvas_crs is not None else '',
        )
        bounds_changed = bounds_changed_significantly(self._scope.bounds_world, new_scope.bounds_world)
        self._scope = new_scope
        self.scope_changed.emit(self._scope)
        if (
            trigger_reload
            and bounds_changed
            and self._has_display
            and self._scope.auto_sync
            and not self._scope.frozen
        ):
            self._begin_loading()

    def _begin_loading(self):
        layer_ids = [layer_id for layer_id in self._checked_layer_ids if self._project.mapLayer(layer_id) is not None]
        if not layer_ids:
            self.status_changed.emit('Keine Punktwolken für den Viewer aktiviert')
            return

        self._cancel_active_loaders()
        self._load_generation += 1

        self._pending_layers = []
        self._loaded_chunks = []
        self._load_progress = {}
        self._load_errors = {}
        self._load_states = {}
        self._active_loader_requests = {}

        scope_enabled = self._scope.auto_sync or self._force_scope_once
        if self._show_full_resolution:
            self._display_point_budget = None
        else:
            self._display_point_budget = PointcloudProcessor.display_point_budget()

        for layer_id in layer_ids:
            layer = self._project.mapLayer(layer_id)
            if not isinstance(layer, QgsPointCloudLayer):
                continue
            source = layer.source()
            if not os.path.isfile(source):
                self._load_states[layer_id] = 'Quelle fehlt'
                continue
            bounds = (
                None
                if (
                    not scope_enabled
                    or layer_id in (self._unscoped_layer_ids | self._temporary_unscoped_layer_ids)
                )
                else self._scope.bounds_per_layer.get(layer_id)
            )
            self._load_progress[layer_id] = 0
            cached_chunk = self._build_reused_chunk(layer_id, source, bounds, self._display_point_budget)
            if cached_chunk is not None:
                self._loaded_chunks.append(cached_chunk)
                self._load_progress[layer_id] = 100
                self._load_states[layer_id] = 'Cache'
                continue
            self._pending_layers.append((layer_id, source, bounds))
            self._load_states[layer_id] = 'Wartet'

        if not self._pending_layers and not self._loaded_chunks:
            self.status_changed.emit('Keine gültigen Punktwolkenquellen gefunden')
            return

        if not self._pending_layers:
            self.progress_changed.emit(100)
            self.status_changed.emit('Verwende vorhandene Punktwolken im Viewer-Cache...')
            self._combine_loaded_chunks()
            return

        self.loading_changed.emit(True)
        self.progress_changed.emit(int(sum(self._load_progress.values()) / max(len(self._load_progress), 1)))
        if self._temporary_unscoped_layer_ids:
            self.status_changed.emit(f'Lade {len(self._pending_layers)} Punktwolken ohne Ausschnittsfilter...')
        elif scope_enabled:
            self.status_changed.emit(f'Lade {len(self._pending_layers)} Punktwolken im aktuellen Ausschnitt...')
        else:
            self.status_changed.emit(f'Lade {len(self._pending_layers)} Punktwolken als reduzierte Anzeige...')
        self._start_pending_loaders()

    def _start_pending_loaders(self):
        while self._pending_layers and len(self._active_loaders) < self.MAX_PARALLEL_LOADERS:
            layer_id, source, bounds = self._pending_layers.pop(0)
            self._load_states[layer_id] = 'Lädt'
            loader = PointcloudLoaderThread(
                source,
                bounds=bounds,
                max_points=self._display_point_budget,
                include_rgb=True,
                layer_id=layer_id,
                parent=self,
            )
            generation = self._load_generation
            loader.progress.connect(lambda value, g=generation, lid=layer_id: self._on_load_progress(g, lid, value))
            loader.finished_loading.connect(
                lambda data, g=generation, lid=layer_id: self._on_chunk_loaded(g, lid, data)
            )
            loader.error_occurred.connect(
                lambda message, g=generation, lid=layer_id: self._on_load_error(g, lid, message)
            )
            loader.finished.connect(loader.deleteLater)
            self._active_loaders[layer_id] = loader
            self._active_loader_requests[layer_id] = {
                'source': source,
                'bounds': bounds,
                'max_points': self._display_point_budget,
            }
            loader.start()

        self._update_loading_status()

    def _on_load_progress(self, generation, layer_id, value):
        if generation != self._load_generation or layer_id not in self._load_progress:
            return
        self._load_progress[layer_id] = max(0, min(100, int(value)))
        overall = int(sum(self._load_progress.values()) / max(len(self._load_progress), 1))
        self.progress_changed.emit(overall)

    def _on_chunk_loaded(self, generation, layer_id, data):
        if generation != self._load_generation:
            return
        request = self._active_loader_requests.get(layer_id)
        if request is not None:
            self._store_layer_cache(layer_id, data, request)
        self._finalize_loader(layer_id, success=True)
        if layer_id:
            self._load_states[layer_id] = data.get('load_mode', 'Geladen')
        self._loaded_chunks.append(data)
        self._start_pending_loaders()
        self._maybe_finish_loading()

    def _combine_loaded_chunks(self):
        self.loading_changed.emit(False)
        if not self._loaded_chunks:
            if self._load_errors:
                self.load_failed.emit('\n'.join(sorted(set(self._load_errors.values()))))
                return
            self.status_changed.emit('Kein Punktwolken-Subset geladen')
            return

        loaded_chunks = self._loaded_chunks
        self._loaded_chunks = []

        xyz_chunks = [chunk['xyz'] for chunk in loaded_chunks if len(chunk['xyz']) > 0]
        if not xyz_chunks:
            fallback_candidates = [
                chunk.get('layer_id')
                for chunk in loaded_chunks
                if chunk.get('layer_id') not in self._unscoped_layer_ids
            ]
            fallback_candidates = [layer_id for layer_id in fallback_candidates if layer_id]
            if fallback_candidates and not self._temporary_unscoped_layer_ids:
                self._temporary_unscoped_layer_ids = set(fallback_candidates)
                self.status_changed.emit('Kein Subset im aktuellen Ausschnitt gefunden, lade gesamten Layer...')
                self._begin_loading()
                return
            self.status_changed.emit('Kein Punktwolken-Subset geladen')
            return
        display_count = sum(int(len(chunk['xyz'])) for chunk in loaded_chunks)
        if display_count <= 0:
            self.status_changed.emit('Kein Punktwolken-Subset geladen')
            return

        centroid_accumulator = np.zeros(3, dtype=np.float64)
        for chunk in loaded_chunks:
            xyz = chunk['xyz']
            if len(xyz) == 0:
                continue
            centroid_accumulator += np.asarray(xyz, dtype=np.float64).sum(axis=0)
        centroid = centroid_accumulator / float(display_count)

        centered_layers = []
        bounds_min = None
        bounds_max = None
        has_rgb = False
        for chunk in loaded_chunks:
            xyz = chunk['xyz']
            if len(xyz) == 0:
                continue
            centered_xyz = (np.asarray(xyz, dtype=np.float64) - centroid).astype(np.float32, copy=False)
            rgb = chunk.get('rgb')
            if rgb is not None:
                rgb = rgb.astype(np.float32, copy=False)
                has_rgb = True
            layer_min = centered_xyz.min(axis=0)
            layer_max = centered_xyz.max(axis=0)
            bounds_min = layer_min if bounds_min is None else np.minimum(bounds_min, layer_min)
            bounds_max = layer_max if bounds_max is None else np.maximum(bounds_max, layer_max)
            centered_layers.append({
                'layer_id': chunk.get('layer_id'),
                'xyz': centered_xyz,
                'rgb': rgb,
                'has_rgb': rgb is not None,
                'point_count': int(chunk.get('point_count') or len(centered_xyz)),
                'display_count': int(len(centered_xyz)),
                'load_mode': chunk.get('load_mode'),
            })

        was_downsampled = any(bool(chunk.get('sampled_for_display')) for chunk in loaded_chunks)
        sampled_input_count = sum(int(chunk.get('point_count') or 0) for chunk in loaded_chunks)
        payload = {
            'layers': centered_layers,
            'centroid': centroid,
            'has_rgb': has_rgb,
            'source_point_count': sampled_input_count,
            'display_count': display_count,
            'sampled_input_count': sampled_input_count,
            'was_downsampled': was_downsampled,
            'bounds': (
                bounds_min.astype(np.float32, copy=False),
                bounds_max.astype(np.float32, copy=False),
            ) if bounds_min is not None and bounds_max is not None else None,
            'scope': self._scope,
            'scope_applied': self._scope.auto_sync or self._force_scope_once,
            'load_states': dict(self._load_states),
        }
        self._temporary_unscoped_layer_ids = set()
        self._force_scope_once = False
        self._has_display = True
        self.point_cloud_ready.emit(payload)

    def _on_load_error(self, generation, layer_id, message):
        if generation != self._load_generation:
            return
        if layer_id:
            self._load_errors[layer_id] = message
            self._load_states[layer_id] = 'Fehler'
        self._finalize_loader(layer_id, success=False)
        self._start_pending_loaders()
        self._maybe_finish_loading()

    def _finalize_loader(self, layer_id, success):
        loader = self._active_loaders.pop(layer_id, None)
        self._active_loader_requests.pop(layer_id, None)
        if loader is not None and loader.isRunning():
            loader.wait(100)
        if layer_id in self._load_progress:
            self._load_progress[layer_id] = 100
        if not success and layer_id in self._load_states and self._load_states[layer_id] != 'Fehler':
            self._load_states[layer_id] = 'Fehler'
        overall = int(sum(self._load_progress.values()) / max(len(self._load_progress), 1))
        self.progress_changed.emit(overall)
        self._update_loading_status()

    def _maybe_finish_loading(self):
        if self._pending_layers or self._active_loaders:
            return
        self._combine_loaded_chunks()

    def _update_loading_status(self):
        total = len(self._load_progress)
        if total <= 0:
            return
        done = sum(1 for value in self._load_progress.values() if value >= 100)
        running = len(self._active_loaders)
        if done >= total:
            self.status_changed.emit(f'Verarbeite {total} geladene Punktwolken...')
            return
        self.status_changed.emit(f'Lade Punktwolken {done}/{total}... ({running} aktiv)')

    def _cancel_active_loaders(self):
        active_loaders = list(self._active_loaders.values())
        self._active_loaders = {}
        self._active_loader_requests = {}
        for loader in active_loaders:
            try:
                loader.cancel()
            except Exception:
                continue
        for loader in active_loaders:
            try:
                if loader.isRunning():
                    loader.wait(3000)
            except Exception:
                continue

    def _build_reused_chunk(self, layer_id, source, bounds, max_points):
        cached = self._layer_cache.get(layer_id)
        if cached is None:
            return None
        if cached.get('source') != source:
            return None
        if not self._bounds_match(cached.get('bounds'), bounds):
            return None

        cached_budget = cached.get('max_points')
        if max_points is None:
            if cached_budget is not None:
                return None
            return self._clone_cached_chunk(cached)

        if cached_budget is None or cached_budget >= max_points:
            return self._clone_cached_chunk(cached, max_points=max_points)
        return None

    def _store_layer_cache(self, layer_id, data, request):
        # The loader arrays are only read downstream (combining creates
        # centered copies), so the cache can share them instead of paying
        # a full duplicate per layer (~50 MB pro 2-Mio-Punkte-Layer).
        self._layer_cache[layer_id] = {
            'source': request.get('source'),
            'bounds': request.get('bounds'),
            'max_points': request.get('max_points'),
            'data': {
                'xyz': np.asarray(data.get('xyz'), dtype=np.float64),
                'rgb': None if data.get('rgb') is None else np.asarray(data.get('rgb')),
                'has_rgb': bool(data.get('has_rgb')),
                'point_count': int(data.get('point_count') or 0),
                'file_path': data.get('file_path'),
                'sampled_for_display': bool(data.get('sampled_for_display')),
                'layer_id': data.get('layer_id'),
                'load_mode': data.get('load_mode'),
            },
        }

    def _clone_cached_chunk(self, cached, max_points=None):
        data = cached['data']
        xyz = np.asarray(data['xyz'], dtype=np.float64)
        rgb = None if data['rgb'] is None else np.asarray(data['rgb'])
        sampled_for_display = bool(data.get('sampled_for_display'))
        if max_points is not None:
            xyz, rgb, was_downsampled, _original_count = PointcloudProcessor.downsample_if_needed(
                xyz,
                rgb,
                max_points=max_points,
            )
            sampled_for_display = sampled_for_display or was_downsampled

        return {
            'xyz': xyz,
            'rgb': rgb,
            'has_rgb': bool(data.get('has_rgb')) and rgb is not None,
            'point_count': int(data.get('point_count') or len(xyz)),
            'file_path': data.get('file_path'),
            'sampled_for_display': sampled_for_display,
            'layer_id': data.get('layer_id'),
            'load_mode': data.get('load_mode'),
        }

    @staticmethod
    def _bounds_match(first, second, tolerance=0.01):
        if first is None or second is None:
            return first is None and second is None
        first_mins, first_maxs = first
        second_mins, second_maxs = second
        return (
            np.allclose(np.asarray(first_mins, dtype=np.float64), np.asarray(second_mins, dtype=np.float64), atol=tolerance, rtol=0.0)
            and np.allclose(np.asarray(first_maxs, dtype=np.float64), np.asarray(second_maxs, dtype=np.float64), atol=tolerance, rtol=0.0)
        )
