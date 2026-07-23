# -*- coding: utf-8 -*-
from dataclasses import dataclass

import numpy as np


@dataclass
class PointCloudData:
    xyz: np.ndarray
    rgb: np.ndarray | None
    source_path: str
    point_count: int | None = None


@dataclass
class PointCloudChunkData:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    rgb: np.ndarray | None
    source_path: str
    point_count: int


@dataclass(frozen=True)
class PointCloudLoadInfo:
    mode: str
    message: str | None = None


class PointCloudSourceError(Exception):
    """Raised when a point cloud file cannot be loaded."""


class PointCloudSource:
    """Centralized LAS/LAZ loading for processing algorithms."""

    _CHUNK_SIZE = 1_000_000

    @classmethod
    def probe_copc_subset(cls, file_path: str, bounds=None):
        if not file_path or bounds is None:
            return PointCloudLoadInfo(mode='full')

        try:
            import laspy
        except ImportError as exc:
            raise PointCloudSourceError(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        _points, load_info = cls._try_query_copc_points(laspy, file_path, bounds)
        return load_info

    @classmethod
    def load_xyz(cls, file_path: str, bounds=None, max_points=None):
        return cls._load(file_path, include_rgb=False, bounds=bounds, max_points=max_points)

    @classmethod
    def load_xyz_rgb(cls, file_path: str, bounds=None, max_points=None):
        return cls._load(file_path, include_rgb=True, bounds=bounds, max_points=max_points)

    @classmethod
    def iter_xyz_rgb_chunks(cls, file_path: str, bounds=None, chunk_size: int | None = None):
        if not file_path:
            raise PointCloudSourceError('Die Quell-Punktwolke hat keinen Dateipfad.')

        try:
            import laspy
        except ImportError as exc:
            raise PointCloudSourceError(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        mins = maxs = None
        if bounds is not None:
            mins, maxs = bounds

        try:
            with laspy.open(file_path) as reader:
                has_rgb = {'red', 'green', 'blue'}.issubset(
                    set(reader.header.point_format.dimension_names)
                )
                for chunk in reader.chunk_iterator(chunk_size or cls._CHUNK_SIZE):
                    xs = np.asarray(chunk.x)
                    ys = np.asarray(chunk.y)
                    zs = np.asarray(chunk.z)
                    point_mask = slice(None)

                    if mins is not None and maxs is not None:
                        point_mask = (
                            (xs >= mins[0]) & (xs <= maxs[0]) &
                            (ys >= mins[1]) & (ys <= maxs[1]) &
                            (zs >= mins[2]) & (zs <= maxs[2])
                        )
                        if not np.any(point_mask):
                            continue

                    x = np.asarray(xs[point_mask], dtype=np.float64)
                    y = np.asarray(ys[point_mask], dtype=np.float64)
                    z = np.asarray(zs[point_mask], dtype=np.float64)
                    rgb = cls._extract_rgb_subset(chunk, point_mask) if has_rgb else None
                    if not len(x):
                        continue
                    yield PointCloudChunkData(
                        x=x,
                        y=y,
                        z=z,
                        rgb=rgb,
                        source_path=file_path,
                        point_count=int(len(x)),
                    )
        except Exception as exc:
            raise PointCloudSourceError(f'Fehler beim Streamen der Punktwolke: {exc}') from exc

    @classmethod
    def _load(cls, file_path: str, include_rgb: bool, bounds=None, max_points=None):
        if not file_path:
            raise PointCloudSourceError('Die Quell-Punktwolke hat keinen Dateipfad.')

        try:
            import laspy
        except ImportError as exc:
            raise PointCloudSourceError(
                'laspy ist nicht installiert. Bitte installieren: pip install laspy[lazrs]'
            ) from exc

        copc_load_info = None
        if bounds is not None:
            points, copc_load_info = cls._try_query_copc_points(laspy, file_path, bounds)
            if points is not None:
                xyz = np.vstack((points.x, points.y, points.z)).T
                rgb = cls._extract_rgb(points) if include_rgb else None
                point_count = int(len(xyz))
                xyz, rgb = cls._sample_array_bundle(xyz, rgb, max_points)
                return PointCloudData(
                    xyz=xyz,
                    rgb=rgb,
                    source_path=file_path,
                    point_count=point_count,
                ), copc_load_info

        if bounds is not None:
            try:
                with laspy.open(file_path) as reader:
                    xyz, rgb, point_count = cls._load_subset_from_chunks(
                        reader,
                        include_rgb,
                        bounds,
                        max_points=max_points,
                    )
                load_info = cls._resolve_fallback_load_info(copc_load_info, success_mode='chunk_subset')
                return PointCloudData(
                    xyz=xyz,
                    rgb=rgb,
                    source_path=file_path,
                    point_count=point_count,
                ), load_info
            except Exception:
                pass

        if max_points is not None:
            try:
                with laspy.open(file_path) as reader:
                    xyz, rgb, point_count = cls._load_full_file_sample(
                        reader,
                        include_rgb,
                        max_points=max_points,
                    )
                load_info = cls._resolve_fallback_load_info(copc_load_info, success_mode='full')
                return PointCloudData(
                    xyz=xyz,
                    rgb=rgb,
                    source_path=file_path,
                    point_count=point_count,
                ), load_info
            except Exception:
                pass

        try:
            las = laspy.read(file_path)
        except Exception as exc:
            raise PointCloudSourceError(f'Fehler beim Laden der Punktwolke: {exc}') from exc

        xyz = np.vstack((las.x, las.y, las.z)).T
        rgb = cls._extract_rgb(las) if include_rgb else None
        point_count = int(len(xyz))
        xyz, rgb = cls._sample_array_bundle(xyz, rgb, max_points)
        load_info = cls._resolve_fallback_load_info(copc_load_info, success_mode='full')
        return PointCloudData(
            xyz=xyz,
            rgb=rgb,
            source_path=file_path,
            point_count=point_count,
        ), load_info

    @staticmethod
    def _resolve_fallback_load_info(copc_load_info, success_mode: str) -> PointCloudLoadInfo:
        if copc_load_info is None:
            return PointCloudLoadInfo(mode=success_mode)
        if copc_load_info.mode == 'copc_fallback':
            return PointCloudLoadInfo(mode=success_mode, message=copc_load_info.message)
        return copc_load_info

    @classmethod
    def _try_query_copc_points(cls, laspy_module, file_path: str, bounds):
        mins, maxs = bounds
        try:
            Bounds = getattr(laspy_module, 'Bounds', None)
            CopcReader = getattr(laspy_module, 'CopcReader', None)
            if Bounds is None or CopcReader is None:
                from laspy.copc import Bounds, CopcReader  # type: ignore

            query_bounds = Bounds(mins=tuple(float(v) for v in mins), maxs=tuple(float(v) for v in maxs))
            with CopcReader.open(file_path) as reader:
                points = reader.query(query_bounds)
        except Exception as exc:
            return None, PointCloudLoadInfo(mode='copc_fallback', message=str(exc))
        return points, PointCloudLoadInfo(mode='copc_subset')

    @staticmethod
    def _extract_rgb(las) -> np.ndarray | None:
        has_rgb = hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue')
        if not has_rgb:
            return None

        r = np.asarray(las.red)
        g = np.asarray(las.green)
        b = np.asarray(las.blue)
        max_val = max(int(r.max(initial=0)), int(g.max(initial=0)), int(b.max(initial=0)), 1)
        scale = 65535.0 if max_val > 255 else 255.0
        rgb = np.column_stack((r / scale, g / scale, b / scale))
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    @classmethod
    def _load_subset_from_chunks(cls, reader, include_rgb: bool, bounds, max_points=None):
        mins, maxs = bounds
        has_rgb = include_rgb and {'red', 'green', 'blue'}.issubset(
            set(reader.header.point_format.dimension_names)
        )
        if max_points is None or int(max_points) <= 0:
            xyz_parts = []
            rgb_parts = [] if include_rgb else None
            point_count = 0
            for chunk in reader.chunk_iterator(cls._CHUNK_SIZE):
                xs = np.asarray(chunk.x)
                ys = np.asarray(chunk.y)
                zs = np.asarray(chunk.z)
                mask = (
                    (xs >= mins[0]) & (xs <= maxs[0]) &
                    (ys >= mins[1]) & (ys <= maxs[1]) &
                    (zs >= mins[2]) & (zs <= maxs[2])
                )
                if not np.any(mask):
                    continue

                xyz_parts.append(np.column_stack((xs[mask], ys[mask], zs[mask])))
                point_count += int(np.count_nonzero(mask))
                if rgb_parts is not None and has_rgb:
                    rgb_parts.append(cls._extract_rgb_subset(chunk, mask))

            xyz = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.empty((0, 3), dtype=np.float64)
            if rgb_parts is None:
                rgb = None
            elif rgb_parts:
                rgb = np.concatenate(rgb_parts, axis=0)
            else:
                rgb = None
            return xyz, rgb, point_count

        return cls._load_sampled_from_chunks(
            reader,
            include_rgb,
            bounds=bounds,
            max_points=max_points,
        )

    @classmethod
    def _load_full_file_sample(cls, reader, include_rgb: bool, max_points):
        return cls._load_sampled_from_chunks(reader, include_rgb, bounds=None, max_points=max_points)

    @classmethod
    def _load_sampled_from_chunks(cls, reader, include_rgb: bool, bounds, max_points):
        """Stream the file once and return at most ``max_points`` points.

        Without bounds the header point count is known, so each chunk is
        decimated proportionally with deterministic linspace indices (one
        pass, no re-sorting).  With bounds the masked total is unknown, so
        a weighted reservoir over random keys is used; the buffer is only
        compressed when it exceeds twice the target, which yields the same
        final selection as per-chunk compression (top-k of top-k unions is
        the global top-k) at a fraction of the array churn.
        """
        mins = maxs = None
        if bounds is not None:
            mins, maxs = bounds

        target_points = max(1, int(max_points))
        has_rgb = include_rgb and {'red', 'green', 'blue'}.issubset(
            set(reader.header.point_format.dimension_names)
        )

        total_points = int(getattr(reader.header, 'point_count', 0) or 0)
        if bounds is None and total_points > 0:
            return cls._decimate_chunks_proportionally(
                reader, has_rgb, target_points, total_points,
            )
        return cls._reservoir_sample_chunks(
            reader, has_rgb, target_points, mins, maxs,
        )

    @classmethod
    def _decimate_chunks_proportionally(cls, reader, has_rgb, target_points, total_points):
        """Take an evenly spread share of every chunk; total known upfront."""
        xyz_parts = []
        rgb_parts = [] if has_rgb else None
        point_count = 0
        picked = 0
        seen = 0

        for chunk in reader.chunk_iterator(cls._CHUNK_SIZE):
            xs = np.asarray(chunk.x)
            chunk_len = int(len(xs))
            if chunk_len == 0:
                continue
            point_count += chunk_len
            seen += chunk_len

            # Error-carrying share so the picks sum to exactly target_points.
            want_cumulative = min(target_points, int(round(target_points * seen / total_points)))
            take = min(want_cumulative - picked, chunk_len)
            if take <= 0:
                continue

            ys = np.asarray(chunk.y)
            zs = np.asarray(chunk.z)
            if take >= chunk_len:
                indices = slice(None)
            else:
                indices = np.linspace(0, chunk_len - 1, num=take, dtype=np.int64)
            xyz_parts.append(np.column_stack((xs[indices], ys[indices], zs[indices])))
            if rgb_parts is not None:
                rgb_parts.append(cls._extract_rgb_subset(chunk, indices))
            picked += take

        xyz = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.empty((0, 3), dtype=np.float64)
        rgb = np.concatenate(rgb_parts, axis=0) if rgb_parts else None
        return xyz, rgb, point_count

    @classmethod
    def _reservoir_sample_chunks(cls, reader, has_rgb, target_points, mins, maxs):
        """Weighted reservoir with amortized compression for unknown totals."""
        rng = np.random.default_rng(0)
        point_count = 0
        xyz_parts = []
        key_parts = []
        rgb_parts = [] if has_rgb else None
        buffered = 0
        compress_threshold = max(2 * target_points, cls._CHUNK_SIZE)

        def compress():
            nonlocal xyz_parts, key_parts, rgb_parts, buffered
            xyz = np.concatenate(xyz_parts, axis=0)
            keys = np.concatenate(key_parts, axis=0)
            rgb = np.concatenate(rgb_parts, axis=0) if rgb_parts else None
            if len(xyz) > target_points:
                keep = np.argpartition(keys, target_points - 1)[:target_points]
                keep.sort()
                xyz = xyz[keep]
                keys = keys[keep]
                rgb = rgb[keep] if rgb is not None else None
            xyz_parts = [xyz]
            key_parts = [keys]
            if rgb_parts is not None:
                rgb_parts = [rgb] if rgb is not None else []
            buffered = len(xyz)

        for chunk in reader.chunk_iterator(cls._CHUNK_SIZE):
            xs = np.asarray(chunk.x)
            ys = np.asarray(chunk.y)
            zs = np.asarray(chunk.z)
            if mins is not None and maxs is not None:
                mask = (
                    (xs >= mins[0]) & (xs <= maxs[0]) &
                    (ys >= mins[1]) & (ys <= maxs[1]) &
                    (zs >= mins[2]) & (zs <= maxs[2])
                )
                if not np.any(mask):
                    continue
                xs = xs[mask]
                ys = ys[mask]
                zs = zs[mask]
                chunk_rgb = cls._extract_rgb_subset(chunk, mask) if has_rgb else None
            else:
                chunk_rgb = cls._extract_rgb_subset(chunk, slice(None)) if has_rgb else None

            chunk_len = int(len(xs))
            if chunk_len == 0:
                continue

            point_count += chunk_len
            xyz_parts.append(np.column_stack((xs, ys, zs)))
            key_parts.append(rng.random(chunk_len))
            if rgb_parts is not None and chunk_rgb is not None:
                rgb_parts.append(chunk_rgb)
            buffered += chunk_len

            if buffered > compress_threshold:
                compress()

        if not xyz_parts:
            return np.empty((0, 3), dtype=np.float64), None, point_count
        compress()
        xyz = xyz_parts[0]
        rgb = rgb_parts[0] if rgb_parts else None
        return xyz, rgb, point_count

    @staticmethod
    def _sample_array_bundle(xyz, rgb, max_points):
        if max_points is None:
            return xyz, rgb

        target_points = int(max_points)
        if target_points <= 0 or len(xyz) <= target_points:
            return xyz, rgb

        indices = np.linspace(0, len(xyz) - 1, num=target_points, dtype=np.int64)
        sampled_xyz = xyz[indices]
        sampled_rgb = rgb[indices] if rgb is not None else None
        return sampled_xyz, sampled_rgb

    @staticmethod
    def _extract_rgb_subset(chunk, mask):
        r = np.asarray(chunk.red)[mask]
        g = np.asarray(chunk.green)[mask]
        b = np.asarray(chunk.blue)[mask]
        max_val = max(int(r.max(initial=0)), int(g.max(initial=0)), int(b.max(initial=0)), 1)
        scale = 65535.0 if max_val > 255 else 255.0
        rgb = np.column_stack((r / scale, g / scale, b / scale))
        return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
