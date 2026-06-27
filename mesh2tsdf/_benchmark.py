"""Benchmark infrastructure for measuring TSDF accuracy and speed."""

import hashlib
import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._tsdf import mesh2tsdf
from ._utils import WORLD_MIN, voxel_size_from_resolution

_gt_cuda_import_error = None
try:
    import torch  # noqa: F401
except Exception:
    pass

try:
    from . import core_cuda as _core_cuda
except Exception as exc:
    _core_cuda = None
    _gt_cuda_import_error = exc


CACHE_DIR = Path.home() / ".cache" / "mesh2tsdf"


def _grid_centers(size: int) -> np.ndarray:
    dx = voxel_size_from_resolution(size)
    axis = WORLD_MIN + (np.arange(size, dtype=np.float64) + 0.5) * dx
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)


def _point_triangle_distance_batch(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)

    ab = b - a
    ac = c - a
    bc = c - b

    closest = np.empty_like(points)
    assigned = np.zeros(points.shape[0], dtype=bool)

    ap = points - a
    d1 = np.einsum("ij,j->i", ap, ab)
    d2 = np.einsum("ij,j->i", ap, ac)
    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = a
    assigned |= mask

    bp = points - b
    d3 = np.einsum("ij,j->i", bp, ab)
    d4 = np.einsum("ij,j->i", bp, ac)
    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = b
    assigned |= mask

    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        v = d1[mask] / (d1[mask] - d3[mask])
        closest[mask] = a + v[:, None] * ab
        assigned |= mask

    cp = points - c
    d5 = np.einsum("ij,j->i", cp, ab)
    d6 = np.einsum("ij,j->i", cp, ac)
    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = c
    assigned |= mask

    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        w = d2[mask] / (d2[mask] - d6[mask])
        closest[mask] = a + w[:, None] * ac
        assigned |= mask

    va = d3 * d6 - d5 * d4
    mask = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        w = (d4[mask] - d3[mask]) / ((d4[mask] - d3[mask]) + (d5[mask] - d6[mask]))
        closest[mask] = b + w[:, None] * bc
        assigned |= mask

    mask = ~assigned
    if np.any(mask):
        denom = 1.0 / (va[mask] + vb[mask] + vc[mask])
        v = vb[mask] * denom
        w = vc[mask] * denom
        closest[mask] = a + v[:, None] * ab + w[:, None] * ac

    return np.linalg.norm(points - closest, axis=1)


def exact_unsigned_distance_field(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
) -> np.ndarray:
    """Compute exact unsigned-distance ground-truth at voxel centers (NumPy)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    points = _grid_centers(size)
    min_dist = np.full(points.shape[0], np.inf, dtype=np.float64)

    for face in faces:
        a, b, c = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        tri_dist = _point_triangle_distance_batch(points, a, b, c)
        min_dist = np.minimum(min_dist, tri_dist)

    return min_dist.reshape(size, size, size)


def exact_unsigned_distance_field_cuda(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
) -> np.ndarray:
    """Compute exact unsigned-distance ground-truth at voxel centers (CUDA)."""
    if _core_cuda is None:
        raise RuntimeError(
            "CUDA GT backend is not available. "
            f"Original import error: {type(_gt_cuda_import_error).__name__}: {_gt_cuda_import_error}"
        )
    return np.asarray(
        _core_cuda.compute_exact_udf(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
            int(size),
        ),
        dtype=np.float32,
    )


def _gt_cache_key(vertices: np.ndarray, faces: np.ndarray, size: int) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.asarray(vertices, dtype=np.float64).tobytes())
    hasher.update(np.asarray(faces, dtype=np.int32).tobytes())
    hasher.update(str(int(size)).encode("ascii"))
    return hasher.hexdigest()


def load_or_compute_exact_unsigned_distance_field(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    backend: str = "python",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load cached GT field or compute and cache it."""
    cache_root = CACHE_DIR if cache_dir is None else Path(cache_dir)
    backend = backend.lower()
    if backend not in {"python", "cuda", "auto"}:
        raise ValueError("GT backend must be one of: python, cuda, auto")

    resolved_backend = backend
    if resolved_backend == "auto":
        resolved_backend = "cuda" if _core_cuda is not None else "python"

    key = _gt_cache_key(vertices, faces, size)
    cache_path = cache_root / f"gt_unsigned_{resolved_backend}_size{int(size)}_{key[:16]}.npz"

    if use_cache and cache_path.exists():
        t0 = time.perf_counter()
        data = np.load(cache_path)
        field = data["field"]
        t1 = time.perf_counter()
        return field, {
            "generator": f"exact point-to-triangle unsigned distance ({resolved_backend})",
            "time_seconds": t1 - t0,
            "cached": True,
            "cache_path": str(cache_path),
            "backend": resolved_backend,
        }

    gt_fn = exact_unsigned_distance_field_cuda if resolved_backend == "cuda" else exact_unsigned_distance_field
    field, compute_time = time_call(gt_fn, vertices, faces, size)
    metadata = {
        "generator": f"exact point-to-triangle unsigned distance ({resolved_backend})",
        "time_seconds": compute_time,
        "cached": False,
        "cache_path": str(cache_path),
        "backend": resolved_backend,
    }

    if use_cache:
        cache_root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, field=field)

    return field, metadata


def abs_error_metrics(
    prediction: np.ndarray,
    gt_unsigned: np.ndarray,
    truncation: float,
    chunk_voxels: int = 8_388_608,
) -> dict[str, float]:
    """Evaluate absolute-value TSDF error against exact unsigned-distance GT."""
    prediction_flat = np.asarray(prediction).reshape(-1)
    gt_flat = np.asarray(gt_unsigned).reshape(-1)
    if prediction_flat.shape != gt_flat.shape:
        raise ValueError("prediction and gt_unsigned must have the same shape")

    total_voxels = int(prediction_flat.size)
    sum_abs_all = 0.0
    sum_sq_all = 0.0
    max_all = 0.0
    sum_abs_band = 0.0
    sum_sq_band = 0.0
    max_band = 0.0
    band_voxels = 0

    for start in range(0, total_voxels, chunk_voxels):
        stop = min(start + chunk_voxels, total_voxels)
        prediction_chunk = np.asarray(prediction_flat[start:stop], dtype=np.float32)
        gt_chunk = np.asarray(gt_flat[start:stop], dtype=np.float32)

        prediction_abs = np.minimum(np.abs(prediction_chunk), truncation)
        gt_tsdf_abs = np.minimum(gt_chunk, truncation)
        error = np.abs(prediction_abs - gt_tsdf_abs)

        sum_abs_all += float(np.sum(error, dtype=np.float64))
        sum_sq_all += float(np.sum(error * error, dtype=np.float64))
        max_all = max(max_all, float(np.max(error)))

        near_mask = gt_chunk < truncation
        local_band_voxels = int(np.count_nonzero(near_mask))
        band_voxels += local_band_voxels
        if local_band_voxels > 0:
            near_error = error[near_mask]
            sum_abs_band += float(np.sum(near_error, dtype=np.float64))
            sum_sq_band += float(np.sum(near_error * near_error, dtype=np.float64))
            max_band = max(max_band, float(np.max(near_error)))

    mae_all = sum_abs_all / max(total_voxels, 1)
    rmse_all = np.sqrt(sum_sq_all / max(total_voxels, 1))
    if band_voxels > 0:
        mae_band = sum_abs_band / band_voxels
        rmse_band = np.sqrt(sum_sq_band / band_voxels)
    else:
        mae_band = mae_all
        rmse_band = rmse_all
        max_band = max_all

    return {
        "mae_all": float(mae_all),
        "rmse_all": float(rmse_all),
        "max_all": float(max_all),
        "mae_band": float(mae_band),
        "rmse_band": float(rmse_band),
        "max_band": float(max_band),
        "band_voxels": int(band_voxels),
    }


def time_call(fn, *args, **kwargs) -> tuple[Any, float]:
    """Run a callable once and return (result, elapsed_seconds)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return result, t1 - t0


def load_mesh2sdf_compute():
    """Load the mesh2sdf baseline compute function."""
    try:
        import mesh2sdf as installed_mesh2sdf
        if hasattr(installed_mesh2sdf, "compute"):
            return installed_mesh2sdf.compute
    except Exception:
        pass

    try:
        from mesh2sdf.mesh2sdf import compute as nested_compute
        return nested_compute
    except Exception:
        pass

    raise ImportError("unable to load mesh2sdf.compute from installed sources")


def benchmark_tsdf_methods(
    vertices: np.ndarray,
    faces: np.ndarray,
    truncation: float,
    size: int,
    include_mesh2sdf: bool = True,
    use_gt_cache: bool = True,
    gt_cache_dir: Path | None = None,
    backend: str = "auto",
    gt_backend: str = "auto",
    sample_spacing_factor: float = 1.0,
    step_size_factor: float = 1.0,
    direction_ratio_small: float = 2.0,
    direction_ratio_medium: float = 4.0,
    direction_budget_small: int = 1,
    direction_budget_medium: int = 3,
    direction_budget_large: int = 5,
    edge_interp_count: int = 0,
    vertex_pair_interp_count: int = 0,
) -> dict[str, Any]:
    """Benchmark mesh2tsdf (and optionally mesh2sdf) against exact GT."""
    report: dict[str, Any] = {
        "size": int(size),
        "voxel_size": float(voxel_size_from_resolution(size)),
        "truncation": float(truncation),
        "backend": backend,
        "gt_backend": gt_backend,
    }

    gt_field, gt_meta = load_or_compute_exact_unsigned_distance_field(
        vertices, faces, size,
        cache_dir=gt_cache_dir, use_cache=use_gt_cache, backend=gt_backend,
    )
    report["gt"] = gt_meta

    ours_field, ours_time = time_call(
        mesh2tsdf, vertices, faces, truncation, size, False, backend,
        sample_spacing_factor, step_size_factor,
        direction_ratio_small, direction_ratio_medium,
        direction_budget_small, direction_budget_medium, direction_budget_large,
        edge_interp_count, vertex_pair_interp_count,
    )
    report["mesh2tsdf"] = {
        "time_seconds": ours_time,
        "metrics": abs_error_metrics(ours_field, gt_field, truncation),
    }

    if include_mesh2sdf:
        try:
            mesh2sdf_compute = load_mesh2sdf_compute()
            baseline_field, baseline_time = time_call(
                mesh2sdf_compute,
                np.asarray(vertices, dtype=np.float32),
                np.asarray(faces, dtype=np.uint32),
                size, False,
            )
            report["mesh2sdf"] = {
                "time_seconds": baseline_time,
                "metrics": abs_error_metrics(baseline_field, gt_field, truncation),
            }
        except Exception as exc:
            report["mesh2sdf"] = {"error": f"{type(exc).__name__}: {exc}"}

    return report


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Render benchmark results as compact text."""
    lines = [
        (
            f"size={report['size']}  voxel_size={report['voxel_size']:.6f}  "
            f"truncation={report['truncation']:.6f}  backend={report.get('backend', 'auto')}"
        ),
        (
            f"GT: {report['gt']['generator']}  time={report['gt']['time_seconds']:.4f}s"
            f"  cached={report['gt'].get('cached', False)}"
        ),
    ]

    for method_name in ("mesh2tsdf", "mesh2sdf"):
        method = report.get(method_name)
        if not method:
            continue
        if "error" in method:
            lines.append(f"{method_name}: unavailable ({method['error']})")
            continue

        metrics = method["metrics"]
        lines.append(
            f"{method_name}: time={method['time_seconds']:.4f}s  "
            f"mae_all={metrics['mae_all']:.6f}  rmse_all={metrics['rmse_all']:.6f}  "
            f"mae_band={metrics['mae_band']:.6f}  rmse_band={metrics['rmse_band']:.6f}  "
            f"band_voxels={metrics['band_voxels']}"
        )

    return "\n".join(lines)
