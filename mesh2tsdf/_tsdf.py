import numpy as np

_torch_import_error = None
try:
    import torch  # noqa: F401
except Exception as exc:
    _torch_import_error = exc

_core_cuda_import_error = None
try:
    from . import core_cuda as _core_cuda
except Exception as exc:
    _core_cuda = None
    _core_cuda_import_error = exc

_core_import_error = None
try:
    from . import core as _core
except Exception as exc:
    _core = None
    _core_import_error = exc

from ._utils import (
    EPS,
    WORLD_MIN,
    deduplicate_directions,
    edge_tangent,
    iter_ray_points,
    normalize,
    sample_edge,
    sample_triangle_face,
    triangle_normal,
    validate_mesh,
    voxel_size_from_resolution,
    world_to_grid_index,
)

DEFAULT_TUNING_PARAMS = {
    "sample_spacing_factor": 1.0,
    "step_size_factor": 1.0,
    "direction_ratio_small": 2.0,
    "direction_ratio_medium": 4.0,
    "direction_budget_small": 1,
    "direction_budget_medium": 3,
    "direction_budget_large": 5,
    "edge_interp_count": 0,
    "vertex_pair_interp_count": 0,
}


def _normalized_tuning_params(
    sample_spacing_factor: float,
    step_size_factor: float,
    direction_ratio_small: float,
    direction_ratio_medium: float,
    direction_budget_small: int,
    direction_budget_medium: int,
    direction_budget_large: int,
    edge_interp_count: int,
    vertex_pair_interp_count: int,
) -> dict[str, float | int]:
    params = {
        "sample_spacing_factor": float(sample_spacing_factor),
        "step_size_factor": float(step_size_factor),
        "direction_ratio_small": float(direction_ratio_small),
        "direction_ratio_medium": float(direction_ratio_medium),
        "direction_budget_small": int(direction_budget_small),
        "direction_budget_medium": int(direction_budget_medium),
        "direction_budget_large": int(direction_budget_large),
        "edge_interp_count": int(edge_interp_count),
        "vertex_pair_interp_count": int(vertex_pair_interp_count),
    }

    if params["sample_spacing_factor"] <= 0.0:
        raise ValueError("sample_spacing_factor must be positive")
    if params["step_size_factor"] <= 0.0:
        raise ValueError("step_size_factor must be positive")
    if params["direction_ratio_small"] <= 0.0 or params["direction_ratio_medium"] < params["direction_ratio_small"]:
        raise ValueError("direction_ratio_* must be positive and ordered")
    if min(
        params["direction_budget_small"],
        params["direction_budget_medium"],
        params["direction_budget_large"],
    ) <= 0:
        raise ValueError("direction_budget_* must be positive")
    if params["edge_interp_count"] < 0 or params["vertex_pair_interp_count"] < 0:
        raise ValueError("interpolation counts must be non-negative")
    return params


def _direction_budget_from_params(
    truncation: float, voxel_size: float, params: dict[str, float | int]
) -> int:
    ratio = truncation / max(voxel_size, EPS)
    if ratio <= float(params["direction_ratio_small"]):
        return int(params["direction_budget_small"])
    if ratio <= float(params["direction_ratio_medium"]):
        return int(params["direction_budget_medium"])
    return int(params["direction_budget_large"])


def _resolve_backend_module(backend: str):
    """Select the computation backend module.

    - auto: try cuda -> cpp -> python fallback
    - cuda: require CUDA extension
    - cpp: require C++ extension
    - python: pure-Python reference implementation
    """
    backend = backend.lower()
    if backend == "auto":
        if _core_cuda is not None:
            return _core_cuda
        if _core is not None:
            return _core
        return None
    if backend == "cuda":
        if _core_cuda is None:
            raise RuntimeError(
                "CUDA backend is not available. "
                f"torch preload error: {type(_torch_import_error).__name__}: {_torch_import_error}; "
                f"original import error: {type(_core_cuda_import_error).__name__}: {_core_cuda_import_error}"
            )
        return _core_cuda
    if backend == "cpp":
        if _core is None:
            raise RuntimeError(
                "C++ backend is not available. "
                f"Original import error: {type(_core_import_error).__name__}: {_core_import_error}"
            )
        return _core
    if backend == "python":
        return None
    raise ValueError("backend must be one of: auto, cuda, cpp, python")


def _update_udf_voxel(
    udf: np.ndarray,
    point: np.ndarray,
    distance: float,
    size: int,
    truncation: float,
) -> None:
    index = world_to_grid_index(point, size)
    if index is None:
        return
    value = float(np.clip(distance, 0.0, truncation))
    current = float(udf[index])
    if value < current or current >= truncation - EPS:
        udf[index] = value


def _propagate_udf_from_sample(
    udf: np.ndarray,
    sample_point: np.ndarray,
    base_directions: list[np.ndarray],
    step_size: float,
    truncation: float,
    size: int,
) -> None:
    _update_udf_voxel(udf, sample_point, 0.0, size, truncation)

    for direction in deduplicate_directions(base_directions):
        for ray_direction in (direction, -direction):
            for point, distance in iter_ray_points(
                sample_point, ray_direction, step_size, truncation
            ):
                _update_udf_voxel(udf, point, distance, size, truncation)


def _build_edge_to_faces(faces: np.ndarray) -> dict[tuple[int, int], list[int]]:
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for face_id, face in enumerate(faces):
        for local_id in range(3):
            a = int(face[local_id])
            b = int(face[(local_id + 1) % 3])
            edge = tuple(sorted((a, b)))
            edge_to_faces.setdefault(edge, []).append(face_id)
    return edge_to_faces


def _build_vertex_to_faces(num_vertices: int, faces: np.ndarray) -> list[list[int]]:
    vertex_to_faces: list[list[int]] = [[] for _ in range(num_vertices)]
    for face_id, face in enumerate(faces):
        for vertex_id in face:
            vertex_to_faces[int(vertex_id)].append(face_id)
    return vertex_to_faces


def _edge_directions(
    edge: tuple[int, int],
    face_ids: list[int],
    vertices: np.ndarray,
    face_normals: np.ndarray,
    truncation: float,
    voxel_size: float,
    tuning_params: dict[str, float | int],
) -> list[np.ndarray]:
    normals = [face_normals[face_id] for face_id in face_ids]
    directions: list[np.ndarray] = []

    if normals:
        bisector = normalize(np.sum(normals, axis=0))
        if np.linalg.norm(bisector) < EPS:
            bisector = normals[0]
        directions.append(bisector)

    budget = _direction_budget_from_params(truncation, voxel_size, tuning_params)
    if budget > 1:
        directions.extend(normals[: max(0, budget - 1)])

    if len(normals) >= 2 and int(tuning_params["edge_interp_count"]) > 0:
        n0 = normals[0]
        n1 = normals[1]
        for interp_id in range(1, int(tuning_params["edge_interp_count"]) + 1):
            t = interp_id / float(int(tuning_params["edge_interp_count"]) + 1)
            directions.append(normalize((1.0 - t) * n0 + t * n1))

    if budget > 3:
        tangent = edge_tangent(vertices[edge[0]], vertices[edge[1]])
        for normal in normals[:2]:
            directions.append(normalize(np.cross(tangent, normal)))

    directions = deduplicate_directions(directions)
    return directions[:budget]


def _vertex_directions(
    face_ids: list[int],
    face_normals: np.ndarray,
    truncation: float,
    voxel_size: float,
    tuning_params: dict[str, float | int],
) -> list[np.ndarray]:
    normals = [face_normals[face_id] for face_id in face_ids]
    if not normals:
        return []

    directions = [normalize(np.sum(normals, axis=0))]
    budget = _direction_budget_from_params(truncation, voxel_size, tuning_params)
    if budget > 1:
        directions.extend(normals[: max(0, budget - 1)])

    pair_count = min(max(0, len(normals) - 1), int(tuning_params["vertex_pair_interp_count"]))
    for pair_id in range(pair_count):
        directions.append(normalize(normals[pair_id] + normals[pair_id + 1]))

    directions = deduplicate_directions(directions)
    return directions[:budget]


def _triangle_intersections_on_yz_slice(
    ys: np.ndarray,
    zs: np.ndarray,
    triangle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, q, r = triangle
    denom = ((q[1] - r[1]) * (p[2] - r[2]) + (r[2] - q[2]) * (p[1] - r[1]))
    if abs(denom) < EPS:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )

    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    a = ((q[1] - r[1]) * (zz - r[2]) + (r[2] - q[2]) * (yy - r[1])) / denom
    b = ((r[1] - p[1]) * (zz - r[2]) + (p[2] - r[2]) * (yy - r[1])) / denom
    c = 1.0 - a - b

    inside = (a >= -EPS) & (b >= -EPS) & (c >= -EPS)
    if not np.any(inside):
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float64),
        )

    x_intersections = a * p[0] + b * q[0] + c * r[0]
    hit_j, hit_k = np.nonzero(inside)
    return hit_j, hit_k, x_intersections[inside]


def mesh_sign_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    size: int = 128,
    backend: str = "auto",
) -> np.ndarray:
    """Compute inside/outside sign mask using ray-parity.

    Returns an array of +1.0 (outside) and -1.0 (inside).
    """
    module = _resolve_backend_module(backend)
    if module is not None:
        return module.compute_sign_mask(vertices, faces, size)

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    validate_mesh(vertices, faces)

    dx = voxel_size_from_resolution(size)
    center_axis = WORLD_MIN + (np.arange(size, dtype=np.float64) + 0.5) * dx
    intersection_count = np.zeros((size, size, size), dtype=np.int32)

    for face in faces:
        triangle = vertices[face]
        min_y = float(np.min(triangle[:, 1]))
        max_y = float(np.max(triangle[:, 1]))
        min_z = float(np.min(triangle[:, 2]))
        max_z = float(np.max(triangle[:, 2]))

        j0 = int(np.searchsorted(center_axis, min_y, side="left"))
        j1 = int(np.searchsorted(center_axis, max_y, side="right"))
        k0 = int(np.searchsorted(center_axis, min_z, side="left"))
        k1 = int(np.searchsorted(center_axis, max_z, side="right"))
        if j0 >= j1 or k0 >= k1:
            continue

        ys = center_axis[j0:j1]
        zs = center_axis[k0:k1]
        local_j, local_k, x_hits = _triangle_intersections_on_yz_slice(ys, zs, triangle)
        if x_hits.size == 0:
            continue

        global_j = local_j + j0
        global_k = local_k + k0
        hit_i = np.searchsorted(center_axis, x_hits, side="right")
        valid = hit_i < size
        if np.any(valid):
            np.add.at(
                intersection_count,
                (hit_i[valid], global_j[valid], global_k[valid]),
                1,
            )

    parity = np.cumsum(intersection_count, axis=0) % 2
    return np.where(parity == 1, -1.0, 1.0).astype(np.float32)


def mesh2tsdf(
    vertices: np.ndarray,
    faces: np.ndarray,
    truncation: float,
    size: int = 128,
    signed_distance: bool = False,
    backend: str = "auto",
    sample_spacing_factor: float = 1.0,
    step_size_factor: float = 1.0,
    direction_ratio_small: float = 2.0,
    direction_ratio_medium: float = 4.0,
    direction_budget_small: int = 1,
    direction_budget_medium: int = 3,
    direction_budget_large: int = 5,
    edge_interp_count: int = 0,
    vertex_pair_interp_count: int = 0,
) -> np.ndarray:
    """Compute a narrow-band UDF or SDF from a triangle mesh.

    Args:
        vertices: (N, 3) float64 array, must be in [-1, 1]^3.
        faces: (M, 3) int32 array of triangle indices.
        truncation: maximum distance value (clamp threshold).
        size: output grid resolution (size^3 voxels).
        signed_distance: if True, multiply UDF by sign mask to get SDF.
        backend: 'auto', 'cuda', 'cpp', or 'python'.

    Returns:
        (size, size, size) float32 array of distance values.
    """
    tuning_params = _normalized_tuning_params(
        sample_spacing_factor,
        step_size_factor,
        direction_ratio_small,
        direction_ratio_medium,
        direction_budget_small,
        direction_budget_medium,
        direction_budget_large,
        edge_interp_count,
        vertex_pair_interp_count,
    )

    module = _resolve_backend_module(backend)
    if module is not None:
        udf = module.compute_udf(
            vertices,
            faces,
            truncation,
            size,
            tuning_params["sample_spacing_factor"],
            tuning_params["step_size_factor"],
            tuning_params["direction_ratio_small"],
            tuning_params["direction_ratio_medium"],
            tuning_params["direction_budget_small"],
            tuning_params["direction_budget_medium"],
            tuning_params["direction_budget_large"],
            tuning_params["edge_interp_count"],
            tuning_params["vertex_pair_interp_count"],
        )
        if not signed_distance:
            return udf
        return udf * mesh_sign_mask(vertices, faces, size=size, backend=backend)

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    validate_mesh(vertices, faces)

    voxel_size = voxel_size_from_resolution(size)
    step_size = float(tuning_params["step_size_factor"]) * voxel_size
    sample_spacing = float(tuning_params["sample_spacing_factor"]) * voxel_size

    udf = np.full((size, size, size), truncation, dtype=np.float32)
    face_normals = np.array(
        [triangle_normal(vertices[f[0]], vertices[f[1]], vertices[f[2]]) for f in faces],
        dtype=np.float64,
    )

    edge_to_faces = _build_edge_to_faces(faces)
    vertex_to_faces = _build_vertex_to_faces(len(vertices), faces)

    # Phase 1: propagate from face interior samples along face normals.
    for face_id, face in enumerate(faces):
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        normal = face_normals[face_id]
        if np.linalg.norm(normal) < EPS:
            continue

        for sample_point in sample_triangle_face(v0, v1, v2, sample_spacing):
            _propagate_udf_from_sample(udf, sample_point, [normal], step_size, truncation, size)

    # Phase 2: propagate from edge samples with multi-directional coverage.
    for edge, face_ids in edge_to_faces.items():
        directions = _edge_directions(
            edge, face_ids, vertices, face_normals, truncation, voxel_size, tuning_params
        )
        if not directions:
            continue

        v0, v1 = vertices[edge[0]], vertices[edge[1]]
        for sample_point in sample_edge(v0, v1, sample_spacing):
            _propagate_udf_from_sample(udf, sample_point, directions, step_size, truncation, size)

    # Phase 3: propagate from vertex samples.
    for vertex_id, face_ids in enumerate(vertex_to_faces):
        directions = _vertex_directions(
            face_ids, face_normals, truncation, voxel_size, tuning_params
        )
        if not directions:
            continue
        _propagate_udf_from_sample(udf, vertices[vertex_id], directions, step_size, truncation, size)

    if not signed_distance:
        return udf

    sign_mask = mesh_sign_mask(vertices, faces, size=size, backend=backend)
    return udf * sign_mask
