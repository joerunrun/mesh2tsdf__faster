import math

import numpy as np


WORLD_MIN = -1.0
WORLD_MAX = 1.0
WORLD_EXTENT = WORLD_MAX - WORLD_MIN
EPS = 1e-8


def voxel_size_from_resolution(size: int) -> float:
    if size <= 0:
        raise ValueError("size must be positive")
    return WORLD_EXTENT / float(size)


def validate_mesh(vertices: np.ndarray, faces: np.ndarray) -> None:
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if np.any(vertices < WORLD_MIN - EPS) or np.any(vertices > WORLD_MAX + EPS):
        raise ValueError("vertices must already be normalized into [-1, 1]")


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < EPS:
        return np.zeros(3, dtype=np.float64)
    return vector / norm


def triangle_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    return normalize(np.cross(v1 - v0, v2 - v0))


def edge_tangent(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    return normalize(v1 - v0)


def world_to_grid_index(point: np.ndarray, size: int) -> tuple[int, int, int] | None:
    """Map a world-space point to the nearest voxel-center index.

    Uses round-half-away-from-zero to match C++/CUDA std::round behavior.
    """
    dx = voxel_size_from_resolution(size)
    grid_f = (point - (WORLD_MIN + 0.5 * dx)) / dx
    grid = np.where(
        grid_f >= 0.0,
        np.floor(grid_f + 0.5),
        np.ceil(grid_f - 0.5),
    ).astype(int)
    if np.any(grid < 0) or np.any(grid >= size):
        return None
    return int(grid[0]), int(grid[1]), int(grid[2])


def iter_ray_points(
    origin: np.ndarray,
    direction: np.ndarray,
    step_size: float,
    max_distance: float,
):
    direction = normalize(direction)
    if np.linalg.norm(direction) < EPS:
        return

    num_steps = int(math.ceil(max_distance / step_size))
    for step in range(1, num_steps + 1):
        distance = min(step * step_size, max_distance)
        yield origin + distance * direction, distance


def sample_triangle_face(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    spacing: float,
) -> list[np.ndarray]:
    max_edge = max(
        np.linalg.norm(v1 - v0),
        np.linalg.norm(v2 - v1),
        np.linalg.norm(v0 - v2),
    )
    subdivisions = max(1, int(math.ceil(max_edge / max(spacing, EPS))))

    samples: list[np.ndarray] = []
    for i in range(1, subdivisions):
        for j in range(1, subdivisions - i):
            k = subdivisions - i - j
            bary = np.array([i, j, k], dtype=np.float64) / float(subdivisions)
            samples.append(bary[0] * v0 + bary[1] * v1 + bary[2] * v2)

    if not samples:
        samples.append((v0 + v1 + v2) / 3.0)
    return samples


def sample_edge(
    v0: np.ndarray,
    v1: np.ndarray,
    spacing: float,
) -> list[np.ndarray]:
    length = np.linalg.norm(v1 - v0)
    if length < EPS:
        return [v0.copy()]

    subdivisions = max(1, int(math.ceil(length / max(spacing, EPS))))
    samples: list[np.ndarray] = []
    for i in range(1, subdivisions):
        t = i / float(subdivisions)
        samples.append((1.0 - t) * v0 + t * v1)

    if not samples:
        samples.append((v0 + v1) / 2.0)
    return samples


def deduplicate_directions(
    directions: list[np.ndarray],
    cosine_threshold: float = 0.98,
) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for direction in directions:
        direction = normalize(direction)
        if np.linalg.norm(direction) < EPS:
            continue
        if all(abs(np.dot(direction, existing)) < cosine_threshold for existing in unique):
            unique.append(direction)
    return unique
