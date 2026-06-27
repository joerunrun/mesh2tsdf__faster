import numpy as np

from . import _tsdf as tsdf_core


def normalize_mesh_to_unit_box(
    vertices: np.ndarray, mesh_scale: float = 0.8
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize mesh vertices into the fixed [-1, 1]^3 world box.

    Args:
        vertices: (N, 3) array of vertex positions.
        mesh_scale: fraction of the box to occupy (0.8 = 80%).

    Returns:
        Tuple of (normalized_vertices, center, scale).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    bbmin = vertices.min(0)
    bbmax = vertices.max(0)
    center = 0.5 * (bbmin + bbmax)
    scale = 2.0 * mesh_scale / float((bbmax - bbmin).max())
    return (vertices - center) * scale, center, scale


def compute(
    vertices: np.ndarray,
    faces: np.ndarray,
    clamp_distance: float,
    size: int = 128,
    fix: bool = False,
    level: int = 2,
    return_mesh: bool = False,
    signed_distance: bool = True,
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
):
    """Compute a TSDF/UDF volume from a triangle mesh in [-1, 1]^3.

    Args:
        vertices: (N, 3) float64, must be normalized into [-1, 1]^3.
        faces: (M, 3) int32 triangle indices.
        clamp_distance: truncation distance in world-space units.
        size: output grid resolution (size^3 voxels).
        fix: if True, extract a cleaner shell via marching cubes and recompute.
        level: marching cubes threshold multiplier when fix=True.
        return_mesh: if True, also return the mesh used for final computation.
        signed_distance: if True, compute SDF; otherwise UDF.
        backend: 'auto', 'cuda', 'cpp', or 'python'.

    Returns:
        (size, size, size) float32 array, or (array, trimesh.Trimesh) if return_mesh=True.
    """
    tuning_kwargs = dict(
        sample_spacing_factor=sample_spacing_factor,
        step_size_factor=step_size_factor,
        direction_ratio_small=direction_ratio_small,
        direction_ratio_medium=direction_ratio_medium,
        direction_budget_small=direction_budget_small,
        direction_budget_medium=direction_budget_medium,
        direction_budget_large=direction_budget_large,
        edge_interp_count=edge_interp_count,
        vertex_pair_interp_count=vertex_pair_interp_count,
    )

    udf = tsdf_core.mesh2tsdf(
        vertices, faces, clamp_distance, size,
        signed_distance=False, backend=backend, **tuning_kwargs,
    )

    if not fix:
        field = (
            udf * tsdf_core.mesh_sign_mask(vertices, faces, size=size, backend=backend)
            if signed_distance
            else udf
        )
        import trimesh
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        return (field, mesh) if return_mesh else field

    import skimage.measure
    import trimesh

    level_value = level * (2.0 / size)
    unsigned_field = np.abs(udf)
    mc_vertices, mc_faces, _, _ = skimage.measure.marching_cubes(unsigned_field, level_value)

    mesh = trimesh.Trimesh(mc_vertices, mc_faces, process=False)
    components = mesh.split(only_watertight=False)
    bbox_sizes = []
    for component in components:
        bbmin = component.vertices.min(0)
        bbmax = component.vertices.max(0)
        bbox_sizes.append((bbmax - bbmin).max())

    mesh = components[int(np.argmax(bbox_sizes))]
    mesh.vertices = mesh.vertices * (2.0 / size) - 1.0

    udf = tsdf_core.mesh2tsdf(
        mesh.vertices, mesh.faces, clamp_distance, size,
        signed_distance=False, backend=backend, **tuning_kwargs,
    )

    field = (
        udf * tsdf_core.mesh_sign_mask(mesh.vertices, mesh.faces, size=size, backend=backend)
        if signed_distance
        else udf
    )
    return (field, mesh) if return_mesh else field
