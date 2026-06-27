"""Build a 512^3 TSDF and extract a watertight mesh."""

import argparse
from pathlib import Path
import sys

import numpy as np
import trimesh

# Allow this example to run directly from a source checkout:
#   python examples/basic_usage.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mesh2tsdf


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a TSDF from the bundled non-watertight mesh."
    )
    parser.add_argument("--size", type=int, default=512, help="Grid resolution")
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "cpp", "python"),
        default="auto",
        help="Computation backend; 512 normally requires cpp or cuda",
    )
    parser.add_argument(
        "--shell-radius-voxels",
        type=float,
        default=1.5,
        help="Half-thickness added around the open input surface",
    )
    parser.add_argument(
        "--truncation-voxels",
        type=float,
        default=4.0,
        help="TSDF truncation distance measured in voxels",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: examples/data)",
    )
    return parser.parse_args()


def resolve_backend(requested: str, size: int) -> str:
    """Resolve auto without silently running a 512 grid in pure Python."""
    from mesh2tsdf import _tsdf

    if requested != "auto":
        resolved = requested
    elif _tsdf._core_cuda is not None:
        resolved = "cuda"
    elif _tsdf._core is not None:
        resolved = "cpp"
    else:
        resolved = "python"

    if resolved == "python" and size >= 256 and requested != "python":
        raise RuntimeError(
            f"No compiled mesh2tsdf backend is available for a {size}^3 grid. "
            "Install the package from source to build the C++ extension, or pass "
            "'--backend python' explicitly if you accept the much longer runtime."
        )
    return resolved


def main():
    args = parse_args()
    if args.size < 16:
        raise ValueError("--size must be at least 16")
    if args.shell_radius_voxels <= 0:
        raise ValueError("--shell-radius-voxels must be positive")
    if args.truncation_voxels <= 0:
        raise ValueError("--truncation-voxels must be positive")

    mesh_path = Path(__file__).parent / "data" / "plane.obj"
    mesh = trimesh.load(str(mesh_path), force="mesh")

    vertices, center, scale = mesh2tsdf.normalize_mesh_to_unit_box(mesh.vertices)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    size = args.size
    backend = resolve_backend(args.backend, size)
    voxel_size = 2.0 / size
    shell_radius = args.shell_radius_voxels * voxel_size
    tsdf_truncation = args.truncation_voxels * voxel_size

    # The bundled airplane has open surfaces and 20 disconnected components, so
    # ray-parity cannot define a reliable inside/outside sign. Compute its UDF,
    # then thicken the surface into a closed shell. For the solid
    # {x | distance(x, surface) <= shell_radius}, the signed field is
    # distance(x, surface) - shell_radius.
    udf_limit = shell_radius + tsdf_truncation

    print(
        f"Computing {size}^3 UDF with backend={backend!r}; "
        f"this array uses about {size**3 * 4 / 2**30:.2f} GiB."
    )
    tsdf = mesh2tsdf.compute(
        vertices, faces,
        clamp_distance=udf_limit,
        size=size,
        signed_distance=False,
        backend=backend,
    )
    tsdf -= shell_radius
    np.clip(tsdf, -tsdf_truncation, tsdf_truncation, out=tsdf)

    print(f"Input mesh: {mesh_path.name} ({len(vertices)} vertices, {len(faces)} faces)")
    print(f"Grid size: {size}^3 = {size**3} voxels")
    print(f"Voxel size: {voxel_size:.6f}")
    print(f"Shell radius: {shell_radius:.6f} ({args.shell_radius_voxels:g} voxels)")
    print(f"TSDF truncation: {tsdf_truncation:.6f} ({args.truncation_voxels:g} voxels)")
    print(f"TSDF range: [{tsdf.min():.6f}, {tsdf.max():.6f}]")
    print(f"Interior voxels (negative): {(tsdf < 0).sum()}")

    output_dir = args.output_dir or mesh_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    tsdf_path = output_dir / f"{mesh_path.stem}.tsdf.{size}.npy"
    np.save(tsdf_path, tsdf)
    print(f"Saved TSDF: {tsdf_path}")

    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError(
            "Mesh extraction requires scikit-image. Install it with "
            "'python -m pip install scikit-image'."
        ) from exc

    mc_vertices, mc_faces, _, _ = marching_cubes(tsdf, level=0.0)

    # Array index 0 stores the voxel centered at -1 + 0.5 * voxel_size.
    normalized_vertices = -1.0 + (mc_vertices + 0.5) * voxel_size
    original_vertices = normalized_vertices / scale + center
    output_mesh = trimesh.Trimesh(
        vertices=original_vertices,
        faces=mc_faces,
        process=True,
    )
    mesh_output_path = output_dir / f"{mesh_path.stem}.reconstructed.{size}.obj"
    output_mesh.export(mesh_output_path)
    print(
        f"Saved mesh: {mesh_output_path} "
        f"({len(output_mesh.vertices)} vertices, {len(output_mesh.faces)} faces, "
        f"watertight={output_mesh.is_watertight})"
    )


if __name__ == "__main__":
    main()
