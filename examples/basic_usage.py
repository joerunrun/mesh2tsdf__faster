"""Build a 512^3 TSDF and extract a watertight mesh."""

import argparse
from pathlib import Path
import sys
import time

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
    parser.add_argument(
        "--pipeline",
        choices=("repair", "shell"),
        default="repair",
        help=(
            "'repair' runs UDF -> shell mesh -> signed TSDF -> final mesh; "
            "'shell' runs one UDF pass and extracts the thickened shell directly"
        ),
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


def elapsed_seconds(start: float) -> float:
    return time.perf_counter() - start


def format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


def extract_mesh_from_tsdf(tsdf: np.ndarray, level: float, voxel_size: float, center, scale):
    from skimage.measure import marching_cubes

    mc_vertices, mc_faces, _, _ = marching_cubes(tsdf, level=level)

    # Array index 0 stores the voxel centered at -1 + 0.5 * voxel_size.
    normalized_vertices = -1.0 + (mc_vertices + 0.5) * voxel_size
    original_vertices = normalized_vertices / scale + center
    return trimesh.Trimesh(
        vertices=original_vertices,
        faces=mc_faces,
        process=True,
    )


def mesh_to_normalized_arrays(mesh: trimesh.Trimesh, center, scale):
    vertices = (np.asarray(mesh.vertices, dtype=np.float64) - center) * scale
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return vertices, faces


def main():
    total_start = time.perf_counter()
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
    timings: list[tuple[str, float]] = []

    # The bundled airplane has open surfaces and 20 disconnected components, so
    # ray-parity cannot define a reliable inside/outside sign. Compute its UDF,
    # then thicken the surface into a closed shell. For the solid
    # {x | distance(x, surface) <= shell_radius}, the signed field is
    # distance(x, surface) - shell_radius.
    udf_limit = shell_radius + tsdf_truncation

    print(
        f"Computing {size}^3 source UDF with backend={backend!r}; "
        f"this array uses about {size**3 * 4 / 2**30:.2f} GiB."
    )
    step_start = time.perf_counter()
    source_udf = mesh2tsdf.compute(
        vertices, faces,
        clamp_distance=udf_limit,
        size=size,
        signed_distance=False,
        backend=backend,
    )
    timings.append(("source UDF", elapsed_seconds(step_start)))

    shell_tsdf = source_udf - shell_radius
    np.clip(shell_tsdf, -tsdf_truncation, tsdf_truncation, out=shell_tsdf)

    print(f"Input mesh: {mesh_path.name} ({len(vertices)} vertices, {len(faces)} faces)")
    print(f"Grid size: {size}^3 = {size**3} voxels")
    print(f"Voxel size: {voxel_size:.6f}")
    print(f"Shell radius: {shell_radius:.6f} ({args.shell_radius_voxels:g} voxels)")
    print(f"TSDF truncation: {tsdf_truncation:.6f} ({args.truncation_voxels:g} voxels)")
    print(f"Pipeline: {args.pipeline}")
    print(f"Shell TSDF range: [{shell_tsdf.min():.6f}, {shell_tsdf.max():.6f}]")
    print(f"Shell interior voxels (negative): {(shell_tsdf < 0).sum()}")

    output_dir = args.output_dir or mesh_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import skimage.measure  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Mesh extraction requires scikit-image. Install it with "
            "'python -m pip install scikit-image'."
        ) from exc

    step_start = time.perf_counter()
    shell_mesh = extract_mesh_from_tsdf(shell_tsdf, level=0.0, voxel_size=voxel_size, center=center, scale=scale)
    timings.append(("shell TSDF -> shell mesh", elapsed_seconds(step_start)))

    shell_mesh_path = output_dir / f"{mesh_path.stem}.shell.{size}.obj"
    shell_mesh.export(shell_mesh_path)
    print(
        f"Saved shell mesh: {shell_mesh_path} "
        f"({len(shell_mesh.vertices)} vertices, {len(shell_mesh.faces)} faces, "
        f"watertight={shell_mesh.is_watertight})"
    )

    if args.pipeline == "repair":
        repaired_vertices, repaired_faces = mesh_to_normalized_arrays(shell_mesh, center, scale)
        print(
            f"Computing final signed TSDF from shell mesh "
            f"({len(repaired_vertices)} vertices, {len(repaired_faces)} faces)."
        )
        step_start = time.perf_counter()
        final_tsdf = mesh2tsdf.compute(
            repaired_vertices, repaired_faces,
            clamp_distance=tsdf_truncation,
            size=size,
            signed_distance=True,
            backend=backend,
        )
        np.clip(final_tsdf, -tsdf_truncation, tsdf_truncation, out=final_tsdf)
        timings.append(("shell mesh -> signed TSDF", elapsed_seconds(step_start)))
    else:
        final_tsdf = shell_tsdf

    print(f"Final TSDF range: [{final_tsdf.min():.6f}, {final_tsdf.max():.6f}]")
    print(f"Final interior voxels (negative): {(final_tsdf < 0).sum()}")

    tsdf_path = output_dir / f"{mesh_path.stem}.tsdf.{size}.npy"
    step_start = time.perf_counter()
    np.save(tsdf_path, final_tsdf)
    timings.append(("save TSDF", elapsed_seconds(step_start)))
    print(f"Saved final TSDF: {tsdf_path}")

    step_start = time.perf_counter()
    output_mesh = extract_mesh_from_tsdf(final_tsdf, level=0.0, voxel_size=voxel_size, center=center, scale=scale)
    timings.append(("final TSDF -> final mesh", elapsed_seconds(step_start)))

    mesh_output_path = output_dir / f"{mesh_path.stem}.reconstructed.{size}.obj"
    step_start = time.perf_counter()
    output_mesh.export(mesh_output_path)
    timings.append(("save final mesh", elapsed_seconds(step_start)))
    print(
        f"Saved final mesh: {mesh_output_path} "
        f"({len(output_mesh.vertices)} vertices, {len(output_mesh.faces)} faces, "
        f"watertight={output_mesh.is_watertight})"
    )
    timings.append(("total", elapsed_seconds(total_start)))

    print("Timing:")
    for name, seconds in timings:
        print(f"  {name}: {format_seconds(seconds)}")


if __name__ == "__main__":
    main()
