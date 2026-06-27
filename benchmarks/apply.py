"""Batch-process meshes via JSON config: normalize, compute TSDF, save output."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

from mesh2tsdf.compute import compute, normalize_mesh_to_unit_box
from mesh2tsdf._cli import load_config, resolve_path, get_tuning_params


def run_from_config(config: dict, config_dir: Path) -> dict:
    """Execute a compute job from a config dictionary."""
    input_path = resolve_path(config_dir, config["input_path"])
    size = int(config.get("size", 128))
    clamp_distance = float(config.get("clamp_distance", 4.0 / size))
    backend = config.get("backend", "auto")
    fix = config.get("fix", False)
    level = config.get("level", 2)
    signed_distance = config.get("signed_distance", True)
    mesh_scale = float(config.get("mesh_scale", 0.8))

    tuning = get_tuning_params(config)

    mesh = trimesh.load(str(input_path), force="mesh")
    vertices, center, scale = normalize_mesh_to_unit_box(mesh.vertices, mesh_scale=mesh_scale)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    t0 = time.perf_counter()
    result = compute(
        vertices, faces, clamp_distance, size,
        fix=fix, level=level, return_mesh=True,
        signed_distance=signed_distance, backend=backend,
        **tuning,
    )
    elapsed = time.perf_counter() - t0

    field, final_mesh = result

    # Resolve output paths
    stem = input_path.stem
    output_dir = resolve_path(config_dir, config.get("output_dir", str(config_dir)))
    output_dir.mkdir(parents=True, exist_ok=True)

    field_path = output_dir / f"{stem}_sdf_size{size}.npy"
    np.save(field_path, field)

    mesh_path = None
    if config.get("output_mesh", False):
        mesh_path = output_dir / f"{stem}_mesh_size{size}.obj"
        final_mesh.export(str(mesh_path))

    return {
        "input": str(input_path),
        "size": size,
        "time_seconds": elapsed,
        "field_path": str(field_path),
        "mesh_path": str(mesh_path) if mesh_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Batch compute TSDF from config.")
    parser.add_argument("config", nargs="?", default=None, help="Path to JSON config file")
    args = parser.parse_args()

    if args.config is None:
        default_config = Path(__file__).parent / "apply_config.example.json"
        if default_config.exists():
            config_path = default_config
        else:
            print("Usage: python -m benchmarks.apply <config.json>", file=sys.stderr)
            sys.exit(1)
    else:
        config_path = Path(args.config)

    config = load_config(config_path)
    result = run_from_config(config, config_path.parent)
    print(f"Done in {result['time_seconds']:.2f}s -> {result['field_path']}")


if __name__ == "__main__":
    main()
