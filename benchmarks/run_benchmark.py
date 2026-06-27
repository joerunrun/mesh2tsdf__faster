"""Single-resolution benchmark: compare mesh2tsdf against exact GT."""

import argparse
from pathlib import Path

import numpy as np
import trimesh

from mesh2tsdf.compute import normalize_mesh_to_unit_box
from mesh2tsdf._benchmark import benchmark_tsdf_methods, format_benchmark_report


def main():
    parser = argparse.ArgumentParser(description="Benchmark mesh2tsdf accuracy and speed.")
    parser.add_argument("mesh_path", help="Path to input mesh file (OBJ, GLB, etc.)")
    parser.add_argument("--size", type=int, default=32, help="Grid resolution")
    parser.add_argument("--truncation", type=float, default=None, help="Clamp distance (default: 4/size)")
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpp", "python"])
    parser.add_argument("--gt-backend", default="auto", choices=["auto", "cuda", "python"])
    parser.add_argument("--no-mesh2sdf", action="store_true", help="Skip mesh2sdf baseline")
    parser.add_argument("--mesh-scale", type=float, default=0.8)

    parser.add_argument("--direction-budget-small", type=int, default=1)
    parser.add_argument("--direction-budget-medium", type=int, default=3)
    parser.add_argument("--direction-budget-large", type=int, default=5)
    parser.add_argument("--edge-interp-count", type=int, default=0)
    parser.add_argument("--vertex-pair-interp-count", type=int, default=0)

    args = parser.parse_args()

    mesh = trimesh.load(args.mesh_path, force="mesh")
    vertices, _, _ = normalize_mesh_to_unit_box(mesh.vertices, mesh_scale=args.mesh_scale)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    truncation = args.truncation if args.truncation else 4.0 / args.size

    report = benchmark_tsdf_methods(
        vertices, faces, truncation, args.size,
        include_mesh2sdf=not args.no_mesh2sdf,
        backend=args.backend,
        gt_backend=args.gt_backend,
        direction_budget_small=args.direction_budget_small,
        direction_budget_medium=args.direction_budget_medium,
        direction_budget_large=args.direction_budget_large,
        edge_interp_count=args.edge_interp_count,
        vertex_pair_interp_count=args.vertex_pair_interp_count,
    )

    print(format_benchmark_report(report))


if __name__ == "__main__":
    main()
