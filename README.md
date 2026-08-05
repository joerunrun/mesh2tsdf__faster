# mesh2tsdf

![poster](poster.png)
Fast TSDF (Truncated Signed Distance Field) computation from triangle meshes.  
**10-50x faster** than [mesh2sdf](https://github.com/wang-ps/mesh2sdf) with comparable accuracy.

## Features

- **Three backends**: CUDA (fastest), C++ (fast), pure Python (reference)
- **Non-watertight mesh support**: works with open surfaces via marching-cubes shell repair
- **Narrow-band TSDF**: only computes distances within a configurable truncation radius
- **Cross-platform**: Linux, macOS, Windows

## How It Works

Unlike mesh2sdf which uses fast-sweeping on the full grid, mesh2tsdf uses a **surface-centric propagation** approach:

1. **Face sampling**: sample points on each triangle face, propagate distance along face normals
2. **Edge sampling**: sample along mesh edges with multi-directional propagation to cover dihedral regions
3. **Vertex sampling**: propagate from vertices to fill sharp corner regions
4. **Sign mask** (optional): ray-parity test along the x-axis determines inside/outside

This approach is inherently narrow-band: only voxels within the truncation distance are visited, making it much faster for large grids with small truncation radii.

## Installation

`mesh2tsdf` is not currently published on PyPI. Therefore, this command does
not work:

```bash
pip install mesh2tsdf
```

Install it from a local source checkout instead. The C++ extension requires a
C++17 compiler (Visual Studio Build Tools with "Desktop development with C++"
on Windows):

```bash
git clone <mesh2tsdf-repository-url>
cd mesh2tsdf
python -m pip install --upgrade pip
python -m pip install -e ".[full]"
```

Using `python -m pip` is recommended because it installs into the same Python
environment that runs the examples.

If you only want to try the examples from this checkout, the compiled extension
is not required. Install the example dependencies and the code will fall back
to the pure-Python backend:

```bash
python -m pip install numpy trimesh scikit-image matplotlib
```

## Running the Examples

Run all commands below from the repository root (the directory containing
`pyproject.toml`).

### 1. Compute a TSDF and reconstruct a mesh

```bash
python examples/basic_usage.py
```

The example runs at `512^3` resolution, reads
`examples/data/plane.obj`, and writes:

```text
examples/data/plane.tsdf.512.npy
examples/data/plane.reconstructed.512.obj
```

`plane.obj` is non-watertight, so the example first computes its unsigned
distance, adds a 1.5-voxel shell thickness, and then extracts the zero level set
as a watertight mesh. A compiled C++ or CUDA backend is strongly recommended at
512 resolution. The TSDF array alone occupies approximately 512 MiB.

### Measured C++ backend timings

Measured on the bundled `examples/data/plane.obj` with `backend="cpp"`, one
unsigned-distance computation and one signed-distance computation per
resolution, and a truncation distance of 4 voxels. The timing excludes mesh
loading, marching cubes, visualization, and file I/O. Because `plane.obj` is
non-watertight, the signed runs are timing measurements only.

| Resolution | Truncation `t` | UDF time | TSDF time | Result |
|---:|---:|---:|---:|---|
| 64 | 0.125000 | 0.016 s | 0.039 s | completed |
| 128 | 0.062500 | 0.045 s | 0.156 s | completed |
| 256 | 0.031250 | 0.543 s | 1.598 s | completed |
| 512 | 0.015625 | 3.339 s | 13.051 s | completed |
| 1024 | 0.007812 | 38.903 s | 107.559 s | completed |
| 2048 | 0.003906 | N/A | N/A | both runs exited with code 1 after reporting a 32.0 GiB output array; no Python exception was printed |

For a quick pure-Python test at lower resolution:

```bash
python examples/basic_usage.py --size 64 --backend python
```

### 2. Visualize the saved SDF

```bash
python examples/visualize_sdf.py examples/data/plane.tsdf.512.npy
```

This writes three slice images next to the `.npy` file:

```text
examples/data/sdf_slice_xy_512.png
examples/data/sdf_slice_xz_512.png
examples/data/sdf_slice_yz_512.png
```

To choose another output directory:

```bash
python examples/visualize_sdf.py examples/data/plane.sdf.npy --output-dir outputs
```

### Windows PowerShell with a virtual environment

Activation is optional. These commands use the virtual environment's Python
directly and also work when PowerShell blocks `Activate.ps1`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[full]"
.\.venv\Scripts\python.exe examples\basic_usage.py
.\.venv\Scripts\python.exe examples\visualize_sdf.py examples\data\plane.tsdf.512.npy
```

If editable installation fails while compiling `mesh2tsdf.core`, install a
C++17 compiler as described above. For a quick functional check without the
compiled backend, use the pure-Python example setup:

```powershell
.\.venv\Scripts\python.exe -m pip install numpy trimesh scikit-image matplotlib
.\.venv\Scripts\python.exe examples\basic_usage.py --size 64 --backend python
```

## Quick Start (Python API)

```python
import numpy as np
import trimesh
import mesh2tsdf

# Load and normalize mesh into [-1, 1]^3
mesh = trimesh.load("model.obj", force="mesh")
vertices, center, scale = mesh2tsdf.normalize_mesh_to_unit_box(mesh.vertices)
faces = np.asarray(mesh.faces, dtype=np.int32)

# Compute SDF at 256^3 resolution
sdf = mesh2tsdf.compute(
    vertices, faces,
    clamp_distance=0.02,
    size=256,
    signed_distance=True,
)
# sdf.shape = (256, 256, 256), dtype = float32
```

## API Reference

### `mesh2tsdf.compute(vertices, faces, clamp_distance, size=128, ...)`

High-level API. Handles normalization checks, optional mesh repair, and sign computation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vertices` | ndarray (N,3) | required | Vertices in [-1, 1]^3 |
| `faces` | ndarray (M,3) | required | Triangle indices (int32) |
| `clamp_distance` | float | required | Truncation distance |
| `size` | int | 128 | Grid resolution |
| `fix` | bool | False | Repair mesh via marching-cubes extraction |
| `signed_distance` | bool | True | Compute SDF (True) or UDF (False) |
| `backend` | str | "auto" | "auto", "cuda", "cpp", or "python" |

Returns: `ndarray` of shape `(size, size, size)`, dtype `float32`.

### `mesh2tsdf.normalize_mesh_to_unit_box(vertices, mesh_scale=0.8)`

Normalize vertices into [-1, 1]^3. Returns `(normalized_vertices, center, scale)`.

### `mesh2tsdf.mesh2tsdf(vertices, faces, truncation, size=128, ...)`

Low-level UDF/SDF computation with full tuning parameter control.

### `mesh2tsdf.mesh_sign_mask(vertices, faces, size=128, backend="auto")`

Compute only the sign mask (+1 outside, -1 inside).

## Tuning Parameters

For advanced users, both `compute()` and `mesh2tsdf()` accept tuning parameters:

- `direction_budget_small/medium/large` (default: 1/3/5): number of propagation directions based on truncation/voxel ratio
- `edge_interp_count` (default: 0): interpolated directions between adjacent face normals at edges
- `vertex_pair_interp_count` (default: 0): averaged normal-pair directions at vertices

Increasing these improves accuracy at thin edges and sharp corners, at the cost of speed.

## Environment Variables

- `MESH2TSDF_CUDA_REPORT=1`: print detailed CUDA timing report
- `MESH2TSDF_CUDA_FAST_MODE=1`: use structured fast mode (GPU-generated directions)
- `MESH2TSDF_CUDA_SKIP_EDGE_VERTEX=1`: skip edge/vertex passes for maximum speed

## License

MIT
