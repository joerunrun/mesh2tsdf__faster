"""Visualize SDF slices and extract level-set meshes."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Visualize a saved SDF field.")
    parser.add_argument("input", help="Path to .npy SDF file")
    parser.add_argument("--output-dir", default=None, help="Output directory for plots")
    parser.add_argument("--levels", nargs="+", type=float, default=None)
    args = parser.parse_args()

    field = np.load(args.input)
    size = field.shape[0]
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.input).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Field shape: {field.shape}, range: [{field.min():.4f}, {field.max():.4f}]")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping slice plots.")
        return

    mid = size // 2
    slices = {"xy": field[:, :, mid], "xz": field[:, mid, :], "yz": field[mid, :, :]}
    fixed_axes = {"xy": "z", "xz": "y", "yz": "x"}
    color_limit = float(np.max(np.abs(field)))

    for name, array_2d in slices.items():
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(
            array_2d.T,
            origin="lower",
            cmap="RdBu",
            vmin=-color_limit,
            vmax=color_limit,
        )
        requested_levels = args.levels if args.levels is not None else [0.0]
        valid_levels = [
            level
            for level in requested_levels
            if float(array_2d.min()) < level < float(array_2d.max())
        ]
        if valid_levels:
            ax.contour(
                array_2d.T,
                levels=valid_levels,
                colors="k",
                linewidths=0.6,
            )
        ax.set_title(f"TSDF slice: {name} ({fixed_axes[name]}={mid})")
        fig.colorbar(im, ax=ax)
        save_path = output_dir / f"sdf_slice_{name}_{size}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
