"""Render contour lines from an existing NumPy heightmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from render.map_renderer import save_contour_map


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render contour lines without regenerating terrain."
    )
    parser.add_argument("heightmap", type=Path, help="path to an existing .npy file")
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: contours.png beside the heightmap)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="normalized contour interval (default: 0.1)",
    )
    return parser


def load_heightmap(heightmap_path: Path) -> NDArray[np.float32]:
    """Load one heightmap while refusing pickled Python objects."""

    heightmap = np.load(heightmap_path, allow_pickle=False)
    if not isinstance(heightmap, np.ndarray):
        raise ValueError("heightmap file must contain one NumPy array")
    return heightmap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = args.output or args.heightmap.with_name("contours.png")

    try:
        heightmap = load_heightmap(args.heightmap)
        saved_path = save_contour_map(
            heightmap,
            output_path,
            interval=args.interval,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved contours: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
