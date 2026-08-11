"""Render a provisional colored terrain map from an existing heightmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from render.map_renderer import save_terrain_map


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render terrain colors and contour lines without regenerating terrain."
    )
    parser.add_argument("heightmap", type=Path, help="path to an existing .npy file")
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: terrain_color.png beside the heightmap)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.1,
        help="normalized minor contour interval (default: 0.1)",
    )
    parser.add_argument(
        "--major-interval",
        type=float,
        default=0.2,
        help="normalized major contour interval (default: 0.2)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = args.output or args.heightmap.with_name("terrain_color.png")

    try:
        heightmap = np.load(args.heightmap, allow_pickle=False)
        if not isinstance(heightmap, np.ndarray):
            raise ValueError("heightmap file must contain one NumPy array")
        saved_path = save_terrain_map(
            heightmap,
            output_path,
            interval=args.interval,
            major_interval=args.major_interval,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved terrain map: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
