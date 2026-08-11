"""Render hillshade from an existing NumPy heightmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from render.hillshade import calculate_hillshade, calculate_multidirectional_hillshade
from render.map_renderer import save_heightmap_preview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render single-source hillshade without regenerating terrain."
    )
    parser.add_argument("heightmap", type=Path, help="path to an existing .npy file")
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: hillshade.png beside the heightmap)",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=315.0,
        help="light direction clockwise from north (default: 315)",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        default=45.0,
        help="light angle above the horizon (default: 45)",
    )
    parser.add_argument(
        "--vertical-exaggeration",
        type=float,
        default=10.0,
        help="slope emphasis for normalized heights (default: 10)",
    )
    parser.add_argument(
        "--multidirectional",
        action="store_true",
        help="blend four light directions around the primary azimuth",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    default_name = (
        "hillshade_multidirectional.png" if args.multidirectional else "hillshade.png"
    )
    output_path = args.output or args.heightmap.with_name(default_name)

    try:
        heightmap = np.load(args.heightmap, allow_pickle=False)
        if not isinstance(heightmap, np.ndarray):
            raise ValueError("heightmap file must contain one NumPy array")
        if args.multidirectional:
            hillshade = calculate_multidirectional_hillshade(
                heightmap,
                primary_azimuth=args.azimuth,
                altitude=args.altitude,
                vertical_exaggeration=args.vertical_exaggeration,
            )
        else:
            hillshade = calculate_hillshade(
                heightmap,
                azimuth=args.azimuth,
                altitude=args.altitude,
                vertical_exaggeration=args.vertical_exaggeration,
            )
        saved_path = save_heightmap_preview(hillshade, output_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved hillshade: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
