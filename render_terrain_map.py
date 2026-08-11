"""Render a provisional colored terrain map from an existing heightmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from render.hillshade import calculate_multidirectional_hillshade
from render.map_renderer import (
    save_faceted_terrain_map,
    save_shaded_terrain_map,
    save_terrain_map,
)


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
        help="normalized minor contour interval (default: 0.1 or faceted 0.08)",
    )
    parser.add_argument(
        "--major-interval",
        type=float,
        help="normalized major contour interval (default: 0.2 or faceted 0.24)",
    )
    shading_group = parser.add_mutually_exclusive_group()
    shading_group.add_argument(
        "--with-hillshade",
        action="store_true",
        help="blend multidirectional hillshade below the contour lines",
    )
    shading_group.add_argument(
        "--with-faceted-shadows",
        action="store_true",
        help="draw selective coarse triangular shadows below the contour lines",
    )
    parser.add_argument(
        "--shade-strength",
        type=float,
        help="shadow strength from 0 to 1 (default: hillshade 0.25, faceted 0.28)",
    )
    parser.add_argument(
        "--mesh-columns",
        type=int,
        default=160,
        help="faceted-shadow mesh columns (default: 160)",
    )
    parser.add_argument(
        "--mesh-rows",
        type=int,
        default=120,
        help="faceted-shadow mesh rows (default: 120)",
    )
    parser.add_argument(
        "--mesh-jitter",
        type=float,
        default=0.18,
        help="reproducible vertex irregularity from 0 to less than 0.45 (default: 0.18)",
    )
    parser.add_argument(
        "--mesh-seed",
        type=int,
        default=0,
        help="seed controlling faceted mesh shape (default: 0)",
    )
    parser.add_argument(
        "--diagonal-mode",
        choices=("alternating", "forward", "backward"),
        default="alternating",
        help="triangle split direction inside grid cells (default: alternating)",
    )
    parser.add_argument(
        "--slope-quantile",
        type=float,
        default=0.45,
        help="omit slopes below this quantile in faceted mode (default: 0.45)",
    )
    parser.add_argument(
        "--relief-quantile",
        type=float,
        default=0.45,
        help="omit local height ranges below this quantile (default: 0.45)",
    )
    parser.add_argument(
        "--darkness-threshold",
        type=float,
        default=0.04,
        help="minimum backlight depth for one face (default: 0.04)",
    )
    parser.add_argument(
        "--minimum-shadow-area",
        type=float,
        default=0.00035,
        help="minimum connected shadow area as a map fraction (default: 0.00035)",
    )
    parser.add_argument(
        "--mask-smoothing",
        type=int,
        default=1,
        help="triangle-neighbor cleanup iterations (default: 1)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.with_faceted_shadows:
        default_name = "terrain_map_faceted.png"
    elif args.with_hillshade:
        default_name = "terrain_map.png"
    else:
        default_name = "terrain_color.png"
    output_path = args.output or args.heightmap.with_name(default_name)
    interval = args.interval if args.interval is not None else (
        0.08 if args.with_faceted_shadows else 0.1
    )
    major_interval = args.major_interval if args.major_interval is not None else (
        0.24 if args.with_faceted_shadows else 0.2
    )
    shade_strength = args.shade_strength if args.shade_strength is not None else (
        0.28 if args.with_faceted_shadows else 0.25
    )

    try:
        heightmap = np.load(args.heightmap, allow_pickle=False)
        if not isinstance(heightmap, np.ndarray):
            raise ValueError("heightmap file must contain one NumPy array")
        if args.with_faceted_shadows:
            saved_path = save_faceted_terrain_map(
                heightmap,
                output_path,
                mesh_columns=args.mesh_columns,
                mesh_rows=args.mesh_rows,
                mesh_jitter=args.mesh_jitter,
                mesh_seed=args.mesh_seed,
                diagonal_mode=args.diagonal_mode,
                slope_quantile=args.slope_quantile,
                relief_quantile=args.relief_quantile,
                darkness_threshold=args.darkness_threshold,
                minimum_shadow_area=args.minimum_shadow_area,
                smoothing_iterations=args.mask_smoothing,
                shade_strength=shade_strength,
                interval=interval,
                major_interval=major_interval,
            )
        elif args.with_hillshade:
            hillshade = calculate_multidirectional_hillshade(heightmap)
            saved_path = save_shaded_terrain_map(
                heightmap,
                hillshade,
                output_path,
                shade_strength=shade_strength,
                interval=interval,
                major_interval=major_interval,
            )
        else:
            saved_path = save_terrain_map(
                heightmap,
                output_path,
                interval=interval,
                major_interval=major_interval,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved terrain map: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
