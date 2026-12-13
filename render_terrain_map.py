"""Render a provisional colored terrain map from an existing heightmap."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from render.hillshade import calculate_multidirectional_hillshade
from render.map_renderer import (
    HAND_DRAWN_PALETTES,
    RELIEF_PALETTES,
    HandDrawnStyleConfig,
    ReliefStyleConfig,
    save_faceted_terrain_map,
    save_hand_drawn_terrain_map,
    save_shaded_terrain_map,
    save_soft_relief_terrain_map,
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
        help="normalized minor contour interval (default: 0.1, faceted/soft-relief 0.08)",
    )
    parser.add_argument(
        "--major-interval",
        type=float,
        help="normalized major contour interval (default: 0.2, faceted/soft-relief 0.24)",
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
    shading_group.add_argument(
        "--with-soft-relief",
        action="store_true",
        help="render Swiss / modern architectural soft-relief base map with smooth contours",
    )
    shading_group.add_argument(
        "--with-hand-drawn",
        action="store_true",
        help="render bold hand-drawn gouache & gritty-ink contour map",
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
    parser.add_argument(
        "--palette",
        choices=tuple(RELIEF_PALETTES) + tuple(HAND_DRAWN_PALETTES),
        help="theme palette (soft-relief default: swiss_sage; hand-drawn default: ink_gouache)",
    )
    parser.add_argument(
        "--azimuth",
        type=float,
        default=315.0,
        help="primary light azimuth in degrees for soft-relief/hand-drawn mode (default: 315)",
    )
    parser.add_argument(
        "--altitude",
        type=float,
        help="light altitude angle in degrees (soft-relief default: 42; hand-drawn default: 38)",
    )
    parser.add_argument(
        "--relief-exaggeration",
        type=float,
        help="resolution-independent relief depth (soft-relief default: 0.22; hand-drawn default: 0.28)",
    )
    parser.add_argument(
        "--macro-blend",
        type=float,
        default=0.58,
        help="macro landform shading mix from 0 to 1 (default: 0.58)",
    )
    parser.add_argument(
        "--shadow-strength",
        type=float,
        help="shadow tinting strength from 0 to 1 (soft-relief default: 0.36; hand-drawn default: 0.44)",
    )
    parser.add_argument(
        "--highlight-strength",
        type=float,
        default=0.18,
        help="warm sunlit highlight strength from 0 to 1 (default: 0.18)",
    )
    parser.add_argument(
        "--ambient-strength",
        type=float,
        default=0.09,
        help="broad ridge/valley ambient relief strength from 0 to 1 (default: 0.09)",
    )
    parser.add_argument(
        "--contour-alpha",
        type=float,
        default=0.72,
        help="contour line opacity from 0 to 1 in soft-relief mode (default: 0.72)",
    )
    parser.add_argument(
        "--contour-smoothing",
        type=float,
        default=0.012,
        help="contour smoothing scale fraction in soft-relief mode (default: 0.012)",
    )
    parser.add_argument(
        "--min-contour-length",
        type=float,
        default=0.028,
        help="minimum contour length fraction in soft-relief mode (default: 0.028)",
    )
    parser.add_argument(
        "--hatch-strength",
        type=float,
        default=0.34,
        help="diagonal pen hatching strength on steep shaded slopes in hand-drawn mode (default: 0.34)",
    )
    parser.add_argument(
        "--paper-grain",
        type=float,
        default=0.045,
        help="archival paper grain intensity in hand-drawn mode (default: 0.045)",
    )
    parser.add_argument(
        "--ink-roughness",
        type=float,
        default=0.70,
        help="hand-inked contour nib wobble in pixels in hand-drawn mode (default: 0.70)",
    )
    parser.add_argument(
        "--style-seed",
        type=int,
        default=0,
        help="deterministic seed for paper grain and ink wobble in hand-drawn mode (default: 0)",
    )
    parser.add_argument(
        "--sea-level",
        type=float,
        default=0.0,
        help="water surface elevation from 0 (off) to below 1 (default: 0.0)",
    )
    parser.add_argument(
        "--river-density",
        type=float,
        default=0.0,
        help="natural downhill river network density from 0 (off) to 1 (default: 0.0)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.with_hand_drawn:
        palette = args.palette or "ink_gouache"
        default_name = f"terrain_map_hand_drawn_{palette}.png"
    elif args.with_soft_relief:
        palette = args.palette or "swiss_sage"
        default_name = f"terrain_map_soft_{palette}.png"
    elif args.with_faceted_shadows:
        palette = args.palette
        default_name = "terrain_map_faceted.png"
    elif args.with_hillshade:
        palette = args.palette
        default_name = "terrain_map.png"
    else:
        palette = args.palette
        default_name = "terrain_color.png"
    output_path = args.output or args.heightmap.with_name(default_name)
    uses_design_contours = (
        args.with_faceted_shadows or args.with_soft_relief or args.with_hand_drawn
    )
    interval = args.interval if args.interval is not None else (
        0.08 if uses_design_contours else 0.1
    )
    major_interval = args.major_interval if args.major_interval is not None else (
        0.24 if uses_design_contours else 0.2
    )
    shade_strength = args.shade_strength if args.shade_strength is not None else (
        0.28 if args.with_faceted_shadows else 0.25
    )

    try:
        heightmap = np.load(args.heightmap, allow_pickle=False)
        if not isinstance(heightmap, np.ndarray):
            raise ValueError("heightmap file must contain one NumPy array")
        if args.with_hand_drawn:
            hand_drawn_config = HandDrawnStyleConfig(
                palette=palette,
                azimuth=args.azimuth,
                altitude=args.altitude if args.altitude is not None else 38.0,
                relief_exaggeration=(
                    args.relief_exaggeration
                    if args.relief_exaggeration is not None
                    else 0.28
                ),
                shadow_strength=(
                    args.shadow_strength if args.shadow_strength is not None else 0.44
                ),
                hatch_strength=args.hatch_strength,
                paper_grain=args.paper_grain,
                ink_roughness=args.ink_roughness,
                seed=args.style_seed,
                interval=interval,
                major_interval=major_interval,
                sea_level=args.sea_level,
                river_density=args.river_density,
            )
            saved_path = save_hand_drawn_terrain_map(
                heightmap,
                output_path,
                config=hand_drawn_config,
            )
        elif args.with_soft_relief:
            style_config = ReliefStyleConfig(
                palette=palette,
                azimuth=args.azimuth,
                altitude=args.altitude if args.altitude is not None else 42.0,
                relief_exaggeration=(
                    args.relief_exaggeration
                    if args.relief_exaggeration is not None
                    else 0.22
                ),
                macro_blend=args.macro_blend,
                ambient_strength=args.ambient_strength,
                shadow_strength=(
                    args.shadow_strength if args.shadow_strength is not None else 0.36
                ),
                highlight_strength=args.highlight_strength,
                interval=interval,
                major_interval=major_interval,
                contour_alpha=args.contour_alpha,
                contour_smoothing=args.contour_smoothing,
                min_contour_length=args.min_contour_length,
                sea_level=args.sea_level,
                river_density=args.river_density,
            )
            saved_path = save_soft_relief_terrain_map(
                heightmap,
                output_path,
                config=style_config,
            )
        elif args.with_faceted_shadows:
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
