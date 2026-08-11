"""Image outputs derived from terrain heightmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

from terrain.analysis import (
    analyze_triangle_surfaces,
    build_triangular_terrain_mesh,
    filter_small_triangle_components,
    smooth_triangle_selection,
)


TERRAIN_COLORS = (
    "#e8ede6",
    "#d8e1d2",
    "#c5d2bb",
    "#d8d1ad",
    "#c9ba96",
    "#b5a187",
    "#9d8979",
)

# 彩色地形图使用较浅的灰绿色等高线，让线条保留层级但不压过地形阴影。
MINOR_CONTOUR_COLOR = "#909a94"
MAJOR_CONTOUR_COLOR = "#626d67"


def _rasterize_triangle_brightness(
    positions: NDArray[np.float32],
    triangles: NDArray[np.int32],
    face_brightness: NDArray[np.float32],
    shape: tuple[int, int],
) -> NDArray[np.float32]:
    """Rasterize opaque per-face brightness once, without alpha edge overlap."""

    height, width = shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor="white",
        frameon=False,
    )
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    triangulation = Triangulation(
        positions[:, 0],
        positions[:, 1],
        triangles,
    )
    axes.tripcolor(
        triangulation,
        facecolors=face_brightness,
        shading="flat",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
        edgecolors="none",
        antialiased=False,
    )
    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    return np.asarray(rgba[..., 0], dtype=np.float32) / 255.0


def _validate_heightmap(heightmap: NDArray[np.float32]) -> None:
    """Validate the shared heightmap contract used by image renderers."""

    if heightmap.ndim != 2:
        raise ValueError("heightmap must be a two-dimensional array")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap must contain only finite values")


def save_heightmap_preview(
    heightmap: NDArray[np.float32],
    output_path: Path,
) -> Path:
    """Save a normalized heightmap as a borderless grayscale PNG."""

    _validate_heightmap(heightmap)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib_image.imsave(
        output_path,
        heightmap,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    return output_path


def save_contour_map(
    heightmap: NDArray[np.float32],
    output_path: Path,
    *,
    interval: float = 0.1,
) -> Path:
    """Render a normalized heightmap as borderless black contour lines."""

    _validate_heightmap(heightmap)
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be greater than 0 and less than 1")

    height, width = heightmap.shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor="white",
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    levels = np.arange(interval, 1.0, interval, dtype=np.float64)
    axes.contour(
        heightmap,
        levels=levels,
        colors="black",
        linewidths=0.6,
    )
    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        facecolor="white",
        bbox_inches=None,
        pad_inches=0,
    )
    return output_path


def save_terrain_map(
    heightmap: NDArray[np.float32],
    output_path: Path,
    *,
    interval: float = 0.1,
    major_interval: float = 0.2,
) -> Path:
    """Render provisional terrain colors with minor and major contour lines."""

    _validate_heightmap(heightmap)
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be greater than 0 and less than 1")
    if not interval < major_interval < 1.0:
        raise ValueError("major_interval must be greater than interval and less than 1")
    interval_ratio = major_interval / interval
    if not np.isclose(interval_ratio, round(interval_ratio)):
        raise ValueError("major_interval must be a multiple of interval")

    height, width = heightmap.shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))

    color_levels = np.array(
        (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0),
        dtype=np.float64,
    )
    axes.contourf(
        heightmap,
        levels=color_levels,
        colors=TERRAIN_COLORS,
        antialiased=False,
    )

    all_levels = np.arange(interval, 1.0, interval, dtype=np.float64)
    major_levels = np.arange(major_interval, 1.0, major_interval, dtype=np.float64)
    is_major = np.any(
        np.isclose(all_levels[:, None], major_levels[None, :]),
        axis=1,
    )
    minor_levels = all_levels[~is_major]
    if minor_levels.size:
        axes.contour(
            heightmap,
            levels=minor_levels,
            colors=MINOR_CONTOUR_COLOR,
            linewidths=0.45,
        )
    axes.contour(
        heightmap,
        levels=major_levels,
        colors=MAJOR_CONTOUR_COLOR,
        linewidths=0.85,
    )

    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        bbox_inches=None,
        pad_inches=0,
    )
    return output_path


def save_shaded_terrain_map(
    heightmap: NDArray[np.float32],
    hillshade: NDArray[np.float32],
    output_path: Path,
    *,
    shade_strength: float = 0.25,
    interval: float = 0.1,
    major_interval: float = 0.2,
) -> Path:
    """Blend terrain colors with hillshade, then draw contours above both."""

    _validate_heightmap(heightmap)
    _validate_heightmap(hillshade)
    if hillshade.shape != heightmap.shape:
        raise ValueError("hillshade must have the same shape as heightmap")
    if np.min(hillshade) < 0.0 or np.max(hillshade) > 1.0:
        raise ValueError("hillshade values must be between 0 and 1")
    if not 0.0 <= shade_strength <= 1.0:
        raise ValueError("shade_strength must be between 0 and 1")
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be greater than 0 and less than 1")
    if not interval < major_interval < 1.0:
        raise ValueError("major_interval must be greater than interval and less than 1")
    interval_ratio = major_interval / interval
    if not np.isclose(interval_ratio, round(interval_ratio)):
        raise ValueError("major_interval must be a multiple of interval")

    color_levels = np.array(
        (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0),
        dtype=np.float64,
    )
    palette = np.asarray([to_rgb(color) for color in TERRAIN_COLORS], dtype=np.float32)
    band_indices = np.digitize(heightmap, color_levels[1:-1])
    terrain_rgb = palette[band_indices]
    shade_factor = 1.0 - shade_strength * (1.0 - hillshade)
    shaded_rgb = np.clip(terrain_rgb * shade_factor[..., None], 0.0, 1.0)

    height, width = heightmap.shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.imshow(shaded_rgb, origin="upper", interpolation="nearest")

    all_levels = np.arange(interval, 1.0, interval, dtype=np.float64)
    major_levels = np.arange(major_interval, 1.0, major_interval, dtype=np.float64)
    is_major = np.any(
        np.isclose(all_levels[:, None], major_levels[None, :]),
        axis=1,
    )
    minor_levels = all_levels[~is_major]
    if minor_levels.size:
        axes.contour(
            heightmap,
            levels=minor_levels,
            colors=MINOR_CONTOUR_COLOR,
            linewidths=0.45,
        )
    axes.contour(
        heightmap,
        levels=major_levels,
        colors=MAJOR_CONTOUR_COLOR,
        linewidths=0.85,
    )
    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        bbox_inches=None,
        pad_inches=0,
    )
    return output_path


def save_faceted_terrain_map(
    heightmap: NDArray[np.float32],
    output_path: Path,
    *,
    mesh_columns: int = 160,
    mesh_rows: int = 120,
    mesh_jitter: float = 0.18,
    mesh_seed: int = 0,
    diagonal_mode: str = "alternating",
    slope_quantile: float = 0.45,
    relief_quantile: float = 0.45,
    darkness_threshold: float = 0.04,
    minimum_shadow_area: float = 0.00035,
    smoothing_iterations: int = 1,
    shade_strength: float = 0.28,
    interval: float = 0.08,
    major_interval: float = 0.24,
    primary_azimuth: float = 315.0,
    altitude: float = 45.0,
    vertical_exaggeration: float = 0.15,
    minimum_height: float | None = None,
    excluded_triangles: NDArray[np.bool_] | None = None,
) -> Path:
    """Render selective, low-complexity triangular shadows below contours."""

    _validate_heightmap(heightmap)
    if not 0.0 <= slope_quantile <= 1.0:
        raise ValueError("slope_quantile must be between 0 and 1")
    if not 0.0 <= relief_quantile <= 1.0:
        raise ValueError("relief_quantile must be between 0 and 1")
    if not 0.0 <= darkness_threshold <= 1.0:
        raise ValueError("darkness_threshold must be between 0 and 1")
    if not 0.0 <= minimum_shadow_area <= 1.0:
        raise ValueError("minimum_shadow_area must be between 0 and 1")
    if not 0.0 <= shade_strength <= 1.0:
        raise ValueError("shade_strength must be between 0 and 1")
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be greater than 0 and less than 1")
    if not interval < major_interval < 1.0:
        raise ValueError("major_interval must be greater than interval and less than 1")
    interval_ratio = major_interval / interval
    if not np.isclose(interval_ratio, round(interval_ratio)):
        raise ValueError("major_interval must be a multiple of interval")
    if not np.isfinite(primary_azimuth):
        raise ValueError("primary_azimuth must be finite")
    if not np.isfinite(altitude) or not 0.0 < altitude <= 90.0:
        raise ValueError("altitude must be greater than 0 and at most 90 degrees")
    if minimum_height is not None and not 0.0 <= minimum_height <= 1.0:
        raise ValueError("minimum_height must be between 0 and 1")

    mesh = build_triangular_terrain_mesh(
        heightmap,
        columns=mesh_columns,
        rows=mesh_rows,
        jitter=mesh_jitter,
        seed=mesh_seed,
        diagonal_mode=diagonal_mode,
    )
    metrics = analyze_triangle_surfaces(
        mesh,
        vertical_exaggeration=vertical_exaggeration,
    )

    azimuth_radians = np.deg2rad(primary_azimuth % 360.0)
    altitude_radians = np.deg2rad(altitude)
    horizontal_light = np.cos(altitude_radians)
    light = np.array(
        (
            np.sin(azimuth_radians) * horizontal_light,
            -np.cos(azimuth_radians) * horizontal_light,
            np.sin(altitude_radians),
        ),
        dtype=np.float32,
    )
    illumination = metrics.unit_normals @ light
    flat_illumination = float(np.sin(altitude_radians))
    slope_threshold = float(np.quantile(metrics.slope_degrees, slope_quantile))
    relief_threshold = float(np.quantile(metrics.height_range, relief_quantile))
    darkness = flat_illumination - illumination
    visible = (
        (metrics.slope_degrees >= slope_threshold)
        & (metrics.height_range >= relief_threshold)
        & (darkness >= darkness_threshold)
    )
    visible = smooth_triangle_selection(
        mesh,
        visible,
        iterations=smoothing_iterations,
    )
    if minimum_height is not None:
        visible &= metrics.mean_height >= minimum_height
    if excluded_triangles is not None:
        excluded = np.asarray(excluded_triangles, dtype=np.bool_)
        if excluded.shape != visible.shape:
            raise ValueError("excluded_triangles must match the mesh triangle count")
        visible &= ~excluded
    visible = filter_small_triangle_components(
        mesh,
        metrics,
        visible,
        minimum_area_fraction=minimum_shadow_area,
    )

    color_levels = np.array(
        (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0),
        dtype=np.float64,
    )
    palette = np.asarray([to_rgb(color) for color in TERRAIN_COLORS], dtype=np.float32)
    band_indices = np.digitize(heightmap, color_levels[1:-1])
    terrain_rgb = palette[band_indices]
    face_brightness = np.ones(mesh.triangles.shape[0], dtype=np.float32)
    if np.any(visible):
        visible_darkness = np.clip(darkness[visible], 0.0, 1.0)
        darkness_ceiling = float(np.quantile(visible_darkness, 0.95))
        darkness_span = max(
            darkness_ceiling - darkness_threshold,
            np.finfo(np.float32).eps,
        )
        normalized_darkness = np.clip(
            (visible_darkness - darkness_threshold) / darkness_span,
            0.0,
            1.0,
        )
        face_brightness[visible] = 1.0 - shade_strength * (
            0.08 + 0.17 * normalized_darkness
        )

    brightness = _rasterize_triangle_brightness(
        mesh.positions,
        mesh.triangles,
        face_brightness,
        heightmap.shape,
    )
    shaded_rgb = np.clip(terrain_rgb * brightness[..., None], 0.0, 1.0)

    height, width = heightmap.shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.imshow(shaded_rgb, origin="upper", interpolation="nearest", zorder=0)

    all_levels = np.arange(interval, 1.0, interval, dtype=np.float64)
    major_levels = np.arange(major_interval, 1.0, major_interval, dtype=np.float64)
    is_major = np.any(
        np.isclose(all_levels[:, None], major_levels[None, :]),
        axis=1,
    )
    minor_levels = all_levels[~is_major]
    if minor_levels.size:
        axes.contour(
            heightmap,
            levels=minor_levels,
            colors=MINOR_CONTOUR_COLOR,
            linewidths=0.4,
            zorder=2,
        )
    axes.contour(
        heightmap,
        levels=major_levels,
        colors=MAJOR_CONTOUR_COLOR,
        linewidths=0.8,
        zorder=3,
    )
    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        facecolor=TERRAIN_COLORS[0],
        bbox_inches=None,
        pad_inches=0,
    )
    return output_path
