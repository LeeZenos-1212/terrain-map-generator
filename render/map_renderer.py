"""Image outputs derived from terrain heightmaps."""

from __future__ import annotations

import io
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

from render.hillshade import (
    calculate_normalized_hillshade,
    calculate_soft_relief,
    gaussian_blur_2d,
)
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


@dataclass(frozen=True, slots=True)
class ReliefPalette:
    """Continuous elevation ramp and warm/cool lighting colors for soft relief maps."""

    name: str
    stops: tuple[float, ...]
    colors: tuple[str, ...]
    highlight_color: str
    shadow_color: str
    minor_contour_color: str
    major_contour_color: str


RELIEF_PALETTES: dict[str, ReliefPalette] = {
    "swiss_sage": ReliefPalette(
        name="swiss_sage",
        stops=(0.0, 0.18, 0.36, 0.54, 0.72, 0.88, 1.0),
        colors=(
            "#e7ede7",
            "#d8e2d5",
            "#cfd8c6",
            "#ddd7be",
            "#d2c4a6",
            "#c0ae96",
            "#b09d8b",
        ),
        highlight_color="#fffcf2",
        shadow_color="#4c6173",
        minor_contour_color="#7e887f",
        major_contour_color="#5a655d",
    ),
    "arch_paper": ReliefPalette(
        name="arch_paper",
        stops=(0.0, 0.35, 0.70, 1.0),
        colors=(
            "#f5f3ee",
            "#efece5",
            "#e7e3da",
            "#ddd8cd",
        ),
        highlight_color="#ffffff",
        shadow_color="#636d78",
        minor_contour_color="#a9aba4",
        major_contour_color="#787c76",
    ),
    "mist_slate": ReliefPalette(
        name="mist_slate",
        stops=(0.0, 0.25, 0.55, 0.82, 1.0),
        colors=(
            "#edf2f4",
            "#dfe8ec",
            "#d0dce1",
            "#c2ced5",
            "#b5c2ca",
        ),
        highlight_color="#fcfdff",
        shadow_color="#43596d",
        minor_contour_color="#8998a2",
        major_contour_color="#5b6d79",
    ),
}


@dataclass(frozen=True, slots=True)
class ReliefStyleConfig:
    """Serializable parameters for Swiss / modern architectural soft-relief maps."""

    palette: str = "swiss_sage"
    azimuth: float = 315.0
    altitude: float = 42.0
    relief_exaggeration: float = 0.22
    macro_blend: float = 0.58
    macro_sigma_fraction: float = 0.022
    ambient_strength: float = 0.09
    shadow_strength: float = 0.36
    highlight_strength: float = 0.18
    interval: float = 0.08
    major_interval: float = 0.24
    minor_linewidth: float = 0.55
    major_linewidth: float = 1.05
    contour_alpha: float = 0.72
    contour_smoothing: float = 0.012
    min_contour_length: float = 0.028

    def __post_init__(self) -> None:
        if self.palette not in RELIEF_PALETTES:
            available = ", ".join(sorted(RELIEF_PALETTES))
            raise ValueError(f"palette must be one of: {available}")
        if not math.isfinite(self.azimuth):
            raise ValueError("azimuth must be finite")
        if not math.isfinite(self.altitude) or not 0.0 < self.altitude <= 90.0:
            raise ValueError("altitude must be greater than 0 and at most 90 degrees")
        if (
            not math.isfinite(self.relief_exaggeration)
            or self.relief_exaggeration <= 0.0
        ):
            raise ValueError("relief_exaggeration must be greater than 0")
        if not math.isfinite(self.macro_blend) or not 0.0 <= self.macro_blend <= 1.0:
            raise ValueError("macro_blend must be between 0 and 1")
        if (
            not math.isfinite(self.macro_sigma_fraction)
            or not 0.0 <= self.macro_sigma_fraction <= 0.25
        ):
            raise ValueError("macro_sigma_fraction must be between 0 and 0.25")
        if (
            not math.isfinite(self.ambient_strength)
            or not 0.0 <= self.ambient_strength <= 1.0
        ):
            raise ValueError("ambient_strength must be between 0 and 1")
        if (
            not math.isfinite(self.shadow_strength)
            or not 0.0 <= self.shadow_strength <= 1.0
        ):
            raise ValueError("shadow_strength must be between 0 and 1")
        if (
            not math.isfinite(self.highlight_strength)
            or not 0.0 <= self.highlight_strength <= 1.0
        ):
            raise ValueError("highlight_strength must be between 0 and 1")
        if not math.isfinite(self.interval) or not 0.0 < self.interval < 1.0:
            raise ValueError("interval must be greater than 0 and less than 1")
        if (
            not math.isfinite(self.major_interval)
            or not self.interval < self.major_interval < 1.0
        ):
            raise ValueError(
                "major_interval must be greater than interval and less than 1"
            )
        interval_ratio = self.major_interval / self.interval
        if not np.isclose(interval_ratio, round(interval_ratio)):
            raise ValueError("major_interval must be a multiple of interval")
        if not math.isfinite(self.minor_linewidth) or self.minor_linewidth <= 0.0:
            raise ValueError("minor_linewidth must be greater than 0")
        if not math.isfinite(self.major_linewidth) or self.major_linewidth <= 0.0:
            raise ValueError("major_linewidth must be greater than 0")
        if (
            not math.isfinite(self.contour_alpha)
            or not 0.0 <= self.contour_alpha <= 1.0
        ):
            raise ValueError("contour_alpha must be between 0 and 1")
        if (
            not math.isfinite(self.contour_smoothing)
            or not 0.0 <= self.contour_smoothing <= 0.1
        ):
            raise ValueError("contour_smoothing must be between 0 and 0.1")
        if (
            not math.isfinite(self.min_contour_length)
            or not 0.0 <= self.min_contour_length <= 0.5
        ):
            raise ValueError("min_contour_length must be between 0 and 0.5")

    def to_dict(self) -> dict[str, str | float]:
        """Return a JSON-serializable representation of this style configuration."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class HandDrawnPalette:
    """Bold gouache / printmaking elevation bands and ink tones."""

    name: str
    band_colors: tuple[str, ...]
    shadow_color: str
    highlight_color: str
    hatch_color: str
    minor_ink_color: str
    major_ink_color: str


HAND_DRAWN_PALETTES: dict[str, HandDrawnPalette] = {
    "ink_gouache": HandDrawnPalette(
        name="ink_gouache",
        band_colors=(
            "#efe6d3",
            "#c8d0ab",
            "#dfb878",
            "#c98259",
            "#945d49",
        ),
        shadow_color="#493b34",
        highlight_color="#fbf5e6",
        hatch_color="#2a221c",
        minor_ink_color="#463d34",
        major_ink_color="#211c17",
    ),
    "woodblock_indigo": HandDrawnPalette(
        name="woodblock_indigo",
        band_colors=(
            "#f2ebe0",
            "#cdd8cf",
            "#96aebc",
            "#d5a56d",
            "#a65e46",
        ),
        shadow_color="#314152",
        highlight_color="#fcf8ef",
        hatch_color="#1d252e",
        minor_ink_color="#3e4954",
        major_ink_color="#1a2129",
    ),
}


@dataclass(frozen=True, slots=True)
class HandDrawnStyleConfig:
    """Serializable parameters for bold hand-drawn ink & gouache maps."""

    palette: str = "ink_gouache"
    azimuth: float = 315.0
    altitude: float = 38.0
    relief_exaggeration: float = 0.28
    shadow_strength: float = 0.44
    hatch_strength: float = 0.34
    paper_grain: float = 0.045
    ink_roughness: float = 0.70
    seed: int = 0
    interval: float = 0.08
    major_interval: float = 0.24
    minor_linewidth: float = 0.80
    major_linewidth: float = 1.65

    def __post_init__(self) -> None:
        if self.palette not in HAND_DRAWN_PALETTES:
            available = ", ".join(sorted(HAND_DRAWN_PALETTES))
            raise ValueError(f"palette must be one of: {available}")
        if not math.isfinite(self.azimuth):
            raise ValueError("azimuth must be finite")
        if not math.isfinite(self.altitude) or not 0.0 < self.altitude <= 90.0:
            raise ValueError("altitude must be greater than 0 and at most 90 degrees")
        if (
            not math.isfinite(self.relief_exaggeration)
            or self.relief_exaggeration <= 0.0
        ):
            raise ValueError("relief_exaggeration must be greater than 0")
        if (
            not math.isfinite(self.shadow_strength)
            or not 0.0 <= self.shadow_strength <= 1.0
        ):
            raise ValueError("shadow_strength must be between 0 and 1")
        if (
            not math.isfinite(self.hatch_strength)
            or not 0.0 <= self.hatch_strength <= 1.0
        ):
            raise ValueError("hatch_strength must be between 0 and 1")
        if not math.isfinite(self.paper_grain) or not 0.0 <= self.paper_grain <= 0.25:
            raise ValueError("paper_grain must be between 0 and 0.25")
        if (
            not math.isfinite(self.ink_roughness)
            or not 0.0 <= self.ink_roughness <= 5.0
        ):
            raise ValueError("ink_roughness must be between 0 and 5")
        if not math.isfinite(self.interval) or not 0.0 < self.interval < 1.0:
            raise ValueError("interval must be greater than 0 and less than 1")
        if (
            not math.isfinite(self.major_interval)
            or not self.interval < self.major_interval < 1.0
        ):
            raise ValueError(
                "major_interval must be greater than interval and less than 1"
            )
        interval_ratio = self.major_interval / self.interval
        if not np.isclose(interval_ratio, round(interval_ratio)):
            raise ValueError("major_interval must be a multiple of interval")
        if not math.isfinite(self.minor_linewidth) or self.minor_linewidth <= 0.0:
            raise ValueError("minor_linewidth must be greater than 0")
        if not math.isfinite(self.major_linewidth) or self.major_linewidth <= 0.0:
            raise ValueError("major_linewidth must be greater than 0")

    def to_dict(self) -> dict[str, str | int | float]:
        """Return a JSON-serializable representation of this style configuration."""

        return asdict(self)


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


def _interpolate_continuous_palette(
    heightmap: NDArray[np.float32],
    palette: ReliefPalette,
) -> NDArray[np.float32]:
    """Map normalized elevations smoothly onto a continuous RGB ramp."""

    clipped = np.clip(np.asarray(heightmap, dtype=np.float64), 0.0, 1.0)
    stops = np.asarray(palette.stops, dtype=np.float64)
    stop_rgb = np.asarray([to_rgb(color) for color in palette.colors], dtype=np.float64)
    rgb = np.empty((*heightmap.shape, 3), dtype=np.float32)
    for channel in range(3):
        rgb[..., channel] = np.interp(clipped, stops, stop_rgb[:, channel]).astype(
            np.float32
        )
    return rgb


def compose_soft_relief_rgb(
    heightmap: NDArray[np.float32],
    config: ReliefStyleConfig | None = None,
) -> NDArray[np.float32]:
    """Compose a smooth, warm/cool shaded terrain base image in memory.

    Returns a ``float32`` RGB array with shape ``(height, width, 3)`` and
    values in ``[0.0, 1.0]`` without modifying the input ``heightmap``.
    """

    _validate_heightmap(heightmap)
    style = config if config is not None else ReliefStyleConfig()
    palette = RELIEF_PALETTES[style.palette]

    base_rgb = _interpolate_continuous_palette(heightmap, palette)
    relief_delta, ambient_offset = calculate_soft_relief(
        heightmap,
        primary_azimuth=style.azimuth,
        altitude=style.altitude,
        relief_exaggeration=style.relief_exaggeration,
        macro_blend=style.macro_blend,
        macro_sigma_fraction=style.macro_sigma_fraction,
        ambient_strength=style.ambient_strength,
    )

    signed_light = np.clip(
        np.asarray(relief_delta, dtype=np.float64)
        + np.asarray(ambient_offset, dtype=np.float64),
        -1.0,
        1.0,
    )
    shadow = np.clip(-signed_light, 0.0, 1.0)
    highlight = np.clip(signed_light, 0.0, 1.0)

    shadow_rgb = np.asarray(to_rgb(palette.shadow_color), dtype=np.float64)
    highlight_rgb = np.asarray(to_rgb(palette.highlight_color), dtype=np.float64)

    shadow_weight = np.clip((shadow**0.85) * style.shadow_strength, 0.0, 0.85)
    highlight_weight = np.clip(
        (highlight**0.90) * style.highlight_strength, 0.0, 0.65
    )

    base = np.asarray(base_rgb, dtype=np.float64)
    shaded_target = base * shadow_rgb[None, None, :]
    lit = base * (1.0 - shadow_weight[..., None]) + shaded_target * shadow_weight[..., None]
    lit = (
        lit * (1.0 - highlight_weight[..., None])
        + highlight_rgb[None, None, :] * highlight_weight[..., None]
    )
    return np.asarray(np.clip(lit, 0.0, 1.0), dtype=np.float32)


def _chaikin_smooth_polyline(
    points: NDArray[np.float64],
    *,
    passes: int = 2,
) -> NDArray[np.float64]:
    """Refine a polyline with Chaikin corner-cutting for fluid cartographic curves."""

    if passes <= 0 or points.shape[0] < 3:
        return points

    is_closed = bool(np.allclose(points[0], points[-1], atol=1e-4))
    current = points[:-1] if is_closed and points.shape[0] > 3 else points
    if current.shape[0] < 3:
        return points

    for _ in range(passes):
        if is_closed:
            next_points = np.roll(current, -1, axis=0)
            q_points = 0.75 * current + 0.25 * next_points
            r_points = 0.25 * current + 0.75 * next_points
            refined = np.empty((current.shape[0] * 2, 2), dtype=np.float64)
            refined[0::2] = q_points
            refined[1::2] = r_points
            current = refined
        else:
            start = current[:1]
            end = current[-1:]
            q_points = 0.75 * current[:-1] + 0.25 * current[1:]
            r_points = 0.25 * current[:-1] + 0.75 * current[1:]
            interior = np.empty(((current.shape[0] - 1) * 2, 2), dtype=np.float64)
            interior[0::2] = q_points
            interior[1::2] = r_points
            current = np.vstack((start, interior, end))

    if is_closed:
        return np.vstack((current, current[:1]))
    return current


def _roughen_polyline_for_ink(
    points: NDArray[np.float64],
    *,
    roughness: float,
    random: np.random.Generator,
) -> NDArray[np.float64]:
    """Apply smooth, deterministic hand-ink nib wobble along one polyline."""

    if roughness <= 0.0 or points.shape[0] < 4:
        return points

    is_closed = bool(np.allclose(points[0], points[-1], atol=1e-4))
    raw_offset = random.normal(0.0, roughness * 0.65, size=points.shape)
    # Average neighboring offsets so nib tremor flows organically rather than zig-zagging.
    smoothed_offset = (
        0.25 * np.roll(raw_offset, 1, axis=0)
        + 0.50 * raw_offset
        + 0.25 * np.roll(raw_offset, -1, axis=0)
    )
    if is_closed:
        smoothed_offset[-1] = smoothed_offset[0]
    else:
        smoothed_offset[0] = 0.0
        smoothed_offset[-1] = 0.0
    return points + smoothed_offset


def _extract_contour_segments(
    field: NDArray[np.float32],
    levels: NDArray[np.float64],
    *,
    min_length_pixels: float = 0.0,
    smooth_passes: int = 0,
    ink_roughness: float = 0.0,
    seed: int = 0,
) -> list[NDArray[np.float64]]:
    """Extract, filter, and optionally smooth or ink-roughen contour polylines."""

    if levels.size == 0:
        return []

    scratch_figure = Figure(figsize=(2, 2), dpi=100)
    FigureCanvasAgg(scratch_figure)
    scratch_axes = scratch_figure.add_axes((0.0, 0.0, 1.0, 1.0))
    contour_set = scratch_axes.contour(field, levels=levels)

    random = np.random.default_rng(seed) if ink_roughness > 0.0 else None
    segments: list[NDArray[np.float64]] = []
    for level_segments in contour_set.allsegs:
        for raw_segment in level_segments:
            segment = np.asarray(raw_segment, dtype=np.float64)
            if segment.shape[0] < 2:
                continue
            if min_length_pixels > 0.0:
                diffs = np.diff(segment, axis=0)
                arc_length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
                if arc_length < min_length_pixels:
                    continue
            if smooth_passes > 0:
                segment = _chaikin_smooth_polyline(segment, passes=smooth_passes)
            if random is not None and ink_roughness > 0.0:
                segment = _roughen_polyline_for_ink(
                    segment,
                    roughness=ink_roughness,
                    random=random,
                )
            segments.append(segment)
    return segments


def _build_soft_relief_figure(
    heightmap: NDArray[np.float32],
    style: ReliefStyleConfig,
) -> tuple[Figure, int, str]:
    palette = RELIEF_PALETTES[style.palette]
    shaded_rgb = compose_soft_relief_rgb(heightmap, style)

    height, width = heightmap.shape
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=palette.colors[0],
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.imshow(shaded_rgb, origin="upper", interpolation="bilinear", zorder=0)

    if style.contour_alpha > 0.0:
        max_extent = float(max(height, width))
        contour_sigma = max_extent * style.contour_smoothing
        contour_field = (
            gaussian_blur_2d(heightmap, contour_sigma)
            if contour_sigma >= 0.5
            else heightmap
        )
        min_length_pixels = max_extent * style.min_contour_length

        all_levels = np.arange(style.interval, 1.0, style.interval, dtype=np.float64)
        major_levels = np.arange(
            style.major_interval, 1.0, style.major_interval, dtype=np.float64
        )
        is_major = np.any(
            np.isclose(all_levels[:, None], major_levels[None, :]),
            axis=1,
        )
        minor_levels = all_levels[~is_major]
        smooth_passes = 2 if style.contour_smoothing > 0.0 else 0

        minor_segments = _extract_contour_segments(
            contour_field,
            minor_levels,
            min_length_pixels=min_length_pixels,
            smooth_passes=smooth_passes,
        )
        if minor_segments:
            axes.add_collection(
                LineCollection(
                    minor_segments,
                    colors=palette.minor_contour_color,
                    linewidths=style.minor_linewidth,
                    alpha=style.contour_alpha * 0.62,
                    capstyle="round",
                    joinstyle="round",
                    zorder=2,
                )
            )
        major_segments = _extract_contour_segments(
            contour_field,
            major_levels,
            min_length_pixels=min_length_pixels,
            smooth_passes=smooth_passes,
        )
        if major_segments:
            axes.add_collection(
                LineCollection(
                    major_segments,
                    colors=palette.major_contour_color,
                    linewidths=style.major_linewidth,
                    alpha=style.contour_alpha,
                    capstyle="round",
                    joinstyle="round",
                    zorder=3,
                )
            )

    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()
    return figure, dpi, palette.colors[0]


def render_soft_relief_png_bytes(
    heightmap: NDArray[np.float32],
    *,
    config: ReliefStyleConfig | None = None,
    fast_png: bool = False,
) -> bytes:
    """Render a soft-relief terrain base map directly to PNG bytes in memory."""

    _validate_heightmap(heightmap)
    style = config if config is not None else ReliefStyleConfig()
    figure, dpi, facecolor = _build_soft_relief_figure(heightmap, style)
    buffer = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if fast_png:
        save_kwargs["pil_kwargs"] = {"compress_level": 1}
    figure.savefig(
        buffer,
        format="png",
        dpi=dpi,
        facecolor=facecolor,
        bbox_inches=None,
        pad_inches=0,
        **save_kwargs,
    )
    return buffer.getvalue()


def save_soft_relief_terrain_map(
    heightmap: NDArray[np.float32],
    output_path: Path,
    *,
    config: ReliefStyleConfig | None = None,
) -> Path:
    """Render a Swiss / modern architectural soft-relief base map with smooth contours."""

    png_bytes = render_soft_relief_png_bytes(heightmap, config=config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png_bytes)
    return output_path


def _smoothstep(edge0: float, edge1: float, values: NDArray[np.float64]) -> NDArray[np.float64]:
    t = np.clip((values - edge0) / max(edge1 - edge0, np.finfo(np.float64).eps), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compose_hand_drawn_rgb(
    heightmap: NDArray[np.float32],
    config: HandDrawnStyleConfig | None = None,
) -> NDArray[np.float32]:
    """Compose a bold hand-drawn gouache, ink-wash, and hatched terrain base image.

    Color bands align directly with ``major_interval`` boundaries so bold inked
    major contours frame each gouache elevation zone cleanly.
    """

    _validate_heightmap(heightmap)
    style = config if config is not None else HandDrawnStyleConfig()
    palette = HAND_DRAWN_PALETTES[style.palette]

    height, width = heightmap.shape
    max_extent = float(max(height, width))
    major_levels = np.arange(
        style.major_interval, 1.0, style.major_interval, dtype=np.float64
    )
    band_count = major_levels.size + 1
    band_indices = np.digitize(heightmap, major_levels)

    raw_palette = np.asarray(
        [to_rgb(color) for color in palette.band_colors], dtype=np.float64
    )
    if band_count == raw_palette.shape[0]:
        band_palette = raw_palette
    else:
        source_positions = np.linspace(0.0, 1.0, raw_palette.shape[0])
        target_positions = np.linspace(0.0, 1.0, band_count)
        band_palette = np.column_stack(
            [
                np.interp(target_positions, source_positions, raw_palette[:, channel])
                for channel in range(3)
            ]
        )
    base_rgb = band_palette[np.clip(band_indices, 0, band_count - 1)]

    # Keep crisp relief character while damping 1-pixel fuzz.
    relief_sigma = max_extent * 0.0032
    relief_surface = (
        gaussian_blur_2d(heightmap, relief_sigma) if relief_sigma >= 0.5 else heightmap
    )
    shade = np.asarray(
        calculate_normalized_hillshade(
            relief_surface,
            azimuth=style.azimuth,
            altitude=style.altitude,
            relief_exaggeration=style.relief_exaggeration,
        ),
        dtype=np.float64,
    )
    flat_light = math.sin(math.radians(style.altitude))
    backlit = np.clip((flat_light - shade) / max(flat_light, 1e-6), 0.0, 1.0)
    sunlit = np.clip((shade - flat_light) / max(1.0 - flat_light, 1e-6), 0.0, 1.0)

    random = np.random.default_rng(style.seed)
    fine_tooth = random.uniform(-1.0, 1.0, size=(height, width)).astype(np.float32)
    fiber_sigma = max(1.0, max_extent * 0.0022)
    paper_fiber = np.asarray(gaussian_blur_2d(fine_tooth, fiber_sigma), dtype=np.float64)
    fiber_std = max(float(np.std(paper_fiber)), 1e-6)
    paper_fiber /= fiber_std * 2.5

    # Two-tier cel/ink-wash shadow steps perturbed slightly by paper tooth.
    textured_backlit = np.clip(backlit + 0.035 * paper_fiber, 0.0, 1.0)
    wash_tier_1 = _smoothstep(0.11, 0.17, textured_backlit)
    wash_tier_2 = _smoothstep(0.32, 0.40, textured_backlit)
    shadow_weight = np.clip(
        style.shadow_strength * (0.48 * wash_tier_1 + 0.52 * wash_tier_2),
        0.0,
        0.80,
    )

    shadow_rgb = np.asarray(to_rgb(palette.shadow_color), dtype=np.float64)
    highlight_rgb = np.asarray(to_rgb(palette.highlight_color), dtype=np.float64)
    hatch_rgb = np.asarray(to_rgb(palette.hatch_color), dtype=np.float64)

    shaded_target = base_rgb * (0.35 + 0.65 * shadow_rgb[None, None, :])
    lit = (
        base_rgb * (1.0 - shadow_weight[..., None])
        + shaded_target * shadow_weight[..., None]
    )

    # Crisp sunlit rim highlight on steepest lit crests.
    rim_light = _smoothstep(0.24, 0.45, sunlit + 0.025 * paper_fiber)
    highlight_weight = np.clip(0.14 * rim_light, 0.0, 0.30)
    lit = (
        lit * (1.0 - highlight_weight[..., None])
        + highlight_rgb[None, None, :] * highlight_weight[..., None]
    )

    # Diagonal pen hatching inside steeper backlit slopes.
    if style.hatch_strength > 0.0:
        grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float64)
        hatch_angle = math.radians((style.azimuth + 90.0) % 180.0)
        spacing = max(4.2, max_extent * 0.0046)
        phase = (
            grid_x * math.cos(hatch_angle)
            + grid_y * math.sin(hatch_angle)
            + 1.6 * paper_fiber
        ) * (2.0 * math.pi / spacing)
        stroke = _smoothstep(0.62, 0.88, np.sin(phase))
        steep_shadow_mask = _smoothstep(0.22, 0.34, textured_backlit)
        hatch_weight = np.clip(
            stroke * steep_shadow_mask * style.hatch_strength,
            0.0,
            0.75,
        )
        lit = (
            lit * (1.0 - hatch_weight[..., None])
            + hatch_rgb[None, None, :] * hatch_weight[..., None]
        )

    # Subtle tactile archival paper grain across the full sheet.
    if style.paper_grain > 0.0:
        grain = (0.55 * fine_tooth.astype(np.float64) + 0.45 * paper_fiber) * style.paper_grain
        lit = lit + grain[..., None]

    return np.asarray(np.clip(lit, 0.0, 1.0), dtype=np.float32)


def _build_hand_drawn_figure(
    heightmap: NDArray[np.float32],
    style: HandDrawnStyleConfig,
) -> tuple[Figure, int, str]:
    palette = HAND_DRAWN_PALETTES[style.palette]
    gouache_rgb = compose_hand_drawn_rgb(heightmap, style)

    height, width = heightmap.shape
    max_extent = float(max(height, width))
    dpi = 100
    figure = Figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
        facecolor=palette.band_colors[0],
        frameon=False,
    )
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axes.imshow(gouache_rgb, origin="upper", interpolation="nearest", zorder=0)

    all_levels = np.arange(style.interval, 1.0, style.interval, dtype=np.float64)
    major_levels = np.arange(
        style.major_interval, 1.0, style.major_interval, dtype=np.float64
    )
    is_major = np.any(
        np.isclose(all_levels[:, None], major_levels[None, :]),
        axis=1,
    )
    minor_levels = all_levels[~is_major]
    min_length_pixels = max_extent * 0.014

    minor_segments = _extract_contour_segments(
        heightmap,
        minor_levels,
        min_length_pixels=min_length_pixels,
        smooth_passes=0,
        ink_roughness=style.ink_roughness * 0.85,
        seed=style.seed + 101,
    )
    if minor_segments:
        axes.add_collection(
            LineCollection(
                minor_segments,
                colors=palette.minor_ink_color,
                linewidths=style.minor_linewidth,
                alpha=0.72,
                capstyle="round",
                joinstyle="round",
                zorder=2,
            )
        )
    major_segments = _extract_contour_segments(
        heightmap,
        major_levels,
        min_length_pixels=min_length_pixels,
        smooth_passes=0,
        ink_roughness=style.ink_roughness,
        seed=style.seed + 202,
    )
    if major_segments:
        axes.add_collection(
            LineCollection(
                major_segments,
                colors=palette.major_ink_color,
                linewidths=style.major_linewidth,
                alpha=0.94,
                capstyle="round",
                joinstyle="round",
                zorder=3,
            )
        )

    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_axis_off()
    return figure, dpi, palette.band_colors[0]


def render_hand_drawn_png_bytes(
    heightmap: NDArray[np.float32],
    *,
    config: HandDrawnStyleConfig | None = None,
    fast_png: bool = False,
) -> bytes:
    """Render a hand-drawn gouache & gritty-ink map directly to PNG bytes in memory."""

    _validate_heightmap(heightmap)
    style = config if config is not None else HandDrawnStyleConfig()
    figure, dpi, facecolor = _build_hand_drawn_figure(heightmap, style)
    buffer = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if fast_png:
        save_kwargs["pil_kwargs"] = {"compress_level": 1}
    figure.savefig(
        buffer,
        format="png",
        dpi=dpi,
        facecolor=facecolor,
        bbox_inches=None,
        pad_inches=0,
        **save_kwargs,
    )
    return buffer.getvalue()


def save_hand_drawn_terrain_map(
    heightmap: NDArray[np.float32],
    output_path: Path,
    *,
    config: HandDrawnStyleConfig | None = None,
) -> Path:
    """Render a bold hand-drawn gouache & gritty-ink contour terrain map."""

    png_bytes = render_hand_drawn_png_bytes(heightmap, config=config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png_bytes)
    return output_path
