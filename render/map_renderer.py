"""Image outputs derived from terrain heightmaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray


TERRAIN_COLORS = (
    "#e8ede6",
    "#d8e1d2",
    "#c5d2bb",
    "#d8d1ad",
    "#c9ba96",
    "#b5a187",
    "#9d8979",
)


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
            colors="#59635d",
            linewidths=0.45,
        )
    axes.contour(
        heightmap,
        levels=major_levels,
        colors="#29312d",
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
