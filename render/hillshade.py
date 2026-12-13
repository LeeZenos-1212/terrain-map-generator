"""Hillshade calculations derived from terrain heightmaps."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


Float32Array = NDArray[np.float32]


def _validate_hillshade_inputs(
    heightmap: Float32Array,
    *,
    azimuth: float,
    altitude: float,
    exaggeration: float,
    exaggeration_name: str,
) -> None:
    if heightmap.ndim != 2 or min(heightmap.shape) < 2:
        raise ValueError("heightmap must be a two-dimensional array at least 2x2")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap must contain only finite values")
    if not math.isfinite(azimuth):
        raise ValueError("azimuth must be finite")
    if not math.isfinite(altitude) or not 0.0 < altitude <= 90.0:
        raise ValueError("altitude must be greater than 0 and at most 90 degrees")
    if not math.isfinite(exaggeration) or exaggeration <= 0.0:
        raise ValueError(f"{exaggeration_name} must be greater than 0")


def _box_blur_1d_axis0(
    array: NDArray[np.float64],
    radius: int,
) -> NDArray[np.float64]:
    if radius <= 0:
        return array
    height, width = array.shape
    window = 2 * radius + 1
    padded = np.pad(array, ((radius, radius), (0, 0)), mode="reflect")
    csum = np.empty((height + 2 * radius + 1, width), dtype=np.float64)
    csum[0, :] = 0.0
    np.cumsum(padded, axis=0, out=csum[1:, :])
    return (csum[window:, :] - csum[:-window, :]) * (1.0 / window)


def _box_blur_1d_axis1(
    array: NDArray[np.float64],
    radius: int,
) -> NDArray[np.float64]:
    if radius <= 0:
        return array
    height, width = array.shape
    window = 2 * radius + 1
    padded = np.pad(array, ((0, 0), (radius, radius)), mode="reflect")
    csum = np.empty((height, width + 2 * radius + 1), dtype=np.float64)
    csum[:, 0] = 0.0
    np.cumsum(padded, axis=1, out=csum[:, 1:])
    return (csum[:, window:] - csum[:, :-window]) * (1.0 / window)


def _box_radii_for_gaussian(sigma: float, passes: int = 3) -> tuple[int, ...]:
    """Compute variance-matched odd box radii approximating a Gaussian blur."""

    w_ideal = math.sqrt((12.0 * sigma * sigma / passes) + 1.0)
    wl = int(math.floor(w_ideal))
    if wl % 2 == 0:
        wl -= 1
    wl = max(1, wl)
    wu = wl + 2
    m_ideal = (
        12.0 * sigma * sigma
        - passes * wl * wl
        - 4.0 * passes * wl
        - 3.0 * passes
    ) / (-4.0 * wl - 4.0)
    m = max(0, min(passes, round(m_ideal)))
    return tuple(
        ((wl - 1) // 2) if idx < m else ((wu - 1) // 2) for idx in range(passes)
    )


def gaussian_blur_2d(array: Float32Array, sigma: float) -> Float32Array:
    """Apply a deterministic separable 2D Gaussian blur using pure NumPy.

    Uses exact 1D Gaussian convolution for small sigmas and O(1)-per-pixel
    3-pass integral box filtering for larger sigmas.
    """

    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be non-negative and finite")
    source = np.asarray(array, dtype=np.float64)
    if sigma == 0.0:
        return np.asarray(source, dtype=np.float32)

    if sigma >= 2.0:
        current = source
        for radius in _box_radii_for_gaussian(sigma, passes=3):
            if radius > 0:
                current = _box_blur_1d_axis0(current, radius)
                current = _box_blur_1d_axis1(current, radius)
        return np.asarray(current, dtype=np.float32)

    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= np.sum(kernel)

    height, width = source.shape
    padded_y = np.pad(source, ((radius, radius), (0, 0)), mode="reflect")
    blurred_y = padded_y[radius : radius + height, :] * kernel[radius]
    for delta in range(1, radius + 1):
        weight = kernel[radius + delta]
        blurred_y += weight * (
            padded_y[radius - delta : radius - delta + height, :]
            + padded_y[radius + delta : radius + delta + height, :]
        )

    padded_x = np.pad(blurred_y, ((0, 0), (radius, radius)), mode="reflect")
    blurred_x = padded_x[:, radius : radius + width] * kernel[radius]
    for delta in range(1, radius + 1):
        weight = kernel[radius + delta]
        blurred_x += weight * (
            padded_x[:, radius - delta : radius - delta + width]
            + padded_x[:, radius + delta : radius + delta + width]
        )

    return np.asarray(blurred_x, dtype=np.float32)


_gaussian_blur_2d = gaussian_blur_2d


def _illumination_from_gradients(
    gradient_y: NDArray[np.float64],
    gradient_x: NDArray[np.float64],
    *,
    azimuth: float,
    altitude: float,
) -> Float32Array:
    normal_x = -gradient_x
    normal_y = -gradient_y
    normal_z = np.ones_like(gradient_x)
    normal_length = np.sqrt(normal_x**2 + normal_y**2 + normal_z**2)

    azimuth_radians = np.deg2rad(azimuth % 360.0)
    altitude_radians = np.deg2rad(altitude)
    horizontal_light = np.cos(altitude_radians)
    light_x = np.sin(azimuth_radians) * horizontal_light
    light_y = -np.cos(azimuth_radians) * horizontal_light
    light_z = np.sin(altitude_radians)

    illumination = (
        normal_x * light_x + normal_y * light_y + normal_z * light_z
    ) / normal_length
    return np.asarray(np.clip(illumination, 0.0, 1.0), dtype=np.float32)


def calculate_hillshade(
    heightmap: Float32Array,
    *,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    vertical_exaggeration: float = 10.0,
) -> Float32Array:
    """Calculate single-source illumination as normalized grayscale values.

    ``azimuth`` is measured clockwise from north. ``altitude`` is the light
    angle above the horizon. Vertical exaggeration strengthens the appearance
    of slopes in normalized height data without modifying the source array.
    """

    _validate_hillshade_inputs(
        heightmap,
        azimuth=azimuth,
        altitude=altitude,
        exaggeration=vertical_exaggeration,
        exaggeration_name="vertical_exaggeration",
    )

    scaled = np.asarray(heightmap, dtype=np.float64) * vertical_exaggeration
    gradient_y, gradient_x = np.gradient(scaled)
    return _illumination_from_gradients(
        gradient_y,
        gradient_x,
        azimuth=azimuth,
        altitude=altitude,
    )


def calculate_multidirectional_hillshade(
    heightmap: Float32Array,
    *,
    primary_azimuth: float = 315.0,
    altitude: float = 45.0,
    vertical_exaggeration: float = 10.0,
) -> Float32Array:
    """Blend four nearby light directions while preserving a primary light cue."""

    direction_offsets = (-90.0, -45.0, 0.0, 45.0)
    weights = (0.1, 0.2, 0.4, 0.3)
    blended = np.zeros(heightmap.shape, dtype=np.float64)

    for offset, weight in zip(direction_offsets, weights, strict=True):
        blended += weight * calculate_hillshade(
            heightmap,
            azimuth=primary_azimuth + offset,
            altitude=altitude,
            vertical_exaggeration=vertical_exaggeration,
        )

    return np.asarray(np.clip(blended, 0.0, 1.0), dtype=np.float32)


def calculate_normalized_hillshade(
    heightmap: Float32Array,
    *,
    azimuth: float = 315.0,
    altitude: float = 42.0,
    relief_exaggeration: float = 0.28,
) -> Float32Array:
    """Calculate resolution-independent single-source hillshade.

    Horizontal coordinates are normalized by the map's longest edge so slope
    appearance remains consistent across preview and high-resolution outputs.
    """

    _validate_hillshade_inputs(
        heightmap,
        azimuth=azimuth,
        altitude=altitude,
        exaggeration=relief_exaggeration,
        exaggeration_name="relief_exaggeration",
    )

    height, width = heightmap.shape
    cell_size = 1.0 / float(max(height, width) - 1)
    scaled = np.asarray(heightmap, dtype=np.float64) * relief_exaggeration
    gradient_y, gradient_x = np.gradient(scaled, cell_size, cell_size)
    return _illumination_from_gradients(
        gradient_y,
        gradient_x,
        azimuth=azimuth,
        altitude=altitude,
    )


def _calculate_multidirectional_normalized(
    heightmap: Float32Array,
    *,
    primary_azimuth: float,
    altitude: float,
    relief_exaggeration: float,
) -> NDArray[np.float64]:
    direction_offsets = (-90.0, -45.0, 0.0, 45.0)
    weights = (0.10, 0.20, 0.45, 0.25)
    height, width = heightmap.shape
    cell_size = 1.0 / float(max(height, width) - 1)
    scaled = np.asarray(heightmap, dtype=np.float64) * relief_exaggeration
    gradient_y, gradient_x = np.gradient(scaled, cell_size, cell_size)

    blended = np.zeros(heightmap.shape, dtype=np.float64)
    for offset, weight in zip(direction_offsets, weights, strict=True):
        blended += weight * _illumination_from_gradients(
            gradient_y,
            gradient_x,
            azimuth=primary_azimuth + offset,
            altitude=altitude,
        )
    return np.clip(blended, 0.0, 1.0)


def calculate_soft_relief(
    heightmap: Float32Array,
    *,
    primary_azimuth: float = 315.0,
    altitude: float = 42.0,
    relief_exaggeration: float = 0.22,
    macro_blend: float = 0.58,
    macro_sigma_fraction: float = 0.022,
    ambient_strength: float = 0.09,
) -> tuple[Float32Array, Float32Array]:
    """Compute multi-scale Swiss-style signed relief and local ambient offset.

    Returns ``(relief_delta, ambient_offset)``:
    - ``relief_delta`` lies in ``[-1.0, 1.0]`` with ``0.0`` on flat ground,
      positive values on sunlit slopes, and negative values on shaded slopes.
    - ``ambient_offset`` lies in ``[-ambient_strength, ambient_strength]`` with
      positive values on broad ridges and negative values in broad valleys.
    """

    _validate_hillshade_inputs(
        heightmap,
        azimuth=primary_azimuth,
        altitude=altitude,
        exaggeration=relief_exaggeration,
        exaggeration_name="relief_exaggeration",
    )
    if not math.isfinite(macro_blend) or not 0.0 <= macro_blend <= 1.0:
        raise ValueError("macro_blend must be between 0 and 1")
    if not math.isfinite(macro_sigma_fraction) or not 0.0 <= macro_sigma_fraction <= 0.25:
        raise ValueError("macro_sigma_fraction must be between 0 and 0.25")
    if not math.isfinite(ambient_strength) or not 0.0 <= ambient_strength <= 1.0:
        raise ValueError("ambient_strength must be between 0 and 1")

    max_extent = float(max(heightmap.shape))
    detail_sigma = max_extent * min(macro_sigma_fraction * 0.25, 0.0055)
    if detail_sigma >= 0.5:
        detail_height = _gaussian_blur_2d(heightmap, detail_sigma)
    else:
        detail_height = np.asarray(heightmap, dtype=np.float32)

    fine_illumination = _calculate_multidirectional_normalized(
        detail_height,
        primary_azimuth=primary_azimuth,
        altitude=altitude,
        relief_exaggeration=relief_exaggeration,
    )

    macro_sigma = max_extent * macro_sigma_fraction
    if macro_sigma >= 0.5:
        smooth_height = _gaussian_blur_2d(heightmap, macro_sigma)
    else:
        smooth_height = detail_height

    if macro_blend > 0.0 and macro_sigma >= 0.5:
        macro_illumination = _calculate_multidirectional_normalized(
            smooth_height,
            primary_azimuth=primary_azimuth,
            altitude=altitude,
            relief_exaggeration=relief_exaggeration * 1.25,
        )
        combined = (
            (1.0 - macro_blend) * fine_illumination
            + macro_blend * macro_illumination
        )
    else:
        combined = fine_illumination

    flat_illumination = math.sin(math.radians(altitude))
    eps = np.finfo(np.float64).eps
    positive_span = max(1.0 - flat_illumination, eps)
    negative_span = max(flat_illumination, eps)
    raw_delta = combined - flat_illumination
    relief_delta = np.where(
        raw_delta >= 0.0,
        raw_delta / positive_span,
        raw_delta / negative_span,
    )
    relief_delta = np.clip(relief_delta, -1.0, 1.0)

    if ambient_strength > 0.0 and macro_sigma >= 0.5:
        broad_height = _gaussian_blur_2d(smooth_height, macro_sigma)
        local_diff = np.asarray(smooth_height, dtype=np.float64) - np.asarray(
            broad_height, dtype=np.float64
        )
        local_scale = max(float(np.std(local_diff)) * 2.5, 0.03)
        ambient_offset = (
            np.clip(local_diff / local_scale, -1.0, 1.0) * ambient_strength
        )
    else:
        ambient_offset = np.zeros(heightmap.shape, dtype=np.float64)

    return (
        np.asarray(relief_delta, dtype=np.float32),
        np.asarray(ambient_offset, dtype=np.float32),
    )
