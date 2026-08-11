"""Hillshade calculations derived from terrain heightmaps."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def calculate_hillshade(
    heightmap: NDArray[np.float32],
    *,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    vertical_exaggeration: float = 10.0,
) -> NDArray[np.float32]:
    """Calculate single-source illumination as normalized grayscale values.

    ``azimuth`` is measured clockwise from north. ``altitude`` is the light
    angle above the horizon. Vertical exaggeration strengthens the appearance
    of slopes in normalized height data without modifying the source array.
    """

    if heightmap.ndim != 2 or min(heightmap.shape) < 2:
        raise ValueError("heightmap must be a two-dimensional array at least 2x2")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap must contain only finite values")
    if not math.isfinite(azimuth):
        raise ValueError("azimuth must be finite")
    if not math.isfinite(altitude) or not 0.0 < altitude <= 90.0:
        raise ValueError("altitude must be greater than 0 and at most 90 degrees")
    if not math.isfinite(vertical_exaggeration) or vertical_exaggeration <= 0.0:
        raise ValueError("vertical_exaggeration must be greater than 0")

    scaled = np.asarray(heightmap, dtype=np.float64) * vertical_exaggeration
    gradient_y, gradient_x = np.gradient(scaled)

    normal_x = -gradient_x
    normal_y = -gradient_y
    normal_z = np.ones_like(scaled)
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


def calculate_multidirectional_hillshade(
    heightmap: NDArray[np.float32],
    *,
    primary_azimuth: float = 315.0,
    altitude: float = 45.0,
    vertical_exaggeration: float = 10.0,
) -> NDArray[np.float32]:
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
