"""Slope, aspect, and reusable terrain-surface analysis operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class TriangularTerrainMesh:
    """A coarse, reproducible triangular representation of one heightmap."""

    positions: NDArray[np.float32]
    elevations: NDArray[np.float32]
    triangles: NDArray[np.int32]
    map_shape: tuple[int, int]


@dataclass(frozen=True, slots=True)
class TriangleSurfaceMetrics:
    """Per-face metrics reusable by rendering and future planning masks."""

    centroids: NDArray[np.float32]
    mean_height: NDArray[np.float32]
    height_range: NDArray[np.float32]
    planar_area: NDArray[np.float32]
    slope_degrees: NDArray[np.float32]
    unit_normals: NDArray[np.float32]


def build_triangular_terrain_mesh(
    heightmap: NDArray[np.float32],
    *,
    columns: int = 40,
    rows: int = 30,
    jitter: float = 0.0,
    seed: int = 0,
    diagonal_mode: Literal["alternating", "forward", "backward"] = "alternating",
) -> TriangularTerrainMesh:
    """Sample a heightmap onto a coarse grid split into alternating triangles."""

    if heightmap.ndim != 2 or min(heightmap.shape) < 2:
        raise ValueError("heightmap must be a two-dimensional array at least 2x2")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap must contain only finite values")

    height, width = heightmap.shape
    if not 2 <= columns <= width or not 2 <= rows <= height:
        raise ValueError("mesh columns and rows must be between 2 and map dimensions")
    if not 0.0 <= jitter < 0.45:
        raise ValueError("jitter must be at least 0 and less than 0.45")
    if diagonal_mode not in {"alternating", "forward", "backward"}:
        raise ValueError("diagonal_mode must be alternating, forward, or backward")

    sample_x = np.linspace(0.0, width - 1.0, columns, dtype=np.float64)
    sample_y = np.linspace(0.0, height - 1.0, rows, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(sample_x, sample_y)
    if jitter > 0.0 and rows > 2 and columns > 2:
        random = np.random.default_rng(seed)
        spacing_x = (width - 1.0) / (columns - 1)
        spacing_y = (height - 1.0) / (rows - 1)
        grid_x[1:-1, 1:-1] += random.uniform(
            -jitter * spacing_x,
            jitter * spacing_x,
            size=(rows - 2, columns - 2),
        )
        grid_y[1:-1, 1:-1] += random.uniform(
            -jitter * spacing_y,
            jitter * spacing_y,
            size=(rows - 2, columns - 2),
        )

    position_x = grid_x.ravel()
    position_y = grid_y.ravel()
    x0 = np.floor(position_x).astype(np.intp)
    y0 = np.floor(position_y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    weight_x = position_x - x0
    weight_y = position_y - y0
    top = heightmap[y0, x0] * (1.0 - weight_x) + heightmap[y0, x1] * weight_x
    bottom = heightmap[y1, x0] * (1.0 - weight_x) + heightmap[y1, x1] * weight_x
    sampled_heights = top * (1.0 - weight_y) + bottom * weight_y

    positions = np.column_stack((position_x, position_y)).astype(np.float32)
    elevations = np.asarray(sampled_heights, dtype=np.float32)

    triangles: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for column in range(columns - 1):
            top_left = row * columns + column
            top_right = top_left + 1
            bottom_left = top_left + columns
            bottom_right = bottom_left + 1
            use_forward_diagonal = diagonal_mode == "forward" or (
                diagonal_mode == "alternating" and (row + column) % 2 == 0
            )
            if use_forward_diagonal:
                triangles.extend(
                    (
                        (top_left, top_right, bottom_right),
                        (top_left, bottom_right, bottom_left),
                    )
                )
            else:
                triangles.extend(
                    (
                        (top_left, top_right, bottom_left),
                        (top_right, bottom_right, bottom_left),
                    )
                )

    return TriangularTerrainMesh(
        positions=positions,
        elevations=elevations,
        triangles=np.asarray(triangles, dtype=np.int32),
        map_shape=(height, width),
    )


def _build_triangle_adjacency(
    triangles: NDArray[np.int32],
) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(triangles.shape[0])]
    edge_owner: dict[tuple[int, int], int] = {}
    for triangle_index, vertices in enumerate(triangles):
        for start, end in (
            (vertices[0], vertices[1]),
            (vertices[1], vertices[2]),
            (vertices[2], vertices[0]),
        ):
            edge = (int(min(start, end)), int(max(start, end)))
            previous = edge_owner.get(edge)
            if previous is None:
                edge_owner[edge] = triangle_index
            else:
                adjacency[triangle_index].append(previous)
                adjacency[previous].append(triangle_index)
    return adjacency


def smooth_triangle_selection(
    mesh: TriangularTerrainMesh,
    selected: NDArray[np.bool_],
    *,
    iterations: int = 1,
) -> NDArray[np.bool_]:
    """Fill small face gaps and remove isolated faces using triangle adjacency."""

    current = np.asarray(selected, dtype=np.bool_)
    if current.shape != (mesh.triangles.shape[0],):
        raise ValueError("selected mask must match the mesh triangle count")
    if iterations < 0:
        raise ValueError("iterations must not be negative")
    current = current.copy()
    if iterations == 0:
        return current

    adjacency = _build_triangle_adjacency(mesh.triangles)
    for _ in range(iterations):
        neighbor_counts = np.fromiter(
            (sum(current[neighbor] for neighbor in neighbors) for neighbors in adjacency),
            dtype=np.int16,
            count=len(adjacency),
        )
        updated = current.copy()
        updated[~current & (neighbor_counts >= 2)] = True
        updated[current & (neighbor_counts == 0)] = False
        current = updated
    return current


def analyze_triangle_surfaces(
    mesh: TriangularTerrainMesh,
    *,
    vertical_exaggeration: float = 0.15,
) -> TriangleSurfaceMetrics:
    """Calculate resolution-independent face normals, slopes, and mean heights."""

    if not np.isfinite(vertical_exaggeration) or vertical_exaggeration <= 0.0:
        raise ValueError("vertical_exaggeration must be greater than 0")

    height, width = mesh.map_shape
    world_positions = np.empty((mesh.positions.shape[0], 3), dtype=np.float64)
    world_positions[:, 0] = mesh.positions[:, 0] / (width - 1)
    world_positions[:, 1] = mesh.positions[:, 1] / (width - 1)
    world_positions[:, 2] = mesh.elevations * vertical_exaggeration

    triangle_vertices = world_positions[mesh.triangles]
    edge_a = triangle_vertices[:, 1] - triangle_vertices[:, 0]
    edge_b = triangle_vertices[:, 2] - triangle_vertices[:, 0]
    normals = np.cross(edge_a, edge_b)
    normals[normals[:, 2] < 0.0] *= -1.0
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= np.finfo(np.float64).eps):
        raise ValueError("triangular mesh contains a degenerate face")
    unit_normals = normals / lengths[:, None]

    slope_degrees = np.rad2deg(
        np.arctan2(
            np.hypot(unit_normals[:, 0], unit_normals[:, 1]),
            unit_normals[:, 2],
        )
    )
    centroids = np.mean(mesh.positions[mesh.triangles], axis=1)
    triangle_elevations = mesh.elevations[mesh.triangles]
    mean_height = np.mean(triangle_elevations, axis=1)
    height_range = np.ptp(triangle_elevations, axis=1)
    planar_area = 0.5 * np.abs(
        edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    )

    return TriangleSurfaceMetrics(
        centroids=np.asarray(centroids, dtype=np.float32),
        mean_height=np.asarray(mean_height, dtype=np.float32),
        height_range=np.asarray(height_range, dtype=np.float32),
        planar_area=np.asarray(planar_area, dtype=np.float32),
        slope_degrees=np.asarray(slope_degrees, dtype=np.float32),
        unit_normals=np.asarray(unit_normals, dtype=np.float32),
    )


def filter_small_triangle_components(
    mesh: TriangularTerrainMesh,
    metrics: TriangleSurfaceMetrics,
    selected: NDArray[np.bool_],
    *,
    minimum_area_fraction: float,
) -> NDArray[np.bool_]:
    """Remove selected face components whose combined map area is too small."""

    selected_mask = np.asarray(selected, dtype=np.bool_)
    triangle_count = mesh.triangles.shape[0]
    if selected_mask.shape != (triangle_count,):
        raise ValueError("selected mask must match the mesh triangle count")
    if not 0.0 <= minimum_area_fraction <= 1.0:
        raise ValueError("minimum_area_fraction must be between 0 and 1")
    if minimum_area_fraction == 0.0 or not np.any(selected_mask):
        return selected_mask.copy()

    height, width = mesh.map_shape
    total_map_area = (height - 1) / (width - 1)
    minimum_area = total_map_area * minimum_area_fraction
    selected_indices = np.flatnonzero(selected_mask)
    adjacency = _build_triangle_adjacency(mesh.triangles)

    retained = np.zeros(triangle_count, dtype=np.bool_)
    visited: set[int] = set()
    for start in selected_indices:
        start_index = int(start)
        if start_index in visited:
            continue
        component: list[int] = []
        pending = [start_index]
        visited.add(start_index)
        while pending:
            current = pending.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if selected_mask[neighbor] and neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)

        component_indices = np.asarray(component, dtype=np.intp)
        component_area = float(np.sum(metrics.planar_area[component_indices]))
        if component_area >= minimum_area:
            retained[component_indices] = True

    return retained
