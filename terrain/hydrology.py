"""Natural hydrology analysis: Priority-Flood connected drainage and river networks."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from render.hillshade import gaussian_blur_2d


Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class RiverSegment:
    """One natural river channel polyline in full-map pixel coordinates."""

    points: NDArray[np.float64]  # shape = (N, 2) as (x, y)
    widths: NDArray[np.float64]  # shape = (N,) normalized 0.0 ~ 1.0 relative width


def _resample_bilinear(
    heightmap: Float32Array,
    target_height: int,
    target_width: int,
) -> NDArray[np.float64]:
    height, width = heightmap.shape
    sample_y = np.linspace(0.0, height - 1.0, target_height, dtype=np.float64)
    sample_x = np.linspace(0.0, width - 1.0, target_width, dtype=np.float64)
    y0 = np.floor(sample_y).astype(np.intp)
    x0 = np.floor(sample_x).astype(np.intp)
    y1 = np.minimum(y0 + 1, height - 1)
    x1 = np.minimum(x0 + 1, width - 1)
    wy = (sample_y - y0)[:, None]
    wx = (sample_x - x0)[None, :]

    top = heightmap[y0[:, None], x0[None, :]] * (1.0 - wx) + heightmap[
        y0[:, None], x1[None, :]
    ] * wx
    bottom = heightmap[y1[:, None], x0[None, :]] * (1.0 - wx) + heightmap[
        y1[:, None], x1[None, :]
    ] * wx
    return top * (1.0 - wy) + bottom * wy


def _priority_flood_fill(
    surface: NDArray[np.float64],
    sea_level: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Fill interior depressions via Barnes Priority-Flood so all land drains to outlets."""

    grid_h, grid_w = surface.shape
    total = grid_h * grid_w
    flat_z = surface.ravel()
    filled = flat_z.copy()
    visited = np.zeros(total, dtype=np.bool_)
    is_outlet = np.zeros(total, dtype=np.bool_)

    heap: list[tuple[float, int]] = []
    # Seed all map borders and sea cells as drainage outlets.
    for row in range(grid_h):
        for col in (0, grid_w - 1):
            idx = row * grid_w + col
            if not visited[idx]:
                visited[idx] = True
                is_outlet[idx] = True
                heapq.heappush(heap, (float(flat_z[idx]), idx))
    for col in range(1, grid_w - 1):
        for row in (0, grid_h - 1):
            idx = row * grid_w + col
            if not visited[idx]:
                visited[idx] = True
                is_outlet[idx] = True
                heapq.heappush(heap, (float(flat_z[idx]), idx))

    if sea_level > 0.0:
        sea_indices = np.flatnonzero(flat_z <= sea_level)
        for idx_val in sea_indices:
            idx = int(idx_val)
            is_outlet[idx] = True
            if not visited[idx]:
                visited[idx] = True
                heapq.heappush(heap, (float(flat_z[idx]), idx))

    eps = 1e-5
    neighbors = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    )

    while heap:
        z_curr, idx = heapq.heappop(heap)
        row = idx // grid_w
        col = idx % grid_w
        for dy, dx in neighbors:
            nr = row + dy
            nc = col + dx
            if 0 <= nr < grid_h and 0 <= nc < grid_w:
                n_idx = nr * grid_w + nc
                if visited[n_idx]:
                    continue
                visited[n_idx] = True
                nz = float(flat_z[n_idx])
                if nz <= z_curr:
                    nz = z_curr + eps
                    filled[n_idx] = nz
                heapq.heappush(heap, (nz, n_idx))

    return filled.reshape(grid_h, grid_w), is_outlet.reshape(grid_h, grid_w)


def _add_natural_meander(
    points: NDArray[np.float64],
    *,
    amplitude_px: float,
    seed: int,
) -> NDArray[np.float64]:
    """Add deterministic two-scale organic meandering perpendicular to river flow.

    Endpoints (headwater and mouth/confluence) are anchored with a smooth envelope
    so tributaries and river mouths remain seamlessly connected.
    """

    count = points.shape[0]
    if count < 6 or amplitude_px <= 0.0:
        return points

    diffs = np.diff(points, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    arc = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(arc[-1])
    if total_len <= 1e-6:
        return points

    # Compute smooth unit normals along the polyline.
    tangents = np.empty_like(points)
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    tangents[1:-1] = points[2:] - points[:-2]
    t_norms = np.hypot(tangents[:, 0], tangents[:, 1])
    t_norms = np.where(t_norms > 1e-6, t_norms, 1.0)
    normals = np.column_stack((-tangents[:, 1] / t_norms, tangents[:, 0] / t_norms))

    # Smooth envelope pins both endpoints to zero while allowing bends along the channel.
    t_norm = arc / total_len
    envelope = np.sin(np.pi * t_norm) ** 0.75

    rng = np.random.default_rng(seed)
    # Two-scale organic meander: medium alluvial curves + subtle small bends.
    phase1 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
    phase3 = float(rng.uniform(0.0, 2.0 * np.pi))
    wl_medium = max(18.0, total_len * 0.24)
    wl_small = max(8.0, total_len * 0.095)
    wl_micro = max(4.5, total_len * 0.045)

    offset = (
        0.52 * np.sin((2.0 * np.pi * arc / wl_medium) + phase1)
        + 0.32 * np.sin((2.0 * np.pi * arc / wl_small) + phase2)
        + 0.16 * np.sin((2.0 * np.pi * arc / wl_micro) + phase3)
    )
    displacement = (amplitude_px * envelope * offset)[:, None] * normals
    return points + displacement


def _smooth_river_polyline(
    points: NDArray[np.float64],
    widths: NDArray[np.float64],
    *,
    laplacian_passes: int = 2,
    chaikin_passes: int = 2,
    meander_px: float = 0.0,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Smooth a river polyline and apply subtle natural meandering."""

    pts = points.copy()
    w = widths.copy()
    if pts.shape[0] >= 4:
        for _ in range(laplacian_passes):
            pts[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]
            w[1:-1] = 0.25 * w[:-2] + 0.50 * w[1:-1] + 0.25 * w[2:]

    if chaikin_passes > 0 and pts.shape[0] >= 3:
        for _ in range(chaikin_passes):
            start_p, end_p = pts[:1], pts[-1:]
            q_p = 0.75 * pts[:-1] + 0.25 * pts[1:]
            r_p = 0.25 * pts[:-1] + 0.75 * pts[1:]
            interior_p = np.empty(((pts.shape[0] - 1) * 2, 2), dtype=np.float64)
            interior_p[0::2] = q_p
            interior_p[1::2] = r_p
            pts = np.vstack((start_p, interior_p, end_p))

            start_w, end_w = w[:1], w[-1:]
            q_w = 0.75 * w[:-1] + 0.25 * w[1:]
            r_w = 0.25 * w[:-1] + 0.75 * w[1:]
            interior_w = np.empty((w.shape[0] - 1) * 2, dtype=np.float64)
            interior_w[0::2] = q_w
            interior_w[1::2] = r_w
            w = np.concatenate((start_w, interior_w, end_w))

    if meander_px > 0.0 and pts.shape[0] >= 6:
        pts = _add_natural_meander(pts, amplitude_px=meander_px, seed=seed)
        pts[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]

    return pts, w


def extract_river_network(
    heightmap: Float32Array,
    *,
    sea_level: float = 0.0,
    river_density: float = 0.45,
    analysis_max_extent: int = 180,
) -> list[RiverSegment]:
    """Extract connected, ocean/border-draining river trunks and tributaries.

    Uses Priority-Flood depression filling followed by D8 flow accumulation so
    rivers form continuous dendritic basins rather than isolated inland stubs.
    Does not modify ``heightmap``.
    """

    if heightmap.ndim != 2 or min(heightmap.shape) < 4:
        raise ValueError("heightmap must be a 2D array at least 4x4")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap must contain only finite values")
    if not math.isfinite(sea_level) or not 0.0 <= sea_level < 1.0:
        raise ValueError("sea_level must be at least 0 and less than 1")
    if not math.isfinite(river_density) or not 0.0 <= river_density <= 1.0:
        raise ValueError("river_density must be between 0 and 1")
    if river_density == 0.0:
        return []

    orig_h, orig_w = heightmap.shape
    longest = max(orig_h, orig_w)
    if longest > analysis_max_extent:
        scale = analysis_max_extent / float(longest)
        grid_h = max(8, round(orig_h * scale))
        grid_w = max(8, round(orig_w * scale))
        grid = _resample_bilinear(heightmap, grid_h, grid_w)
    else:
        grid_h, grid_w = orig_h, orig_w
        grid = np.asarray(heightmap, dtype=np.float64)

    # Smooth terrain slightly so valleys align with macro landform ridges.
    smooth_sigma = max(1.0, max(grid_h, grid_w) * 0.011)
    surface = np.asarray(
        gaussian_blur_2d(grid.astype(np.float32), smooth_sigma),
        dtype=np.float64,
    )

    filled, is_outlet = _priority_flood_fill(surface, sea_level=sea_level)

    # Vectorized D8 steepest descent on depression-free surface.
    neighbor_offsets = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    best_slope = np.zeros((grid_h, grid_w), dtype=np.float64)
    receiver = np.full((grid_h, grid_w), -1, dtype=np.int32)
    cell_indices = np.arange(grid_h * grid_w, dtype=np.int32).reshape(grid_h, grid_w)

    padded_filled = np.pad(filled, 1, mode="edge")
    padded_indices = np.pad(cell_indices, 1, mode="constant", constant_values=-1)

    for dy, dx, dist in neighbor_offsets:
        neighbor_z = padded_filled[1 + dy : 1 + dy + grid_h, 1 + dx : 1 + dx + grid_w]
        neighbor_idx = padded_indices[1 + dy : 1 + dy + grid_h, 1 + dx : 1 + dx + grid_w]
        slope = (filled - neighbor_z) / dist
        better = (neighbor_idx >= 0) & (slope > best_slope)
        best_slope = np.where(better, slope, best_slope)
        receiver = np.where(better, neighbor_idx, receiver)

    receiver[is_outlet] = -1

    flat_receiver = receiver.ravel()
    flat_outlet = is_outlet.ravel()
    total_cells = grid_h * grid_w

    # Vectorized topological flow accumulation via in-degree peeling.
    valid_mask = flat_receiver >= 0
    in_degree = np.zeros(total_cells, dtype=np.int32)
    np.add.at(in_degree, flat_receiver[valid_mask], 1)

    accumulation = np.ones(total_cells, dtype=np.float64)
    accumulation[flat_outlet] = 0.0

    frontier = np.flatnonzero(in_degree == 0)
    while frontier.size > 0:
        targets = flat_receiver[frontier]
        flowing = targets >= 0
        if not np.any(flowing):
            break
        active_src = frontier[flowing]
        active_dst = targets[flowing]
        np.add.at(accumulation, active_dst, accumulation[active_src])
        np.add.at(in_degree, active_dst, -1)
        unique_dst = np.unique(active_dst)
        frontier = unique_dst[in_degree[unique_dst] == 0]

    # Separate mouth selection threshold (keeps only major basins) from upstream
    # channel threshold (allows selected trunks to trace high up into mountain ridges).
    land_cells = max(int(np.sum(~flat_outlet)), 1)
    mouth_fraction = 0.008 + ((1.0 - river_density) ** 1.35) * 0.036
    mouth_threshold = max(14.0, land_cells * mouth_fraction)
    channel_threshold = max(3.0, mouth_threshold * 0.10)
    tributary_threshold = max(6.0, mouth_threshold * 0.35)

    is_channel = (accumulation >= channel_threshold) & (~flat_outlet)
    if not np.any(is_channel):
        return []

    # Build upstream adjacency across all channel cells so main trunks trace all the way up.
    upstream_map: dict[int, list[int]] = {}
    channel_indices = np.flatnonzero(is_channel)
    for idx_val in channel_indices:
        idx = int(idx_val)
        dst = int(flat_receiver[idx])
        if dst >= 0:
            upstream_map.setdefault(dst, []).append(idx)

    # Find major river mouths (cells exceeding mouth_threshold that drain to sea/border).
    mouths: list[tuple[float, int]] = []
    for idx_val in np.flatnonzero((accumulation >= mouth_threshold) & (~flat_outlet)):
        idx = int(idx_val)
        dst = int(flat_receiver[idx])
        if dst < 0 or flat_outlet[dst]:
            mouths.append((float(accumulation[idx]), idx))
    if not mouths:
        return []

    # Keep only the most significant drainage basins according to river_density.
    mouths.sort(key=lambda pair: pair[0], reverse=True)
    max_basins = max(2, round(2 + river_density * 6))
    selected_mouths = mouths[:max_basins]

    max_accum = max(pair[0] for pair in selected_mouths)
    log_min = math.log1p(channel_threshold)
    log_span = max(math.log1p(max_accum) - log_min, 1e-6)

    scale_x = (orig_w - 1.0) / max(grid_w - 1.0, 1.0)
    scale_y = (orig_h - 1.0) / max(grid_h - 1.0, 1.0)

    min_trunk_cells = max(10, round(max(grid_h, grid_w) * 0.14))
    min_tributary_cells = max(6, round(max(grid_h, grid_w) * 0.065))

    segments: list[RiverSegment] = []

    def _trace_upstream_tree(start_cell: int, *, is_trunk: bool) -> None:
        # Walk upstream following the highest-accumulation branch; queue major tributaries.
        chain: list[int] = []
        side_tributaries: list[int] = []
        curr = start_cell
        seen_local: set[int] = set()
        while curr not in seen_local:
            seen_local.add(curr)
            chain.append(curr)
            ups = upstream_map.get(curr)
            if not ups:
                break
            ups_sorted = sorted(ups, key=lambda c: float(accumulation[c]), reverse=True)
            curr = ups_sorted[0]
            if len(ups_sorted) > 1:
                for cand in ups_sorted[1:]:
                    if float(accumulation[cand]) >= tributary_threshold:
                        side_tributaries.append(cand)

        # Reverse so polyline runs from high headwater -> mouth/confluence.
        chain.reverse()
        # Extend one step into the sea/border outlet so river meets coastline cleanly.
        outlet_cell = int(flat_receiver[start_cell])
        if outlet_cell >= 0:
            chain.append(outlet_cell)

        # Enforce downhill adherence to real contours while allowing minor valley undulations.
        flat_real = surface.ravel()
        valid_chain: list[int] = []
        running_min = float("inf")
        for cell in chain:
            z_real = float(flat_real[cell])
            if z_real > running_min + 0.045:
                break
            running_min = min(running_min, z_real)
            valid_chain.append(cell)
        chain = valid_chain

        min_len = min_trunk_cells if is_trunk else min_tributary_cells
        if len(chain) < min_len:
            return

        idx_arr = np.asarray(chain, dtype=np.int32)
        rows = (idx_arr // grid_w).astype(np.float64) * scale_y
        cols = (idx_arr % grid_w).astype(np.float64) * scale_x
        points = np.column_stack((cols, rows))

        acc_vals = np.maximum(accumulation[idx_arr], channel_threshold)
        # Preserve mouth width when stepping onto outlet cell (whose accum was 0).
        if acc_vals.size >= 2 and acc_vals[-1] <= channel_threshold:
            acc_vals[-1] = acc_vals[-2]
        acc_vals = np.maximum.accumulate(acc_vals)

        log_norm = np.clip((np.log1p(acc_vals) - log_min) / log_span, 0.0, 1.0)
        # Smooth progressive taper from whisper-thin mountain spring to wide river mouth.
        progress = np.linspace(0.0, 1.0, points.shape[0], dtype=np.float64)
        tip_taper = progress**0.72
        norm_widths = np.clip((0.10 + 0.90 * (log_norm**0.80)) * tip_taper, 0.0, 1.0)

        meander_amp = max(orig_h, orig_w) * (0.0085 if is_trunk else 0.0065)
        smooth_pts, smooth_w = _smooth_river_polyline(
            points,
            norm_widths,
            laplacian_passes=3,
            chaikin_passes=2,
            meander_px=meander_amp,
            seed=int(start_cell) * 31 + len(chain),
        )
        segments.append(RiverSegment(points=smooth_pts, widths=smooth_w))

        for trib in side_tributaries:
            _trace_upstream_tree(trib, is_trunk=False)

    for _, mouth_cell in selected_mouths:
        _trace_upstream_tree(mouth_cell, is_trunk=True)

    return segments


def carve_river_valleys(
    heightmap: Float32Array,
    river_mask: Float32Array,
    *,
    carve_depth: float = 0.036,
) -> Float32Array:
    """Gently carve natural V-shaped valleys along rivers on a working copy.

    Contours and hillshade computed from the carved surface naturally bend
    upstream around river channels and shade the riverbanks. Does not modify
    the original ``heightmap``.
    """

    if carve_depth <= 0.0 or not np.any(river_mask > 0.01):
        return heightmap

    max_extent = float(max(heightmap.shape))
    valley_sigma = max(1.2, max_extent * 0.0085)
    valley_profile = gaussian_blur_2d(river_mask, valley_sigma)
    peak = float(np.max(valley_profile))
    if peak <= 1e-6:
        return heightmap
    valley_norm = np.clip(valley_profile / peak, 0.0, 1.0)
    carved = np.asarray(heightmap, dtype=np.float64) - carve_depth * (
        0.45 * np.asarray(river_mask, dtype=np.float64) + 0.55 * valley_norm
    )
    return np.asarray(np.clip(carved, 0.0, 1.0), dtype=np.float32)
