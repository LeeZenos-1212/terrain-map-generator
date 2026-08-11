from __future__ import annotations

import unittest

import numpy as np

from terrain.analysis import (
    analyze_triangle_surfaces,
    build_triangular_terrain_mesh,
    filter_small_triangle_components,
    smooth_triangle_selection,
)


class TriangularTerrainMeshTests(unittest.TestCase):
    def test_builds_expected_mesh_topology(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 48, dtype=np.float32).reshape(6, 8)

        mesh = build_triangular_terrain_mesh(heightmap, columns=4, rows=3)

        self.assertEqual(mesh.positions.shape, (12, 2))
        self.assertEqual(mesh.elevations.shape, (12,))
        self.assertEqual(mesh.triangles.shape, (12, 3))
        self.assertEqual(mesh.map_shape, (6, 8))
        np.testing.assert_array_equal(mesh.positions[0], (0.0, 0.0))
        np.testing.assert_array_equal(mesh.positions[-1], (7.0, 5.0))

    def test_surface_metrics_are_finite_and_reusable_for_masks(self) -> None:
        x = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        heightmap = np.tile(x, (6, 1))
        mesh = build_triangular_terrain_mesh(heightmap, columns=4, rows=3)

        metrics = analyze_triangle_surfaces(mesh)

        self.assertEqual(metrics.centroids.shape, (12, 2))
        self.assertEqual(metrics.mean_height.shape, (12,))
        self.assertEqual(metrics.height_range.shape, (12,))
        self.assertEqual(metrics.planar_area.shape, (12,))
        self.assertEqual(metrics.slope_degrees.shape, (12,))
        self.assertEqual(metrics.unit_normals.shape, (12, 3))
        self.assertTrue(np.isfinite(metrics.unit_normals).all())
        self.assertTrue((metrics.slope_degrees > 0.0).all())
        self.assertTrue((metrics.mean_height >= 0.0).all())
        self.assertTrue((metrics.mean_height <= 1.0).all())
        self.assertTrue((metrics.height_range > 0.0).all())
        self.assertTrue((metrics.planar_area > 0.0).all())

    def test_filters_isolated_small_shadow_components(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 48, dtype=np.float32).reshape(6, 8)
        mesh = build_triangular_terrain_mesh(heightmap, columns=4, rows=3)
        metrics = analyze_triangle_surfaces(mesh)
        selected = np.zeros(12, dtype=np.bool_)
        selected[[0, 1, 2, 3]] = True
        selected[11] = True

        retained = filter_small_triangle_components(
            mesh,
            metrics,
            selected,
            minimum_area_fraction=0.2,
        )

        self.assertTrue(retained[[0, 1, 2, 3]].all())
        self.assertFalse(retained[11])

    def test_jitter_is_reproducible_and_preserves_map_boundary(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 120, dtype=np.float32).reshape(10, 12)

        first = build_triangular_terrain_mesh(
            heightmap,
            columns=6,
            rows=5,
            jitter=0.2,
            seed=7,
        )
        second = build_triangular_terrain_mesh(
            heightmap,
            columns=6,
            rows=5,
            jitter=0.2,
            seed=7,
        )
        different = build_triangular_terrain_mesh(
            heightmap,
            columns=6,
            rows=5,
            jitter=0.2,
            seed=8,
        )

        np.testing.assert_array_equal(first.positions, second.positions)
        self.assertFalse(np.array_equal(first.positions, different.positions))
        self.assertTrue((first.positions[:, 0] >= 0.0).all())
        self.assertTrue((first.positions[:, 0] <= 11.0).all())
        self.assertTrue((first.positions[:, 1] >= 0.0).all())
        self.assertTrue((first.positions[:, 1] <= 9.0).all())

    def test_smooths_triangle_selection_by_shared_edges(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 48, dtype=np.float32).reshape(6, 8)
        mesh = build_triangular_terrain_mesh(heightmap, columns=4, rows=3)
        selected = np.zeros(12, dtype=np.bool_)
        selected[[0, 6, 11]] = True

        smoothed = smooth_triangle_selection(mesh, selected)

        self.assertTrue(smoothed[1])
        self.assertFalse(smoothed[11])

    def test_rejects_invalid_mesh_inputs(self) -> None:
        heightmap = np.zeros((4, 5), dtype=np.float32)

        for columns, rows in ((1, 3), (6, 3), (3, 1), (3, 5)):
            with self.subTest(columns=columns, rows=rows):
                with self.assertRaises(ValueError):
                    build_triangular_terrain_mesh(
                        heightmap,
                        columns=columns,
                        rows=rows,
                    )
        with self.assertRaises(ValueError):
            build_triangular_terrain_mesh(heightmap, jitter=0.5)
        with self.assertRaises(ValueError):
            build_triangular_terrain_mesh(heightmap, diagonal_mode="invalid")


if __name__ == "__main__":
    unittest.main()
