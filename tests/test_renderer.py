from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image

from render.map_renderer import (
    HAND_DRAWN_PALETTES,
    RELIEF_PALETTES,
    HandDrawnStyleConfig,
    ReliefStyleConfig,
    compose_hand_drawn_rgb,
    compose_soft_relief_rgb,
    save_contour_map,
    save_faceted_terrain_map,
    save_hand_drawn_terrain_map,
    save_heightmap_preview,
    save_shaded_terrain_map,
    save_soft_relief_terrain_map,
    save_terrain_map,
)


class HeightmapPreviewTests(unittest.TestCase):
    def test_saves_exact_size_grayscale_png(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 35, dtype=np.float32).reshape(5, 7)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "preview.png"
            returned_path = save_heightmap_preview(heightmap, output_path)
            image = matplotlib_image.imread(output_path)

        self.assertEqual(returned_path, output_path)
        self.assertEqual(image.shape[:2], (5, 7))
        np.testing.assert_array_equal(image[..., 0], image[..., 1])
        np.testing.assert_array_equal(image[..., 1], image[..., 2])

    def test_rejects_invalid_heightmaps(self) -> None:
        invalid_heightmaps = (
            np.zeros((2, 2, 2), dtype=np.float32),
            np.array([[0.0, np.nan]], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "preview.png"
            for heightmap in invalid_heightmaps:
                with self.subTest(shape=heightmap.shape):
                    with self.assertRaises(ValueError):
                        save_heightmap_preview(heightmap, output_path)


class ContourMapTests(unittest.TestCase):
    def test_saves_exact_size_black_and_white_png(self) -> None:
        y, x = np.mgrid[-1.0:1.0:41j, -1.0:1.0:61j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "contours.png"
            returned_path = save_contour_map(heightmap, output_path, interval=0.1)
            image = matplotlib_image.imread(output_path)

        self.assertEqual(returned_path, output_path)
        self.assertEqual(image.shape[:2], (41, 61))
        np.testing.assert_array_equal(image[..., 0], image[..., 1])
        np.testing.assert_array_equal(image[..., 1], image[..., 2])
        self.assertLess(float(image[..., :3].min()), 1.0)

    def test_rejects_invalid_interval(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 25, dtype=np.float32).reshape(5, 5)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "contours.png"
            for interval in (0.0, -0.1, 1.0):
                with self.subTest(interval=interval):
                    with self.assertRaises(ValueError):
                        save_contour_map(heightmap, output_path, interval=interval)


class TerrainMapTests(unittest.TestCase):
    def test_saves_exact_size_colored_map(self) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "terrain_map.png"
            returned_path = save_terrain_map(heightmap, output_path)
            image = matplotlib_image.imread(output_path)

        self.assertEqual(returned_path, output_path)
        self.assertEqual(image.shape[:2], (81, 101))
        self.assertFalse(np.array_equal(image[..., 0], image[..., 1]))
        self.assertGreater(np.unique(image[..., :3].reshape(-1, 3), axis=0).shape[0], 7)

    def test_rejects_invalid_major_interval(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 25, dtype=np.float32).reshape(5, 5)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "terrain_map.png"
            for major_interval in (0.05, 0.25, 1.0):
                with self.subTest(major_interval=major_interval):
                    with self.assertRaises(ValueError):
                        save_terrain_map(
                            heightmap,
                            output_path,
                            major_interval=major_interval,
                        )

    def test_shaded_map_is_exact_size_and_darker_than_unshaded_map(self) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)
        hillshade = np.linspace(0.5, 0.9, heightmap.size, dtype=np.float32).reshape(
            heightmap.shape
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            base_path = Path(temporary_directory) / "terrain_color.png"
            shaded_path = Path(temporary_directory) / "terrain_map.png"
            save_terrain_map(heightmap, base_path)
            save_shaded_terrain_map(heightmap, hillshade, shaded_path)
            base_image = matplotlib_image.imread(base_path)
            shaded_image = matplotlib_image.imread(shaded_path)

        self.assertEqual(shaded_image.shape[:2], heightmap.shape)
        self.assertLess(
            float(shaded_image[..., :3].mean()),
            float(base_image[..., :3].mean()),
        )

    def test_rejects_invalid_hillshade_blend(self) -> None:
        heightmap = np.zeros((5, 7), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "terrain_map.png"
            with self.assertRaises(ValueError):
                save_shaded_terrain_map(
                    heightmap,
                    np.zeros((7, 5), dtype=np.float32),
                    output_path,
                )
            with self.assertRaises(ValueError):
                save_shaded_terrain_map(
                    heightmap,
                    np.full_like(heightmap, 1.1),
                    output_path,
                )
            with self.assertRaises(ValueError):
                save_shaded_terrain_map(
                    heightmap,
                    np.ones_like(heightmap),
                    output_path,
                    shade_strength=1.1,
                )

    def test_faceted_map_supports_future_triangle_exclusion_mask(self) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)
        excluded = np.ones(12, dtype=np.bool_)

        with tempfile.TemporaryDirectory() as temporary_directory:
            excluded_path = Path(temporary_directory) / "excluded.png"
            zero_strength_path = Path(temporary_directory) / "zero_strength.png"
            save_faceted_terrain_map(
                heightmap,
                excluded_path,
                mesh_columns=4,
                mesh_rows=3,
                excluded_triangles=excluded,
            )
            save_faceted_terrain_map(
                heightmap,
                zero_strength_path,
                mesh_columns=4,
                mesh_rows=3,
                shade_strength=0.0,
            )
            excluded_image = matplotlib_image.imread(excluded_path)
            zero_strength_image = matplotlib_image.imread(zero_strength_path)

        self.assertEqual(excluded_image.shape[:2], heightmap.shape)
        np.testing.assert_array_equal(excluded_image, zero_strength_image)

    def test_rejects_invalid_faceted_map_parameters(self) -> None:
        heightmap = np.zeros((9, 11), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "faceted.png"
            with self.assertRaises(ValueError):
                save_faceted_terrain_map(
                    heightmap,
                    output_path,
                    slope_quantile=1.1,
                )
            with self.assertRaises(ValueError):
                save_faceted_terrain_map(
                    heightmap,
                    output_path,
                    minimum_height=-0.1,
                )
            with self.assertRaises(ValueError):
                save_faceted_terrain_map(
                    heightmap,
                    output_path,
                    mesh_columns=4,
                    mesh_rows=3,
                    excluded_triangles=np.zeros(11, dtype=np.bool_),
                )


class SoftReliefMapTests(unittest.TestCase):
    def test_compose_soft_relief_rgb_supports_all_palettes_without_mutating_input(
        self,
    ) -> None:
        y, x = np.mgrid[-1.0:1.0:61j, -1.0:1.0:81j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)
        original = heightmap.copy()

        for palette_name in RELIEF_PALETTES:
            with self.subTest(palette=palette_name):
                config = ReliefStyleConfig(palette=palette_name)
                rgb = compose_soft_relief_rgb(heightmap, config)
                self.assertEqual(rgb.shape, (*heightmap.shape, 3))
                self.assertEqual(rgb.dtype, np.float32)
                self.assertTrue(np.isfinite(rgb).all())
                self.assertGreaterEqual(float(rgb.min()), 0.0)
                self.assertLessEqual(float(rgb.max()), 1.0)
                self.assertIn("palette", config.to_dict())

        np.testing.assert_array_equal(heightmap, original)

    def test_save_soft_relief_terrain_map_produces_exact_size_warm_cool_image(
        self,
    ) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "soft_relief.png"
            returned_path = save_soft_relief_terrain_map(
                heightmap,
                output_path,
                config=ReliefStyleConfig(palette="swiss_sage"),
            )
            image = matplotlib_image.imread(output_path)

        self.assertEqual(returned_path, output_path)
        self.assertEqual(image.shape[:2], heightmap.shape)
        # Northwest-facing sunlit quadrant should be brighter than southeast-facing shaded quadrant.
        nw_brightness = float(image[:35, :45, :3].mean())
        se_brightness = float(image[45:, 55:, :3].mean())
        self.assertGreater(nw_brightness, se_brightness)

    def test_rejects_invalid_relief_style_config(self) -> None:
        invalid_cases = (
            {"palette": "unknown_theme"},
            {"altitude": 0.0},
            {"relief_exaggeration": -0.1},
            {"shadow_strength": 1.2},
            {"highlight_strength": -0.1},
            {"major_interval": 0.25, "interval": 0.08},
            {"contour_alpha": 1.5},
            {"contour_smoothing": 0.2},
            {"min_contour_length": -0.1},
        )
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ReliefStyleConfig(**kwargs)


class HandDrawnMapTests(unittest.TestCase):
    def test_compose_hand_drawn_rgb_is_reproducible_and_preserves_input(self) -> None:
        y, x = np.mgrid[-1.0:1.0:61j, -1.0:1.0:81j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)
        original = heightmap.copy()

        for palette_name in HAND_DRAWN_PALETTES:
            with self.subTest(palette=palette_name):
                config = HandDrawnStyleConfig(palette=palette_name, seed=7)
                first = compose_hand_drawn_rgb(heightmap, config)
                second = compose_hand_drawn_rgb(heightmap, config)
                self.assertEqual(first.shape, (*heightmap.shape, 3))
                self.assertEqual(first.dtype, np.float32)
                self.assertTrue(np.isfinite(first).all())
                self.assertGreaterEqual(float(first.min()), 0.0)
                self.assertLessEqual(float(first.max()), 1.0)
                np.testing.assert_array_equal(first, second)
                self.assertIn("ink_roughness", config.to_dict())

        np.testing.assert_array_equal(heightmap, original)

    def test_save_hand_drawn_terrain_map_produces_exact_size_png(self) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "hand_drawn.png"
            returned_path = save_hand_drawn_terrain_map(
                heightmap,
                output_path,
                config=HandDrawnStyleConfig(palette="ink_gouache", seed=3),
            )
            image = matplotlib_image.imread(output_path)

        self.assertEqual(returned_path, output_path)
        self.assertEqual(image.shape[:2], heightmap.shape)
        self.assertLess(float(image[..., :3].min()), 0.35)

    def test_rejects_invalid_hand_drawn_style_config(self) -> None:
        invalid_cases = (
            {"palette": "unknown"},
            {"hatch_strength": 1.2},
            {"paper_grain": 0.5},
            {"ink_roughness": -0.2},
            {"major_interval": 0.25, "interval": 0.08},
        )
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    HandDrawnStyleConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
