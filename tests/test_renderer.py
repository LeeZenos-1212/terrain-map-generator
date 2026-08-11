from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image

from render.map_renderer import (
    save_contour_map,
    save_heightmap_preview,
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


if __name__ == "__main__":
    unittest.main()
