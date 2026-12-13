from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image

from render_terrain_map import main


class RenderTerrainMapCommandTests(unittest.TestCase):
    def test_renders_existing_heightmap_without_changing_it(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 99, dtype=np.float32).reshape(9, 11)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)
            original_bytes = heightmap_path.read_bytes()

            with redirect_stdout(StringIO()):
                exit_code = main([str(heightmap_path)])

            terrain_map_path = Path(temporary_directory) / "terrain_color.png"
            image = matplotlib_image.imread(terrain_map_path)
            unchanged_bytes = heightmap_path.read_bytes()

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], (9, 11))
        self.assertEqual(original_bytes, unchanged_bytes)

    def test_hillshade_flag_uses_final_map_output_name(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 99, dtype=np.float32).reshape(9, 11)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)

            with redirect_stdout(StringIO()):
                exit_code = main([str(heightmap_path), "--with-hillshade"])

            terrain_map_path = Path(temporary_directory) / "terrain_map.png"
            image = matplotlib_image.imread(terrain_map_path)

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], (9, 11))

    def test_faceted_flag_uses_design_contour_defaults(self) -> None:
        y, x = np.mgrid[-1.0:1.0:81j, -1.0:1.0:101j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)

            with redirect_stdout(StringIO()):
                exit_code = main(
                    [
                        str(heightmap_path),
                        "--with-faceted-shadows",
                        "--mesh-columns",
                        "8",
                        "--mesh-rows",
                        "6",
                    ]
                )

            output_path = Path(temporary_directory) / "terrain_map_faceted.png"
            image = matplotlib_image.imread(output_path)

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], heightmap.shape)

    def test_soft_relief_flag_uses_palette_output_name_and_preserves_heightmap(
        self,
    ) -> None:
        y, x = np.mgrid[-1.0:1.0:61j, -1.0:1.0:81j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)
            original_bytes = heightmap_path.read_bytes()

            with redirect_stdout(StringIO()):
                exit_code = main(
                    [
                        str(heightmap_path),
                        "--with-soft-relief",
                        "--palette",
                        "arch_paper",
                    ]
                )

            output_path = (
                Path(temporary_directory) / "terrain_map_soft_arch_paper.png"
            )
            image = matplotlib_image.imread(output_path)
            unchanged_bytes = heightmap_path.read_bytes()

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], heightmap.shape)
        self.assertEqual(original_bytes, unchanged_bytes)

    def test_hand_drawn_flag_uses_palette_output_name_and_preserves_heightmap(
        self,
    ) -> None:
        y, x = np.mgrid[-1.0:1.0:61j, -1.0:1.0:81j]
        heightmap = np.clip(1.0 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)
            original_bytes = heightmap_path.read_bytes()

            with redirect_stdout(StringIO()):
                exit_code = main(
                    [
                        str(heightmap_path),
                        "--with-hand-drawn",
                        "--palette",
                        "woodblock_indigo",
                    ]
                )

            output_path = (
                Path(temporary_directory)
                / "terrain_map_hand_drawn_woodblock_indigo.png"
            )
            image = matplotlib_image.imread(output_path)
            unchanged_bytes = heightmap_path.read_bytes()

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], heightmap.shape)
        self.assertEqual(original_bytes, unchanged_bytes)


if __name__ == "__main__":
    unittest.main()
