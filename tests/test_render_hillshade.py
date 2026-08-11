from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image

from render_hillshade import main


class RenderHillshadeCommandTests(unittest.TestCase):
    def test_renders_existing_heightmap_without_changing_it(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 99, dtype=np.float32).reshape(9, 11)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)
            original_bytes = heightmap_path.read_bytes()

            with redirect_stdout(StringIO()):
                exit_code = main([str(heightmap_path)])

            hillshade_path = Path(temporary_directory) / "hillshade.png"
            image = matplotlib_image.imread(hillshade_path)
            unchanged_bytes = heightmap_path.read_bytes()

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], (9, 11))
        np.testing.assert_array_equal(image[..., 0], image[..., 1])
        np.testing.assert_array_equal(image[..., 1], image[..., 2])
        self.assertEqual(original_bytes, unchanged_bytes)

    def test_multidirectional_flag_uses_distinct_default_output(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 99, dtype=np.float32).reshape(9, 11)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)

            with redirect_stdout(StringIO()):
                exit_code = main([str(heightmap_path), "--multidirectional"])

            output_path = (
                Path(temporary_directory) / "hillshade_multidirectional.png"
            )
            image = matplotlib_image.imread(output_path)

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], (9, 11))


if __name__ == "__main__":
    unittest.main()
