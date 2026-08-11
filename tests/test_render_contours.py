from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from matplotlib import image as matplotlib_image

from render_contours import main


class RenderContoursCommandTests(unittest.TestCase):
    def test_renders_existing_heightmap_without_changing_it(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 35, dtype=np.float32).reshape(5, 7)

        with tempfile.TemporaryDirectory() as temporary_directory:
            heightmap_path = Path(temporary_directory) / "heightmap.npy"
            np.save(heightmap_path, heightmap, allow_pickle=False)
            original_bytes = heightmap_path.read_bytes()

            with redirect_stdout(StringIO()):
                exit_code = main([str(heightmap_path)])

            contour_path = Path(temporary_directory) / "contours.png"
            image = matplotlib_image.imread(contour_path)
            unchanged_bytes = heightmap_path.read_bytes()

        self.assertEqual(exit_code, 0)
        self.assertEqual(image.shape[:2], (5, 7))
        self.assertEqual(original_bytes, unchanged_bytes)


if __name__ == "__main__":
    unittest.main()
