from __future__ import annotations

import unittest

import numpy as np

from terrain.hydrology import extract_river_network


class HydrologyTests(unittest.TestCase):
    def test_extracts_downhill_rivers_on_sloped_valley_without_mutating_input(
        self,
    ) -> None:
        y, x = np.mgrid[0.0:1.0:80j, 0.0:1.0:100j]
        # Sloped valley draining from north (y=0) to south (y=1) along x=0.5.
        heightmap = np.clip(
            (1.0 - y) * 0.65 + np.abs(x - 0.5) * 0.45,
            0.0,
            1.0,
        ).astype(np.float32)
        original = heightmap.copy()

        rivers = extract_river_network(
            heightmap,
            sea_level=0.15,
            river_density=0.6,
        )

        np.testing.assert_array_equal(heightmap, original)
        self.assertGreater(len(rivers), 0)
        for river in rivers:
            self.assertEqual(river.points.ndim, 2)
            self.assertEqual(river.points.shape[1], 2)
            self.assertEqual(river.widths.shape[0], river.points.shape[0])
            self.assertTrue(np.isfinite(river.points).all())
            self.assertGreaterEqual(float(river.widths.min()), 0.0)
            self.assertLessEqual(float(river.widths.max()), 1.0)

    def test_zero_density_returns_no_rivers_and_rejects_invalid_inputs(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)

        self.assertEqual(
            extract_river_network(heightmap, river_density=0.0),
            [],
        )
        for kwargs in (
            {"sea_level": -0.1},
            {"sea_level": 1.0},
            {"river_density": 1.2},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    extract_river_network(heightmap, **kwargs)


if __name__ == "__main__":
    unittest.main()
