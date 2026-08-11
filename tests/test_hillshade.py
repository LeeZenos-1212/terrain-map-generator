from __future__ import annotations

import unittest

import numpy as np

from render.hillshade import (
    calculate_hillshade,
    calculate_multidirectional_hillshade,
)


class HillshadeTests(unittest.TestCase):
    def test_returns_finite_normalized_float32_values(self) -> None:
        heightmap = np.linspace(0.0, 1.0, 63, dtype=np.float32).reshape(7, 9)

        hillshade = calculate_hillshade(heightmap)

        self.assertEqual(hillshade.shape, heightmap.shape)
        self.assertEqual(hillshade.dtype, np.float32)
        self.assertTrue(np.isfinite(hillshade).all())
        self.assertGreaterEqual(float(hillshade.min()), 0.0)
        self.assertLessEqual(float(hillshade.max()), 1.0)

    def test_light_direction_changes_plane_brightness(self) -> None:
        heightmap = np.tile(
            np.linspace(0.0, 1.0, 21, dtype=np.float32),
            (11, 1),
        )

        light_from_west = calculate_hillshade(heightmap, azimuth=270.0)
        light_from_east = calculate_hillshade(heightmap, azimuth=90.0)

        self.assertGreater(float(light_from_west.mean()), float(light_from_east.mean()))

    def test_rejects_invalid_inputs(self) -> None:
        valid = np.zeros((3, 3), dtype=np.float32)
        cases = (
            (np.zeros((3,), dtype=np.float32), {}),
            (np.array([[0.0, np.nan], [0.0, 0.0]], dtype=np.float32), {}),
            (valid, {"azimuth": float("nan")}),
            (valid, {"altitude": 0.0}),
            (valid, {"altitude": 91.0}),
            (valid, {"vertical_exaggeration": 0.0}),
        )

        for heightmap, parameters in cases:
            with self.subTest(shape=heightmap.shape, parameters=parameters):
                with self.assertRaises(ValueError):
                    calculate_hillshade(heightmap, **parameters)

    def test_multidirectional_blend_preserves_shape_and_softens_dark_side(self) -> None:
        heightmap = np.tile(
            np.linspace(0.0, 1.0, 21, dtype=np.float32),
            (11, 1),
        )

        opposing_single_light = calculate_hillshade(heightmap, azimuth=90.0)
        multidirectional = calculate_multidirectional_hillshade(heightmap)

        self.assertEqual(multidirectional.shape, heightmap.shape)
        self.assertEqual(multidirectional.dtype, np.float32)
        self.assertGreater(
            float(multidirectional.mean()),
            float(opposing_single_light.mean()),
        )


if __name__ == "__main__":
    unittest.main()
