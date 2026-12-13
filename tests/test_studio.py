from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from studio import create_studio_server


class StudioServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self._temp_dir.name) / "output"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.server = create_studio_server(
            host="127.0.0.1",
            port=0,
            output_dir=self.output_dir,
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3)
        self._temp_dir.cleanup()

    def _post_json(
        self,
        path: str,
        payload: dict[str, object],
    ) -> tuple[int, dict[str, str], bytes]:
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(request) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
            return response.status, headers, response.read()

    def test_serves_studio_html_and_state_catalog(self) -> None:
        with self._opener.open(f"{self.base_url}/") as response:
            html = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("等高线底图工坊", html)

        with self._opener.open(f"{self.base_url}/api/state") as response:
            self.assertEqual(response.status, 200)
            state = json.loads(response.read().decode("utf-8"))

        soft_names = [item["name"] for item in state["palettes"]["soft_relief"]]
        hand_names = [item["name"] for item in state["palettes"]["hand_drawn"]]
        self.assertEqual(soft_names, ["swiss_sage", "arch_paper", "mist_slate"])
        self.assertEqual(hand_names, ["ink_gouache", "woodblock_indigo"])

    def test_renders_both_soft_relief_and_hand_drawn_routes_in_memory(self) -> None:
        terrain_payload = {
            "seed": 1234,
            "width": 120,
            "height": 90,
            "base_frequency": 2,
            "octaves": 4,
            "persistence": 0.5,
            "lacunarity": 2.0,
        }

        for style_mode, palette in (
            ("soft_relief", "swiss_sage"),
            ("soft_relief", "arch_paper"),
            ("hand_drawn", "ink_gouache"),
            ("hand_drawn", "woodblock_indigo"),
        ):
            with self.subTest(style_mode=style_mode, palette=palette):
                status, headers, body = self._post_json(
                    "/api/render",
                    {
                        "source": "generate",
                        "terrain": terrain_payload,
                        "style_mode": style_mode,
                        "style": {"palette": palette},
                        "preview": True,
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(headers["content-type"], "image/png")
                self.assertTrue(body.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(headers["x-image-width"], "120")
                self.assertEqual(headers["x-image-height"], "90")

    def test_exports_generated_and_saved_maps_and_blocks_path_traversal(self) -> None:
        status, _, body = self._post_json(
            "/api/export",
            {
                "source": "generate",
                "terrain": {
                    "seed": 7777,
                    "width": 100,
                    "height": 80,
                    "base_frequency": 2,
                    "octaves": 4,
                    "persistence": 0.5,
                    "lacunarity": 2.0,
                },
                "style_mode": "hand_drawn",
                "style": {"palette": "ink_gouache"},
            },
        )
        self.assertEqual(status, 200)
        exported = json.loads(body.decode("utf-8"))
        self.assertEqual(exported["width"], 100)
        self.assertEqual(exported["height"], 80)
        self.assertTrue(exported["heightmap_saved"])
        self.assertTrue(Path(exported["png_path"]).is_file())
        self.assertTrue(Path(exported["style_path"]).is_file())

        # Saved heightmap should remain intact when re-exported in another style.
        npy_path = self.output_dir / "7777" / "heightmap.npy"
        original_npy = npy_path.read_bytes()
        status2, _, body2 = self._post_json(
            "/api/export",
            {
                "source": "saved",
                "saved_name": "7777",
                "style_mode": "soft_relief",
                "style": {"palette": "arch_paper"},
            },
        )
        self.assertEqual(status2, 200)
        exported2 = json.loads(body2.decode("utf-8"))
        self.assertFalse(exported2["heightmap_saved"])
        self.assertEqual(npy_path.read_bytes(), original_npy)

        # Download endpoint should serve the exported PNG cleanly.
        with self._opener.open(
            f"{self.base_url}{exported2['download_url']}"
        ) as download_response:
            self.assertEqual(download_response.status, 200)
            self.assertTrue(download_response.read().startswith(b"\x89PNG\r\n\x1a\n"))

        # Path traversal must be rejected.
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._opener.open(f"{self.base_url}/api/download?file=../studio.py")
        self.assertEqual(ctx.exception.code, 400)

    def test_layered_export_produces_base_png_transparent_linework_and_svg(
        self,
    ) -> None:
        status, _, body = self._post_json(
            "/api/export",
            {
                "source": "generate",
                "terrain": {
                    "seed": 8888,
                    "width": 120,
                    "height": 90,
                    "base_frequency": 2,
                    "octaves": 4,
                    "persistence": 0.5,
                    "lacunarity": 2.0,
                },
                "style_mode": "soft_relief",
                "style": {
                    "palette": "swiss_sage",
                    "sea_level": 0.30,
                    "river_density": 0.55,
                },
                "export_layers": True,
            },
        )
        self.assertEqual(status, 200)
        exported = json.loads(body.decode("utf-8"))
        layers = exported["layers"]
        self.assertIn("base_png", layers)
        self.assertIn("linework_png", layers)
        self.assertIn("vectors_svg", layers)

        base_path = Path(layers["base_png"]["path"])
        linework_path = Path(layers["linework_png"]["path"])
        svg_path = Path(layers["vectors_svg"]["path"])
        self.assertTrue(base_path.is_file())
        self.assertTrue(linework_path.is_file())
        self.assertTrue(svg_path.is_file())

        svg_text = svg_path.read_text(encoding="utf-8")
        self.assertIn('viewBox="0 0 120 90"', svg_text)
        self.assertIn('id="major-contours"', svg_text)
        self.assertIn('id="shoreline"', svg_text)

        # SVG download endpoint should return image/svg+xml.
        with self._opener.open(
            f"{self.base_url}{layers['vectors_svg']['download_url']}"
        ) as svg_response:
            self.assertEqual(svg_response.status, 200)
            self.assertIn("image/svg+xml", svg_response.headers["Content-Type"])


if __name__ == "__main__":
    unittest.main()
