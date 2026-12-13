"""Local interactive web studio for terrain base-map styling and export."""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.parse
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from config import TerrainConfig
from main import generate_heightmap, prepare_run, save_heightmap
from render.map_renderer import (
    HAND_DRAWN_PALETTES,
    RELIEF_PALETTES,
    HandDrawnStyleConfig,
    ReliefStyleConfig,
    render_base_layer_png_bytes,
    render_hand_drawn_png_bytes,
    render_linework_layer_png_bytes,
    render_soft_relief_png_bytes,
    render_vectors_svg,
)


PREVIEW_MAX_EXTENT = 720
MAX_CACHE_ENTRIES = 10


def _downsample_heightmap(
    heightmap: NDArray[np.float32],
    max_extent: int,
) -> NDArray[np.float32]:
    """Bilinearly resample a heightmap for fast preview without modifying source data."""

    height, width = heightmap.shape
    longest = max(height, width)
    if longest <= max_extent:
        return heightmap

    scale = max_extent / float(longest)
    target_height = max(2, round(height * scale))
    target_width = max(2, round(width * scale))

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
    resampled = top * (1.0 - wy) + bottom * wy
    return np.asarray(resampled, dtype=np.float32)


def _list_saved_heightmaps(output_root: Path) -> list[dict[str, Any]]:
    """Discover existing heightmap.npy runs under ``output_root``."""

    if not output_root.exists():
        return []

    saved: list[dict[str, Any]] = []
    for run_dir in sorted(output_root.iterdir(), key=lambda p: p.name, reverse=True):
        if not run_dir.is_dir():
            continue
        heightmap_path = run_dir / "heightmap.npy"
        if not heightmap_path.is_file():
            continue
        width: int | None = None
        height: int | None = None
        metadata_path = run_dir / "metadata.json"
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                width = int(metadata.get("width", 0)) or None
                height = int(metadata.get("height", 0)) or None
            except (OSError, ValueError, TypeError):
                pass
        if width is None or height is None:
            try:
                array = np.load(heightmap_path, mmap_mode="r", allow_pickle=False)
                if array.ndim == 2:
                    height, width = int(array.shape[0]), int(array.shape[1])
            except (OSError, ValueError):
                continue
        saved.append(
            {
                "name": run_dir.name,
                "width": width,
                "height": height,
                "path": f"{run_dir.name}/heightmap.npy",
            }
        )
    return saved


def _build_palette_catalog() -> dict[str, list[dict[str, Any]]]:
    soft_labels = {
        "swiss_sage": ("瑞士灰绿", "低饱和自然规划图"),
        "arch_paper": ("建筑白模纸", "极浅暖纸 · 极适合二次手绘"),
        "mist_slate": ("清冷雾蓝", "现代数字地图基调"),
    }
    hand_labels = {
        "ink_gouache": ("复古水粉地质", "暖纸水粉 + 粗粝墨线与排线"),
        "woodblock_indigo": ("版画靛蓝赭石", "矿石靛蓝 + 焦赭高地"),
    }

    soft_items = []
    for name, palette in RELIEF_PALETTES.items():
        title, subtitle = soft_labels.get(name, (name, ""))
        soft_items.append(
            {
                "name": name,
                "title": title,
                "subtitle": subtitle,
                "swatches": list(palette.colors),
                "accent": palette.major_contour_color,
            }
        )

    hand_items = []
    for name, palette in HAND_DRAWN_PALETTES.items():
        title, subtitle = hand_labels.get(name, (name, ""))
        hand_items.append(
            {
                "name": name,
                "title": title,
                "subtitle": subtitle,
                "swatches": list(palette.band_colors),
                "accent": palette.major_ink_color,
            }
        )

    return {
        "soft_relief": soft_items,
        "hand_drawn": hand_items,
    }


def _parse_terrain_config(raw: dict[str, Any]) -> TerrainConfig:
    return TerrainConfig(
        seed=int(raw.get("seed", 20260811)),
        width=int(raw.get("width", 1280)),
        height=int(raw.get("height", 960)),
        base_frequency=int(raw.get("base_frequency", 2)),
        octaves=int(raw.get("octaves", 6)),
        persistence=float(raw.get("persistence", 0.5)),
        lacunarity=float(raw.get("lacunarity", 2.0)),
    )


def _parse_style_config(
    style_mode: str,
    raw: dict[str, Any],
) -> ReliefStyleConfig | HandDrawnStyleConfig:
    if style_mode == "soft_relief":
        defaults = ReliefStyleConfig().to_dict()
        merged = {**defaults, **{k: raw[k] for k in defaults if k in raw}}
        return ReliefStyleConfig(
            palette=str(merged["palette"]),
            azimuth=float(merged["azimuth"]),
            altitude=float(merged["altitude"]),
            relief_exaggeration=float(merged["relief_exaggeration"]),
            macro_blend=float(merged["macro_blend"]),
            macro_sigma_fraction=float(merged["macro_sigma_fraction"]),
            ambient_strength=float(merged["ambient_strength"]),
            shadow_strength=float(merged["shadow_strength"]),
            highlight_strength=float(merged["highlight_strength"]),
            interval=float(merged["interval"]),
            major_interval=float(merged["major_interval"]),
            minor_linewidth=float(merged["minor_linewidth"]),
            major_linewidth=float(merged["major_linewidth"]),
            contour_alpha=float(merged["contour_alpha"]),
            contour_smoothing=float(merged["contour_smoothing"]),
            min_contour_length=float(merged["min_contour_length"]),
            sea_level=float(merged["sea_level"]),
            river_density=float(merged["river_density"]),
        )
    if style_mode == "hand_drawn":
        defaults = HandDrawnStyleConfig().to_dict()
        merged = {**defaults, **{k: raw[k] for k in defaults if k in raw}}
        return HandDrawnStyleConfig(
            palette=str(merged["palette"]),
            azimuth=float(merged["azimuth"]),
            altitude=float(merged["altitude"]),
            relief_exaggeration=float(merged["relief_exaggeration"]),
            shadow_strength=float(merged["shadow_strength"]),
            hatch_strength=float(merged["hatch_strength"]),
            paper_grain=float(merged["paper_grain"]),
            ink_roughness=float(merged["ink_roughness"]),
            seed=int(merged["seed"]),
            interval=float(merged["interval"]),
            major_interval=float(merged["major_interval"]),
            minor_linewidth=float(merged["minor_linewidth"]),
            major_linewidth=float(merged["major_linewidth"]),
            sea_level=float(merged["sea_level"]),
            river_density=float(merged["river_density"]),
        )
    raise ValueError("style_mode must be soft_relief or hand_drawn")


class StudioService:
    """Thread-safe terrain cache, renderer, and exporter backing the web UI."""

    def __init__(self, output_dir: Path, static_dir: Path) -> None:
        self.output_dir = output_dir.resolve()
        self.static_dir = static_dir.resolve()
        self._cache: OrderedDict[tuple[Any, ...], NDArray[np.float32]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._render_lock = threading.Lock()

    def get_state(self) -> dict[str, Any]:
        return {
            "palettes": _build_palette_catalog(),
            "defaults": {
                "terrain": TerrainConfig(
                    seed=20260811,
                    width=1280,
                    height=960,
                    base_frequency=2,
                    octaves=6,
                    persistence=0.5,
                    lacunarity=2.0,
                ).to_dict(),
                "soft_relief": ReliefStyleConfig().to_dict(),
                "hand_drawn": HandDrawnStyleConfig().to_dict(),
            },
            "saved_heightmaps": _list_saved_heightmaps(self.output_dir),
        }

    def _cache_get(self, key: tuple[Any, ...]) -> NDArray[np.float32] | None:
        with self._cache_lock:
            value = self._cache.get(key)
            if value is not None:
                self._cache.move_to_end(key)
            return value

    def _cache_put(self, key: tuple[Any, ...], value: NDArray[np.float32]) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)

    def _resolve_saved_heightmap_path(self, saved_name: str) -> Path:
        if not saved_name or "/" in saved_name or "\\" in saved_name or ".." in saved_name:
            raise ValueError("invalid saved heightmap name")
        candidate = (self.output_dir / saved_name / "heightmap.npy").resolve()
        if not candidate.is_relative_to(self.output_dir):
            raise ValueError("saved heightmap path escapes output directory")
        if not candidate.is_file():
            raise ValueError(f"saved heightmap not found: {saved_name}")
        return candidate

    def _load_heightmap_for_request(
        self,
        payload: dict[str, Any],
        *,
        for_preview: bool,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        source = str(payload.get("source", "generate"))
        if source == "saved":
            saved_name = str(payload.get("saved_name", ""))
            heightmap_path = self._resolve_saved_heightmap_path(saved_name)
            mtime_ns = heightmap_path.stat().st_mtime_ns
            cache_key = ("saved", saved_name, mtime_ns, for_preview)
            cached = self._cache_get(cache_key)
            if cached is None:
                loaded = np.load(heightmap_path, allow_pickle=False)
                if not isinstance(loaded, np.ndarray) or loaded.ndim != 2:
                    raise ValueError("heightmap file must contain a 2D NumPy array")
                heightmap = np.asarray(loaded, dtype=np.float32)
                if for_preview:
                    heightmap = _downsample_heightmap(heightmap, PREVIEW_MAX_EXTENT)
                self._cache_put(cache_key, heightmap)
            else:
                heightmap = cached
            info = {"source": "saved", "saved_name": saved_name}
            return heightmap, info

        if source == "generate":
            terrain_config = _parse_terrain_config(payload.get("terrain", {}))
            if for_preview:
                longest = max(terrain_config.width, terrain_config.height)
                if longest > PREVIEW_MAX_EXTENT:
                    scale = PREVIEW_MAX_EXTENT / float(longest)
                    render_config = TerrainConfig(
                        seed=terrain_config.seed,
                        width=max(2, round(terrain_config.width * scale)),
                        height=max(2, round(terrain_config.height * scale)),
                        base_frequency=terrain_config.base_frequency,
                        octaves=terrain_config.octaves,
                        persistence=terrain_config.persistence,
                        lacunarity=terrain_config.lacunarity,
                    )
                else:
                    render_config = terrain_config
            else:
                render_config = terrain_config

            cache_key = (
                "generate",
                render_config.seed,
                render_config.width,
                render_config.height,
                render_config.base_frequency,
                render_config.octaves,
                render_config.persistence,
                render_config.lacunarity,
            )
            cached = self._cache_get(cache_key)
            if cached is None:
                heightmap = generate_heightmap(render_config)
                self._cache_put(cache_key, heightmap)
            else:
                heightmap = cached
            info = {"source": "generate", "terrain": terrain_config.to_dict()}
            return heightmap, info

        raise ValueError("source must be generate or saved")

    def render_png(self, payload: dict[str, Any]) -> tuple[bytes, tuple[int, int], float]:
        started = time.perf_counter()
        style_mode = str(payload.get("style_mode", "soft_relief"))
        style_config = _parse_style_config(style_mode, payload.get("style", {}))
        for_preview = bool(payload.get("preview", True))
        heightmap, _ = self._load_heightmap_for_request(payload, for_preview=for_preview)

        with self._render_lock:
            if isinstance(style_config, ReliefStyleConfig):
                png_bytes = render_soft_relief_png_bytes(
                    heightmap,
                    config=style_config,
                    fast_png=for_preview,
                )
            else:
                png_bytes = render_hand_drawn_png_bytes(
                    heightmap,
                    config=style_config,
                    fast_png=for_preview,
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        height, width = heightmap.shape
        return png_bytes, (width, height), elapsed_ms

    def export_high_res(self, payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        style_mode = str(payload.get("style_mode", "soft_relief"))
        style_config = _parse_style_config(style_mode, payload.get("style", {}))
        heightmap, source_info = self._load_heightmap_for_request(
            payload,
            for_preview=False,
        )

        if source_info["source"] == "saved":
            run_name = str(source_info["saved_name"])
            run_dir = (self.output_dir / run_name).resolve()
            if not run_dir.is_relative_to(self.output_dir):
                raise ValueError("export path escapes output directory")
            heightmap_saved = False
        else:
            terrain_config = _parse_terrain_config(payload.get("terrain", {}))
            metadata_path = prepare_run(terrain_config, self.output_dir)
            run_dir = metadata_path.parent
            run_name = run_dir.name
            save_heightmap(heightmap, run_dir)
            heightmap_saved = True

        export_layers = bool(payload.get("export_layers", False))
        with self._render_lock:
            if isinstance(style_config, ReliefStyleConfig):
                png_bytes = render_soft_relief_png_bytes(heightmap, config=style_config)
                file_stem = f"terrain_map_soft_{style_config.palette}"
            else:
                png_bytes = render_hand_drawn_png_bytes(heightmap, config=style_config)
                file_stem = f"terrain_map_hand_drawn_{style_config.palette}"

            base_bytes: bytes | None = None
            linework_bytes: bytes | None = None
            svg_text: str | None = None
            if export_layers:
                base_bytes = render_base_layer_png_bytes(
                    heightmap,
                    style_mode=style_mode,
                    config=style_config,
                )
                linework_bytes = render_linework_layer_png_bytes(
                    heightmap,
                    style_mode=style_mode,
                    config=style_config,
                )
                svg_text = render_vectors_svg(
                    heightmap,
                    style_mode=style_mode,
                    config=style_config,
                )

        png_path = run_dir / f"{file_stem}.png"
        png_path.write_bytes(png_bytes)

        layer_exports: dict[str, dict[str, str]] = {}
        if export_layers and base_bytes is not None and linework_bytes is not None and svg_text is not None:
            base_path = run_dir / f"{file_stem}_base.png"
            linework_path = run_dir / f"{file_stem}_linework.png"
            svg_path = run_dir / f"{file_stem}_vectors.svg"
            base_path.write_bytes(base_bytes)
            linework_path.write_bytes(linework_bytes)
            svg_path.write_text(svg_text, encoding="utf-8")
            for key, path_obj in (
                ("base_png", base_path),
                ("linework_png", linework_path),
                ("vectors_svg", svg_path),
            ):
                rel = f"{run_name}/{path_obj.name}"
                layer_exports[key] = {
                    "path": str(path_obj),
                    "relative": rel,
                    "download_url": f"/api/download?file={urllib.parse.quote(rel)}",
                }

        style_metadata = {
            "style_mode": style_mode,
            "style": style_config.to_dict(),
            "source": source_info,
            "dimensions": {
                "width": int(heightmap.shape[1]),
                "height": int(heightmap.shape[0]),
            },
        }
        style_json_path = run_dir / f"{file_stem}.style.json"
        style_json_path.write_text(
            json.dumps(style_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        relative_png = f"{run_name}/{png_path.name}"
        return {
            "png_path": str(png_path),
            "style_path": str(style_json_path),
            "relative_png": relative_png,
            "download_url": f"/api/download?file={urllib.parse.quote(relative_png)}",
            "layers": layer_exports,
            "width": int(heightmap.shape[1]),
            "height": int(heightmap.shape[0]),
            "heightmap_saved": heightmap_saved,
            "elapsed_ms": round(elapsed_ms, 1),
            "saved_heightmaps": _list_saved_heightmaps(self.output_dir),
        }

    def resolve_download_file(self, relative_file: str) -> Path:
        if not relative_file or ".." in relative_file:
            raise ValueError("invalid download file path")
        candidate = (self.output_dir / relative_file).resolve()
        if not candidate.is_relative_to(self.output_dir) or not candidate.is_file():
            raise ValueError("requested file not found")
        if candidate.suffix.lower() not in {".png", ".svg", ".json"}:
            raise ValueError("only PNG, SVG, and JSON files can be downloaded")
        return candidate


def _make_handler(service: StudioService) -> type[BaseHTTPRequestHandler]:
    class StudioRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 2_000_000:
                raise ValueError("request body must be non-empty JSON")
            raw = self.rfile.read(content_length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON payload must be an object")
            return parsed

        def do_GET(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            if parsed_url.path in {"/", "/index.html"}:
                index_path = service.static_dir / "index.html"
                if not index_path.is_file():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "studio/index.html not found"},
                    )
                    return
                body = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed_url.path == "/api/state":
                self._send_json(HTTPStatus.OK, service.get_state())
                return

            if parsed_url.path == "/api/download":
                query = urllib.parse.parse_qs(parsed_url.query)
                relative_file = query.get("file", [""])[0]
                try:
                    file_path = service.resolve_download_file(relative_file)
                except ValueError as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                body = file_path.read_bytes()
                suffix = file_path.suffix.lower()
                if suffix == ".png":
                    content_type = "image/png"
                elif suffix == ".svg":
                    content_type = "image/svg+xml; charset=utf-8"
                else:
                    content_type = "application/json; charset=utf-8"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{file_path.name}"',
                )
                self.end_headers()
                self.wfile.write(body)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})

        def do_POST(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            try:
                payload = self._read_json_body()
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                return

            if parsed_url.path == "/api/render":
                try:
                    png_bytes, (width, height), elapsed_ms = service.render_png(payload)
                except (OSError, ValueError, TypeError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Image-Width", str(width))
                self.send_header("X-Image-Height", str(height))
                self.send_header("X-Render-Ms", f"{elapsed_ms:.1f}")
                self.end_headers()
                self.wfile.write(png_bytes)
                return

            if parsed_url.path == "/api/export":
                try:
                    result = service.export_high_res(payload)
                except (OSError, ValueError, TypeError) as error:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})

    return StudioRequestHandler


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    output_dir: Path = Path("output"),
    static_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured local HTTP server for the terrain map studio."""

    resolved_static = (
        static_dir
        if static_dir is not None
        else Path(__file__).resolve().parent / "studio"
    )
    service = StudioService(output_dir=output_dir, static_dir=resolved_static)
    return ThreadingHTTPServer((host, port), _make_handler(service))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the local interactive terrain base-map studio."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="bind TCP port (default: 8765)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="directory for saved heightmaps and exported maps (default: output)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="do not automatically open the browser on startup",
    )
    return parser


def _bind_with_fallback(
    host: str,
    requested_port: int,
    *,
    output_dir: Path,
) -> ThreadingHTTPServer:
    """Bind to ``requested_port``, falling back if Windows reserves or occupies it."""

    candidates: list[int] = [requested_port]
    if requested_port != 0:
        for fallback in (18765, 28765, 38765, 0):
            if fallback not in candidates:
                candidates.append(fallback)

    last_error: OSError | None = None
    for candidate in candidates:
        try:
            server = create_studio_server(
                host=host,
                port=candidate,
                output_dir=output_dir,
            )
            if candidate != requested_port:
                actual_port = server.server_address[1]
                print(
                    f"Port {requested_port} is unavailable on this machine; "
                    f"using port {actual_port} instead."
                )
            return server
        except OSError as error:
            last_error = error
    assert last_error is not None
    raise last_error


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    server = _bind_with_fallback(
        host=args.host,
        requested_port=args.port,
        output_dir=args.output_dir,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"
    print(f"Terrain Map Studio running at {url}")
    print("Press Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
