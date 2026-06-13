"""Minimal TCP/JSON client for the UE_Bridge plugin (NDJSON over TCP)."""

from __future__ import annotations

import base64
import json
import math
import os
import random
import socket
import struct
import time
import zlib
import binascii
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

try:
    import numpy as _np  # type: ignore
    from PIL import Image as _PILImage  # type: ignore
    _HAVE_FAST_IMG = True
except ImportError:
    _np = None
    _PILImage = None
    _HAVE_FAST_IMG = False

try:
    from scipy.ndimage import label as _scipy_label  # type: ignore
    from scipy.ndimage import binary_dilation as _scipy_dilate  # type: ignore
    _HAVE_SCIPY = True
except ImportError:
    _scipy_label = None
    _scipy_dilate = None
    _HAVE_SCIPY = False

DEFAULT_CC_TOLERANCE = 2

DEFAULT_RGB_CAMERA_ID = "RGBSceneCapture2D"
DEFAULT_SEG_CAMERA_ID = "SegSceneCapture2D"
DEFAULT_DEPTH_CAMERA_ID = "DepthSceneCapture2D"
DEFAULT_RENDER_DIR = Path.home() / "ue_renders"
STAND = "Stand"
CROUCH = "Crouch"
PRONE = "Prone"
WALK = "Walk"
RUN = "Run"

_GENERAL = "/Game/Characters/mw_characters/general_characters"

SWAT_GUY_BP = "/Game/Characters/mw_characters/military_person/swat_guy_BP.swat_guy_BP_C"
LEONARD_BP = f"{_GENERAL}/Leonard/Leonard_BP.Leonard_BP_C"
REMY_BP = f"{_GENERAL}/Remy/Remy_BP.Remy_BP_C"
MARTHA_BP = f"{_GENERAL}/Martha/Martha_BP.Martha_BP_C"
MEGAN_BP = f"{_GENERAL}/Megan/Megan_BP.Megan_BP_C"
CH33_BP = f"{_GENERAL}/CH33/CH33_BP.CH33_BP_C"

# Speed-driven characters (Leonard/Remy/Martha/Megan/CH33) have no MovementState
# enum: their Walk/Run is chosen by the AnimBP from speed (below/above ~150).
# We keep speeds clearly off the 150 boundary so the transition never loops.
_SPEED_DRIVEN_POSTURES = [
    (None, "walk_speed"),
    (None, "run_speed"),
]

CHARACTER_TYPES: list[dict[str, Any]] = [
    {
        "name": "swat_guy",
        "blueprint": SWAT_GUY_BP,
        "mesh": None,
        "postures": [
            (STAND, "walk_speed"),
            (STAND, "run_speed"),
            (CROUCH, "crouch_speed"),
            (PRONE, "prone_speed"),
        ],
    },
    {"name": "leonard", "blueprint": LEONARD_BP, "mesh": None, "postures": _SPEED_DRIVEN_POSTURES},
    {"name": "remy", "blueprint": REMY_BP, "mesh": None, "postures": _SPEED_DRIVEN_POSTURES},
    {"name": "martha", "blueprint": MARTHA_BP, "mesh": None, "postures": _SPEED_DRIVEN_POSTURES},
    {"name": "ch33", "blueprint": CH33_BP, "mesh": None, "postures": _SPEED_DRIVEN_POSTURES},
    {"name": "megan", "blueprint": MEGAN_BP, "mesh": None, "postures": _SPEED_DRIVEN_POSTURES},
]


def _postures_for_type(c: "UEBridgeClient", char_type: dict[str, Any]) -> list[tuple[str | None, float]]:
    return [(state, float(getattr(c, speed_attr))) for state, speed_attr in char_type["postures"]]


def _largest_component_bbox(
    mask,
    min_area: int = 4,
    tolerance: int = DEFAULT_CC_TOLERANCE,
) -> tuple[int, int, int, int, int, int] | None:
    """Find largest connected component of ``mask`` (numpy bool/uint).

    ``tolerance`` is the maximum Chebyshev-distance gap (in pixels) that still
    counts as connected. ``tolerance=0`` means standard 8-connectivity (only
    immediate neighbors); ``tolerance=2`` bridges gaps up to 2 pixels (helps
    with aliasing splitting a character into fragments). The reported bbox/area
    are always measured on the original mask pixels, not the bridged pixels.

    Returns (x_min, y_min, x_max, y_max, area, num_components) or None if no
    component meets ``min_area``. Uses scipy if available, else an iterative
    flood fill with an expanded neighborhood.
    """
    assert _np is not None
    mask = _np.ascontiguousarray(mask, dtype=_np.uint8)
    if mask.sum() == 0:
        return None

    if _HAVE_SCIPY:
        assert _scipy_label is not None
        if tolerance > 0:
            assert _scipy_dilate is not None
            size = 2 * tolerance + 1
            structure = _np.ones((size, size), dtype=bool)
            grouping_mask = _scipy_dilate(mask.astype(bool), structure=structure)
        else:
            grouping_mask = mask.astype(bool)
        labels, n_components = _scipy_label(
            grouping_mask, structure=_np.ones((3, 3), dtype=_np.uint8)
        )
        if n_components == 0:
            return None
        # Count only original-mask pixels under each label.
        labels_in_mask = _np.where(mask > 0, labels, 0)
        counts = _np.bincount(labels_in_mask.ravel(), minlength=n_components + 1)
        counts[0] = 0
        if counts.max() < min_area:
            return None
        largest = int(counts.argmax())
        ys, xs = _np.where(labels_in_mask == largest)
        eligible_components = int((counts >= min_area).sum())
        return (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max()),
            int(counts[largest]),
            eligible_components,
        )

    height, width = mask.shape
    # Expand neighborhood radius for numpy-only fallback.
    radius = max(1, 1 + tolerance)
    visited = _np.zeros_like(mask, dtype=_np.uint8)
    best: tuple[int, int, int, int, int] | None = None
    eligible = 0
    ys_all, xs_all = _np.where(mask > 0)
    coords = list(zip(ys_all.tolist(), xs_all.tolist()))
    for sy, sx in coords:
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = 1
        area = 1
        x_min = x_max = sx
        y_min = y_max = sy
        while stack:
            y, x = stack.pop()
            if x < x_min: x_min = x
            if x > x_max: x_max = x
            if y < y_min: y_min = y
            if y > y_max: y_max = y
            for dy in range(-radius, radius + 1):
                ny = y + dy
                if ny < 0 or ny >= height:
                    continue
                for dx in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = x + dx
                    if nx < 0 or nx >= width:
                        continue
                    if not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = 1
                        area += 1
                        stack.append((ny, nx))
        if area >= min_area:
            eligible += 1
            if best is None or area > best[0]:
                best = (area, x_min, y_min, x_max, y_max)
    if best is None:
        return None
    return (best[1], best[2], best[3], best[4], best[0], eligible)


def _largest_component_bbox_py(
    mask_pixels: "bytearray",
    width: int,
    height: int,
    min_area: int = 4,
    tolerance: int = DEFAULT_CC_TOLERANCE,
) -> tuple[int, int, int, int, int, int] | None:
    """Pure-Python flood-fill fallback for when numpy is unavailable.

    ``tolerance`` widens the neighborhood radius so small gaps in the mask
    don't split a character into fragments.
    """
    radius = max(1, 1 + tolerance)
    visited = bytearray(width * height)
    best: tuple[int, int, int, int, int] | None = None
    eligible = 0
    for i in range(width * height):
        if not mask_pixels[i] or visited[i]:
            continue
        stack = [i]
        visited[i] = 1
        area = 1
        sx = i % width
        sy = i // width
        x_min = x_max = sx
        y_min = y_max = sy
        while stack:
            idx = stack.pop()
            x = idx % width
            y = idx // width
            if x < x_min: x_min = x
            if x > x_max: x_max = x
            if y < y_min: y_min = y
            if y > y_max: y_max = y
            for dy in range(-radius, radius + 1):
                ny = y + dy
                if ny < 0 or ny >= height:
                    continue
                row = ny * width
                for dx in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = x + dx
                    if nx < 0 or nx >= width:
                        continue
                    nidx = row + nx
                    if not visited[nidx] and mask_pixels[nidx]:
                        visited[nidx] = 1
                        area += 1
                        stack.append(nidx)
        if area >= min_area:
            eligible += 1
            if best is None or area > best[0]:
                best = (area, x_min, y_min, x_max, y_max)
    if best is None:
        return None
    return (best[1], best[2], best[3], best[4], best[0], eligible)


def resolve_render_base_dir(output_dir: str | Path | None = None) -> Path:
    """Root directory for ``run_NNNN`` folders (local disk, not iCloud by default)."""
    if output_dir is not None:
        base = Path(output_dir).expanduser()
    else:
        env = os.environ.get("UE_RENDER_DIR")
        base = Path(env).expanduser() if env else DEFAULT_RENDER_DIR
    base.mkdir(parents=True, exist_ok=True)
    return base


class UEBridgeClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        timeout_s: float = 5.0,
        output_dir: str | Path | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._timeout_s = timeout_s
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._next_id = 1
        self._capture_idx = 0
        self._render_base_dir = resolve_render_base_dir(output_dir)
        self._run_dir = self._create_next_run_dir()
        # Keep walk + jitter (default ±50) under the speed-driven AnimBP's ~150
        # walk/run threshold, and run + jitter safely above it.
        self.walk_speed = 90.0
        self.run_speed = 300.0
        self.crouch_speed = 75.0
        self.prone_speed = 50.0

    def connect(self) -> None:
        try:
            s = socket.create_connection((self._host, self._port), timeout=self._timeout_s)
        except ConnectionRefusedError as e:
            raise ConnectionRefusedError(
                f"{e}. Nothing is accepting TCP on {self._host}:{self._port}. "
                "Fully quit and reopen the Unreal editor (so UE_Bridge loads), then check "
                "Window → Developer Tools → Output Log for the line: UE_Bridge: listening on 0.0.0.0:..."
            ) from e
        s.settimeout(self._timeout_s)
        self._sock = s
        self._buf.clear()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                self._buf.clear()

    def __enter__(self) -> "UEBridgeClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def reconnect(self, *, attempts: int = 3, delay_s: float = 2.0) -> None:
        """Re-establish the TCP socket after a drop (bounded retries)."""
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                self.close()
                self.connect()
                return
            except (ConnectionError, OSError, ConnectionRefusedError) as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    break
                print(
                    f"reconnect attempt {attempt + 1}/{attempts} failed: {exc}; "
                    f"retrying in {delay_s:.1f}s"
                )
                time.sleep(delay_s)
        raise ConnectionError(f"reconnect failed after {attempts} attempts: {last_exc}")

    def _request_once(self, cmd: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("not connected")

        req: dict[str, Any] = {"id": self._next_id, "cmd": cmd}
        self._next_id += 1
        if args is not None:
            req["args"] = args

        payload = json.dumps(req, separators=(",", ":")) + "\n"
        self._sock.sendall(payload.encode("utf-8"))

        while True:
            line = self._read_line()
            if line is None:
                raise ConnectionError("connection closed before response")
            msg = json.loads(line.decode("utf-8"))
            if msg.get("id") == req["id"]:
                return msg

    def request(self, cmd: str, args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return self._request_once(cmd, args)
            except (ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt == 0:
                    print(f"socket error during {cmd}: {exc}; reconnecting...")
                    self.reconnect()
                    continue
                raise
        raise ConnectionError(f"request {cmd} failed after reconnect: {last_exc}")

    def request_with_timeout(self, cmd: str, args: Optional[dict[str, Any]] = None, timeout_s: float = 30.0) -> dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("not connected")
        previous_timeout = self._sock.gettimeout()
        self._sock.settimeout(timeout_s)
        try:
            return self.request(cmd, args)
        finally:
            self._sock.settimeout(previous_timeout)

    def get_bridge_version(self) -> str:
        resp = self.request("get_bridge_version")
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_bridge_version_failed"))
        version = resp.get("bridge_version")
        if not isinstance(version, str) or not version:
            raise RuntimeError("missing_bridge_version")
        return version

    def spawn_character(
        self,
        character_id: str,
        location: list[float],
        blueprint: str | None = None,
        mesh: str | None = None,
        yaw: float | None = None,
        scale: float | None = None,
    ) -> dict[str, Any]:
        if len(location) != 3:
            raise ValueError("location must be [x, y, z]")
        args: dict[str, Any] = {
            "character_id": character_id,
            "location": [float(coord) for coord in location],
        }
        if blueprint:
            args["blueprint"] = blueprint
        if mesh:
            args["mesh"] = mesh
        if yaw is not None:
            args["yaw"] = float(yaw)
        if scale is not None:
            args["scale"] = float(scale)
        return self.request("spawn_character", args)

    def move_character_to_location(self, character_id: str, location: list[float]) -> dict[str, Any]:
        if len(location) != 3:
            raise ValueError("location must be [x, y, z]")
        return self.request(
            "move_character",
            {
                "character_id": character_id,
                "location": [float(coord) for coord in location],
            },
        )

    def set_character_movement_state(self, character_id: str, movement_state: str) -> dict[str, Any]:
        return self.request(
            "set_character_movement_state",
            {
                "character_id": character_id,
                "movement_state": movement_state,
            },
        )

    def get_character_movement_state(self, character_id: str) -> str:
        resp = self.request(
            "get_character_movement_state",
            {
                "character_id": character_id,
            },
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_character_movement_state_failed"))
        movement_state = resp.get("movement_state")
        if not isinstance(movement_state, str) or not movement_state:
            raise RuntimeError("missing_movement_state")
        return movement_state

    def set_character_speed(self, character_id: str, speed: float) -> dict[str, Any]:
        return self.request(
            "set_character_speed",
            {
                "character_id": character_id,
                "speed": float(speed),
            },
        )

    def get_character_location(self, character_id: str) -> list[float]:
        resp = self.request(
            "get_character_location",
            {"character_id": character_id},
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_character_location_failed"))
        location = resp.get("location")
        if not isinstance(location, list) or len(location) != 3:
            raise RuntimeError("missing_location")
        return [float(coord) for coord in location]

    def destroy_character(self, character_id: str) -> dict[str, Any]:
        resp = self.request("destroy_character", {"character_id": character_id})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "destroy_character_failed"))
        return resp

    def list_characters(self) -> list[dict[str, Any]]:
        resp = self.request("list_characters")
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "list_characters_failed"))
        characters = resp.get("characters", [])
        if not isinstance(characters, list):
            raise RuntimeError("missing_characters")
        return characters

    def set_character_location(
        self,
        character_id: str,
        location: list[float],
        rotation: list[float] | None = None,
    ) -> dict[str, Any]:
        if len(location) != 3:
            raise ValueError("location must be [x, y, z]")
        args: dict[str, Any] = {
            "character_id": character_id,
            "location": [float(coord) for coord in location],
        }
        if rotation is not None:
            if len(rotation) != 3:
                raise ValueError("rotation must be [pitch, yaw, roll]")
            args["rotation"] = [float(coord) for coord in rotation]
        resp = self.request("set_character_location", args)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_character_location_failed"))
        return resp

    def get_character_rotation(self, character_id: str) -> list[float]:
        resp = self.request(
            "get_character_rotation",
            {"character_id": character_id},
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_character_rotation_failed"))
        rotation = resp.get("rotation")
        if not isinstance(rotation, list) or len(rotation) != 3:
            raise RuntimeError("missing_rotation")
        return [float(coord) for coord in rotation]

    def set_character_rotation(self, character_id: str, rotation: list[float]) -> dict[str, Any]:
        if len(rotation) != 3:
            raise ValueError("rotation must be [pitch, yaw, roll]")
        resp = self.request(
            "set_character_rotation",
            {
                "character_id": character_id,
                "rotation": [float(coord) for coord in rotation],
            },
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_character_rotation_failed"))
        return resp

    def get_character_state(self, character_id: str) -> dict[str, Any]:
        resp = self.request(
            "get_character_state",
            {"character_id": character_id},
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_character_state_failed"))
        return resp

    def get_positions_in_camera_view(
        self,
        camera_id: str = DEFAULT_RGB_CAMERA_ID,
        min_distance: float = 300.0,
        max_distance: float = 2000.0,
        count: int = 6,
        spread: float = 0.8,
        vertical_spread_deg: float = 10.0,
        trace_extent_cm: float = 200000.0,
    ) -> list[list[float]]:
        resp = self.request(
            "get_positions_in_camera_view",
            {
                "camera_id": camera_id,
                "min_distance": float(min_distance),
                "max_distance": float(max_distance),
                "count": int(count),
                "spread": float(spread),
                "vertical_spread_deg": float(vertical_spread_deg),
                "trace_extent_cm": float(trace_extent_cm),
            },
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_positions_in_camera_view_failed"))
        return [[float(c) for c in p] for p in resp.get("positions", [])]

    def get_positions_in_radius(
        self,
        center: list[float],
        max_radius: float,
        min_radius: float = 0.0,
        count: int = 6,
        trace_extent_cm: float = 200000.0,
    ) -> list[list[float]]:
        if len(center) != 3:
            raise ValueError("center must be [x, y, z]")
        resp = self.request(
            "get_positions_in_radius",
            {
                "center": [float(coord) for coord in center],
                "max_radius": float(max_radius),
                "min_radius": float(min_radius),
                "count": int(count),
                "trace_extent_cm": float(trace_extent_cm),
            },
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_positions_in_radius_failed"))
        return [[float(c) for c in p] for p in resp.get("positions", [])]

    def get_camera_pose(self, camera_id: str = DEFAULT_RGB_CAMERA_ID) -> dict[str, Any]:
        resp = self.request("get_camera_pose", {"camera_id": camera_id})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_camera_pose_failed"))
        return resp

    def set_camera_pose(
        self,
        camera_id: str = DEFAULT_RGB_CAMERA_ID,
        location: list[float] | None = None,
        rotation: list[float] | None = None,
        fov: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"camera_id": camera_id}
        if location is not None:
            if len(location) != 3:
                raise ValueError("location must be [x, y, z]")
            args["location"] = [float(coord) for coord in location]
        if rotation is not None:
            if len(rotation) != 3:
                raise ValueError("rotation must be [pitch, yaw, roll]")
            args["rotation"] = [float(coord) for coord in rotation]
        if fov is not None:
            args["fov"] = float(fov)
        resp = self.request("set_camera_pose", args)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_camera_pose_failed"))
        return resp

    def line_trace(
        self,
        start: list[float],
        end: list[float],
        channel: str = "WorldStatic",
    ) -> dict[str, Any]:
        if len(start) != 3 or len(end) != 3:
            raise ValueError("start and end must be [x, y, z]")
        resp = self.request(
            "line_trace",
            {
                "start": [float(coord) for coord in start],
                "end": [float(coord) for coord in end],
                "channel": channel,
            },
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "line_trace_failed"))
        return resp

    def set_random_seed(self, seed: int | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if seed is not None:
            args["seed"] = int(seed)
        resp = self.request("set_random_seed", args if args else None)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_random_seed_failed"))
        return resp

    def set_paused(self, paused: bool) -> dict[str, Any]:
        resp = self.request("set_paused", {"paused": bool(paused)})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_paused_failed"))
        return resp

    def set_sun_lighting(
        self,
        pitch: float | None = None,
        yaw: float | None = None,
        intensity: float | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if pitch is not None:
            args["pitch"] = float(pitch)
        if yaw is not None:
            args["yaw"] = float(yaw)
        if intensity is not None:
            args["intensity"] = float(intensity)
        if temperature is not None:
            args["temperature"] = float(temperature)
        resp = self.request("set_sun_lighting", args if args else None)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_sun_lighting_failed"))
        return resp

    def get_sun_lighting(self) -> dict[str, Any]:
        """Read the directional light's current rotation/intensity/temperature.

        Calls set_sun_lighting with no args (bridge >= 0.7.8 treats this as a
        read-only query) so callers can apply a small *relative* time-of-day
        jitter anchored to the level's authored sun.
        """
        resp = self.request("set_sun_lighting", None)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_sun_lighting_failed"))
        return resp

    def set_sky(
        self,
        fog_density: float | None = None,
        sky_light_intensity: float | None = None,
        rayleigh_scattering_scale: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if fog_density is not None:
            args["fog_density"] = float(fog_density)
        if sky_light_intensity is not None:
            args["sky_light_intensity"] = float(sky_light_intensity)
        if rayleigh_scattering_scale is not None:
            args["rayleigh_scattering_scale"] = float(rayleigh_scattering_scale)
        resp = self.request("set_sky", args if args else None)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_sky_failed"))
        return resp

    def set_capture_post_process(
        self,
        camera_id: str = DEFAULT_RGB_CAMERA_ID,
        exposure: float | None = None,
        contrast: float | None = None,
        saturation: float | None = None,
        white_balance_temp: float | None = None,
        white_balance_tint: float | None = None,
        vignette: float | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"camera_id": camera_id}
        if exposure is not None:
            args["exposure"] = float(exposure)
        if contrast is not None:
            args["contrast"] = float(contrast)
        if saturation is not None:
            args["saturation"] = float(saturation)
        if white_balance_temp is not None:
            args["white_balance_temp"] = float(white_balance_temp)
        if white_balance_tint is not None:
            args["white_balance_tint"] = float(white_balance_tint)
        if vignette is not None:
            args["vignette"] = float(vignette)
        resp = self.request("set_capture_post_process", args)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "set_capture_post_process_failed"))
        return resp

    def capture_rgb(
        self,
        camera_id: str = DEFAULT_RGB_CAMERA_ID,
        save_path: str | None = None,
        include_bytes: bool = False,
        save_in_ue: bool = True,
    ) -> dict[str, Any]:
        out_path = Path(save_path) if save_path else self._resolve_capture_path("rgb", None)
        args: dict[str, Any] = {"camera_id": camera_id}
        if save_in_ue:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            args["save_path"] = str(out_path.resolve())

        resp = self.request_with_timeout("capture_rgb", args, timeout_s=30.0)
        if not resp.get("ok"):
            return resp
        if "saved_path" in resp and save_in_ue:
            if include_bytes:
                image_bytes = Path(resp["saved_path"]).read_bytes()
                resp["image_bytes"] = image_bytes
            else:
                resp["image_bytes_len"] = Path(resp["saved_path"]).stat().st_size
            return resp

        image_bytes = base64.b64decode(resp["data"])
        resp.pop("data", None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(image_bytes)
        resp["saved_path"] = str(out_path.resolve())
        if include_bytes:
            resp["image_bytes"] = image_bytes
        else:
            resp["image_bytes_len"] = len(image_bytes)
        return resp

    def capture_segmentation(
        self,
        camera_id: str = DEFAULT_SEG_CAMERA_ID,
        save_path: str | None = None,
        include_bytes: bool = False,
        save_in_ue: bool = True,
        colorize: bool = True,
        refresh_scene_stencils: bool = True,
    ) -> dict[str, Any]:
        out_path = Path(save_path) if save_path else self._resolve_capture_path("seg", None)
        args: dict[str, Any] = {"camera_id": camera_id}
        if save_in_ue:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            args["save_path"] = str(out_path.resolve())
        if refresh_scene_stencils:
            # Keep semantic stencil classes up to date before each seg capture.
            self.refresh_scene_stencils()

        resp = self.request_with_timeout("capture_segmentation", args, timeout_s=30.0)
        if not resp.get("ok"):
            return resp
        if "saved_path" in resp and save_in_ue:
            seg_path = Path(resp["saved_path"])
            if colorize:
                color_path = self._colorized_seg_path(seg_path)
                self._colorize_segmentation_png(seg_path, color_path)
                resp["saved_color_path"] = str(color_path.resolve())
            if include_bytes:
                image_bytes = seg_path.read_bytes()
                resp["image_bytes"] = image_bytes
            else:
                resp["image_bytes_len"] = seg_path.stat().st_size
            return resp

        image_bytes = base64.b64decode(resp["data"])
        resp.pop("data", None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(image_bytes)
        resp["saved_path"] = str(out_path.resolve())
        if colorize:
            color_path = self._colorized_seg_path(out_path)
            self._colorize_segmentation_png(out_path, color_path)
            resp["saved_color_path"] = str(color_path.resolve())
        if include_bytes:
            resp["image_bytes"] = image_bytes
        else:
            resp["image_bytes_len"] = len(image_bytes)
        return resp

    def capture_depth(
        self,
        camera_id: str = DEFAULT_DEPTH_CAMERA_ID,
        save_path: str | None = None,
        include_bytes: bool = False,
        save_in_ue: bool = True,
        colorize: bool = True,
        max_depth_cm: float = 65535.0,
    ) -> dict[str, Any]:
        out_path = Path(save_path) if save_path else self._resolve_capture_path("depth", None)
        args: dict[str, Any] = {"camera_id": camera_id}
        if save_in_ue:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            args["save_path"] = str(out_path.resolve())

        resp = self.request_with_timeout("capture_depth", args, timeout_s=30.0)
        if not resp.get("ok"):
            return resp
        diag = resp.get("diag")
        if diag:
            print(
                "depth diag:",
                f"path={diag.get('readback_path')}",
                f"rt_fmt={diag.get('rt_pixel_format_name')}",
                f"raw_R min/max/mean={diag.get('raw_r_min'):.3f}/{diag.get('raw_r_max'):.3f}/{diag.get('raw_r_mean'):.3f}",
                f"nonzero={diag.get('nonzero_count')}/{diag.get('pixel_count')}",
            )
        if "saved_path" in resp and save_in_ue:
            depth_path = Path(resp["saved_path"])
            if colorize:
                color_path = self._colorized_depth_path(depth_path)
                self._colorize_depth_png(depth_path, color_path, max_depth_cm=max_depth_cm)
                resp["saved_color_path"] = str(color_path.resolve())
            if include_bytes:
                image_bytes = depth_path.read_bytes()
                resp["image_bytes"] = image_bytes
            else:
                resp["image_bytes_len"] = depth_path.stat().st_size
            return resp

        image_bytes = base64.b64decode(resp["data"])
        resp.pop("data", None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(image_bytes)
        resp["saved_path"] = str(out_path.resolve())
        if colorize:
            color_path = self._colorized_depth_path(out_path)
            self._colorize_depth_png(out_path, color_path, max_depth_cm=max_depth_cm)
            resp["saved_color_path"] = str(color_path.resolve())
        if include_bytes:
            resp["image_bytes"] = image_bytes
        else:
            resp["image_bytes_len"] = len(image_bytes)
        return resp

    def get_stencil_map(self) -> dict[str, int]:
        resp = self.request("get_stencil_map")
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "get_stencil_map_failed"))
        return resp.get("mapping", {})

    def refresh_scene_stencils(self) -> dict[str, int]:
        resp = self.request("refresh_scene_stencils")
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "refresh_scene_stencils_failed"))
        return self.get_stencil_map()

    def list_cameras(self) -> list[dict[str, Any]]:
        resp = self.request("list_cameras")
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "list_cameras_failed"))
        return resp.get("cameras", [])

    def debug_segmentation_info(self, camera_id: str = DEFAULT_SEG_CAMERA_ID) -> dict[str, Any]:
        resp = self.request("debug_segmentation_info", {"camera_id": camera_id})
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "debug_segmentation_info_failed"))
        return resp.get("info", {})

    def _read_line(self) -> Optional[bytes]:
        assert self._sock is not None
        while True:
            i = self._buf.find(b"\n")
            if i != -1:
                line = bytes(self._buf[:i])
                del self._buf[: i + 1]
                return line
            try:
                chunk = self._sock.recv(4096)
            except TimeoutError as e:
                raise TimeoutError(
                    "Timed out waiting for UE_Bridge response. "
                    "Large captures can take longer; increase timeout or lower render target resolution."
                ) from e
            if not chunk:
                return None
            self._buf.extend(chunk)

    def _create_next_run_dir(self) -> Path:
        base_dir = self._render_base_dir
        base_dir.mkdir(parents=True, exist_ok=True)

        max_idx = -1
        for path in base_dir.iterdir():
            if not path.is_dir() or not path.name.startswith("run_"):
                continue
            suffix = path.name.removeprefix("run_")
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))

        run_dir = base_dir / f"run_{max_idx + 1:04d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _resolve_capture_path(self, prefix: str, save_path: str | None) -> Path:
        if save_path:
            return Path(save_path)
        self._capture_idx += 1
        return self._run_dir / f"{prefix}_{self._capture_idx:04d}.png"

    def _colorized_seg_path(self, seg_path: Path) -> Path:
        stem = seg_path.stem
        if stem.startswith("seg_"):
            stem = "seg_color_" + stem.removeprefix("seg_")
        else:
            stem = f"{stem}_color"
        return seg_path.with_name(stem + seg_path.suffix)

    def _colorized_depth_path(self, depth_path: Path) -> Path:
        stem = depth_path.stem
        if stem == "depth":
            stem = "depth_color"
        elif stem.startswith("depth_"):
            stem = "depth_color_" + stem.removeprefix("depth_")
        else:
            stem = f"{stem}_color"
        return depth_path.with_name(stem + depth_path.suffix)

    def _depth_palette_color(self, t: float) -> tuple[int, int, int]:
        t = max(0.0, min(1.0, t))
        stops = (
            (0.0, (30, 30, 120)),
            (0.25, (0, 180, 220)),
            (0.5, (60, 200, 80)),
            (0.75, (240, 220, 40)),
            (1.0, (220, 40, 40)),
        )
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t <= t1:
                if t1 <= t0:
                    return c1
                u = (t - t0) / (t1 - t0)
                return (
                    int(c0[0] + (c1[0] - c0[0]) * u),
                    int(c0[1] + (c1[1] - c0[1]) * u),
                    int(c0[2] + (c1[2] - c0[2]) * u),
                )
        return stops[-1][1]

    def _colorize_depth_png(
        self,
        src_path: Path,
        dst_path: Path,
        max_depth_cm: float = 65535.0,
        auto_range: bool = True,
        low_percentile: float = 2.0,
        high_percentile: float = 98.0,
        gamma: float = 0.5,
    ) -> None:
        if _HAVE_FAST_IMG:
            self._colorize_depth_png_fast(
                src_path,
                dst_path,
                max_depth_cm=max_depth_cm,
                auto_range=auto_range,
                low_percentile=low_percentile,
                high_percentile=high_percentile,
                gamma=gamma,
            )
            return
        width, height, gray16 = self._read_png_gray16(src_path)
        if auto_range:
            nonzero = [v for v in gray16 if v > 0]
            if nonzero:
                nonzero_sorted = sorted(nonzero)
                lo_idx = int(len(nonzero_sorted) * (low_percentile / 100.0))
                hi_idx = min(len(nonzero_sorted) - 1, int(len(nonzero_sorted) * (high_percentile / 100.0)))
                lo = float(nonzero_sorted[lo_idx])
                hi = float(nonzero_sorted[hi_idx])
            else:
                lo, hi = 0.0, max(1.0, max_depth_cm)
        else:
            lo, hi = 0.0, max(1.0, max_depth_cm)
        span = max(1.0, hi - lo)
        colored = bytearray(width * height * 3)
        for i, depth_val in enumerate(gray16):
            if depth_val <= 0:
                colored[i * 3] = 0
                colored[i * 3 + 1] = 0
                colored[i * 3 + 2] = 0
                continue
            t = (depth_val - lo) / span
            t = max(0.0, min(1.0, t))
            if gamma != 1.0:
                t = t ** gamma
            r, g, b = self._depth_palette_color(t)
            out_i = i * 3
            colored[out_i] = r
            colored[out_i + 1] = g
            colored[out_i + 2] = b
        self._write_png_rgb8(dst_path, width, height, colored)

    def _colorize_depth_png_fast(
        self,
        src_path: Path,
        dst_path: Path,
        max_depth_cm: float = 65535.0,
        auto_range: bool = True,
        low_percentile: float = 2.0,
        high_percentile: float = 98.0,
        gamma: float = 0.5,
    ) -> None:
        assert _np is not None and _PILImage is not None
        with _PILImage.open(src_path) as im:
            if im.mode != "I;16":
                im = im.convert("I;16")
            arr = _np.asarray(im).astype(_np.float32)
        valid_mask = arr > 0
        if auto_range and valid_mask.any():
            valid = arr[valid_mask]
            lo = float(_np.percentile(valid, low_percentile))
            hi = float(_np.percentile(valid, high_percentile))
        else:
            lo, hi = 0.0, max(1.0, max_depth_cm)
        span = max(1.0, hi - lo)
        t = _np.clip((arr - lo) / span, 0.0, 1.0)
        if gamma != 1.0:
            t = t ** gamma
        stops_t = _np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=_np.float32)
        stops_rgb = _np.array(
            [
                [30, 30, 120],
                [0, 180, 220],
                [60, 200, 80],
                [240, 220, 40],
                [220, 40, 40],
            ],
            dtype=_np.float32,
        )
        flat = t.ravel()
        r = _np.interp(flat, stops_t, stops_rgb[:, 0]).reshape(t.shape)
        g = _np.interp(flat, stops_t, stops_rgb[:, 1]).reshape(t.shape)
        b = _np.interp(flat, stops_t, stops_rgb[:, 2]).reshape(t.shape)
        out = _np.stack([r, g, b], axis=-1).astype(_np.uint8)
        out[~valid_mask] = 0
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        _PILImage.fromarray(out, mode="RGB").save(dst_path, format="PNG")

    def _read_png_gray16(self, path: Path) -> tuple[int, int, list[int]]:
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG file: {path}")

        pos = 8
        width = height = None
        bit_depth = color_type = None
        idat = bytearray()
        while pos < len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            pos += 4
            chunk_type = data[pos : pos + 4]
            pos += 4
            chunk_data = data[pos : pos + length]
            pos += length
            pos += 4  # crc
            if chunk_type == b"IHDR":
                width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk_data)
            elif chunk_type == b"IDAT":
                idat.extend(chunk_data)
            elif chunk_type == b"IEND":
                break

        if width is None or height is None or bit_depth != 16 or color_type != 0:
            raise ValueError(
                f"Unsupported PNG format in {path} (bit_depth={bit_depth}, color_type={color_type}); "
                "expected 16-bit grayscale"
            )

        channels = 2  # two bytes per pixel for filter
        raw = zlib.decompress(bytes(idat))
        stride = width * channels
        out: list[int] = []

        in_pos = 0
        prev = bytearray(stride)
        for _y in range(height):
            filt = raw[in_pos]
            in_pos += 1
            row = bytearray(raw[in_pos : in_pos + stride])
            in_pos += stride
            self._unfilter_row(row, prev, channels, filt)
            for x in range(width):
                hi = row[x * 2]
                lo = row[x * 2 + 1]
                out.append((hi << 8) | lo)
            prev = row

        return width, height, out

    def _palette_color(self, seg_id: int) -> tuple[int, int, int]:
        if seg_id == 0:
            return (0, 0, 0)
        # Deterministic vivid pseudo-color from ID.
        r = (seg_id * 73 + 41) % 256
        g = (seg_id * 151 + 97) % 256
        b = (seg_id * 199 + 53) % 256
        if r == 0 and g == 0 and b == 0:
            return (255, 0, 255)
        return (r, g, b)

    def extract_bboxes_from_seg(
        self,
        seg_path: Path | str,
        characters: list[dict[str, Any]] | None = None,
        min_component_area: int = 1,
        tolerance: int = DEFAULT_CC_TOLERANCE,
    ) -> dict[str, Any]:
        """Compute per-character bounding boxes (in image pixel coords) from a seg PNG.

        Uses connected-components labeling per stencil ID and returns the bbox of the
        largest component, ignoring stray noise pixels that would otherwise inflate the
        box. Components smaller than ``min_component_area`` pixels are ignored entirely.

        Args:
            seg_path: path to the seg.png produced by capture_segmentation (R channel = stencil id).
            characters: list of dicts from list_characters() (must contain character_id + stencil_id).
                        If None, queries list_characters() now.
            min_component_area: minimum pixel count for a component to be considered.

        Returns:
            dict with keys:
              width, height,
              bboxes: { character_id: { stencil_id, x_min, y_min, x_max, y_max, w, h,
                                        area, total_pixels, num_components } }
            Characters with no visible pixels (or only sub-threshold noise) are omitted.
        """
        seg_path = Path(seg_path)
        if characters is None:
            characters = self.list_characters()

        char_lookup: dict[int, str] = {}
        for entry in characters:
            cid = entry.get("character_id")
            sid = entry.get("stencil_id")
            if cid is None or sid is None:
                continue
            char_lookup[int(sid)] = str(cid)

        if _HAVE_FAST_IMG:
            assert _np is not None and _PILImage is not None
            with _PILImage.open(seg_path) as im:
                arr = _np.asarray(im.convert("RGBA"))
            seg = arr[..., 0]
            height, width = seg.shape
            bboxes: dict[str, Any] = {}
            for sid, cid in char_lookup.items():
                mask = seg == sid
                total_pixels = int(mask.sum())
                if total_pixels == 0:
                    continue
                comp_box = _largest_component_bbox(
                    mask, min_area=min_component_area, tolerance=tolerance
                )
                if comp_box is None:
                    continue
                x_min, y_min, x_max, y_max, area, num_components = comp_box
                bboxes[cid] = {
                    "stencil_id": sid,
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                    "w": x_max - x_min + 1,
                    "h": y_max - y_min + 1,
                    "area": area,
                    "total_pixels": total_pixels,
                    "num_components": num_components,
                }
            return {"width": int(width), "height": int(height), "bboxes": bboxes}

        # Slow fallback: load via stdlib, then run connected components.
        width, height, pixels = self._read_png_rgba8(seg_path)
        bboxes = {}
        for sid, cid in char_lookup.items():
            mask_pixels = bytearray(width * height)
            total_pixels = 0
            for i in range(width * height):
                if pixels[i * 4] == sid:
                    mask_pixels[i] = 1
                    total_pixels += 1
            if total_pixels == 0:
                continue
            comp_box = _largest_component_bbox_py(
                mask_pixels, width, height,
                min_area=min_component_area, tolerance=tolerance,
            )
            if comp_box is None:
                continue
            x_min, y_min, x_max, y_max, area, num_components = comp_box
            bboxes[cid] = {
                "stencil_id": sid,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "w": x_max - x_min + 1,
                "h": y_max - y_min + 1,
                "area": area,
                "total_pixels": total_pixels,
                "num_components": num_components,
            }
        return {"width": width, "height": height, "bboxes": bboxes}

    def _colorize_segmentation_png(self, src_path: Path, dst_path: Path) -> None:
        if _HAVE_FAST_IMG:
            self._colorize_segmentation_png_fast(src_path, dst_path)
            return
        width, height, pixels = self._read_png_rgba8(src_path)
        colored = bytearray(width * height * 3)
        for i in range(width * height):
            seg_id = pixels[i * 4]  # grayscale ID lives in R (same as G/B)
            r, g, b = self._palette_color(seg_id)
            out_i = i * 3
            colored[out_i] = r
            colored[out_i + 1] = g
            colored[out_i + 2] = b
        self._write_png_rgb8(dst_path, width, height, colored)

    def _colorize_segmentation_png_fast(self, src_path: Path, dst_path: Path) -> None:
        assert _np is not None and _PILImage is not None
        with _PILImage.open(src_path) as im:
            arr = _np.asarray(im.convert("RGBA"))
        seg = arr[..., 0]
        seg32 = seg.astype(_np.uint32)
        r = ((seg32 * 73 + 41) % 256).astype(_np.uint8)
        g = ((seg32 * 151 + 97) % 256).astype(_np.uint8)
        b = ((seg32 * 199 + 53) % 256).astype(_np.uint8)
        zero_mask = seg == 0
        r[zero_mask] = 0
        g[zero_mask] = 0
        b[zero_mask] = 0
        nonzero_black = (~zero_mask) & (r == 0) & (g == 0) & (b == 0)
        r[nonzero_black] = 255
        g[nonzero_black] = 0
        b[nonzero_black] = 255
        out = _np.stack([r, g, b], axis=-1)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        _PILImage.fromarray(out, mode="RGB").save(dst_path, format="PNG")

    def _read_png_rgba8(self, path: Path) -> tuple[int, int, bytearray]:
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG file: {path}")

        pos = 8
        width = height = None
        bit_depth = color_type = None
        idat = bytearray()
        while pos < len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            pos += 4
            chunk_type = data[pos : pos + 4]
            pos += 4
            chunk_data = data[pos : pos + length]
            pos += length
            pos += 4  # crc
            if chunk_type == b"IHDR":
                width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", chunk_data)
            elif chunk_type == b"IDAT":
                idat.extend(chunk_data)
            elif chunk_type == b"IEND":
                break

        if width is None or height is None or bit_depth != 8 or color_type not in (2, 6):
            raise ValueError(f"Unsupported PNG format in {path} (bit_depth={bit_depth}, color_type={color_type})")

        channels = 3 if color_type == 2 else 4
        raw = zlib.decompress(bytes(idat))
        stride = width * channels
        out = bytearray(width * height * 4)

        in_pos = 0
        prev = bytearray(stride)
        for y in range(height):
            filt = raw[in_pos]
            in_pos += 1
            row = bytearray(raw[in_pos : in_pos + stride])
            in_pos += stride
            self._unfilter_row(row, prev, channels, filt)
            for x in range(width):
                src = x * channels
                dst = (y * width + x) * 4
                out[dst] = row[src]
                out[dst + 1] = row[src + 1]
                out[dst + 2] = row[src + 2]
                out[dst + 3] = 255 if channels == 3 else row[src + 3]
            prev = row

        return width, height, out

    def _unfilter_row(self, row: bytearray, prev: bytearray, bpp: int, filt: int) -> None:
        if filt == 0:
            return
        if filt == 1:  # Sub
            for i in range(bpp, len(row)):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
            return
        if filt == 2:  # Up
            for i in range(len(row)):
                row[i] = (row[i] + prev[i]) & 0xFF
            return
        if filt == 3:  # Average
            for i in range(len(row)):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                row[i] = (row[i] + ((left + up) // 2)) & 0xFF
            return
        if filt == 4:  # Paeth
            for i in range(len(row)):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
            return
        raise ValueError(f"Unsupported PNG filter type: {filt}")

    def _write_png_rgb8(self, path: Path, width: int, height: int, rgb: bytearray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sig = b"\x89PNG\r\n\x1a\n"
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # RGB8

        stride = width * 3
        raw = bytearray()
        for y in range(height):
            raw.append(0)  # filter type 0
            s = y * stride
            raw.extend(rgb[s : s + stride])
        idat = zlib.compress(bytes(raw), level=6)

        def chunk(typ: bytes, payload: bytes) -> bytes:
            crc = binascii.crc32(typ)
            crc = binascii.crc32(payload, crc) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + typ + payload + struct.pack(">I", crc)

        png = sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
        path.write_bytes(png)

    def move_character(self, character_id: str, waypoint: list[float], speed: float, movement_state: str | None) -> dict[str, Any]:
        # Some characters (e.g. the shared X_BP / Leonard / Remy rig) have no
        # explicit MovementState enum — their Walk/Run states are driven purely
        # by speed in the anim state machine. For those, reading/setting the
        # state raises movement_state_enum_not_found; degrade to speed-only so
        # large-scale runs with mixed character types don't crash.
        if movement_state is not None:
            try:
                curr_movement_state = self.get_character_movement_state(character_id)
                if curr_movement_state != movement_state:
                    self.set_character_movement_state(character_id, movement_state)
                    self.set_character_speed(character_id, 0.0)
                    time.sleep(1.0)
            except RuntimeError as exc:
                if "movement_state_enum_not_found" not in str(exc):
                    raise

        self.set_character_speed(character_id, speed)
        return self.move_character_to_location(character_id, waypoint)
    
    def bound(self, character_id: str, waypoint: list[float]) -> dict[str, Any]:
        self.move_character(character_id, waypoint, 0.0, STAND)
        self.move_character(character_id, waypoint, self.run_speed, STAND)
        time.sleep(2.0)
        self.move_character(character_id, waypoint, 0.0, PRONE)
        time.sleep(2.0)
        self.move_character(character_id, waypoint, self.crouch_speed, CROUCH)
        time.sleep(2.0)
        self.move_character(character_id, waypoint, 0, CROUCH)

    def move_random(
        self,
        character_id: str,
        waypoint: list[float],
        cycle_s: float = 4.0,
        arrival_radius_cm: float = 150.0,
        speed_jitter: float = 50.0,
        max_cycles: int = 200,
        postures: list[tuple[str, float]] | None = None,
    ) -> dict[str, Any]:
        if len(waypoint) != 3:
            raise ValueError("waypoint must be [x, y, z]")
        if postures is None:
            postures = [
                (STAND, self.walk_speed),
                (STAND, self.run_speed),
                (CROUCH, self.crouch_speed),
                (PRONE, self.prone_speed),
            ]
        last_resp: dict[str, Any] = {}
        self.move_character_to_location(character_id, waypoint)
        for _ in range(max_cycles):
            posture, base_speed = random.choice(postures)
            speed = max(0.0, base_speed + random.uniform(-speed_jitter, speed_jitter))
            last_resp = self.move_character(character_id, waypoint, speed, posture)
            time.sleep(cycle_s)
            # get_character_location avoids the MovementState enum lookup that
            # get_character_state performs (which fails for speed-driven X_BP rigs).
            loc = self.get_character_location(character_id)
            dx = float(loc[0]) - float(waypoint[0])
            dy = float(loc[1]) - float(waypoint[1])
            if (dx * dx + dy * dy) ** 0.5 <= arrival_radius_cm:
                self.set_character_speed(character_id, 0.0)
                return {
                    "ok": True,
                    "arrived": True,
                    "location": [float(c) for c in loc],
                    "last_resp": last_resp,
                }
        self.set_character_speed(character_id, 0.0)
        return {"ok": True, "arrived": False, "last_resp": last_resp}


def _pick_spread_points(pool: list[list[float]], k: int, min_sep_cm: float) -> list[list[float]]:
    shuffled = list(pool)
    random.shuffle(shuffled)
    picked: list[list[float]] = []
    for p in shuffled:
        if all(((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 >= min_sep_cm for q in picked):
            picked.append(p)
            if len(picked) == k:
                return picked
    return picked


def _camera_forward(rotation_pyr: list[float]) -> list[float]:
    pitch_rad = math.radians(rotation_pyr[0])
    yaw_rad = math.radians(rotation_pyr[1])
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return [cp * cy, cp * sy, sp]


def _ground_z_at(
    c: UEBridgeClient,
    x: float,
    y: float,
    search_z: float,
    extent_cm: float = 200000.0,
) -> float | None:
    resp = c.line_trace(
        start=[x, y, search_z + extent_cm],
        end=[x, y, search_z - extent_cm],
        channel="WorldStatic",
    )
    if not resp.get("hit"):
        return None
    impact = resp.get("impact_point")
    if not impact or len(impact) != 3:
        return None
    return float(impact[2])


def _is_ground_hit(resp: dict[str, Any]) -> bool:
    """True if a line-trace hit is the landscape/terrain rather than an obstacle.

    The ground is WorldStatic too, so we must NOT treat hitting it as a tree --
    otherwise every ground-facing camera pose gets rejected. Landscape actors are
    named ``Landscape`` / ``LandscapeStreamingProxy_*``.
    """
    name = f"{resp.get('hit_actor_name', '')} {resp.get('hit_component_name', '')}".lower()
    return "landscape" in name or "terrain" in name


def _camera_pose_has_clearance(
    c: UEBridgeClient,
    location: list[float],
    rotation_pyr: list[float],
    clearance_radius_cm: float = 250.0,
    forward_clearance_cm: float = 2500.0,
) -> bool:
    """Reject camera poses sitting inside / right against trees or foliage.

    The plugin exposes line traces, not shape overlaps, so this fires a few short
    rays around the lens plus one forward ray. A hit only counts as a blocker if
    it's NOT the landscape -- hitting the ground is expected (the camera looks at
    it) and must be ignored, otherwise valid downward poses get thrown out.
    """
    x, y, z = (float(v) for v in location)
    r = float(clearance_radius_cm)
    probes = [
        ([x, y, z], [x + r, y, z]),
        ([x, y, z], [x - r, y, z]),
        ([x, y, z], [x, y + r, z]),
        ([x, y, z], [x, y - r, z]),
        ([x, y, z], [x, y, z + r]),
    ]
    fwd = _camera_forward(rotation_pyr)
    probes.append((
        [x, y, z],
        [
            x + fwd[0] * forward_clearance_cm,
            y + fwd[1] * forward_clearance_cm,
            z + fwd[2] * forward_clearance_cm,
        ],
    ))

    for start, end in probes:
        resp = c.line_trace(start=start, end=end, channel="WorldStatic")
        if resp.get("hit") and not _is_ground_hit(resp):
            actor = str(resp.get("hit_actor_name", ""))
            component = str(resp.get("hit_component_name", ""))
            print(f"camera candidate rejected: nearby {actor}/{component}")
            return False
    return True


def _apply_scene_domain_randomization(
    c: UEBridgeClient,
    camera_id: str = DEFAULT_RGB_CAMERA_ID,
    *,
    base_pose: dict[str, Any] | None = None,
    sun_base_rotation: list[float] | None = None,
    camera_loc_jitter_cm: float = 400.0,
    camera_height_jitter_cm: float = 250.0,
    camera_pitch_jitter_deg: float = 5.0,
    camera_yaw_jitter_deg: float = 8.0,
    camera_roll_jitter_deg: float = 3.0,
    camera_fov_jitter_deg: float = 4.0,
    camera_roam: bool = True,
    camera_roam_radius_cm: float = 30000.0,
    camera_height_range_cm: tuple[float, float] = (70.0, 2200.0),
    camera_look_distance_cm: float = 25000.0,
    camera_max_down_pitch_low_deg: float = 4.0,
    camera_max_down_pitch_high_deg: float = 30.0,
    camera_max_up_pitch_deg: float = 2.0,
    camera_clearance_radius_cm: float = 250.0,
    camera_forward_clearance_cm: float = 2500.0,
    trace_extent_cm: float = 200000.0,
    sun_yaw_jitter_deg: float = 180.0,
    sun_pitch_jitter_deg: float = 10.0,
    sync_camera_ids: tuple[str, ...] = (DEFAULT_SEG_CAMERA_ID, DEFAULT_DEPTH_CAMERA_ID),
    post_process_randomize: bool = True,
    exposure_bias_range_ev: tuple[float, float] = (-0.6, 0.6),
    contrast_range: tuple[float, float] = (0.95, 1.08),
    saturation_range: tuple[float, float] = (0.88, 1.12),
    white_temp_range_k: tuple[float, float] = (5800.0, 7200.0),
    white_tint_range: tuple[float, float] = (-0.04, 0.04),
    vignette_range: tuple[float, float] = (0.0, 0.45),
) -> dict[str, Any]:
    # Per-batch domain randomization applied here:
    #   1. Camera placement: roam to a new vantage point (camera_roam) at
    #      ground+Z, aimed back at the scene -- or, if disabled, jitter the
    #      authored pose. Plus FOV jitter.
    #   2. Time-of-day: rotate the sun (full 360 yaw, moderate pitch). Sun
    #      intensity/temperature are left untouched so brightness stays sane.
    #   3. Post-process: subtle exposure-BIAS / contrast / saturation / white
    #      balance / vignette on the RGB camera only.
    # Sky/fog and *manual* exposure stay disabled -- those are what produced the
    # dark/washed-out frames before.
    #
    # CRITICAL: jitter/roam must be anchored to a FIXED authored baseline, not
    # the live camera. If we read the current pose each batch (which already has
    # the previous batch's jitter baked in) the camera, FOV and sun random-walk
    # away from the authored setup -- the FOV collapses toward ~1deg (telephoto,
    # nothing in frame) and the camera wanders tens of thousands of units across
    # the map, producing empty frames. ``base_pose`` is captured once by the
    # batch driver and passed in so every batch jitters from the same anchor.
    if base_pose is None:
        base_pose = c.get_camera_pose(camera_id=camera_id)
    base_loc = [float(v) for v in base_pose["location"]]
    base_rot = [float(v) for v in base_pose["rotation"]]
    base_fov = float(base_pose.get("fov", 90.0))

    if camera_roam:
        # Roaming placement: move the camera to a fresh vantage point anywhere
        # within camera_roam_radius_cm of its authored spot, sit it at
        # (ground height + a random Z in camera_height_range_cm), then aim it
        # back at the area the level's camera was originally looking at so the
        # action stays framed. Spawns are resampled inside the resulting frustum
        # afterward, so people still land in view.
        base_fwd = _camera_forward(base_rot)
        look_target = [
            base_loc[0] + base_fwd[0] * camera_look_distance_cm,
            base_loc[1] + base_fwd[1] * camera_look_distance_cm,
            base_loc[2] + base_fwd[2] * camera_look_distance_cm,
        ]
        jitter_loc: list[float] | None = None
        jitter_rot: list[float] | None = None
        ground_z = None
        for _ in range(30):
            cand_x = base_loc[0] + random.uniform(-camera_roam_radius_cm, camera_roam_radius_cm)
            cand_y = base_loc[1] + random.uniform(-camera_roam_radius_cm, camera_roam_radius_cm)
            gz = _ground_z_at(c, cand_x, cand_y, base_loc[2], extent_cm=trace_extent_cm)
            if gz is None:
                continue

            cam_z = gz + random.uniform(*camera_height_range_cm)
            dir_x = look_target[0] - cand_x
            dir_y = look_target[1] - cand_y
            dir_z = look_target[2] - cam_z
            look_yaw = math.degrees(math.atan2(dir_y, dir_x))
            look_pitch = math.degrees(math.atan2(dir_z, math.hypot(dir_x, dir_y)))

            # Don't let a near-ground camera tilt steeply downward -- a ground-level
            # cam should look roughly horizontal, while a high cam can look down more.
            # Scale the max downward pitch by how high the camera sits in its band.
            height_above = max(0.0, cam_z - gz)
            h_lo, h_hi = camera_height_range_cm
            denom = max(1.0, h_hi - h_lo)
            height_frac = min(1.0, max(0.0, (height_above - h_lo) / denom))
            max_down = camera_max_down_pitch_low_deg + height_frac * (
                camera_max_down_pitch_high_deg - camera_max_down_pitch_low_deg
            )
            # Pitch is negative looking down, positive looking up. People are always
            # on the ground, so never let the camera look up at the sky: clamp into
            # [-max_down, +max_up]. When the camera roams close to the look target the
            # raw aim pitch can swing wildly (small horizontal distance), so this
            # clamp is what prevents the "camera pointed at the sky" frames.
            look_pitch = min(camera_max_up_pitch_deg, max(look_pitch, -max_down))

            candidate_loc = [cand_x, cand_y, cam_z]
            pitch_with_jitter = look_pitch + random.uniform(
                -camera_pitch_jitter_deg, camera_pitch_jitter_deg
            )
            # Hard ceiling so the pitch jitter itself can't tip it up into the sky.
            pitch_with_jitter = min(camera_max_up_pitch_deg, pitch_with_jitter)
            candidate_rot = [
                pitch_with_jitter,
                look_yaw + random.uniform(-camera_yaw_jitter_deg, camera_yaw_jitter_deg),
                random.uniform(-camera_roll_jitter_deg, camera_roll_jitter_deg),
            ]
            if _camera_pose_has_clearance(
                c,
                location=candidate_loc,
                rotation_pyr=candidate_rot,
                clearance_radius_cm=camera_clearance_radius_cm,
                forward_clearance_cm=camera_forward_clearance_cm,
            ):
                jitter_loc = candidate_loc
                jitter_rot = candidate_rot
                ground_z = gz
                break

        if jitter_loc is None or jitter_rot is None:
            # Couldn't find ground under any sampled XY -- fall back to the
            # authored location's height band so we still vary altitude. This is
            # preferable to failing the whole run, but the log tells us the roam
            # constraints may be too tight for this map.
            print("camera roam fallback: no clear candidate after 30 samples")
            ground_z = base_loc[2] - camera_height_range_cm[0]
            jitter_loc = [
                base_loc[0] + random.uniform(-camera_loc_jitter_cm, camera_loc_jitter_cm),
                base_loc[1] + random.uniform(-camera_loc_jitter_cm, camera_loc_jitter_cm),
                ground_z + random.uniform(*camera_height_range_cm),
            ]
            jitter_rot = [
                base_rot[0] + random.uniform(-camera_pitch_jitter_deg, camera_pitch_jitter_deg),
                base_rot[1] + random.uniform(-camera_yaw_jitter_deg, camera_yaw_jitter_deg),
                base_rot[2] + random.uniform(-camera_roll_jitter_deg, camera_roll_jitter_deg),
            ]
    else:
        jitter_loc = [
            base_loc[0] + random.uniform(-camera_loc_jitter_cm, camera_loc_jitter_cm),
            base_loc[1] + random.uniform(-camera_loc_jitter_cm, camera_loc_jitter_cm),
            base_loc[2] + random.uniform(-camera_height_jitter_cm, camera_height_jitter_cm),
        ]
        # rotation = [pitch, yaw, roll]. Yaw can swing a bit more than pitch
        # (spawns are resampled inside the resulting frustum anyway), and a small
        # roll adds a dutch-angle variation. Set any to 0.0 to lock that axis.
        jitter_rot = [
            base_rot[0] + random.uniform(-camera_pitch_jitter_deg, camera_pitch_jitter_deg),
            base_rot[1] + random.uniform(-camera_yaw_jitter_deg, camera_yaw_jitter_deg),
            base_rot[2] + random.uniform(-camera_roll_jitter_deg, camera_roll_jitter_deg),
        ]
    jitter_fov = max(1.0, base_fov + random.uniform(-camera_fov_jitter_deg, camera_fov_jitter_deg))
    camera = c.set_camera_pose(
        camera_id=camera_id,
        location=jitter_loc,
        rotation=jitter_rot,
        fov=jitter_fov,
    )

    # IMPORTANT: RGB and segmentation (and depth) are separate SceneCapture2D
    # actors. They must share the exact same pose + FOV, otherwise the bboxes
    # computed from seg.png won't line up with the jittered rgb.png. Push the
    # same jittered transform to every companion camera so all captures stay
    # pixel-aligned.
    synced: list[str] = []
    for sync_id in sync_camera_ids:
        try:
            c.set_camera_pose(
                camera_id=sync_id,
                location=jitter_loc,
                rotation=jitter_rot,
                fov=jitter_fov,
            )
            synced.append(sync_id)
        except (RuntimeError, ConnectionError) as exc:
            print(f"camera sync skipped for {sync_id}: {exc}")

    sampled: dict[str, Any] = {
        "camera": {
            "location": camera.get("location"),
            "rotation": camera.get("rotation"),
            "fov": camera.get("fov"),
            "base_fov": base_fov,
            "synced_camera_ids": synced,
        },
    }

    # Time-of-day jitter: read the level's authored sun, nudge it a few degrees.
    # Requires bridge >= 0.7.8 (set_sun_lighting acts as a getter with no args).
    try:
        # Same anchoring rule as the camera: jitter from a fixed authored sun
        # rotation (passed in by the batch driver) so the sun doesn't drift over
        # batches. Fall back to reading the live sun for one-off scenes.
        if sun_base_rotation is not None:
            sun_rot = [float(v) for v in sun_base_rotation]
        else:
            sun = c.get_sun_lighting()
            sun_rot = [float(v) for v in sun.get("rotation", [0.0, 0.0, 0.0])]
        base_pitch, base_yaw = sun_rot[0], sun_rot[1]
        new_pitch = base_pitch + random.uniform(-sun_pitch_jitter_deg, sun_pitch_jitter_deg)
        new_yaw = base_yaw + random.uniform(-sun_yaw_jitter_deg, sun_yaw_jitter_deg)
        sun_applied = c.set_sun_lighting(pitch=new_pitch, yaw=new_yaw)
        sampled["sun"] = {
            "base_rotation": [base_pitch, base_yaw],
            "rotation": sun_applied.get("rotation"),
            "intensity": sun_applied.get("intensity"),
        }
    except (RuntimeError, ConnectionError) as exc:
        # No directional light, or an older bridge without the getter: skip the
        # time-of-day jitter rather than failing the whole scene.
        print(f"time-of-day jitter skipped: {exc}")

    # Camera "quality" randomization: subtle per-batch post-process variation on
    # the RGB camera only (seg/depth must stay untouched). Exposure is applied as
    # an auto-exposure *bias* (EV), NOT manual exposure -- this is what keeps the
    # frame correctly exposed instead of going black like the old exposure DR.
    # Keep the ranges modest so frames stay usable; widen via the args if wanted.
    if post_process_randomize:
        try:
            pp_exposure = random.uniform(*exposure_bias_range_ev)
            pp_contrast = random.uniform(*contrast_range)
            pp_saturation = random.uniform(*saturation_range)
            pp_white_temp = random.uniform(*white_temp_range_k)
            pp_white_tint = random.uniform(*white_tint_range)
            pp_vignette = random.uniform(*vignette_range)
            c.set_capture_post_process(
                camera_id=camera_id,
                exposure=pp_exposure,
                contrast=pp_contrast,
                saturation=pp_saturation,
                white_balance_temp=pp_white_temp,
                white_balance_tint=pp_white_tint,
                vignette=pp_vignette,
            )
            sampled["post_process"] = {
                "exposure_bias_ev": pp_exposure,
                "contrast": pp_contrast,
                "saturation": pp_saturation,
                "white_balance_temp": pp_white_temp,
                "white_balance_tint": pp_white_tint,
                "vignette": pp_vignette,
            }
        except (RuntimeError, ConnectionError) as exc:
            print(f"post-process randomization skipped: {exc}")

    cam = sampled.get("camera", {})
    loc = cam.get("location") or [0, 0, 0]
    print(
        "domain_randomization: "
        f"cam_loc=[{loc[0]:.0f},{loc[1]:.0f},{loc[2]:.0f}] fov={cam.get('fov')}"
    )
    return sampled


def record_multi_agent_scene(
    c: UEBridgeClient,
    camera_id: str = DEFAULT_RGB_CAMERA_ID,
    num_agents: int | None = None,
    spawn_distances_cm: list[float] | None = None,
    spawn_distance_band_cm: float = 2500.0,
    spawn_spread: float = 0.85,
    capture_fps: float = 1.0,
    posture_cycle_s: float = 4.0,
    max_duration_s: float = 60.0,
    arrival_radius_cm: float = 150.0,
    speed_jitter: float = 50.0,
    capsule_z_offset: float = 90.0,
    goal_min_distance: float = 50000.0,
    goal_max_distance: float = 80000.0,
    spread: float = 0.7,
    vertical_spread_deg: float = 8.0,
    trace_extent_cm: float = 200000.0,
    min_sep_cm: float = 5000.0,
    settle_s: float = 3.0,
    character_types: list[dict[str, Any]] | None = None,
    yaw_range: tuple[float, float] = (0.0, 360.0),
    scale_range: tuple[float, float] = (0.95, 1.05),
    domain_randomize: bool = True,
    num_agents_range: tuple[int, int] | None = None,
    spawn_distance_range_cm: tuple[float, float] = (10000.0, 40000.0),
    max_frames: int | None = None,
    frame_idx_start: int = 0,
    batch_idx: int | None = None,
    camera_baseline: dict[str, Any] | None = None,
    sun_baseline: list[float] | None = None,
    save_seg_color: bool = False,
    draw_bbox_overlay: bool = False,
) -> dict[str, Any]:
    # Default lineup: 100m (×2), 200m, 300m, 400m. Each entry is a target
    # camera-space distance for one agent; the actual spawn point is sampled
    # within ±spawn_distance_band_cm of that distance, anywhere inside the
    # camera FOV (FOV is read server-side by get_positions_in_camera_view).
    #
    # If num_agents_range is given (and num_agents / spawn_distances_cm are
    # left default), randomize the agent count per scene and sample each
    # agent's target distance uniformly from spawn_distance_range_cm. This is
    # what makes the *number* of characters vary across batches.
    if num_agents is None and num_agents_range is not None:
        lo, hi = int(num_agents_range[0]), int(num_agents_range[1])
        num_agents = random.randint(min(lo, hi), max(lo, hi))
    if spawn_distances_cm is None:
        if num_agents is not None:
            spawn_distances_cm = [
                random.uniform(*spawn_distance_range_cm) for _ in range(num_agents)
            ]
        else:
            spawn_distances_cm = [10000.0, 10000.0, 20000.0, 30000.0, 40000.0]
    if num_agents is None:
        num_agents = len(spawn_distances_cm)
    if num_agents < 1:
        raise ValueError("num_agents must be >= 1")
    if num_agents != len(spawn_distances_cm):
        if num_agents < len(spawn_distances_cm):
            spawn_distances_cm = spawn_distances_cm[:num_agents]
        else:
            # Extend by repeating the last distance.
            last = spawn_distances_cm[-1] if spawn_distances_cm else 10000.0
            spawn_distances_cm = list(spawn_distances_cm) + [last] * (num_agents - len(spawn_distances_cm))

    if character_types is None:
        character_types = CHARACTER_TYPES

    for entry in c.list_characters():
        cid = entry.get("character_id")
        if cid:
            try:
                c.destroy_character(cid)
            except RuntimeError:
                pass

    c.refresh_scene_stencils()

    domain_sample: dict[str, Any] | None = None
    if domain_randomize:
        domain_sample = _apply_scene_domain_randomization(
            c,
            camera_id=camera_id,
            base_pose=camera_baseline,
            sun_base_rotation=sun_baseline,
        )

    pose = c.get_camera_pose(camera_id=camera_id)
    cam_loc = pose["location"]
    cam_rot = pose["rotation"]
    forward = _camera_forward(cam_rot)
    print(f"camera_loc={cam_loc} camera_rot={cam_rot} forward={forward}")

    spawn_positions: list[list[float]] = []
    for i, target_dist in enumerate(spawn_distances_cm):
        band_min = max(100.0, float(target_dist) - spawn_distance_band_cm)
        band_max = float(target_dist) + spawn_distance_band_cm
        candidates = c.get_positions_in_camera_view(
            camera_id=camera_id,
            min_distance=band_min,
            max_distance=band_max,
            count=24,
            spread=spawn_spread,
            vertical_spread_deg=vertical_spread_deg,
            trace_extent_cm=trace_extent_cm,
        )
        if not candidates:
            raise RuntimeError(
                f"no FOV spawn candidates for agent {i} in band "
                f"[{band_min:.0f}, {band_max:.0f}] cm (FOV too narrow or ground trace missing?)"
            )
        # Pick the first candidate that's at least min_sep_cm away from every
        # already-chosen spawn (lateral separation only — distance bands already
        # provide depth separation). Fall back to the first candidate otherwise.
        chosen = None
        for cand in candidates:
            if all(
                math.hypot(cand[0] - u[0], cand[1] - u[1]) >= min_sep_cm
                for u in spawn_positions
            ):
                chosen = cand
                break
        if chosen is None:
            chosen = candidates[0]
        spawn_positions.append([chosen[0], chosen[1], chosen[2] + capsule_z_offset])

    goal_candidates = c.get_positions_in_camera_view(
        camera_id=camera_id,
        min_distance=goal_min_distance,
        max_distance=goal_max_distance,
        count=max(32, num_agents * 8),
        spread=spread,
        vertical_spread_deg=vertical_spread_deg,
        trace_extent_cm=trace_extent_cm,
    )
    if len(goal_candidates) < num_agents:
        raise RuntimeError(
            f"need {num_agents} goal points in camera view, got {len(goal_candidates)} "
            f"(goal_min_distance={goal_min_distance}, goal_max_distance={goal_max_distance})"
        )
    goal_picks = _pick_spread_points(goal_candidates, num_agents, min_sep_cm=min_sep_cm)
    if len(goal_picks) < num_agents:
        goal_picks = goal_candidates[:num_agents]
    goal_positions = [[p[0], p[1], p[2] + capsule_z_offset] for p in goal_picks]

    agents: list[tuple[str, list[float]]] = []
    spawn_stencil_ids: dict[str, int] = {}
    agent_types: dict[str, dict[str, Any]] = {}
    agent_spawn_meta: dict[str, dict[str, Any]] = {}
    for i, (spawn, goal) in enumerate(zip(spawn_positions, goal_positions)):
        cid = f"agent_{i:02d}"
        char_type = random.choice(character_types)
        agent_yaw = random.uniform(*yaw_range)
        agent_scale = random.uniform(*scale_range)
        spawn_kwargs: dict[str, Any] = {
            "blueprint": char_type["blueprint"],
            "yaw": agent_yaw,
            "scale": agent_scale,
        }
        if char_type.get("mesh"):
            spawn_kwargs["mesh"] = char_type["mesh"]
        spawn_reply = c.spawn_character(cid, spawn, **spawn_kwargs)
        sid = spawn_reply.get("stencil_id")
        if isinstance(sid, (int, float)):
            spawn_stencil_ids[cid] = int(sid)
        agent_types[cid] = char_type
        agent_spawn_meta[cid] = {
            "character_type": char_type["name"],
            "blueprint": char_type["blueprint"],
            "mesh": char_type.get("mesh"),
            "yaw": agent_yaw,
            "scale": agent_scale,
            "stencil_id": sid,
        }
        print(
            f"{cid}: type={char_type['name']} spawn={spawn} goal={goal} "
            f"yaw={agent_yaw:.1f} scale={agent_scale:.3f} stencil_id={sid}"
        )
        agents.append((cid, goal))

    spawn_z_by_cid = {f"agent_{i:02d}": float(p[2]) for i, p in enumerate(spawn_positions)}

    time.sleep(settle_s)
    c.refresh_scene_stencils()

    # Post-settle height check: if gravity is working the capsule should be at
    # roughly the same Z it spawned at (spawn Z already includes the capsule
    # half-height offset). A large positive delta means the actor never settled
    # / is floating; a large negative delta means it fell through the world.
    for cid, _ in agents:
        try:
            loc = c.get_character_location(cid)
        except RuntimeError:
            continue
        dz = float(loc[2]) - spawn_z_by_cid.get(cid, float(loc[2]))
        print(f"  {cid} post_settle_z={float(loc[2]):.1f} (dz_from_spawn={dz:+.1f})")

    arrived = {cid: False for cid, _ in agents}

    def _issue_random_move() -> None:
        for cid, goal in agents:
            if arrived[cid]:
                continue
            try:
                postures = _postures_for_type(c, agent_types[cid])
                posture, base_speed = random.choice(postures)
                speed = max(0.0, base_speed + random.uniform(-speed_jitter, speed_jitter))
                c.move_character(cid, goal, speed, posture)
            except RuntimeError as exc:
                print(f"move skipped for {cid}: {exc}")

    scene_dir = c._run_dir
    frames_written = 0
    frame_idx = frame_idx_start

    start_t = time.monotonic()
    last_posture_switch_t = start_t - posture_cycle_s
    posture_switches = 0
    # Arrival checks issue one blocking socket round-trip per agent, each of
    # which waits on the UE game thread (which is busy rendering the big RGB
    # target). Keep them infrequent so they don't dominate the capture loop --
    # agents walk toward distant goals, so 1 Hz precision isn't needed.
    arrival_check_interval_s = 3.0
    last_arrival_check_t = start_t

    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ue_bridge_post")
    pending: list[Future] = []
    failed_jobs: list[str] = []

    def _drain_pending() -> None:
        # Reap finished futures so the list doesn't grow unbounded; capture errors.
        still: list[Future] = []
        for fut in pending:
            if fut.done():
                try:
                    fut.result()
                except Exception as exc:
                    failed_jobs.append(repr(exc))
            else:
                still.append(fut)
        pending[:] = still

    if spawn_stencil_ids and len(spawn_stencil_ids) == len(agents):
        # Use the stencil ids the plugin handed us at spawn time; this is robust
        # to any later refresh/cleanup churn and guarantees we have an entry per
        # spawned agent (vs. list_characters which can omit briefly-stale ones).
        character_snapshot = [
            {"character_id": cid, "stencil_id": spawn_stencil_ids[cid]}
            for cid, _ in agents
            if cid in spawn_stencil_ids
        ]
    else:
        character_snapshot = c.list_characters()
    print(f"character_snapshot ({len(character_snapshot)}): {character_snapshot}")

    manifest = {
        "batch_idx": batch_idx,
        "agents": agent_spawn_meta,
        "domain_randomization": domain_sample,
        "spawn_distances_cm": spawn_distances_cm,
        "frame_idx_start": frame_idx_start,
        "max_frames": max_frames,
    }
    manifest_name = "scene_manifest.json" if batch_idx is None else f"scene_manifest_batch_{batch_idx:04d}.json"
    (scene_dir / manifest_name).write_text(json.dumps(manifest, indent=2))

    def _submit_colorize_seg(seg_src: Path) -> None:
        dst = c._colorized_seg_path(seg_src)
        pending.append(pool.submit(c._colorize_segmentation_png, seg_src, dst))

    try:
        from draw_bboxes import draw_bboxes_on_frame as _draw_bboxes_on_frame  # type: ignore
    except ImportError:
        _draw_bboxes_on_frame = None

    def _extract_and_save_bboxes(seg_src: Path) -> None:
        result = c.extract_bboxes_from_seg(seg_src, characters=character_snapshot)
        out = seg_src.with_name("bboxes.json")
        out.write_text(json.dumps(result, indent=2))
        # The rgb_bboxes.png overlay is visualization-only and decodes/re-encodes
        # the full-res rgb.png, so it's skipped during data-gen by default.
        if draw_bbox_overlay and _draw_bboxes_on_frame is not None:
            _draw_bboxes_on_frame(seg_src.parent)

    def _submit_bboxes(seg_src: Path) -> None:
        pending.append(pool.submit(_extract_and_save_bboxes, seg_src))

    capture_period_s = 1.0 / max(1e-6, capture_fps)
    print(
        f"capture loop: target_fps={capture_fps:.2f} (~{capture_period_s*1000:.0f} ms/frame), "
        f"fast_img={_HAVE_FAST_IMG}, post_workers={pool._max_workers}, depth=disabled"
    )

    timings_acc = {"rgb": 0.0, "seg": 0.0}
    timings_n = 0

    try:
        while True:
            now = time.monotonic()
            if now - start_t >= max_duration_s:
                break
            if max_frames is not None and frames_written >= max_frames:
                break
            if all(arrived.values()):
                break

            if now - last_posture_switch_t >= posture_cycle_s:
                _issue_random_move()
                last_posture_switch_t = now
                posture_switches += 1

            frame_dir = scene_dir / f"frame_{frame_idx:04d}"
            frame_dir.mkdir(parents=True, exist_ok=True)
            rgb_path = frame_dir / "rgb.png"
            seg_path = frame_dir / "seg.png"

            # Depth capture is intentionally disabled for now. Only RGB + seg are
            # captured on the (serial) bridge socket; everything heavy after that
            # (seg colorization, bbox extraction, overlay drawing) is offloaded to
            # the worker pool so the capture loop isn't blocked on PNG processing.
            t0 = time.monotonic()
            c.capture_rgb(camera_id=camera_id, save_path=str(rgb_path))
            t1 = time.monotonic()
            c.capture_segmentation(
                save_path=str(seg_path),
                colorize=False,
                refresh_scene_stencils=False,
            )
            t2 = time.monotonic()

            # seg_color.png is a visualization-only recolor of the 12MP seg mask;
            # skip it during data-gen (bboxes are derived from raw seg.png anyway).
            if save_seg_color:
                _submit_colorize_seg(seg_path)
            _submit_bboxes(seg_path)
            _drain_pending()

            timings_acc["rgb"] += t1 - t0
            timings_acc["seg"] += t2 - t1
            timings_n += 1
            frames_written += 1

            if frame_idx % max(1, int(capture_fps)) == 0:
                batch_prefix = "" if batch_idx is None else f"batch {batch_idx:04d} "
                print(
                    f"{batch_prefix}frame {frame_idx:04d} -> {frame_dir.name} "
                    f"(rgb={t1-t0:.2f}s seg={t2-t1:.2f}s "
                    f"queued_post={len(pending)})"
                )

            now = time.monotonic()
            if now - last_arrival_check_t >= arrival_check_interval_s:
                last_arrival_check_t = now
                for cid, goal in agents:
                    if arrived[cid]:
                        continue
                    # Use get_character_location (not get_character_state) for the
                    # arrival check: get_character_state reads the MovementState enum
                    # and raises movement_state_enum_not_found for speed-driven rigs
                    # (X_BP / Leonard / Remy). We only need the position here.
                    try:
                        loc = c.get_character_location(cid)
                    except RuntimeError:
                        continue
                    dx = float(loc[0]) - float(goal[0])
                    dy = float(loc[1]) - float(goal[1])
                    if (dx * dx + dy * dy) ** 0.5 <= arrival_radius_cm:
                        arrived[cid] = True
                        c.set_character_speed(cid, 0.0)
                        print(f"{cid} arrived at frame {frame_idx}")

            frame_idx += 1
    finally:
        for cid, _ in agents:
            try:
                c.set_character_speed(cid, 0.0)
            except RuntimeError:
                pass
        print(f"waiting for {len(pending)} colorize jobs to drain...")
        pool.shutdown(wait=True)
        for fut in pending:
            try:
                fut.result()
            except Exception as exc:
                failed_jobs.append(repr(exc))
        pending.clear()

    elapsed = time.monotonic() - start_t
    effective_fps = frames_written / elapsed if elapsed > 0 else 0.0
    if timings_n > 0:
        print(
            f"avg per-frame bridge time: "
            f"rgb={timings_acc['rgb']/timings_n*1000:.0f}ms "
            f"seg={timings_acc['seg']/timings_n*1000:.0f}ms"
        )
    print(f"recorded {frames_written} frames in {elapsed:.1f}s ({effective_fps:.2f} fps)")
    if failed_jobs:
        print(f"colorize jobs that failed: {len(failed_jobs)} -> {failed_jobs[:3]}")

    return {
        "scene_dir": str(scene_dir),
        "frames_written": frames_written,
        "next_frame_idx": frame_idx,
        "batch_idx": batch_idx,
        "elapsed_s": elapsed,
        "effective_fps": effective_fps,
        "posture_switches": posture_switches,
        "arrived": arrived,
        "spawns": spawn_positions,
        "goals": goal_positions,
        "agents": agent_spawn_meta,
        "domain_randomization": domain_sample,
        "fast_img": _HAVE_FAST_IMG,
        "colorize_failed": len(failed_jobs),
    }


def record_randomized_batches(
    c: UEBridgeClient,
    *,
    total_frames: int | None = None,
    frames_per_jitter: int = 3,
    num_agents_range: tuple[int, int] | None = (3, 6),
    **scene_kwargs: Any,
) -> dict[str, Any]:
    """Capture repeated randomized batches into one run directory.

    Each batch destroys/reloads characters, applies fresh camera/sun jitter,
    randomizes the agent count (``num_agents_range``) and types, samples new
    spawn/goal points inside the jittered camera frustum, then records up to
    ``frames_per_jitter`` frames. Frame folders use a global index
    (frame_0000, frame_0001, ...), so batches do not overwrite each other.

    If ``total_frames`` is None the run continues indefinitely until you stop it
    with Ctrl+C; the manifest is rewritten after every batch (and on the final
    Ctrl+C) so progress is preserved even if the process is killed.
    """
    # Don't let an explicit kwarg collide with our forwarded value.
    scene_kwargs.pop("num_agents_range", None)
    if total_frames is not None and total_frames < 1:
        raise ValueError("total_frames must be >= 1 or None for an unbounded run")
    if frames_per_jitter < 1:
        raise ValueError("frames_per_jitter must be >= 1")

    # Capture the authored camera + sun ONCE, before any batch jitters them, and
    # feed this fixed anchor into every batch. Without this, each batch would
    # read the previous batch's already-jittered pose as its baseline, so the
    # camera/FOV/sun random-walk away from the authored setup (FOV collapses to
    # ~1deg, camera wanders across the map) and frames come back empty.
    # NOTE: for the truest anchor, run this on a fresh PIE session -- if a prior
    # run already moved the camera, that drifted pose becomes the baseline.
    cam_id = scene_kwargs.get("camera_id", DEFAULT_RGB_CAMERA_ID)
    camera_baseline: dict[str, Any] | None = None
    sun_baseline: list[float] | None = None
    try:
        camera_baseline = c.get_camera_pose(camera_id=cam_id)
        print(f"authored camera baseline: {json.dumps(camera_baseline)}")
    except (RuntimeError, ConnectionError) as exc:
        print(f"could not capture camera baseline (will read live each batch): {exc}")
    try:
        sun_state = c.get_sun_lighting()
        sun_baseline = [float(v) for v in sun_state.get("rotation", [0.0, 0.0, 0.0])]
        print(f"authored sun baseline: {sun_baseline}")
    except (RuntimeError, ConnectionError) as exc:
        print(f"could not capture sun baseline (will read live each batch): {exc}")

    batches: list[dict[str, Any]] = []
    failed_batches = 0
    failed_batch_errors: list[dict[str, Any]] = []
    next_frame_idx = 0
    batch_idx = 0
    start_t = time.monotonic()
    stopped_reason = "completed"

    manifest_path = c._run_dir / "scene_manifest.json"

    def _write_manifest() -> dict[str, Any]:
        elapsed = time.monotonic() - start_t
        summary = {
            "scene_dir": str(c._run_dir),
            "frames_written": next_frame_idx,
            "target_total_frames": total_frames,
            "frames_per_jitter": frames_per_jitter,
            "stopped_reason": stopped_reason,
            "batches": batches,
            "failed_batches": failed_batches,
            "failed_batch_errors": failed_batch_errors,
            "elapsed_s": elapsed,
            "effective_fps": next_frame_idx / elapsed if elapsed > 0 else 0.0,
        }
        manifest_path.write_text(json.dumps(summary, indent=2))
        return summary

    if total_frames is None:
        print("running indefinitely -- press Ctrl+C to stop and save the manifest")

    try:
        while total_frames is None or next_frame_idx < total_frames:
            if total_frames is None:
                frames_this_batch = frames_per_jitter
            else:
                frames_this_batch = min(frames_per_jitter, total_frames - next_frame_idx)
            print(
                f"randomized batch {batch_idx:04d}: "
                f"frames {next_frame_idx:04d}-{next_frame_idx + frames_this_batch - 1:04d}"
                + (" (unbounded)" if total_frames is None else "")
            )
            try:
                result = record_multi_agent_scene(
                    c,
                    max_frames=frames_this_batch,
                    frame_idx_start=next_frame_idx,
                    batch_idx=batch_idx,
                    num_agents_range=num_agents_range,
                    camera_baseline=camera_baseline,
                    sun_baseline=sun_baseline,
                    **scene_kwargs,
                )
                batches.append(result)
                written = int(result.get("frames_written", 0))
                if written <= 0:
                    break
                next_frame_idx = int(result.get("next_frame_idx", next_frame_idx + written))
            except Exception as exc:
                failed_batches += 1
                failed_batch_errors.append(
                    {"batch_idx": batch_idx, "frame_idx_start": next_frame_idx, "error": repr(exc)}
                )
                print(f"batch {batch_idx:04d} failed: {exc!r}")
                try:
                    c.reconnect()
                except Exception as reconnect_exc:
                    print(f"reconnect after batch failure failed: {reconnect_exc!r}")
            batch_idx += 1
            # Rewrite the manifest after every batch so progress survives even a
            # hard kill / crash, not just a clean Ctrl+C.
            _write_manifest()
    except KeyboardInterrupt:
        stopped_reason = "interrupted"
        print("\ninterrupted by user (Ctrl+C) -- saving manifest and stopping...")

    summary = _write_manifest()
    print(
        f"recorded {next_frame_idx} frames across {len(batches)} randomized batches "
        f"in {summary['elapsed_s']:.1f}s ({summary['effective_fps']:.2f} fps) "
        f"[{stopped_reason}]"
    )
    return summary


def rebuild_bboxes_in_run(
    run_dir: Path | str,
    min_component_area: int = 1,
    output_name: str = "bboxes.json",
    tolerance: int = DEFAULT_CC_TOLERANCE,
    character_id_range: tuple[int, int] = (200, 255),
) -> dict[str, Any]:
    """Build bboxes from scratch for every ``seg.png`` under ``run_dir``.

    For each frame, scans the seg mask for any stencil id inside
    ``character_id_range`` (default 200–255, the range bridge 0.6.1+ assigns to
    spawned characters) and writes a fresh ``bboxes.json`` with one entry per
    such id, named ``stencil_<n>`` since previous bbox files (if any) are
    ignored. Box geometry comes from the largest connected component of that
    id, with gap-bridging controlled by ``tolerance``.
    """
    if not _HAVE_FAST_IMG:
        raise RuntimeError("rebuild_bboxes_in_run requires numpy + Pillow")
    assert _np is not None and _PILImage is not None

    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    seg_paths = sorted(run_dir.rglob("seg.png"))
    if not seg_paths:
        return {"run_dir": str(run_dir), "frames": 0, "skipped": 0}

    id_lo, id_hi = int(character_id_range[0]), int(character_id_range[1])
    processed = 0
    skipped = 0
    total_chars = 0
    for seg_path in seg_paths:
        try:
            with _PILImage.open(seg_path) as im:
                arr = _np.asarray(im.convert("RGBA"))
        except (OSError, ValueError) as exc:
            print(f"skip {seg_path}: {exc}")
            skipped += 1
            continue
        seg = arr[..., 0]
        height, width = seg.shape

        unique_ids = _np.unique(seg).tolist()
        target_ids = sorted(int(s) for s in unique_ids if id_lo <= int(s) <= id_hi)

        bboxes: dict[str, Any] = {}
        for sid in target_ids:
            mask = seg == sid
            total_pixels = int(mask.sum())
            if total_pixels == 0:
                continue
            comp = _largest_component_bbox(
                mask, min_area=min_component_area, tolerance=tolerance
            )
            if comp is None:
                continue
            x_min, y_min, x_max, y_max, area, num_components = comp
            cid = f"stencil_{sid}"
            bboxes[cid] = {
                "stencil_id": sid,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "w": x_max - x_min + 1,
                "h": y_max - y_min + 1,
                "area": area,
                "total_pixels": total_pixels,
                "num_components": num_components,
            }
        out_path = seg_path.with_name(output_name)
        out_path.write_text(json.dumps({
            "width": int(width),
            "height": int(height),
            "min_component_area": min_component_area,
            "tolerance": tolerance,
            "character_id_range": [id_lo, id_hi],
            "bboxes": bboxes,
        }, indent=2))
        processed += 1
        total_chars += len(bboxes)

    summary = {
        "run_dir": str(run_dir),
        "frames": processed,
        "skipped": skipped,
        "total_characters": total_chars,
        "output_name": output_name,
        "min_component_area": min_component_area,
        "tolerance": tolerance,
        "character_id_range": [id_lo, id_hi],
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="UE_Bridge Python client")
    parser.add_argument(
        "--rebuild-bboxes",
        metavar="RUN_DIR",
        help=(
            "Recompute tight bounding boxes from existing seg.png files in RUN_DIR "
            "using largest-connected-component per stencil id. Writes "
            "bboxes_clean.json next to each seg.png. Does not connect to UE."
        ),
    )
    parser.add_argument(
        "--min-component-area",
        type=int,
        default=1,
        help="Minimum pixel area for a component to count (default: 1).",
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=DEFAULT_CC_TOLERANCE,
        help=(
            "Pixel gap that still counts as connected when grouping pixels "
            f"of the same stencil id (default: {DEFAULT_CC_TOLERANCE})."
        ),
    )
    parser.add_argument(
        "--character-id-range",
        default="200-255",
        help=(
            "Inclusive stencil-id range to treat as characters when rebuilding "
            "(default: 200-255, matching bridge 0.6.1+ character allocation)."
        ),
    )
    parser.add_argument(
        "--total-frames",
        type=int,
        default=None,
        help=(
            "Total frames to capture in normal data-gen mode. Omit (default) to "
            "run indefinitely until Ctrl+C; the manifest is saved on stop."
        ),
    )
    parser.add_argument(
        "--frames-per-jitter",
        type=int,
        default=3,
        help=(
            "Frames to collect before re-jittering camera/sun and reloading "
            "characters (default: 3). Lower = more scene diversity per frame."
        ),
    )
    parser.add_argument(
        "--min-agents",
        type=int,
        default=3,
        help="Minimum random character count per batch (default: 3).",
    )
    parser.add_argument(
        "--max-agents",
        type=int,
        default=6,
        help="Maximum random character count per batch (default: 6).",
    )
    parser.add_argument(
        "--save-seg-color",
        action="store_true",
        help=(
            "Also write the colorized seg_color.png per frame (visualization "
            "only; off by default to speed up data-gen)."
        ),
    )
    parser.add_argument(
        "--draw-bbox-overlay",
        action="store_true",
        help=(
            "Also write the rgb_bboxes.png overlay per frame (visualization "
            "only; off by default to speed up data-gen)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Base directory for run_NNNN output folders (default: UE_RENDER_DIR "
            f"env var, else {DEFAULT_RENDER_DIR})."
        ),
    )
    args = parser.parse_args()

    if args.rebuild_bboxes:
        try:
            lo_s, hi_s = args.character_id_range.split("-", 1)
            cid_range = (int(lo_s), int(hi_s))
        except ValueError as e:
            raise SystemExit(f"--character-id-range must look like LO-HI: {e}")
        rebuild_bboxes_in_run(
            args.rebuild_bboxes,
            min_component_area=args.min_component_area,
            tolerance=args.tolerance,
            character_id_range=cid_range,
        )
    else:
        output_dir = resolve_render_base_dir(args.output_dir)
        print(f"output_dir: {output_dir}")
        with UEBridgeClient(output_dir=output_dir) as c:
            ping = c.request("ping")
            print(ping)
            print("bridge_version:", c.get_bridge_version())
            print("cameras:", c.list_cameras())
            print("depth camera info:", c.debug_segmentation_info(DEFAULT_DEPTH_CAMERA_ID))

            result = record_randomized_batches(
                c,
                total_frames=args.total_frames,
                frames_per_jitter=args.frames_per_jitter,
                num_agents_range=(args.min_agents, args.max_agents),
                save_seg_color=args.save_seg_color,
                draw_bbox_overlay=args.draw_bbox_overlay,
            )
            print(result)
