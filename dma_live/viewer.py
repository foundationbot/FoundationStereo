"""MJPEG depth viewer — a plain <img> in any browser, no JS, no client deps.

Serves on 0.0.0.0:<port> inside the pod; with hostNetwork that is directly
http://<robot-hostname>:<port>/ from the workstation.

Endpoints:
    /             small HTML page embedding the stream
    /stream.mjpg  multipart/x-mixed-replace MJPEG of the current pane
    /depth.mjpg   the same stream under its original name (kept: the depth
                  node's URL is in runbooks and browser bookmarks)
    /stats.json   publisher/loop counters (rate, sequence, sync drops, ...)
    /healthz      200 once the server is up (k8s readiness/liveness)

Two apps serve panes through this: the depth node (run_live_dma.py) and the
camera passthrough (stream_queues.py), which is why the title is a parameter
and the stream path has an alias.

The depth pane is colourised with the SAME ramp and legend as OKVIS2-X's
tools/vio_tuner/depth.py, so the same depth reads the same in both tools —
near=warm -> far=cool, invalid (0 mm on the wire) pure black, and a colorbar
burnt in server-side because an MJPEG <img> has no hover and no tooltip.

Span: per-frame 2nd-98th percentile by default, matching the tuner. That is an
AUTOSCALE — each frame is self-consistent with its own legend, but the same
colour means different depths across frames, so you cannot eyeball "did that
get closer" between two frames. Pass --viz-max-m > 0 for a fixed 0..N m span
instead, which is steadier on a live stream at the cost of crushing the scene
when a few pixels saturate.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

_BOUNDARY = b"fsdepthframe"

_PAGE_TMPL = """<!doctype html>
<title>{title}</title>
<style>body{{background:#111;color:#ccc;font:13px monospace;margin:12px}}</style>
<h3>{title}</h3>
<img src="/stream.mjpg" style="max-width:100%;image-rendering:pixelated">
<p><a href="/stats.json" style="color:#8ab">stats.json</a></p>
"""

DEFAULT_TITLE = "FoundationStereo &rarr; /depth_image"


class FrameStore:
    """Latest encoded JPEG + a condition to wake the streaming threads."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._version = 0
        self.stats: dict = {}

    def set_bgr(self, img: np.ndarray) -> None:
        # q80, the same as vio_tuner's JPEG_Q. Note what this codec does to a
        # colour-mapped depth image: the information lives entirely in chroma,
        # and JPEG subsamples chroma, so it smears exactly the depth boundaries
        # you are looking for. The pane is for LOOKING at; read /stats.json for
        # anything quantitative.
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._version += 1
            self._cond.notify_all()

    def wait_jpeg(self, last_version: int, timeout: float = 1.0):
        with self._cond:
            if self._version == last_version:
                self._cond.wait(timeout)
            return self._jpeg, self._version


# --- depth colourisation ---------------------------------------------------
#
# Ported from OKVIS2-X `tools/vio_tuner/depth.py` (_RAMP_NEAR_TO_FAR, _ramp,
# colourise, render) so that the same depth frame reads identically in the
# tuner and in this stream. The anchors and the near->far ordering are the
# contract between the two files: if one changes, change the other.
#
# Turbo-like, hand-rolled — matplotlib is not a dependency here, and turbo's
# value is its ORDERING, which eight anchors and a linear interpolation
# reproduce well enough for a diagnostic pane.
#
# Two deliberate departures from textbook turbo:
#   * it runs near->far rather than low->high, because "close things are hot"
#     is the convention every depth-camera viewer uses and inverting it would
#     make the pane read backwards next to any other tool;
#   * the far end stops at indigo instead of turbo's near-black violet, so the
#     farthest VALID pixel can never be confused with an INVALID one. Invalid
#     is pure black and nothing else in the ramp goes there.
#
# It is ordered, not iso-luminant — read the burnt-in colorbar for magnitudes
# rather than judging them by brightness.
_RAMP_NEAR_TO_FAR = np.array(
    [
        (150, 20, 12),    # nearest
        (215, 74, 26),
        (246, 138, 40),
        (240, 200, 56),
        (160, 216, 92),
        (60, 194, 190),
        (58, 122, 224),
        (62, 62, 172),    # farthest
    ],
    dtype=np.float32,
)

INVALID_RGB = (0, 0, 0)

#: Height of the burnt-in legend strip under the panes.
LEGEND_H = 34


def _ramp(t: np.ndarray) -> np.ndarray:
    """Interpolate the ramp at t in [0,1]. Returns (..., 3) float32 RGB.

    This is the DEFINITION of the ramp and stays exact — `_RAMP_LUT` below is
    built from it, so the two can never disagree about the ramp's shape.
    """
    idx = np.clip(t, 0.0, 1.0) * (len(_RAMP_NEAR_TO_FAR) - 1)
    i0 = np.floor(idx).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(_RAMP_NEAR_TO_FAR) - 1)
    f = (idx - i0)[..., None]
    return _RAMP_NEAR_TO_FAR[i0] * (1.0 - f) + _RAMP_NEAR_TO_FAR[i1] * f


#: Number of LUT entries. 1024 keeps the quantisation error at <= 1 LSB per
#: channel against the exact `_ramp` (256 reaches 2 LSB on ~8% of pixels, for
#: no speed gain — the cost is the gather, not the table size).
_RAMP_LUT_N = 1024

#: `_ramp` evaluated once at import. Colourising a 512x320 frame used to run
#: np.interp over 163 840 pixels x 3 channels EVERY frame: 16.7 ms measured on
#: Thor, which was 17 ms of a ~30 ms non-inference loop budget and the single
#: largest CPU cost in the live node. A gather off this table is 2.4 ms.
_RAMP_LUT = np.clip(
    _ramp(np.linspace(0.0, 1.0, _RAMP_LUT_N)) + 0.5, 0, 255
).astype(np.uint8)


def depth_span_m(depth_mm: np.ndarray, lo_pct: float = 2.0,
                 hi_pct: float = 98.0) -> tuple[float, float] | None:
    """Colour span over VALID pixels, as percentiles. None if nothing is valid.

    Percentiles rather than min/max because a handful of saturated or
    near-plane pixels otherwise compress the whole scene into two shades — the
    far plane in use is a couple of metres while the wire ceiling is 65.5 m.
    """
    d = depth_mm[depth_mm != 0]
    if d.size == 0:
        return None
    d = d.astype(np.float32) / 1000.0
    lo = float(np.percentile(d, lo_pct))
    hi = float(np.percentile(d, hi_pct))
    if hi - lo < 1e-3:  # a flat wall: give it a band so it is not one colour
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.05, mid + 0.05
    return (lo, hi)


def colourise_depth(depth_mm: np.ndarray,
                    span: tuple[float, float]) -> np.ndarray:
    """(H, W, 3) uint8 RGB over `span` = (near_m, far_m). Invalid is black."""
    img = np.zeros((depth_mm.shape[0], depth_mm.shape[1], 3), dtype=np.uint8)
    img[:] = INVALID_RGB
    valid = depth_mm != 0
    if not valid.any():
        return img
    lo, hi = span
    d = depth_mm.astype(np.float32) / 1000.0
    t = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Gather off the precomputed ramp rather than interpolating per pixel.
    # np.rint (not truncation) so the quantisation error is symmetric and
    # stays within 1 LSB of the exact `_ramp` — see _RAMP_LUT.
    idx = np.rint(t * (_RAMP_LUT_N - 1)).astype(np.int32)
    img[:] = _RAMP_LUT[idx]
    img[~valid] = INVALID_RGB
    return img


def render_depth_pane(
    depth_mm: np.ndarray,
    viz_max_m: float = 0.0,
    left_rgb: np.ndarray | None = None,
    right_rgb: np.ndarray | None = None,
    footer: str = "",
    fx: float | None = None,
    depth_rgb: np.ndarray | None = None,
    span: tuple[float, float] | None = None,
) -> np.ndarray:
    """Colorized depth, optionally preceded by the rectified eyes, BGR uint8.

    Panes read left to right in the order the pipeline sees them: left eye,
    right eye, depth. Passing both eyes gives the three-pane view — the one
    that makes a bad disparity legible, because the same feature has to sit at
    the same row in both eyes for the depth beside it to mean anything.

    `viz_max_m` > 0 pins the span to 0..viz_max_m; <= 0 (the default) autoscales
    per frame to the 2nd-98th percentile, which is what vio_tuner does. The
    colorbar in the legend is drawn from the SAME ramp and the SAME span as the
    pixels above it, so the pane and its scale can never disagree.
    """
    valid = depth_mm != 0
    # `depth_rgb`/`span` let a CUDA caller hand in a pane it already
    # colourised on the GPU (run_live_dma does; the model output is on the
    # device anyway, so the ramp gather is free there and only the finished
    # RGB comes back). This module stays torch-free on purpose: stream_queues
    # runs with no CUDA and no torch, and vio_tuner shares this file.
    if span is None:
        span = (0.0, viz_max_m) if viz_max_m > 0 else depth_span_m(depth_mm)
    if depth_rgb is not None:
        rgb = depth_rgb
    else:
        # Colourise on the RGB side (shared with the tuner), flip once at the
        # boundary: cv2.putText and cv2.imencode below both speak BGR.
        rgb = colourise_depth(depth_mm, span if span is not None else (0.0, 1.0))
    pane = np.ascontiguousarray(rgb[:, :, ::-1])

    depth_w = pane.shape[1]
    eyes = []
    for eye in (left_rgb, right_rgb):
        if eye is None:
            continue
        eye_bgr = cv2.cvtColor(eye, cv2.COLOR_RGB2BGR)
        if eye_bgr.shape[:2] != pane.shape[:2]:
            eye_bgr = cv2.resize(eye_bgr, (pane.shape[1], pane.shape[0]))
        eyes.append(eye_bgr)
    depth_x0 = 0
    if eyes:
        # A 1-px seam: without it two similar rectified eyes read as one wide
        # image and the pane boundary is impossible to find by eye.
        seam = np.full((pane.shape[0], 1, 3), 60, dtype=np.uint8)
        parts = []
        for part in eyes + [pane]:
            if parts:
                parts.append(seam)
            parts.append(part)
        depth_x0 = sum(p.shape[1] for p in parts[:-1])
        pane = np.concatenate(parts, axis=1)

    h, w = pane.shape[:2]
    out = np.zeros((h + LEGEND_H, w, 3), dtype=np.uint8)
    out[:h] = pane
    out[h:] = (22, 20, 18)

    if span is None:
        _text(out, "no valid pixels — every depth on this frame is the 0 sentinel"
                   f"   {footer}", 6, h + 21, (150, 150, 150))
        return out

    # Colorbar, under the DEPTH pane only — spanning the eyes as well would
    # claim a depth scale for images that have none.
    lo, hi = span
    bar_x0 = depth_x0 + 6
    bar_x1 = max(bar_x0 + 1, depth_x0 + depth_w - 6)
    bar_y0, bar_y1 = h + 5, h + 14
    t = np.linspace(0.0, 1.0, bar_x1 - bar_x0, dtype=np.float32)[None, :]
    bar = _ramp(np.repeat(t, bar_y1 - bar_y0, axis=0))[:, :, ::-1]  # -> BGR
    out[bar_y0:bar_y1, bar_x0:bar_x1] = bar.astype(np.uint8)

    _text(out, f"{lo:.2f}m", bar_x0, bar_y1 + 12, (210, 210, 210))
    right = f"{hi:.2f}m"
    _text(out, right, bar_x1 - 7 * len(right), bar_y1 + 12, (210, 210, 210))

    d = depth_mm[valid]
    bits = []
    if d.size:
        d_m = d.astype(np.float32) / 1000.0
        bits.append(f"min {float(d_m.min()):.2f}  med {float(np.median(d_m)):.2f}  "
                    f"max {float(d_m.max()):.2f} m")
    bits.append(f"valid {100.0 * float(valid.mean()) if valid.size else 0.0:.0f}%")
    bits.append(f"{depth_mm.shape[1]}x{depth_mm.shape[0]}")
    if fx is not None:
        bits.append(f"fx {fx:.1f}")
    if footer:
        bits.append(footer)
    mid = "   ".join(bits)
    # Keep the stats clear of the bar's own end labels: with eyes present there
    # is empty legend under them, otherwise fall back to centring it like the
    # tuner does, floored so it cannot start on top of the "lo" label.
    mid_x = 6 if depth_x0 else max(bar_x0 + 56, (w - 7 * len(mid)) // 2)
    _text(out, mid[:220], mid_x, bar_y1 + 12, (170, 200, 220))
    return out


def _text(img, s, x, y, colour, scale: float = 0.36) -> None:
    cv2.putText(img, s, (int(max(2, x)), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, colour, 1, cv2.LINE_AA)


def _make_handler(store: FrameStore, title: str):
    page = _PAGE_TMPL.format(title=title).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # stdlib default spams one line per request
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = page
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/healthz":
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/stats.json":
                body = json.dumps(store.stats, default=str).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/stream.mjpg", "/depth.mjpg"):
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    f"multipart/x-mixed-replace; boundary={_BOUNDARY.decode()}",
                )
                self.end_headers()
                version = -1
                try:
                    while True:
                        jpeg, version_now = store.wait_jpeg(version)
                        if jpeg is None:
                            time.sleep(0.2)
                            continue
                        if version_now == version:
                            continue  # timeout tick, nothing new
                        version = version_now
                        self.wfile.write(
                            b"--" + _BOUNDARY + b"\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        )
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return  # viewer tab closed
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

    return Handler


def start_viewer(port: int, bind: str = "0.0.0.0",
                 title: str = DEFAULT_TITLE) -> tuple[ThreadingHTTPServer, FrameStore]:
    store = FrameStore()
    server = ThreadingHTTPServer((bind, port), _make_handler(store, title))
    thread = threading.Thread(target=server.serve_forever, name="mjpeg-viewer", daemon=True)
    thread.start()
    return server, store
