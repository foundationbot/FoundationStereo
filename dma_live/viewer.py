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

The pane colormap runs near=warm -> far=cool over a FIXED span (--viz-max-m),
not per-frame min/max: an auto-scaled live stream flickers and two frames of
the same scene get different colours. Invalid pixels (0 mm on the wire) are
pure black, and nothing else in the ramp is black.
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
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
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


def render_depth_pane(
    depth_mm: np.ndarray,
    viz_max_m: float,
    left_rgb: np.ndarray | None = None,
    right_rgb: np.ndarray | None = None,
    footer: str = "",
) -> np.ndarray:
    """Colorized depth, optionally preceded by the rectified eyes, BGR uint8.

    Panes read left to right in the order the pipeline sees them: left eye,
    right eye, depth. Passing both eyes gives the three-pane view — the one
    that makes a bad disparity legible, because the same feature has to sit at
    the same row in both eyes for the depth beside it to mean anything.
    """
    valid = depth_mm != 0
    d_m = depth_mm.astype(np.float32) / 1000.0
    t = np.clip(d_m / max(viz_max_m, 1e-3), 0.0, 1.0)
    # TURBO maps 0->blue..255->red; invert so NEAR is warm, the convention
    # every depth-camera viewer uses.
    idx = ((1.0 - t) * 255.0).astype(np.uint8)
    pane = cv2.applyColorMap(idx, cv2.COLORMAP_TURBO)
    pane[~valid] = 0

    eyes = []
    for eye in (left_rgb, right_rgb):
        if eye is None:
            continue
        eye_bgr = cv2.cvtColor(eye, cv2.COLOR_RGB2BGR)
        if eye_bgr.shape[:2] != pane.shape[:2]:
            eye_bgr = cv2.resize(eye_bgr, (pane.shape[1], pane.shape[0]))
        eyes.append(eye_bgr)
    if eyes:
        # A 1-px seam: without it two similar rectified eyes read as one wide
        # image and the pane boundary is impossible to find by eye.
        seam = np.full((pane.shape[0], 1, 3), 60, dtype=np.uint8)
        parts = []
        for part in eyes + [pane]:
            if parts:
                parts.append(seam)
            parts.append(part)
        pane = np.concatenate(parts, axis=1)

    strip = np.zeros((22, pane.shape[1], 3), dtype=np.uint8)
    strip[:] = (24, 22, 20)
    pct = 100.0 * float(valid.mean()) if valid.size else 0.0
    text = f"0..{viz_max_m:.1f} m (near=warm, black=invalid)  valid {pct:.0f}%  {footer}"
    cv2.putText(strip, text[:180], (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1, cv2.LINE_AA)
    return np.concatenate([pane, strip], axis=0)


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
