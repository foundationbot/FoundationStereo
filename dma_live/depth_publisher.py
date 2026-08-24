"""Publish depth to the /depth_image shm ring via the dma_ipc pybind.

Wire type is ethercat_ipc::DepthImageData (dma_common/depth_image_ipc_types.h,
dma_common >= 2.10.0): 80-byte header (timestamp_ns, sequence, width, height,
fx, fy, cx, cy) + row-major uint16 millimetres at stride == width, ceiling
512x320, capacity-4 ring. 0 mm is the INVALID sentinel — there is no separate
validity layer on this wire.

Single-writer contract: dma::ShmRingBuffer allows exactly one creator per
queue name. OKVIS publishes the same channel when its rig yaml has
output_parameters.ui_publish_depth: true (mk13_stereo.yaml currently does) —
do not run both publishers against the same name, or pass --queue to move one.

Ownership: create=True makes this process the owner, and the pybind object's
destructor shm_unlink()s the name on teardown. A consumer that stays attached
keeps its mapping of the LAST frame and cannot tell it is orphaned, so
close() publishes an all-invalid tombstone frame first — anyone still reading
sees "no valid pixels", not a stale scene (the same lesson as the
/velocity_cmd frozen-twist incident).
"""

from __future__ import annotations

import time

import numpy as np

try:
    import dma_ipc
except ImportError as exc:  # pragma: no cover - environment, not logic
    raise ImportError(
        "dma_ipc is not importable. It ships in the foundationbot/dma-common "
        "image (>= 2.10.0 / feat-AI-1125) and is baked into the FoundationStereo "
        "docker base — run inside the container, or install the dma_common wheel."
    ) from exc

if not hasattr(dma_ipc, "DepthImageQueue"):
    raise ImportError(
        "this dma_ipc build predates the /depth_image wire type (needs "
        "dma_common >= 2.10.0, branch feat/AI-1125) — rebuild the base image "
        "against a dma-common tag that carries depth_image_ipc_types.h"
    )

DEPTH_MAX_WIDTH = 512
DEPTH_MAX_HEIGHT = 320
DEFAULT_QUEUE = "/depth_image"


class DepthPublisher:
    def __init__(self, queue_name: str = DEFAULT_QUEUE):
        self.queue_name = queue_name
        self._queue = dma_ipc.DepthImageQueue(queue_name, True)  # create => own
        self._msg = dma_ipc.DepthImageData()  # ~320 KB: allocate once, reuse
        self._seq = 0
        self._last_shape: tuple[int, int] | None = None

    @property
    def sequence(self) -> int:
        return self._seq

    def publish(self, depth_mm: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> None:
        """Push one frame. depth_mm: (H, W) uint16, 0 = invalid."""
        if depth_mm.dtype != np.uint16 or depth_mm.ndim != 2:
            raise ValueError(f"depth_mm must be 2-D uint16, got {depth_mm.dtype} {depth_mm.shape}")
        h, w = depth_mm.shape
        if w > DEPTH_MAX_WIDTH or h > DEPTH_MAX_HEIGHT:
            raise ValueError(f"{w}x{h} exceeds the wire ceiling {DEPTH_MAX_WIDTH}x{DEPTH_MAX_HEIGHT}")
        msg = self._msg
        # Wall clock by wire contract: timestamp_ns is an observability/join
        # key only; consumers must judge freshness by `sequence`.
        msg.timestamp_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
        msg.sequence = self._seq
        msg.fx, msg.fy, msg.cx, msg.cy = float(fx), float(fy), float(cx), float(cy)
        msg.set_depth_image(np.ascontiguousarray(depth_mm))  # sets width/height
        self._queue.push(msg)
        self._seq += 1
        self._last_shape = (h, w)

    def close(self) -> None:
        """Tombstone (all-invalid frame), then release — the owner destructor
        shm_unlink()s the name so no future attach can find stale depth."""
        if self._queue is None:
            return
        try:
            h, w = self._last_shape or (DEPTH_MAX_HEIGHT, DEPTH_MAX_WIDTH)
            self.publish(np.zeros((h, w), dtype=np.uint16), 1.0, 1.0, 0.0, 0.0)
        except Exception:
            pass  # closing anyway; the unlink below still protects new attaches
        self._queue = None
        self._msg = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
