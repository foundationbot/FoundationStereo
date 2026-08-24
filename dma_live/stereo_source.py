"""Synchronized stereo pairs off the DMA video queues.

Pairing strategy: block on the LEFT queue's next frame (read_next skips ahead
when the model loop falls behind — no backlog builds up), then pick the RIGHT
meta whose capture timestamp is nearest. capture_timestamp_ns is DEVICE
monotonic; both eyes of a rig pair sit on the same OAK board, so the
timestamps are directly comparable. The tolerance rejects cross-board or
dropped-frame mismatches rather than papering over them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .video_queue_reader import VideoFrameMeta, VideoQueueReader

# Numeric FrameFormat values (dma_common/video_frame_meta.hpp; 4 and 6 are
# emitted by the Python producers and are not in the C++ enum).
FMT_MJPEG, FMT_H264_IDR, FMT_H264_P, FMT_RAW_NV12 = 0, 1, 2, 3
FMT_GRAY8, FMT_BGR = 4, 6


def decode_to_rgb(meta: VideoFrameMeta, raw: bytes) -> np.ndarray | None:
    """Wire bytes -> (H, W, 3) uint8 RGB, or None for undecodable formats."""
    w, h = meta.width, meta.height
    if meta.format == FMT_RAW_NV12:
        need = w * h * 3 // 2
        if len(raw) < need:
            return None
        yuv = np.frombuffer(raw, np.uint8, need).reshape(h * 3 // 2, w)
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_NV12)
    if meta.format == FMT_GRAY8:
        need = w * h
        if len(raw) < need:
            return None
        gray = np.frombuffer(raw, np.uint8, need).reshape(h, w)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if meta.format == FMT_BGR:
        need = w * h * 3
        if len(raw) < need:
            return None
        return np.frombuffer(raw, np.uint8, need).reshape(h, w, 3)[:, :, ::-1].copy()
    if meta.format == FMT_MJPEG:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None  # H264 needs a stateful decoder; not a live-inference input


@dataclass
class StereoPair:
    left_rgb: np.ndarray
    right_rgb: np.ndarray
    left_meta: VideoFrameMeta
    right_meta: VideoFrameMeta
    sync_delta_ms: float


class StereoSource:
    def __init__(self, left_cam: int, right_cam: int, sync_tol_ms: float = 5.0):
        self.left = VideoQueueReader(camera_id=left_cam)
        self.right = VideoQueueReader(camera_id=right_cam)
        self.sync_tol_ms = sync_tol_ms
        self.n_sync_rejects = 0
        self.n_decode_fails = 0
        self._last_left_seq: int | None = None

    def next_pair(self, timeout_s: float = 0.5) -> StereoPair | None:
        got = self.left.read_next(timeout_s=timeout_s)
        if got is None:
            return None
        lmeta, _ = got
        if lmeta.frame_sequence == self._last_left_seq:
            return None
        # Give the right eye a moment: its meta for the same shutter can land
        # a poll later than the left's.
        deadline = time.monotonic() + 0.05
        best, best_dt = None, None
        while True:
            for rmeta, _ in self.right.read_latest_batch(8):
                dt = abs(rmeta.capture_timestamp_ns - lmeta.capture_timestamp_ns) / 1e6
                if best_dt is None or dt < best_dt:
                    best, best_dt = rmeta, dt
            if best_dt is not None and best_dt <= self.sync_tol_ms:
                break
            if time.monotonic() >= deadline:
                self.n_sync_rejects += 1
                return None
            time.sleep(0.002)

        left_rgb = decode_to_rgb(lmeta, self.left.get_frame(lmeta))
        right_rgb = decode_to_rgb(best, self.right.get_frame(best))
        if left_rgb is None or right_rgb is None:
            self.n_decode_fails += 1
            return None
        self._last_left_seq = lmeta.frame_sequence
        return StereoPair(left_rgb, right_rgb, lmeta, best, float(best_dt))

    def close(self) -> None:
        self.left.close()
        self.right.close()
