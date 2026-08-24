"""Camera passthrough: DMA video queues in, MJPEG out. No model, no GPU.

    /video_meta_camL + /video_frames_camL ─┐
                                           ├─ decode ─ [rectify] ─ side-by-side
    /video_meta_camR + /video_frames_camR ─┘        └─► http://<robot>:<port>/

This is the depth node (scripts/run_live_dma.py) with the stereo model and the
/depth_image publisher taken out: it answers "what do the cameras see, right
now, through OUR reader and OUR calibration" without a checkpoint on the node,
without CUDA, and without touching the single-writer /depth_image channel. Use
it to bring a robot up, to prove the queues are live, and to eyeball the
rectification before spending Thor cycles on inference.

Unlike the depth node this does NOT enforce the stereo sync tolerance: a pair
that would be rejected for inference is still worth looking at, so the eyes are
read independently (left blocking, right latest) and the capture delta is
reported in the footer instead of dropping the frame.

Usage (defaults suit phantom13 inside the container):
    python scripts/stream_queues.py --calib /etc/okvis/mk13_stereo.yaml --port 9310
    python scripts/stream_queues.py --left-cam 2 --right-cam 1 --port 9310  # no calib
"""

import argparse
import logging
import os
import signal
import sys
import time

import cv2
import numpy as np

# Importable both from the repo (scripts/..) and from a ConfigMap-mounted copy
# outside it (the image keeps the repo at /home/FoundationStereo).
for _root in (os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
              "/home/FoundationStereo"):
    if os.path.isdir(f"{_root}/dma_live"):
        sys.path.insert(0, _root)
        break

from dma_live.stereo_source import decode_to_rgb  # noqa: E402
from dma_live.video_queue_reader import VideoQueueReader  # noqa: E402
from dma_live.viewer import start_viewer  # noqa: E402

FORMAT_NAMES = {0: "MJPEG", 1: "H264-IDR", 2: "H264-P", 3: "NV12", 4: "GRAY8", 6: "BGR"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default="/etc/okvis/mk13_stereo.yaml",
                   help="OKVIS rig yaml; supplies the queue indices and (with "
                        "--rectify) the maps. Optional if both --*-cam are given")
    p.add_argument("--left-cam", type=int, default=None,
                   help="left eye's video queue index (default: rig dma_queue)")
    p.add_argument("--right-cam", type=int, default=None,
                   help="right eye's queue index; -1 streams the left eye alone")
    p.add_argument("--rectify", action="store_true",
                   help="stream the rectified pair (the model's actual input) "
                        "instead of the raw queue frames")
    p.add_argument("--net-width", type=int, default=None,
                   help="rectified width (default: rig stereo_network_width, else 512)")
    p.add_argument("--net-height", type=int, default=None,
                   help="rectified height (default: rig stereo_network_height, else 320)")
    p.add_argument("--port", type=int, default=9310, help="MJPEG viewer port on 0.0.0.0")
    p.add_argument("--max-width", type=int, default=1280,
                   help="downscale the finished pane to this width (0 = native)")
    p.add_argument("--max-fps", type=float, default=15.0,
                   help="cap the encode rate (0 = every frame the queue yields)")
    return p.parse_args()


def resolve_cams(args):
    """(left, right, rectifier) — the rig yaml decides unless overridden."""
    if args.left_cam is not None and args.right_cam is not None and not args.rectify:
        return args.left_cam, args.right_cam, None

    if not os.path.exists(args.calib):
        raise SystemExit(
            f"{args.calib} not found: pass --left-cam/--right-cam to stream raw "
            "frames without it (--rectify needs the rig yaml)")

    from dma_live.calib import StereoRectifier, load_rig
    rig = load_rig(args.calib)
    left = args.left_cam if args.left_cam is not None else rig.left.dma_queue
    right = args.right_cam if args.right_cam is not None else rig.right.dma_queue
    rect = None
    if args.rectify:
        w = args.net_width or rig.net_width or 512
        h = args.net_height or rig.net_height or 320
        rect = StereoRectifier(rig, w, h)
        logging.info("rectify %dx%d fx=%.2f baseline=%.4f m", w, h, rect.fx, rect.baseline_m)
    return left, right, rect


def compose(left_rgb, right_rgb, max_width: int, footer: str) -> np.ndarray:
    """Side-by-side BGR pane with an info strip, ready for JPEG encoding."""
    panes = [cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)]
    if right_rgb is not None:
        right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
        if right_bgr.shape[:2] != panes[0].shape[:2]:
            right_bgr = cv2.resize(right_bgr, (panes[0].shape[1], panes[0].shape[0]))
        panes.append(right_bgr)
    img = np.concatenate(panes, axis=1) if len(panes) > 1 else panes[0]

    if max_width and img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, max(1, int(round(img.shape[0] * scale)))),
                         interpolation=cv2.INTER_AREA)

    strip = np.zeros((22, img.shape[1], 3), dtype=np.uint8)
    strip[:] = (24, 22, 20)
    cv2.putText(strip, footer[:200], (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (200, 200, 200), 1, cv2.LINE_AA)
    return np.concatenate([img, strip], axis=0)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[fs-stream] %(message)s")

    left_cam, right_cam, rect = resolve_cams(args)
    stereo = right_cam is not None and right_cam >= 0
    logging.info("left=cam%s right=%s rectify=%s", left_cam,
                 f"cam{right_cam}" if stereo else "(none)", bool(rect))

    left = VideoQueueReader(camera_id=left_cam)
    right = VideoQueueReader(camera_id=right_cam) if stereo else None

    try:
        _, store = start_viewer(args.port, title="FoundationStereo &rarr; camera queues")
    except TypeError:
        # An image built before the viewer grew `title`: the page still works,
        # it just says "depth" and serves the stream only at /depth.mjpg.
        _, store = start_viewer(args.port)
        logging.warning("viewer has no title parameter (older image) — "
                        "stream is at /depth.mjpg")
    logging.info("viewer on http://0.0.0.0:%d/ (stream at /stream.mjpg)", args.port)

    stop = {"flag": False}

    def _stop(signum, _frame):
        logging.info("signal %d: shutting down", signum)
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    n_frames = n_decode_fails = n_right_missing = 0
    t_window, n_window, rate_hz = time.monotonic(), 0, 0.0
    min_interval = 1.0 / args.max_fps if args.max_fps > 0 else 0.0
    t_last = 0.0

    def stats(waiting=False, **extra):
        return {
            "frames_streamed": n_frames,
            "rate_hz": round(rate_hz, 2),
            "left_cam": left_cam,
            "right_cam": right_cam if stereo else None,
            "rectified": bool(rect),
            "decode_fails": n_decode_fails,
            "right_missing": n_right_missing,
            "waiting_for_frames": waiting,
            **extra,
        }

    try:
        while not stop["flag"]:
            got = left.read_next(timeout_s=0.5)
            if got is None:
                store.stats = stats(waiting=True)
                continue
            lmeta, _ = got
            if min_interval and (time.monotonic() - t_last) < min_interval:
                continue
            t_last = time.monotonic()

            left_rgb = decode_to_rgb(lmeta, left.get_frame(lmeta))
            if left_rgb is None:
                n_decode_fails += 1
                continue

            right_rgb, rmeta, sync_ms = None, None, None
            if right is not None:
                got_r = right.read_latest()
                if got_r is None:
                    n_right_missing += 1
                else:
                    rmeta, _ = got_r
                    right_rgb = decode_to_rgb(rmeta, right.get_frame(rmeta))
                    if right_rgb is None:
                        n_decode_fails += 1
                    else:
                        sync_ms = (rmeta.capture_timestamp_ns
                                   - lmeta.capture_timestamp_ns) / 1e6

            if rect is not None and right_rgb is not None:
                left_rgb, right_rgb = rect.rectify(left_rgb, right_rgb)

            n_frames += 1
            n_window += 1
            now = time.monotonic()
            if now - t_window >= 2.0:
                rate_hz = n_window / (now - t_window)
                t_window, n_window = now, 0

            fmt = FORMAT_NAMES.get(lmeta.format, f"fmt{lmeta.format}")
            footer = (f"cam{left_cam} seq {lmeta.frame_sequence} "
                      f"{lmeta.width}x{lmeta.height} {fmt}"
                      + (f"  |  cam{right_cam} seq {rmeta.frame_sequence}" if rmeta else "")
                      + (f"  d {sync_ms:+.1f} ms" if sync_ms is not None else "")
                      + f"  |  {rate_hz:.1f} Hz  |  "
                      + ("rectified" if rect is not None else "raw"))
            store.set_bgr(compose(left_rgb, right_rgb, args.max_width, footer))
            store.stats = stats(
                left_sequence=lmeta.frame_sequence,
                right_sequence=rmeta.frame_sequence if rmeta else None,
                sync_delta_ms=None if sync_ms is None else round(sync_ms, 2),
                frame_format=fmt,
                source_size=[lmeta.width, lmeta.height],
            )

            if n_frames % 200 == 1:
                logging.info("streamed %d frames  %.1f Hz  left_seq=%d  decode_fails=%d",
                             n_frames, rate_hz, lmeta.frame_sequence, n_decode_fails)
    finally:
        left.close()
        if right is not None:
            right.close()
        logging.info("stopped after %d frames", n_frames)


if __name__ == "__main__":
    main()
