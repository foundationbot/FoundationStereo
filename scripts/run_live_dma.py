"""Fast-FoundationStereo live: DMA camera queues in, /depth_image out, MJPEG view.

Pipeline (all on-robot, shared memory only):

    /video_meta_camL + /video_frames_camL ─┐
                                           ├─ sync pair ─ fisheye rectify ─
    /video_meta_camR + /video_frames_camR ─┘        (net WxH, K', baseline')
       ─ Fast-FoundationStereo ─ disparity ─ depth_mm ─► /depth_image ring
                                        └─────────► http://<robot>:<port>/

Calibration comes from the OKVIS rig yaml (the per-robot staged copy under
/etc/okvis), so the eyes/queues/intrinsics can never drift from the VIO's.

The published intrinsics are those of the RECTIFIED image (from the projection
matrices), never the raw rig values. Depth is uint16 millimetres, 0 = invalid,
per the dma_common wire contract.

Unlike the FoundationStereo branch, the checkpoint here is a SERIALIZED
nn.Module (`model_best_bp2_serialize.pth`): `torch.load` returns the built
model, so nothing is constructed from cfg.yaml and no torch-hub/timm download
can happen at startup. `valid_iters` and `max_disp` are set on the loaded
object afterwards, which makes max_disp a RUNTIME knob here rather than a
cfg.yaml edit.

Usage (defaults suit phantom13 inside the container):
    python scripts/run_live_dma.py \
        --calib /etc/okvis/mk13_stereo.yaml \
        --ckpt-dir /fs-models/23-36-37/model_best_bp2_serialize.pth \
        --port 9310
"""

import argparse
import logging
import os
import signal
import sys
import time

import numpy as np

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f"{code_dir}/..")

from dma_live.calib import StereoRectifier, load_rig  # noqa: E402
from dma_live.depth_publisher import (  # noqa: E402
    DEFAULT_QUEUE,
    DEPTH_MAX_HEIGHT,
    DEPTH_MAX_WIDTH,
    DepthPublisher,
)
from dma_live.stereo_source import StereoSource  # noqa: E402
from dma_live.viewer import render_depth_pane, start_viewer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", default="/etc/okvis/mk13_stereo.yaml",
                   help="OKVIS rig yaml (per-robot staged copy)")
    p.add_argument("--ckpt-dir", default="/fs-models/23-36-37/model_best_bp2_serialize.pth",
                   help="SERIALIZED model FILE (torch.load returns the module itself). "
                        "23-36-37 = most accurate, 20-26-39 = middle, 20-30-48 = fastest")
    p.add_argument("--left-cam", type=int, default=None,
                   help="override the left eye's video queue index (default: rig yaml dma_queue)")
    p.add_argument("--right-cam", type=int, default=None,
                   help="override the right eye's video queue index")
    p.add_argument("--net-width", type=int, default=None,
                   help="rectified/network width (default: rig stereo_network_width, else 512)")
    p.add_argument("--net-height", type=int, default=None,
                   help="rectified/network height (default: rig stereo_network_height, else 320)")
    p.add_argument("--valid-iters", type=int, default=8,
                   help="GRU refinement iterations; upstream profiles this family at 8 and 4")
    p.add_argument("--max-disp", type=int, default=192,
                   help="max disparity for the cost volume. A RUNTIME knob on this branch "
                        "(set on the loaded model, no cfg.yaml edit). fx*baseline on the "
                        "mk13 rig is ~15.15 px*m, so 192 px => 7.9 cm minimum depth")
    p.add_argument("--optimize-build-volume", default="pytorch1", choices=["pytorch1", "triton"],
                   help="cost-volume build kernel; 'triton' needs a working triton install")
    p.add_argument("--trt-engine", default=None,
                   help="path to a compiled TensorRT engine. When set the engine runs "
                        "INSTEAD of the PyTorch module and --ckpt-dir is never loaded. The "
                        "engine bakes in checkpoint, resolution, valid_iters and max_disp, so "
                        "those flags cannot change its behaviour — the sidecar .yaml is checked "
                        "against them and a mismatch is fatal")
    p.add_argument("--queue", default=DEFAULT_QUEUE,
                   help="output shm queue name (change it if OKVIS ui_publish_depth owns /depth_image)")
    p.add_argument("--port", type=int, default=9310,
                   help="MJPEG viewer port on 0.0.0.0 (0 disables the viewer)")
    p.add_argument("--z-near", type=float, default=0.1, help="metres; closer -> invalid")
    p.add_argument("--z-far", type=float, default=10.0, help="metres; farther -> invalid")
    p.add_argument("--sync-tol-ms", type=float, default=5.0,
                   help="max |capture delta| between the eyes (rig timestamp_tolerance is 5 ms)")
    p.add_argument("--viz-max-m", type=float, default=0.0,
                   help="fixed colormap span for the viewer; 0 = autoscale per "
                        "frame to the 2nd-98th percentile, as vio_tuner does")
    p.add_argument("--max-fps", type=float, default=0.0,
                   help="throttle the loop (0 = run at whatever the model manages)")
    p.add_argument("--show-left", action="store_true",
                   help="stream the rectified left eye beside the depth pane")
    p.add_argument("--show-right", action="store_true",
                   help="also stream the rectified right eye; with --show-left "
                        "that is the three-pane view (left | right | depth)")
    return p.parse_args()


class TrtStereo:
    """Run a compiled TensorRT engine in place of the PyTorch module.

    An engine is a COMPILED artifact, not a checkpoint: weights, resolution,
    valid_iters and max_disp are baked in at export, and it is tied to the GPU
    architecture and the TensorRT version that built it. One engine serves
    exactly one configuration — changing checkpoint or iterations means
    exporting and building again (~6 min, ~69 MB each).

    It also expects IMAGENET-NORMALISED input. scripts/make_single_onnx.py
    patches core.foundation_stereo.normalize_image to the identity before
    tracing, so the normalisation the PyTorch path does inside forward() has to
    happen HERE instead. Feeding raw 0-255 yields plausible-looking, entirely
    wrong depth — which is why the sidecar check below is fatal, not a warning.

    Measured on phantom13 (23-36-37, 320x512, iters=11, max_disp=192):
    57.1 ms vs PyTorch fp16's 96.8 ms (1.69x), 99.6% of pixels within 0.5 px
    of the PyTorch disparity, median depth difference 0 mm.
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, torch, engine_path: str, net_h: int, net_w: int,
                 valid_iters: int, max_disp: int):
        import tensorrt as trt
        import yaml

        self.t = torch
        side = os.path.splitext(engine_path)[0] + ".yaml"
        cfg = {}
        if os.path.exists(side):
            cfg = yaml.safe_load(open(side)) or {}
            for key, want in (("valid_iters", valid_iters), ("max_disp", max_disp)):
                if key in cfg and int(cfg[key]) != int(want):
                    raise SystemExit(
                        f"engine {engine_path} was built with {key}={cfg[key]} but "
                        f"--{key.replace('_', '-')}={want} was requested. The engine bakes "
                        f"this in: pass the matching flag, or build an engine for {want}.")
            size = cfg.get("image_size")
            if size and tuple(size) != (net_h, net_w):
                raise SystemExit(
                    f"engine is {tuple(size)} but this node rectifies to ({net_h}, {net_w})")
        else:
            logging.warning("no sidecar %s — cannot verify the engine matches this config", side)
        self.cfg = cfg

        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise SystemExit(
                f"could not deserialize {engine_path}. Engines are specific to the GPU and "
                f"the TensorRT version that built them — rebuild it on this robot.")
        self.ctx = self.engine.create_execution_context()

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.buf = {}
        for n in names:
            self.buf[n] = torch.zeros(tuple(self.engine.get_tensor_shape(n)),
                                      dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        for n in ("left_image", "right_image", "disparity"):
            if n not in self.buf:
                raise SystemExit(f"engine has no tensor {n!r}; it exposes {names}")
        want_in, want_out = (1, 3, net_h, net_w), (1, 1, net_h, net_w)
        for n in ("left_image", "right_image"):
            if tuple(self.buf[n].shape) != want_in:
                raise SystemExit(f"engine {n} is {tuple(self.buf[n].shape)}, expected {want_in}")
        if tuple(self.buf["disparity"].shape) != want_out:
            raise SystemExit(
                f"engine disparity is {tuple(self.buf['disparity'].shape)}, expected {want_out}")

        self.mean = torch.tensor(self.IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(self.IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
        self.stream = torch.cuda.Stream()

    def __call__(self, lt, rt):
        """(1,3,H,W) raw 0-255 RGB on the GPU -> (1,1,H,W) disparity on the GPU."""
        self.buf["left_image"].copy_((lt / 255.0 - self.mean) / self.std)
        self.buf["right_image"].copy_((rt / 255.0 - self.mean) / self.std)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.buf["disparity"]


def load_model(ckpt_path: str, valid_iters: int, max_disp: int):
    """Same load as scripts/run_demo.py, minus the GUI/point-cloud deps.

    The file is a serialized nn.Module, not a state_dict: torch.load returns
    the built model. Unpickling never calls __init__, so the timm/torch-hub
    downloads that the FoundationStereo branch had to pre-bake cannot fire
    here — but the `core.*` classes still have to be IMPORTABLE for the
    pickle to resolve, which is why the image ships the repo, not just weights.
    """
    import torch

    torch.autograd.set_grad_enabled(False)
    # weights_only=False: this IS a pickled module, not a tensor dict, so
    # torch >= 2.6's safe default cannot load it. The file comes from our own
    # read-only models mount.
    model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Both are runtime knobs on this branch — set AFTER load, on the object.
    model.args.valid_iters = valid_iters
    model.args.max_disp = max_disp
    model.cuda()
    model.eval()
    return model


class GpuDepthPost:
    """Disparity (already on the GPU) -> uint16 mm + colourised RGB pane.

    The model's output never leaves the device until it is finished, so the
    mm conversion, the percentile span and the ramp gather all run there. Only
    two finished buffers come back. Previously the float32 disparity came back
    and all three ran on the CPU, where the ramp gather alone was the single
    largest cost in the non-inference loop (16.7 ms of ~30 ms measured on
    Thor at 512x320).

    Semantics are matched to the CPU path deliberately, NOT approximated:
    depth is quantised to whole millimetres BEFORE the ramp (the CPU path
    colourises `depth_mm`, not the raw float), the same 2nd-98th percentile
    span and the same flat-wall guard are applied, the same five invalidation
    rules run, and INVALID stays pure black. The image selftest asserts all
    of that against the CPU functions (disparity_to_depth_mm, depth_span_m,
    colourise_depth) on synthetic disparity — but CI has NO GPU, so that check
    SKIPS there and only really runs when the selftest is run on the robot.
    Run it on the node after any change here.
    """

    def __init__(self, torch, viewer_mod, net_h: int, net_w: int, fx: float,
                 baseline_m: float, z_near: float, z_far: float):
        self.t = torch
        self.h, self.w = net_h, net_w
        self.fxb = fx * baseline_m
        self.z_near, self.z_far = z_near, z_far
        self.n = viewer_mod._RAMP_LUT_N
        self.lut = torch.from_numpy(np.ascontiguousarray(viewer_mod._RAMP_LUT)).cuda()
        # Column index, for the "match falls off the right image" rule.
        self.xx = torch.arange(net_w, dtype=torch.float32, device="cuda")[None, :]

    def __call__(self, disp_t, viz_max_m: float):
        t = self.t
        disp = disp_t.float().reshape(self.h, self.w)
        depth_m = self.fxb / disp
        invalid = (
            ~t.isfinite(depth_m)
            | (disp <= 0)
            | (depth_m < self.z_near)
            | (depth_m > self.z_far)
            | ((self.xx - disp) < 0)
        )
        # Whole millimetres first: the CPU path colourises the uint16 array.
        depth_mm = t.nan_to_num(depth_m * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        depth_mm = t.clamp(depth_mm, 0, 65535).to(t.int32)
        depth_mm = t.where(invalid, t.zeros_like(depth_mm), depth_mm)
        valid = depth_mm != 0

        d_m = depth_mm.float() / 1000.0
        if viz_max_m > 0:
            span = (0.0, float(viz_max_m))
        elif not bool(valid.any()):
            span = None
        else:
            dv = d_m[valid]
            lo = float(t.quantile(dv, 0.02))
            hi = float(t.quantile(dv, 0.98))
            if hi - lo < 1e-3:            # flat wall: give it a band
                mid = 0.5 * (lo + hi)
                lo, hi = mid - 0.05, mid + 0.05
            span = (lo, hi)

        if span is None:
            rgb = t.zeros((self.h, self.w, 3), dtype=t.uint8, device="cuda")
        else:
            lo, hi = span
            tt = t.clamp((d_m - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            idx = t.round(tt * (self.n - 1)).to(t.long)
            rgb = self.lut[idx]
            rgb = t.where(valid[..., None], rgb, t.zeros_like(rgb))

        return (depth_mm.cpu().numpy().astype(np.uint16),
                rgb.cpu().numpy(), span)


def disparity_to_depth_mm(disp: np.ndarray, fx: float, baseline_m: float,
                          z_near: float, z_far: float) -> np.ndarray:
    """(H, W) float disparity -> (H, W) uint16 mm with 0 = invalid."""
    with np.errstate(divide="ignore", invalid="ignore"):
        depth_m = fx * baseline_m / disp
    # Pixels whose match falls off the right image have no valid disparity.
    xx = np.arange(disp.shape[1], dtype=np.float32)[None, :]
    invalid = (
        ~np.isfinite(depth_m)
        | (disp <= 0)
        | (depth_m < z_near)
        | (depth_m > z_far)
        | ((xx - disp) < 0)
    )
    depth_mm = np.clip(depth_m * 1000.0, 0, 65535)
    depth_mm[invalid] = 0
    return depth_mm.astype(np.uint16)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[fs-live] %(message)s")

    rig = load_rig(args.calib)
    left_cam = args.left_cam if args.left_cam is not None else rig.left.dma_queue
    right_cam = args.right_cam if args.right_cam is not None else rig.right.dma_queue
    net_w = args.net_width or rig.net_width or DEPTH_MAX_WIDTH
    net_h = args.net_height or rig.net_height or DEPTH_MAX_HEIGHT
    if net_w > DEPTH_MAX_WIDTH or net_h > DEPTH_MAX_HEIGHT:
        raise SystemExit(f"{net_w}x{net_h} exceeds the /depth_image wire ceiling "
                         f"{DEPTH_MAX_WIDTH}x{DEPTH_MAX_HEIGHT}")
    if net_w % 32 or net_h % 32:
        raise SystemExit(f"{net_w}x{net_h} must be 32-divisible for FoundationStereo")

    rect = StereoRectifier(rig, net_w, net_h)
    logging.info(
        "calib %s: left=cam%d right=cam%d -> %dx%d fx=%.2f baseline=%.4f m",
        args.calib, left_cam, right_cam, net_w, net_h, rect.fx, rect.baseline_m,
    )

    import torch  # after the cheap failures above; the import costs seconds

    from Utils import AMP_DTYPE  # noqa: E402 — upstream's single autocast dtype

    from dma_live import viewer as _viewer_mod

    gpu_post = GpuDepthPost(torch, _viewer_mod, net_h, net_w, rect.fx,
                            rect.baseline_m, args.z_near, args.z_far)

    if args.trt_engine:
        runner = TrtStereo(torch, args.trt_engine, net_h, net_w,
                           args.valid_iters, args.max_disp)
        backend = "tensorrt"

        def infer(lt, rt):
            return runner(lt, rt)

        logging.info("TensorRT engine ready: %s (valid_iters=%d max_disp=%d, both BAKED IN)",
                     args.trt_engine, args.valid_iters, args.max_disp)
    else:
        model = load_model(args.ckpt_dir, args.valid_iters, args.max_disp)
        backend = "pytorch"

        def infer(lt, rt):
            with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
                return model.forward(lt, rt, iters=args.valid_iters, test_mode=True,
                                     optimize_build_volume=args.optimize_build_volume)

        logging.info("model ready (valid_iters=%d max_disp=%d build_volume=%s)",
                     args.valid_iters, args.max_disp, args.optimize_build_volume)

    store = None
    if args.port:
        _, store = start_viewer(args.port)
        logging.info("viewer on http://0.0.0.0:%d/ (depth stream at /depth.mjpg)", args.port)

    publisher = DepthPublisher(args.queue)
    logging.info("publishing to %s (uint16 mm, 0=invalid)", args.queue)

    source = StereoSource(left_cam, right_cam, sync_tol_ms=args.sync_tol_ms)

    stop = {"flag": False}

    def _stop(signum, _frame):
        logging.info("signal %d: shutting down", signum)
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    n_frames = 0
    t_window = time.monotonic()
    n_window = 0
    rate_hz = 0.0
    min_interval = 1.0 / args.max_fps if args.max_fps > 0 else 0.0
    t_last = 0.0

    try:
        while not stop["flag"]:
            pair = source.next_pair(timeout_s=0.5)
            if pair is None:
                if store is not None:
                    store.stats = _stats(source, publisher, rate_hz, n_frames,
                                         waiting=True, backend=backend)
                continue
            if min_interval and (time.monotonic() - t_last) < min_interval:
                continue
            t_last = time.monotonic()

            left_r, right_r = rect.rectify(pair.left_rgb, pair.right_rgb)

            t0 = time.monotonic()
            # Raw 0-255 RGB NCHW. The PyTorch path normalises inside forward();
            # the TensorRT path does it in TrtStereo, because the ONNX export
            # stripped normalize_image out of the graph.
            lt = torch.as_tensor(left_r).cuda().float()[None].permute(0, 3, 1, 2)
            rt = torch.as_tensor(right_r).cuda().float()[None].permute(0, 3, 1, 2)
            disp = infer(lt, rt)
            # Sync explicitly: the old code got this for free from .cpu(), and
            # infer_ms has to keep meaning the same thing across that change.
            torch.cuda.synchronize()
            infer_ms = (time.monotonic() - t0) * 1e3

            # mm conversion + percentile span + ramp gather, all on the device.
            depth_mm, depth_rgb, span = gpu_post(disp, args.viz_max_m)
            publisher.publish(depth_mm, rect.fx, rect.fy, rect.cx, rect.cy)

            n_frames += 1
            n_window += 1
            now = time.monotonic()
            if now - t_window >= 2.0:
                rate_hz = n_window / (now - t_window)
                t_window, n_window = now, 0

            if store is not None:
                footer = (f"seq {publisher.sequence}  {rate_hz:.1f} Hz  "
                          f"infer {infer_ms:.0f} ms  sync {pair.sync_delta_ms:.1f} ms")
                store.set_bgr(render_depth_pane(
                    depth_mm, args.viz_max_m,
                    left_rgb=left_r if args.show_left else None,
                    right_rgb=right_r if args.show_right else None,
                    footer=footer, fx=rect.fx,
                    depth_rgb=depth_rgb, span=span))
                store.stats = _stats(source, publisher, rate_hz, n_frames,
                                     infer_ms=infer_ms, sync_ms=pair.sync_delta_ms,
                                     depth=_depth_stats(depth_mm, rect),
                                     backend=backend)

            if n_frames % 100 == 1:
                logging.info(
                    "published seq=%d  %.1f Hz  infer %.0f ms  sync %.1f ms  "
                    "sync_rejects=%d decode_fails=%d",
                    publisher.sequence, rate_hz, infer_ms, pair.sync_delta_ms,
                    source.n_sync_rejects, source.n_decode_fails,
                )
    finally:
        # Tombstone + unlink so no consumer is left staring at frozen depth.
        publisher.close()
        source.close()
        logging.info("stopped after %d frames; %s tombstoned and unlinked", n_frames, args.queue)


def _depth_stats(depth_mm, rect):
    """The numbers the JPEG pane cannot be trusted for.

    Mirrors vio_tuner's /api/status depth block: chroma subsampling smears the
    colour-mapped boundaries, so anything quantitative has to come from here
    rather than from a pixel someone eyedropped off the stream.
    """
    valid = depth_mm != 0
    out = {
        "valid_frac": round(float(valid.mean()), 4) if valid.size else 0.0,
        "intrinsics": [round(rect.fx, 2), round(rect.fy, 2),
                       round(rect.cx, 2), round(rect.cy, 2)],
        "min_m": None, "med_m": None, "max_m": None,
    }
    d = depth_mm[valid]
    if d.size:
        d_m = d.astype(np.float32) / 1000.0
        out["min_m"] = round(float(d_m.min()), 3)
        out["med_m"] = round(float(np.median(d_m)), 3)
        out["max_m"] = round(float(d_m.max()), 3)
    return out


def _stats(source, publisher, rate_hz, n_frames, waiting=False, infer_ms=None,
           sync_ms=None, depth=None, backend="pytorch"):
    return {
        "backend": backend,
        "frames_published": n_frames,
        "sequence": publisher.sequence,
        "rate_hz": round(rate_hz, 2),
        "infer_ms": None if infer_ms is None else round(infer_ms, 1),
        "sync_delta_ms": None if sync_ms is None else round(sync_ms, 2),
        "sync_rejects": source.n_sync_rejects,
        "decode_fails": source.n_decode_fails,
        "waiting_for_frames": waiting,
        "queue": publisher.queue_name,
        "depth": depth,
    }


if __name__ == "__main__":
    main()
