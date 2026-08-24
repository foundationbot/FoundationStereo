"""In-image self-test, run by the Docker `test` stage in CI.

A green build must mean the artifact works, not merely that layers stacked
(the OKVIS lesson: a wrong dma-common base compiles green and silently drops
the publisher). This checks, inside the exact image being shipped:

  1. dma_ipc imports and carries the /depth_image wire type,
  2. a publish/read round trip through a real shm ring preserves the pixels
     and the ring geometry matches the wire contract,
  3. the rectification math produces the calibrated baseline from a rig yaml,
  4. the viewer renders,
  5. torch sees the right CUDA build and the model code imports,
  6. the serialized-checkpoint load path's dependencies resolve WITHOUT a
     checkpoint present — the unpickler needs every core.* class importable,
     so a missing module here is a robot-side crash at model load.

No cameras, no GPU, no checkpoint are available in CI — those stay runtime
concerns. Everything here is CPU + /dev/shm only.
"""

import os
import sys
import tempfile

# `python3 tests/image_selftest.py` puts tests/ (not the repo root) at
# sys.path[0], so `import dma_live` fails without this. Pin the root
# explicitly rather than relying on the CWD or on import side effects —
# the first CI run failed exactly here.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

FAILURES = []


def check(name):
    def wrap(fn):
        try:
            fn()
            print(f"ok   {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, then exit 1
            FAILURES.append((name, exc))
            print(f"FAIL {name}: {exc!r}")
    return wrap


@check("dma_ipc carries the /depth_image wire type")
def _():
    import dma_ipc

    assert hasattr(dma_ipc, "DepthImageQueue"), \
        "dma_ipc predates depth_image_ipc_types.h — wrong dma-common base"
    assert hasattr(dma_ipc, "DepthImageData")


@check("depth publish/read round trip through a real shm ring")
def _():
    import dma_ipc

    from dma_live.depth_publisher import DepthPublisher

    name = f"/fs_selftest_depth_{os.getpid()}"
    pub = DepthPublisher(name)
    rng = np.random.default_rng(0)
    depth = rng.integers(0, 60000, size=(320, 512), dtype=np.uint16)
    depth[0, :] = 0  # invalid row must survive verbatim
    pub.publish(depth, fx=380.0, fy=380.0, cx=256.0, cy=160.0)

    seg = f"/dev/shm{name}"
    size = os.stat(seg).st_size
    assert size == 1311424, f"segment {size} B != 1311424 (ring geometry drifted)"

    q = dma_ipc.DepthImageQueue(name, False)
    msg = q.read_latest()
    assert msg is not None, "no committed slot after a push"
    got = msg.depth_image()
    assert got.shape == (320, 512) and got.dtype == np.uint16
    assert np.array_equal(got, depth), "pixels corrupted on the wire"
    assert msg.sequence == 0 and abs(msg.fx - 380.0) < 1e-5
    del q

    # Sub-ceiling frames ride the same ring at stride == width.
    small = np.full((64, 96), 1234, dtype=np.uint16)
    pub.publish(small, fx=100.0, fy=100.0, cx=48.0, cy=32.0)
    q = dma_ipc.DepthImageQueue(name, False)
    msg = q.read_latest()
    assert msg.depth_image().shape == (64, 96)
    assert int(msg.depth_image()[10, 10]) == 1234
    del q

    pub.close()
    assert not os.path.exists(seg), "owner close() must shm_unlink the segment"


@check("rig yaml -> rectifier reproduces the calibrated baseline")
def _():
    from dma_live.calib import StereoRectifier, load_rig

    rig_yaml = """%YAML:1.0
cameras:
    - {T_SC: [1.0, 0.0, 0.0, 0.0,   0.0, 1.0, 0.0, 0.0,   0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 1.0],
       image_dimension: [1280, 800],
       distortion_coefficients: [-0.013, 0.036, -0.036, 0.014],
       distortion_type: equidistant,
       focal_length: [565.6, 565.0],
       principal_point: [643.4, 374.7],
       dma_queue: 2}
    - {T_SC: [1.0, 0.0, 0.0, 0.043,  0.0, 1.0, 0.0, 0.0,   0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 1.0],
       image_dimension: [1280, 800],
       distortion_coefficients: [-0.014, 0.036, -0.035, 0.013],
       distortion_type: equidistant,
       focal_length: [565.7, 565.4],
       principal_point: [644.1, 376.8],
       dma_queue: 1}
camera_parameters:
    deep_stereo_indices: [0, 1]
    fov_scale: 1.0
    stereo_network_width: 512
    stereo_network_height: 320
"""
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        fh.write(rig_yaml)
        path = fh.name
    rig = load_rig(path)
    assert (rig.left.dma_queue, rig.right.dma_queue) == (2, 1)
    assert (rig.net_width, rig.net_height) == (512, 320)
    rect = StereoRectifier(rig, 512, 320)
    assert abs(rect.baseline_m - 0.043) < 1e-3, f"baseline {rect.baseline_m}"
    assert rect.fx > 0 and rect.fy > 0

    left = np.zeros((800, 1280, 3), np.uint8)
    right = np.zeros((800, 1280, 3), np.uint8)
    lr, rr = rect.rectify(left, right)
    assert lr.shape == (320, 512, 3) and rr.shape == (320, 512, 3)


@check("disparity -> depth invalidation rules")
def _():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from run_live_dma import disparity_to_depth_mm

    disp = np.full((320, 512), 40.0, np.float32)
    disp[0, 0] = 0.0        # zero disparity -> invalid
    disp[0, 1] = -1.0       # negative -> invalid
    disp[0, 2] = np.inf     # occlusion sentinel -> invalid
    disp[10, 5] = 100.0     # u - d < 0: match off the right image -> invalid
    d = disparity_to_depth_mm(disp, fx=380.0, baseline_m=0.043, z_near=0.1, z_far=10.0)
    assert d.dtype == np.uint16
    assert d[0, 0] == 0 and d[0, 1] == 0 and d[0, 2] == 0 and d[10, 5] == 0
    expect = int(round(380.0 * 0.043 / 40.0 * 1000.0))
    assert abs(int(d[100, 300]) - expect) <= 1


@check("viewer renders a pane")
def _():
    from dma_live.viewer import render_depth_pane

    depth = np.zeros((320, 512), np.uint16)
    depth[100:200, 100:200] = 1500
    for kwargs in ({"viz_max_m": 5.0}, {}):  # fixed span, then the autoscale
        pane = render_depth_pane(depth, footer="selftest", **kwargs)
        assert pane.ndim == 3 and pane.shape[1] == 512
        assert pane[150, 150].any(), "valid pixels must be coloured"
        assert not pane[10, 10].any(), "invalid pixels must be black"

    # The ramp is shared with OKVIS2-X tools/vio_tuner/depth.py. Pure black is
    # reserved for INVALID, so no stop on the ramp may approach it — otherwise
    # the farthest valid pixel becomes indistinguishable from a hole.
    from dma_live.viewer import _RAMP_NEAR_TO_FAR, _ramp

    assert len(_RAMP_NEAR_TO_FAR) == 8, "ramp stop count drifted from vio_tuner"
    stops = _ramp(np.linspace(0.0, 1.0, 256))
    assert stops.sum(axis=-1).min() > 100.0, "a ramp stop is near-black"
    near, far = stops[0], stops[-1]
    assert near[0] > near[2] and far[2] > far[0], "ramp must run near=warm -> far=cool"

    # The LUT is an OPTIMISATION, never a redefinition: colourise_depth gathers
    # off _RAMP_LUT instead of interpolating per pixel (16.7 ms -> 2.4 ms on a
    # 512x320 frame). It must stay within 1 LSB of the exact `_ramp`, or this
    # tool's depth reads differently from vio_tuner's for the same millimetres.
    from dma_live.viewer import _RAMP_LUT, _RAMP_LUT_N, colourise_depth

    exact = np.clip(_ramp(np.linspace(0.0, 1.0, _RAMP_LUT_N)) + 0.5, 0, 255).astype(np.uint8)
    assert _RAMP_LUT.shape == (_RAMP_LUT_N, 3), "LUT shape drifted"
    assert np.array_equal(_RAMP_LUT, exact), "LUT is not _ramp evaluated on its own grid"

    # Round trip a real frame: every valid pixel within 1 LSB of the exact
    # ramp, and INVALID must still be pure black (black is the hole sentinel).
    depth = np.zeros((16, 64), dtype=np.uint16)
    depth[:] = np.linspace(200, 5000, 64).astype(np.uint16)[None, :]
    depth[0, :4] = 0
    span = (0.2, 5.0)
    got = colourise_depth(depth, span)
    d_m = depth.astype(np.float32) / 1000.0
    t = np.clip((d_m - span[0]) / (span[1] - span[0]), 0.0, 1.0)
    ref = np.clip(_ramp(t) + 0.5, 0, 255).astype(np.uint8)
    valid = depth != 0
    err = np.abs(got[valid].astype(np.int16) - ref[valid].astype(np.int16))
    assert err.max() <= 1, f"LUT colourisation drifts {err.max()} LSB from _ramp"
    assert (got[~valid] == 0).all(), "INVALID pixels must stay pure black"


@check("GPU depth post-processing matches the CPU path (needs a GPU; skips in CI)")
def _():
    import torch

    if not torch.cuda.is_available():
        print("     .. SKIPPED: no GPU in this environment (expected in CI)")
        return

    from run_live_dma import GpuDepthPost, disparity_to_depth_mm
    from dma_live import viewer as vmod

    H, W = 32, 64
    fx, base, zn, zf = 191.77, 0.0790, 0.1, 10.0
    rng = np.random.default_rng(0)
    disp = (rng.random((H, W)).astype(np.float32) * 40.0 + 2.0)
    disp[0, :3] = 0.0          # exercise the disp<=0 rule
    disp[1, :3] = 1e-6         # exercise z_far
    d_t = torch.from_numpy(disp).cuda()

    post = GpuDepthPost(torch, vmod, H, W, fx, base, zn, zf)
    depth_gpu, rgb_gpu, span_gpu = post(d_t, 0.0)

    depth_cpu = disparity_to_depth_mm(disp, fx, base, zn, zf)
    assert np.array_equal(depth_gpu, depth_cpu), "GPU depth_mm differs from CPU"

    span_cpu = vmod.depth_span_m(depth_cpu)
    assert span_cpu is not None and span_gpu is not None
    assert abs(span_gpu[0] - span_cpu[0]) < 2e-3 and abs(span_gpu[1] - span_cpu[1]) < 2e-3, \
        f"span drift {span_gpu} vs {span_cpu}"

    rgb_cpu = vmod.colourise_depth(depth_cpu, span_cpu)
    err = np.abs(rgb_gpu.astype(np.int16) - rgb_cpu.astype(np.int16))
    assert err.max() <= 1, f"GPU colourisation drifts {err.max()} LSB from CPU"
    assert (rgb_gpu[depth_gpu == 0] == 0).all(), "INVALID must stay pure black on the GPU path"


@check("torch is the CUDA build and the model code imports")
def _():
    import torch

    assert torch.version.cuda is not None, "CPU-only torch wheel in the image"
    from core.foundation_stereo import FoundationStereo  # noqa: F401
    from dma_live.stereo_source import decode_to_rgb  # noqa: F401


@check("serialized-load path resolves (unpickler deps, default volume kernel)")
def _():
    # torch.load of a serialized nn.Module resolves class paths at unpickle
    # time. Anything core.foundation_stereo pulls in must therefore import
    # cleanly in the image, with no checkpoint and no GPU.
    from core.extractor import ContextNetSharedBackbone, DepthAnythingFeature, Feature  # noqa: F401
    from core.update import BasicSelectiveMultiUpdateBlock  # noqa: F401
    from core.geometry import Combined_Geo_Encoding_Volume  # noqa: F401

    # The default cost-volume kernel must exist WITHOUT triton: the live node
    # runs --optimize-build-volume pytorch1, and triton has no aarch64 wheel.
    from core.submodule import build_gwc_volume_optimized_pytorch1  # noqa: F401
    import core.submodule as sm

    assert hasattr(sm, "build_gwc_volume_triton"), "triton builder symbol missing"

    # This family distilled the ViT-L away: DepthAnythingFeature survives only
    # as a config stub. If it ever becomes an nn.Module again, the base image
    # needs its torch-hub prefetch back (see docker/base.Dockerfile).
    import torch.nn as nn

    assert not issubclass(DepthAnythingFeature, nn.Module), \
        "DepthAnythingFeature is a Module again — restore the dinov2 hub prefetch"

    from Utils import AMP_DTYPE
    import torch

    assert AMP_DTYPE is torch.float16, f"unexpected AMP dtype {AMP_DTYPE}"

    # The released checkpoints are serialized modules whose pickles name
    # core.distill_block.{ForwardHelper,PostForwardHelper} — ALL of them, the
    # three documented ones included. That module opens with
    # `from foundation_stereo_ori.submodule import FeatureAtt`, a namespace
    # upstream did not ship, so without our shim torch.load dies with
    # ModuleNotFoundError before restoring a single weight. This check is the
    # gate: if it fails, no checkpoint on this branch can load.
    import core.distill_block  # noqa: F401
    import foundation_stereo_ori.submodule as fso_sm
    import core.submodule as core_sm

    assert fso_sm is core_sm, "shim must ALIAS core.submodule, not duplicate it"
    assert hasattr(fso_sm, "FeatureAtt")

    # The root class the pickles instantiate. `FoundationStereo` also exists in
    # this module (upstream keeps it) — the serialized models are the Fast one.
    from core.foundation_stereo import FastFoundationStereo  # noqa: F401


if __name__ == "__main__":
    if FAILURES:
        print(f"\n{len(FAILURES)} selftest check(s) FAILED")
        sys.exit(1)
    print("\nall image selftest checks passed")
