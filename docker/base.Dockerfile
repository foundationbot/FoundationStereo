# syntax=docker/dockerfile:1
# ============================================================================
# Fast-FoundationStereo base image — CUDA + torch + the DMA.common Python surface.
#
# Mirrors OKVIS2-X's docker/base.Dockerfile mechanism: CI's build-base job
# content-keys this file (sha256 of its full text + the dma-common and cuda
# registry digests + build args) and only rebuilds when the key changes.
# cache-bust: 2026-08-24c — bump this date to force build-base to REBUILD the
# base rather than re-point a cached one.
# ============================================================================
# RUNTIME, not devel. Measured 2026-08-24 inside the devel-based image:
# /usr/local/cuda-13.0 was 4.95 GB on disk — nvcc, libcublas-dev (1.07 GB),
# nsight-compute (514 MB), libcufft-dev, libnpp-dev — while torch's cu130
# wheels ship their OWN 2.87 GB of CUDA libs under site-packages/nvidia/,
# and those are the ones torch actually loads. Nothing in this image compiles
# at runtime, so the toolkit was pure weight on a robot.
# devel 3.84 GB -> runtime 1.73 GB compressed.
ARG BASE_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu24.04

# --- DMA.common pin: THE single source of truth --------------------------
# Keep it UNSUFFIXED: CI appends -aarch64 on the thor build. A branch name is
# not a statement about which wire format you want — this pin is. It must
# resolve to a dma-common >= 2.10.0 (branch feat/AI-1125 or later): that is
# where the /depth_image wire type and its pybind (DepthImageQueue) landed.
ARG DMA_COMMON_TAG=feat-AI-1125-latest
FROM foundationbot/dma-common:${DMA_COMMON_TAG} AS dma_common

FROM ${BASE_IMAGE}

ARG TORCH_VERSION=2.12.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# --- Python env -----------------------------------------------------------
# A venv (not --break-system-packages) so the site-packages dir is a single,
# known place the dma_ipc extension can be dropped into and verified.
ENV FS_VENV=/opt/fs-venv
RUN python3 -m venv ${FS_VENV}
ENV PATH=${FS_VENV}/bin:$PATH

# torch first and alone: it is the biggest layer and the least churny.
# The cu130 wheels exist for both x86_64 and aarch64 (sbsa) — same pin the
# OKVIS2-X base uses for libtorch.
RUN pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} \
        torch==${TORCH_VERSION} torchvision

# Inference deps. Deliberately NOT flash-attn / xformers: nothing under
# core/ references either (upstream's own dockerfile installs xformers but
# never imports it), and neither has sane aarch64 wheels. TRITON is likewise
# absent on purpose: core/submodule.py guards its import with try/except and
# build_gwc_volume_triton is only reachable via --optimize-build-volume triton,
# which this node does not use. opencv HEADLESS: no GUI stack in the image;
# open3d is not needed (Utils.py wraps its import in try/except).
RUN pip install --no-cache-dir \
        numpy \
        opencv-python-headless \
        omegaconf \
        timm \
        einops \
        scipy \
        pillow \
        imageio \
        pyyaml \
        huggingface-hub

# --- DMA.common: headers (reference/verification) + Python bindings --------
# The dma-common image builds dma_ipc against ubuntu 24.04's python3.12 —
# the same interpreter this image runs — and links only librt, so the .so
# drops straight into our venv. The pure-Python dma_common package sits
# beside it, exactly as the dma-common image co-locates them.
COPY --from=dma_common /usr/local/include/dma_common /usr/local/include/dma_common
RUN --mount=type=bind,from=dma_common,source=/usr/local/lib,target=/mnt/dma-lib \
    set -eu; \
    SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    SO="$(find /mnt/dma-lib -name 'dma_ipc*.so' -print -quit)"; \
    test -n "$SO" || { echo "FATAL: dma_ipc*.so not found in the dma-common image"; exit 1; }; \
    cp "$SO" "$SITE/"; \
    PKG="$(dirname "$SO")/dma_common"; \
    test -d "$PKG" || { echo "FATAL: dma_common python package not beside dma_ipc in the dma-common image"; exit 1; }; \
    cp -r "$PKG" "$SITE/"

# --- Verify the wire surface this image must ship ---------------------------
# A thin or stale dma-common layer must fail HERE, not at 2 am on the robot.
# Same floor the dma-common image asserts about itself (>= 23 headers), plus
# the two things this repo actually depends on: the depth wire header and the
# pybind class.
RUN set -eu; \
    test -f /usr/local/include/dma_common/depth_image_ipc_types.h \
        || { echo "FATAL: depth_image_ipc_types.h missing — the pinned dma-common predates /depth_image"; exit 1; }; \
    N="$(ls -1 /usr/local/include/dma_common | wc -l)"; \
    test "$N" -ge 23 || { echo "FATAL: only $N dma_common headers, expected >= 23 (thin/stale base)"; ls /usr/local/include/dma_common; exit 1; }; \
    python3 - <<'EOF'
import dma_common, dma_ipc
assert hasattr(dma_ipc, "DepthImageQueue"), "dma_ipc predates the /depth_image wire type"
assert hasattr(dma_ipc, "DepthImageData")
print("dma_common", dma_common.__version__, "+ dma_ipc with DepthImageQueue: OK")
EOF

# --- Prefetch the one network-touching constructor --------------------------
# The live node loads a SERIALIZED module, and unpickling never calls
# __init__, so in the normal path nothing here reaches the network at all.
# This bakes timm's edgenext_small anyway, because `Feature.__init__` still
# calls timm.create_model(pretrained=True) and anything that CONSTRUCTS the
# model rather than unpickling it (a future export/retrain script) would
# otherwise hit the internet from the robot.
#
# The dinov2 torch-hub prefetch that the FoundationStereo branch needed is
# GONE: this family distilled the ViT-L away, DepthAnythingFeature is a bare
# config stub in core/extractor.py, and there is no dinov2/ tree to import.
ENV TORCH_HOME=/opt/torch-hub \
    HF_HOME=/opt/hf-home \
    XFORMERS_DISABLED=1
RUN python3 - <<'EOF'
import timm
timm.create_model("edgenext_small", pretrained=True, features_only=True)
print("timm cache primed")
EOF

# --- TensorRT + ONNX ------------------------------------------------------
# Deliberately LAST: this is by far the largest layer in the image
# (tensorrt_cu13_libs is a 2.58 GB wheel), so keeping it at the end means a
# change anywhere above it does not have to re-push or re-pull it once
# build-base has a layer cache to reuse (see .circleci/config.yml).
#
# The engine is built and loaded IN THE IMAGE, never installed on the robot —
# phantom13 has no TensorRT and no trtexec, and host packages are out of
# bounds. The pip wheels do not ship the trtexec binary either, which is fine:
# upstream's scripts/build_plugin_trt.py drives the TensorRT PYTHON API
# (trt.Builder), so a binary is not needed.
#
# tensorrt-cu13 matches the cu130 torch above. The bindings are ABI-specific
# (cp312, the ubuntu 24.04 interpreter); the libs wheel is py3-none. Both are
# pulled from NVIDIA's index — PyPI carries only redirect stubs for them.
# Versions are PINNED: an engine is tied to the TensorRT that built it, so a
# silent minor bump would invalidate every engine staged on the robot.
ARG TENSORRT_VERSION=11.2.1.2
RUN pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com \
        tensorrt-cu13-bindings==${TENSORRT_VERSION} \
        tensorrt-cu13-libs==${TENSORRT_VERSION} \
        tensorrt-cu13==${TENSORRT_VERSION} \
        onnx onnxscript \
    && python3 -c "import tensorrt, onnx; print('tensorrt', tensorrt.__version__, '| onnx', onnx.__version__)"

# --- Slim pass ---------------------------------------------------------------
# triton arrives as a torch dependency and is 660 MB. Nothing here uses it:
# the live node runs --optimize-build-volume pytorch1, core/submodule.py
# guards `import triton` with try/except, and build_gwc_volume_triton raises
# if selected. torch only reaches for it via torch.compile / inductor, which
# this image never uses (the export scripts even set TORCH_COMPILE_DISABLE).
# torch/include is C++ headers for extension builds, and the static .a
# archives are link-time only — neither is reachable at runtime.
RUN set -eu; \
    pip uninstall -y triton 2>/dev/null || true; \
    SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -rf "$SITE/torch/include" "$SITE/torch/test"; \
    find "$SITE" -name '*.a' -delete; \
    find "$SITE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true; \
    python3 -c "import torch, cv2, numpy; print('post-slim torch', torch.__version__, 'cuda', torch.version.cuda)"

ENV OPENCV_IO_ENABLE_OPENEXR=1
