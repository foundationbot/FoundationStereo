# syntax=docker/dockerfile:1
# ============================================================================
# FoundationStereo base image — CUDA + torch + the DMA.common Python surface.
#
# Mirrors OKVIS2-X's docker/base.Dockerfile mechanism: CI's build-base job
# content-keys this file (sha256 of its full text + the dma-common and cuda
# registry digests + build args) and only rebuilds when the key changes.
# cache-bust: 2026-08-21 — bump this date to force build-base to REBUILD the
# base rather than re-point a cached one.
# ============================================================================
ARG BASE_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04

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

# Inference deps. Deliberately NOT flash-attn / xformers: the model's
# attention runs on F.scaled_dot_product_attention, and neither package has
# sane aarch64 wheels. opencv HEADLESS: no GUI stack in the image; open3d is
# not needed (Utils.py imports it lazily, only for point-cloud export).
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

# --- Prefetch the network-touching model constructors -----------------------
# FoundationStereo's __init__ downloads two things even though the checkpoint
# later overwrites all weights: the dinov2 torch-hub REPO (a code zip) and
# timm's edgenext_small weights. Bake both caches so the robot image never
# reaches for the internet at startup.
ENV TORCH_HOME=/opt/torch-hub \
    HF_HOME=/opt/hf-home \
    XFORMERS_DISABLED=1
RUN python3 - <<'EOF'
import timm, torch
torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", pretrained=False)
timm.create_model("edgenext_small", pretrained=True, features_only=True)
print("torch-hub + timm caches primed")
EOF

ENV OPENCV_IO_ENABLE_OPENEXR=1
