# syntax=docker/dockerfile:1
# ============================================================================
# Fast-FoundationStereo app image. Three stages, same shape as OKVIS2-X:
#   build : source on top of the base (deps + dma_ipc live in the base)
#   test  : in-graph selftest — CI builds this target with no output; the
#           RUN executing it IS the test gate
#   app   : the published stage (default)
#
# BASE_IMAGE is pinned by CI to the content-keyed base tag resolved by the
# build-base job (foundationstereo-base:<arch>-k<key>); the :thor default
# only serves hand builds.
# ============================================================================
ARG BASE_IMAGE=foundationbot/foundationstereo-base:thor

FROM ${BASE_IMAGE} AS build

WORKDIR /home/FoundationStereo
COPY . .

# Byte-compile everything the live path can import: a syntax error must fail
# the build, not the robot bring-up.
# NOTE: core/distill_block.py is training-only and imports a module
# (foundation_stereo_ori) that does not ship in this repo, so it is compiled
# but must never be imported by the live path.
RUN python3 -m compileall -q core foundation_stereo_ori dma_live scripts Utils.py

# ---------------------------------------------------------------------------
FROM build AS test
# CACHEBUST re-executes the selftest on every CI run even when the layer
# inputs are unchanged (buildkit would otherwise serve a cached green).
ARG CACHEBUST=0
RUN echo "cachebust ${CACHEBUST}" && python3 tests/image_selftest.py

# ---------------------------------------------------------------------------
FROM build AS app

# Models are NOT in the image (mounted at runtime like OKVIS's
# /okvis-models): /fs-models must contain <run>/model_best_bp2_serialize.pth.
# cfg.yaml is not read by the live node on this branch — the serialized module
# carries its own .args — but stage it anyway for scripts/run_demo.py.
VOLUME ["/fs-models", "/output"]

ENV OMP_NUM_THREADS=4

RUN install -m 0755 /home/FoundationStereo/docker/entrypoint.sh /usr/local/bin/entrypoint.sh \
    && test -s /usr/local/bin/entrypoint.sh && bash -n /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
# Default: the live DMA node with its phantom-suitable defaults
# (/etc/okvis/mk13_stereo.yaml, /fs-models/23-36-37, viewer :9310).
CMD ["live"]
