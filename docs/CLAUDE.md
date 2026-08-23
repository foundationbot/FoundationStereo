# CLAUDE.md — FoundationStereo live-depth working context (2026-08-21)

This repo is Ketan's fork of NVlabs FoundationStereo plus a **live DMA depth
node**: it reads the phantom robots' shared-memory camera queues, runs the
stereo model on the rectified pair, and publishes metric depth to the
`/depth_image` shm ring, with an MJPEG viewer. Companion context lives in
`../OKVIS2-X/CLAUDE.md` (robot facts, standing rules — **they apply here
too**, especially: never modify `/etc/phantom*` host configs, never deploy or
restart anything without being asked).

Everything below was verified on 2026-08-21 unless marked otherwise.

---

## 0. State

**Live state moved to the repo-root `CLAUDE.md` (session handoff) — it wins
over anything here.** Snapshot when this file was last touched (2026-08-22):
CI fully green and published on `1d58549`; the depth pod is RUNNING on
phantom13 at ~2.1 Hz with the checkpoint staged, on the **2026-08-22
recalibration** (baseline 0.0790 m — see root `CLAUDE.md` §1). As of the
evening the branch is pushed through `c212df2`, CI is green on it, and BOTH
manifests run the image's own code — the ConfigMap override era is over. No
foundationstereo pod is running: okvis2x has the robot and owns
`/depth_image`.
- Deployment target: **phantom13, k0s/containerd** (no docker daemon on the
  robot). `deployment/foundationstereo.yaml` passed a server-side dry-run
  against the live cluster; `dockerhub-creds`, runtimeclass `nvidia`, and the
  `foundation.bot/robot=true` node label all exist there.
- Viewer port **9310** was verified free on phantom13 (9299 = DMA.video
  viewer, 9300 = DMA metrics — taken).

## 1. The live pipeline (what runs where)

```
dma-video pod ──► /dev/shm/video_meta_cam{2,1} + video_frames_cam{2,1}
                        │  (meta ring + FramePool, per eye)
                        ▼
  foundationstereo pod: pair by capture_ns (≤5 ms) ─ decode (NV12/GRAY8/BGR/MJPEG)
        ─ fisheye rectify to 512×320 (maps from the OKVIS rig yaml)
        ─ FoundationStereo (torch, SDPA, fp16 autocast, valid_iters=16)
        ─ disparity → uint16 mm (0 = invalid)
                        ├──► /dev/shm/depth_image   (ShmRingBuffer, cap 4)
                        └──► http://phantom13:9310/ (MJPEG + /stats.json + /healthz)
```

- `scripts/run_live_dma.py` — the depth node. `dma_live/` — calib parsing +
  rectification, stereo pairing, publisher, viewer.
- `scripts/stream_queues.py` — the `stream` app (added 2026-08-22): the same
  queues and the same rectifier with the model and the publisher removed, so
  it runs with no checkpoint, no CUDA and no `/depth_image` writer. It
  deliberately does NOT enforce `--sync-tol-ms`: a pair too skewed to infer
  from is still worth looking at, so the delta goes in the footer instead.
  The viewer renders up to three panes (`--show-left --show-right` on the
  depth node): rectified left | rectified right | depth, in pipeline order.
- The depth pane's colour map is shared with OKVIS2-X
  `tools/vio_tuner/depth.py` — same 8-stop near=warm→far=cool ramp, same pure
  black for INVALID, same 34 px burnt-in colorbar, same JPEG q80, and the same
  per-frame 2nd–98th percentile autoscale. Keep the two in step; the selftest
  asserts the ramp's shape but only this note says WHY it has that shape.
- `dma_live/video_queue_reader.py` is **vendored byte-identical** from
  `DMA.streams/python/dma_video/video_queue_reader.py` (same convention as
  positronic_control and dino_vision). Do not edit it here; fix the source
  repo and re-copy.
- Calibration source of truth is the **OKVIS rig yaml** the robot stages at
  `/etc/phantomos/okvis/mk13_stereo.yaml` (mounted read-only at `/etc/okvis`).
  Eyes and queues come from it: on phantom13 **left = queue 2, right =
  queue 1** (the head_camera.json labels are swapped — 2026-08-16 role fix).
  Rectified at 512×320: fx≈**191.77**, **baseline 0.0790 m** (measured with
  the real file, post-recalibration; matches Kalibr's cam-cam distance). The
  pre-2026-08-22 rig gave fx≈186.3 / 0.0431 m — the cameras were repositioned
  in the head, adding **21.34°** of raw relative rotation, which
  `cv2.fisheye.stereoRectify` absorbs with 98.5% two-eye overlap left over.
  These numbers move whenever the rig is recalibrated: read them off the
  node's log line, never from this file.

## 2. Wire contracts (do not re-derive — these were measured)

### `/depth_image` — ethercat_ipc::DepthImageData

Exists only in **dma_common ≥ 2.10.0 (branch `feat/AI-1125`)** — NOT on
dma-common main. Layout (`dma_common/depth_image_ipc_types.h`):

```
header  "<qQHHffff44x" = 80 B   (timestamp_ns, sequence, width, height, fx, fy, cx, cy)
depth   uint16[512*320] at +80, row-major, STRIDE == width (not 512!)
record 327760 B · slot stride 327808 · capacity 4 · segment 1311424 B
```

- **0 mm = INVALID** — there is no validity layer. A consumer that treats 0
  as range puts a surface on the lens.
- **Freshness = `sequence`**, never `timestamp_ns` (wall clock, observability
  only — deliberately unlike the monotonic camera stamps).
- Intrinsics on the record are those **of the rectified image at its
  published size**. Never rescale from the rig yaml.
- Publish via `dma_ipc.DepthImageQueue` (pybind; `set_depth_image()` packs
  and sets width/height). Python check: `hasattr(dma_ipc, "DepthImageQueue")`.

### Video queues (per camera N)

- `/video_meta_camN`: 192-B `ShmHeader` (magic `DMA_QUEU`, head @64), 64
  slots × 128 B; slot n valid iff its 8-B sequence == n+1; the packed 51-B
  `VideoFrameMeta` sits at **slot+8** (`<qqQIIffIHHBBB>`), NOT at +64 where a
  C++ `ShmRingBuffer<VideoFrameMeta>` would put it.
- `/video_frames_camN`: a FramePool (magic `FRAMEPOO`), 64-B header
  (`<QQQQQ>`: magic, ver, num_slots, max_frame, stride) + slots of 64-B
  header + frame bytes; addressed by the meta's `pool_slot_index`.
- `capture_timestamp_ns` is DEVICE monotonic, `publish_timestamp_ns` is HOST
  monotonic — never subtract across without the min-offset estimator.
- Formats seen live: 3=NV12 (color default), 4=GRAY8, 6=BGR, 0=MJPEG.

## 3. Traps (each of these cost someone time already)

- **Single writer per queue.** OKVIS publishes `/depth_image` too when
  `ui_publish_depth` / `OKVIS_PUBLISH_DEPTH` is on — and mk13_stereo.yaml has
  it **true**. Run only one publisher, or start this node with
  `--queue /depth_image_fs`.
- **An orphaned shm segment reads perfectly and lies.** Never trust a reading
  until head/sequence ADVANCES between two looks. On clean shutdown this
  node publishes an all-invalid tombstone frame and then unlinks, precisely
  so an attached consumer sees "no valid pixels" instead of a frozen scene.
- **`Utils.py` heavy imports are lazy on purpose** (open3d/trimesh/joblib/
  pandas were module-scope; only `toOpen3dCloud` used open3d). Reintroducing
  a module-scope `import open3d` breaks the headless arm64 image, because
  `core/extractor.py` imports Utils.
- **Model construction hits the network** even though the checkpoint
  overwrites all weights: the dinov2 torch-hub repo zip and timm's
  edgenext_small weights. The base image bakes both caches
  (`TORCH_HOME=/opt/torch-hub`, `HF_HOME=/opt/hf-home`). `XFORMERS_DISABLED=1`
  is set in the base; flash-attn/xformers are NOT installed and NOT needed
  (attention runs on `F.scaled_dot_product_attention`).
- **`torch.load` needs `weights_only=False`** — upstream checkpoints carry
  non-tensor objects and torch ≥ 2.6 defaults to rejecting them.
- **`cfg.yaml` must sit beside the checkpoint** (`pretrained_models/` is
  gitignored — the models are never in the repo or the image).
- **cv2 rejects non-contiguous views**: matrix slices fed to
  `cv2.fisheye.stereoRectify` must be `np.ascontiguousarray`'d (calib.py does).
- The entrypoint dispatcher **errors on an unknown app** instead of silently
  passing an unshifted argv to the default binary (the OKVIS dispatcher trap).

## 4. CI / images (mirrors OKVIS — read its CLAUDE.md §6 for the lore)

- `docker/base.Dockerfile` `ARG DMA_COMMON_TAG=feat-AI-1125-latest` is THE
  single source of wire truth; CI appends `-aarch64` on thor. The pin is
  MUTABLE — dma-common republishes move it.
- **Deliberate divergence from OKVIS: no `main-latest` fallback.** An
  unresolvable pin fails the build. dma-common main predates `/depth_image`,
  so the fallback could only produce a broken image (OKVIS's fallback shipped
  one: `260819.1.0`).
- build-base content-keys the base (Dockerfile text + dma/cuda digests +
  args) → `foundationstereo-base:<arch>-k<key>`, handed to build-image via a
  workspace env file (parsed, never sourced).
- The Docker `test` stage runs `tests/image_selftest.py` **inside the build
  graph**: dma_ipc wire surface, a real shm round trip (segment must be
  exactly 1311424 B), rectification math, disparity→depth invalidation rules,
  viewer render, CUDA-torch + model imports. `CACHEBUST` forces re-execution.
- Tags: `bkimg-<arch>-<sha>` → promoted `<arch>-<sha>` → minted
  `<branch>-<yymmdd>.<n>.0` (`thor-`/`amd64-` + merged). Branch builds
  publish behind a `hold-publish` approval.
- Verify the tag you DEPLOY, not the build: on the robot (no docker),
  `k0s kubectl run fs-selftest --rm -it --restart=Never --image=$IMG ... -- selftest`.

## 5. Deployment (details + checklist in `deployment/README.md`)

- Bare Pod, ns `positronic`, `restartPolicy: Never` (restart = delete +
  re-apply), hostNetwork+hostIPC, hostPath `/dev/shm`, runtimeClass `nvidia`,
  caps SYS_NICE + IPC_LOCK, 4 CPU / 16 Gi.
- Mounts: `/etc/phantomos/okvis → /etc/okvis` (ro, calibration),
  `/etc/phantomos/foundationstereo-models → /fs-models` (ro, checkpoint),
  `/data/foundationstereo → /output`.
- The manifest's `image:` is pinned to a sha tag, not `CHANGEME` any more:
  `thor-c212df24bec88963e6e3ac1840edbed8364616ab`, pulled on phantom13 but
  **not yet selftested there**. A sha tag cannot drift the way a branch-date
  tag can be re-cut, which is why both manifests use one.
- Stage the checkpoint once:
  `scp pretrained_models/23-51-11/{model_best_bp2.pth,cfg.yaml} root@phantom13:/etc/phantomos/foundationstereo-models/23-51-11/`

## 6. Open items

1. ~~Push, enable CI, approve `hold-publish`, verify + pin the tag.~~ DONE
   2026-08-22: `thor-1d58549d99530d71a6dd471ecdc91433b24a21c8` is pinned in
   `deployment/foundationstereo.yaml` and its selftest passed ON the node.
2. ~~Measure the Thor inference rate.~~ MEASURED: **460–490 ms → 2.0–2.1 Hz**
   (ViT-L @ 512×320, 16 iters, fp16); cameras run 15 Hz, so ~7 of 8 frames are
   skipped. Whether that is too slow is a consumer question, still open. The
   TensorRT path is the follow-up — export via `scripts/make_onnx.py` (H/W and
   iters are BAKED at export; batch is the only dynamic axis), build with
   trtexec `--fp16` on the robot GPU (engines are device-specific), load from
   `/fs-models`. The shm/rectify/publish layers don't change. Cheaper knobs
   first: fewer `--valid-iters`, or the ViT-small `11-33-40` checkpoint.
3. Decide the `/depth_image` ownership split vs OKVIS (`--queue` flag exists).
   No longer hypothetical — okvis2x is RUNNING and publishing that ring, so
   the depth manifest's `--queue=/depth_image` is a collision waiting for
   whoever applies it next.
4. Consider pinning `DMA_COMMON_TAG` to an immutable sha-style tag once
   dma-common's `feat/AI-1125` merges.
