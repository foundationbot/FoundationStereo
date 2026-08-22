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

- Branch **`feat/dma-live-depth`** @ `6b6b364` on `master` (upstream mirror at
  `6e88068`). NOT pushed at the time of writing; origin is
  `Ketan13294/FoundationStereo`, no `upstream` remote to NVlabs.
- CI has never run: the CircleCI project must be enabled for the repo with
  project env vars `DOCKER_USER` / `DOCKER_PASS` before the first push builds.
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

- `scripts/run_live_dma.py` — the node. `dma_live/` — calib parsing +
  rectification, stereo pairing, publisher, viewer.
- `dma_live/video_queue_reader.py` is **vendored byte-identical** from
  `DMA.streams/python/dma_video/video_queue_reader.py` (same convention as
  positronic_control and dino_vision). Do not edit it here; fix the source
  repo and re-copy.
- Calibration source of truth is the **OKVIS rig yaml** the robot stages at
  `/etc/phantomos/okvis/mk13_stereo.yaml` (mounted read-only at `/etc/okvis`).
  Eyes and queues come from it: on phantom13 **left = queue 2, right =
  queue 1** (the head_camera.json labels are swapped — 2026-08-16 role fix).
  Rectified at 512×320: fx≈186.3, **baseline 0.0431 m** (measured with the
  real file; matches Kalibr's cam-cam distance).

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
- The manifest's `image:` is a deliberate `CHANGEME` — set it to a verified
  CI tag before applying.
- Stage the checkpoint once:
  `scp pretrained_models/23-51-11/{model_best_bp2.pth,cfg.yaml} root@phantom13:/etc/phantomos/foundationstereo-models/23-51-11/`

## 6. Open items

1. Push `feat/dma-live-depth`; enable the CircleCI project + env vars; approve
   `hold-publish`; verify + pin the tag in the manifest.
2. Measure the Thor inference rate (ViT-L @ 512×320, 16 iters, fp16). If too
   slow: the TensorRT path is the follow-up — export via `scripts/make_onnx.py`
   (H/W and iters are BAKED at export; batch is the only dynamic axis), build
   with trtexec `--fp16` on the robot GPU (engines are device-specific), load
   from `/fs-models`. The shm/rectify/publish layers don't change.
3. Decide the `/depth_image` ownership split vs OKVIS (`--queue` flag exists).
4. Consider pinning `DMA_COMMON_TAG` to an immutable sha-style tag once
   dma-common's `feat/AI-1125` merges.
