# Deploying Fast-FoundationStereo live depth on a phantom robot

The pod reads the DMA camera queues (`/dev/shm/video_meta_camN` +
`/dev/shm/video_frames_camN`), runs Fast-FoundationStereo on the rectified pair,
publishes `ethercat_ipc::DepthImageData` to the `/depth_image` shm ring
(uint16 mm, 0 = invalid, dma_common ≥ 2.10.0 wire), and serves an MJPEG view.

```
dma-video ──► /video_*_cam{L,R} ──► foundationstereo pod ──► /depth_image
                                            └──► http://phantom13:9310/
```

## Camera passthrough: see the queues before depth is deployable

`foundationstereo-stream.yaml` runs the same node without the model — DMA
queues in, MJPEG out on :9310, no checkpoint, no CUDA, and **no `/depth_image`
writer**, so it is safe next to a running OKVIS. It is the fastest answer to
"are the cameras actually live, and is the rig yaml giving us the right two
eyes" — and with `--rectify`, "is the pair the model would consume actually
rectified".

```bash
k0s kubectl apply -f deployment/foundationstereo-stream.yaml
curl -s http://phantom13:9310/stats.json    # frames_streamed must CLIMB
```

`frames_streamed` climbing is the only proof worth having: a stale shm segment
renders a perfectly plausible still frame.

Only one of `foundationstereo` and `foundationstereo-stream` can run at a time
— both bind hostPort 9310. Swapping means deleting one before applying the
other.

| flag | default | meaning |
|---|---|---|
| `--calib` | `/etc/okvis/mk13_stereo.yaml` | rig yaml; supplies the queue indices (optional if both `--*-cam` are given and `--rectify` is off) |
| `--left-cam/--right-cam` | rig `dma_queue` | queue indices; `--right-cam -1` streams the left eye alone |
| `--rectify` | off | stream the rectified pair (the model's input) instead of raw queue frames |
| `--max-width` | 1280 | downscale the finished side-by-side pane (0 = native) |
| `--max-fps` | 15 | cap the encode rate |
| `--port` | 9310 | MJPEG viewer |

Endpoints: `/` (page), `/stream.mjpg` (`/depth.mjpg` still works), `/stats.json`,
`/healthz`. Unlike the depth node this does **not** drop out-of-tolerance
pairs — the capture delta is printed in the footer instead, because a frame
that is useless for inference is still useful to look at.

## One-time: stage the checkpoint on the node

Models are never baked into the image (multi-GB). On the robot:

This branch loads a **serialized module**, not a state_dict: `torch.load`
returns the built model, and `--ckpt-dir` points at the `.pth` FILE.

Download the weights from upstream's Drive folder (linked in `readme.md`,
"Weights and Trade-off") into `weights/<run>/`, then push them to the node.
Three runs are supported:

| run | accuracy | upstream latency (3090, 640×480) |
|---|---|---|
| `23-36-37` | highest — the manifest default | 49.4 ms @ 8 iters, 41.1 ms @ 4 |
| `20-26-39` | middle | 43.6 ms @ 8 iters, 37.5 ms @ 4 |
| `20-30-48` | lowest | 38.4 ms @ 8 iters, 29.3 ms @ 4 |

```bash
RUN=23-36-37   # or 20-26-39 / 20-30-48
ssh root@phantom13 "mkdir -p /etc/phantomos/foundationstereo-models/$RUN"
# from the workstation:
scp weights/$RUN/model_best_bp2_serialize.pth \
    root@phantom13:/etc/phantomos/foundationstereo-models/$RUN/
# cfg.yaml is optional for `live` (the serialized module carries its own
# .args) but scripts/run_demo.py still reads it — stage it if you use demo:
scp weights/$RUN/cfg.yaml root@phantom13:/etc/phantomos/foundationstereo-models/$RUN/
```

Those numbers are a 3090; Thor is slower, so treat them as an ordering, not a
prediction. The FoundationStereo branch measures **462 ms** on this same rig
at 512×320 for comparison.

## Every deploy: verify the image BEFORE trusting it

A green CI build proves the in-graph selftest ran for that commit — but the
tag you deploy is what matters. On the robot (k0s = containerd, no docker):

```bash
IMG=$(awk '/^      image:/{print $2}' deployment/foundationstereo.yaml)
k0s kubectl -n positronic run fs-selftest --rm -it --restart=Never \
  --image="$IMG" --overrides='{"spec":{"imagePullSecrets":[{"name":"dockerhub-creds"}],"runtimeClassName":"nvidia"}}' \
  -- selftest
# expect: "all image selftest checks passed"
```

## Bring-up order and the single-writer rule

1. **`/depth_image` has exactly one writer.** OKVIS publishes the same
   channel when `ui_publish_depth` / `OKVIS_PUBLISH_DEPTH` is on (the mk13
   rig yaml currently enables it). Either keep the okvis2x pod's depth
   publish off, or run this pod with `--queue /depth_image_fs`.
2. Confirm the cameras are live: `ls -la /dev/shm/video_meta_cam*` and check
   the mtimes tick. (Do NOT trust `detect-cameras.sh` — the producer pod
   holds the USB devices.)
3. Check the `image:` line in `foundationstereo.yaml` is a tag you verified
   on this node, then apply. Both pods run the image's own code as of
   c212df2 — there is no ConfigMap to refresh any more, so a repo edit
   reaches the robot only through a new CI tag:
   ```bash
   k0s kubectl apply -f deployment/foundationstereo.yaml
   k0s kubectl -n positronic logs -f foundationstereo
   ```
   A bare Pod's spec is immutable: changing args/mounts is delete + apply,
   not apply alone (the error names only `image` as mutable).
4. Trust the queue only once its head ADVANCES (an orphaned segment from a
   dead producer reads perfectly and lies):
   ```bash
   # watch the sequence move between two reads
   python3 - <<'EOF'
   import struct, time
   for _ in range(2):
       with open('/dev/shm/depth_image','rb') as f: buf=f.read(72)
       print('head', struct.unpack_from('<Q', buf, 64)[0]); time.sleep(1)
   EOF
   ```
5. Viewer: `http://phantom13:9310/` from any machine on the robot's network
   (hostNetwork pod — the port is bound on the host). `/stats.json` has
   rate/sync counters, `/healthz` backs the k8s probes.

Restart = delete + re-apply (bare Pod, `restartPolicy: Never`, spec immutable):

```bash
k0s kubectl -n positronic delete pod foundationstereo --grace-period=30
k0s kubectl apply -f deployment/foundationstereo.yaml
```

On shutdown the publisher writes one all-invalid tombstone frame and then
unlinks `/depth_image`, so a consumer that stays attached sees "no valid
pixels" rather than a frozen last scene, and a re-attach finds nothing rather
than stale depth.

## TensorRT (optional): 1.5x end-to-end

Measured on phantom13, 23-36-37 @ 320x512, iters=11, max_disp=192:

| | PyTorch fp16 | TensorRT |
|---|---|---|
| inference | 96.1 ms | **57.7 ms** |
| end-to-end | 9.22 Hz | **13.99 Hz** |
| GPU memory | 764 MiB | 1226 MiB |

Accuracy against the PyTorch path on a real pair: 99.6% of pixels within
0.5 px of disparity, correlation 0.999946, median depth difference **0 mm**
(p99 2 mm, max 56 mm).

**An engine is a compiled artifact, not a checkpoint.** Baked in at build:
the weights, the resolution, `valid_iters`, `max_disp`, the GPU architecture
and the TensorRT version. One engine = one configuration; `--ckpt-dir` and
`--valid-iters` stop being live knobs. Changing any of them means exporting
and building again (~6 min, ~69 MB). Engines are NOT in the image and NOT in
the repo — build them on the robot.

```bash
# 1. export ONNX at the EXACT config the node runs (H/W and iters bake in)
python3 scripts/make_single_onnx.py \
    --model_dir /fs-models/23-36-37/model_best_bp2_serialize.pth \
    --save_path /output/trt --height 320 --width 512 \
    --valid_iters 11 --max_disp 192 \
    --onnx_name ffs_23-36-37_320x512_it11_md192

# 2. build the engine (TensorRT Python API; the pip wheels ship no trtexec)
#    Build WEAKLY TYPED — see the trap below.
# 3. point the node at it
#    --trt-engine=/output/trt/ffs_23-36-37_320x512_it11_md192.engine
```

**Traps, all of which cost time on 2026-08-24:**

- **Do NOT convert the ONNX to fp16 first.** TensorRT 11 networks are
  STRONGLY TYPED and `BuilderFlag.FP16` no longer exists, so a converted graph
  must be perfectly type-consistent — and it cannot be:
  `PositionalEncodingFourier` builds its embedding INSIDE the graph from
  `Range`/`sin`/`cos`, so it stays float32 and feeds a half-weighted Conv,
  which TRT rejects. `onnxconverter-common` cannot fix this with or without an
  `op_block_list`. Export FP32 and build with `create_network(0)` (weakly
  typed) — TRT then picks precisions itself and reaches 57.7 ms.
- **`torch.onnx.export` needs `dynamo=False`** on torch >= 2.9: the dynamo
  exporter has no ONNX function for `aten.adaptive_max_pool2d`, which
  `ChannelAttentionEnhancement` uses. Already set in `make_single_onnx.py`.
- **The engine expects IMAGENET-NORMALISED input.** The export patches
  `normalize_image` to the identity, so `TrtStereo` in `run_live_dma.py`
  normalises before the engine. Feeding raw 0-255 gives plausible-looking,
  wrong depth.
- `EXPLICIT_BATCH` and `platform_has_fast_fp16` were both removed in TRT 11.

## Knobs

| flag | default | meaning |
|---|---|---|
| `--calib` | `/etc/okvis/mk13_stereo.yaml` | OKVIS rig yaml; eyes + queues + intrinsics come from here |
| `--left-cam/--right-cam` | rig `dma_queue` | override the video queue indices |
| `--net-width/height` | rig `stereo_network_*` (512×320) | rectified/network size; wire ceiling 512×320, must be 32-divisible |
| `--valid-iters` | 8 | GRU iterations; upstream profiles this family at 8 and 4 |
| `--max-disp` | 192 | cost-volume disparity range. A **runtime** knob here (set on the loaded module) — no `cfg.yaml` edit. 192 px ⇒ 7.9 cm minimum depth on the mk13 rig |
| `--optimize-build-volume` | `pytorch1` | cost-volume kernel. `triton` is implemented upstream but triton is not installed in the image and has no aarch64 wheel |
| `--trt-engine` | unset | path to a compiled TensorRT engine. When set the engine runs INSTEAD of PyTorch and `--ckpt-dir` is never loaded; the sidecar `.yaml` is checked against `--valid-iters`/`--max-disp`/resolution and a mismatch is FATAL |
| `--queue` | `/depth_image_fs` | output ring name — shared with the FoundationStereo branch's pod, so only one may run |
| `--port` | 9310 | MJPEG viewer (0 disables) |
| `--z-near/--z-far` | 0.1 / 10.0 m | outside → invalid (0) |
| `--sync-tol-ms` | 5.0 | max L/R capture delta (rig `timestamp_tolerance`) |
| `--viz-max-m` | 5.0 | fixed colormap span |
| `--show-left` | off | stream the rectified left eye beside the depth |
| `--show-right` | off | also stream the rectified right eye — with `--show-left` that is the three-pane view (left \| right \| depth) |

## CI / images

- `.circleci/config.yml` mirrors OKVIS2-X: `build-base` content-keys
  `foundationstereo-base` from `docker/base.Dockerfile` (the dma-common pin
  in that file is the single source of wire truth; unresolvable pin = hard
  fail, no main-latest fallback), `build-image` runs the selftest inside the
  build graph, branch builds publish behind a `hold-publish` approval.
- Tags: `thor-…` (arm64/robot), `amd64-…` (workstation), merged manifest
  without prefix. Branch `feat/foo` → `feat-foo-<yymmdd>.<n>.0`.
- Required CircleCI project env vars: `DOCKER_USER`, `DOCKER_PASS`.
