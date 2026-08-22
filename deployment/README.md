# Deploying FoundationStereo live depth on a phantom robot

The pod reads the DMA camera queues (`/dev/shm/video_meta_camN` +
`/dev/shm/video_frames_camN`), runs FoundationStereo on the rectified pair,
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
# code ships in a ConfigMap while the pinned image predates the `stream` app
k0s kubectl -n positronic create configmap fs-stream-code \
  --from-file=stream_queues.py=scripts/stream_queues.py \
  --from-file=viewer.py=dma_live/viewer.py \
  --dry-run=client -o yaml | k0s kubectl apply -f -
k0s kubectl apply -f deployment/foundationstereo-stream.yaml
curl -s http://phantom13:9310/stats.json    # frames_streamed must CLIMB
```

`frames_streamed` climbing is the only proof worth having: a stale shm segment
renders a perfectly plausible still frame. Once CI publishes a tag that
contains `scripts/stream_queues.py`, drop the ConfigMap and the `command:`
override from the manifest and pass `args: [stream, ...]` instead.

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

```bash
mkdir -p /etc/phantomos/foundationstereo-models/23-51-11
# from the workstation:
scp pretrained_models/23-51-11/model_best_bp2.pth pretrained_models/23-51-11/cfg.yaml \
    root@phantom13:/etc/phantomos/foundationstereo-models/23-51-11/
```

## Every deploy: verify the image BEFORE trusting it

A green CI build proves the in-graph selftest ran for that commit — but the
tag you deploy is what matters. On the robot (k0s = containerd, no docker):

```bash
IMG=foundationbot/foundationstereo:thor-<branch>-<yymmdd>.<n>.0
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
3. Check the `image:` line in `foundationstereo.yaml`, refresh the interim
   code ConfigMap (the pinned tag predates the three-pane viewer — see the
   manifest header; skip this once a newer tag is published), then apply:
   ```bash
   k0s kubectl -n positronic create configmap fs-live-code \
     --from-file=run_live_dma.py=scripts/run_live_dma.py \
     --from-file=viewer.py=dma_live/viewer.py \
     --dry-run=client -o yaml | k0s kubectl apply -f -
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

## Knobs

| flag | default | meaning |
|---|---|---|
| `--calib` | `/etc/okvis/mk13_stereo.yaml` | OKVIS rig yaml; eyes + queues + intrinsics come from here |
| `--left-cam/--right-cam` | rig `dma_queue` | override the video queue indices |
| `--net-width/height` | rig `stereo_network_*` (512×320) | rectified/network size; wire ceiling 512×320, must be 32-divisible |
| `--valid-iters` | 16 | GRU iterations (32 = slower, slightly better) |
| `--queue` | `/depth_image` | output ring name |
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
