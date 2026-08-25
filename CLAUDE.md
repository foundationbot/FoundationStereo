# CLAUDE.md — Fast-FoundationStereo live-depth branch (created 2026-08-24)

`feat/fast-dma-live-depth`: NVlabs **Fast-FoundationStereo** (CVPR 2026) with
the same live-DMA stack as `feat/dma-live-depth`. Read that branch's
`CLAUDE.md` and `docs/CLAUDE.md` first — the wire contracts, robot facts,
CI lore and deployment traps are IDENTICAL and are not repeated here. Robot
rules from `../OKVIS2-X/CLAUDE.md` apply: never modify `/etc/phantom*` host
configs (exceptions `/etc/phantomos/okvis`, `okvis-models`,
`foundationstereo-models`), never deploy or restart without being asked.

This file covers ONLY what differs from the FoundationStereo branch.

---

## 0. Why this branch exists

Profiling `feat/dma-live-depth` on phantom13 (2026-08-24) put the live node at
**462 ms / 2.06 Hz** at 512×320, and decomposed it:

| block | share of frame |
|---|---|
| cost-volume 3D stack (build + corr_stem + att + hourglass + classifier) | ~44% |
| GRU refinement ×16 | ~36% |
| feature extraction incl. DINOv2 ViT-L | ~14% |
| everything else | ~8% |

The model was **374.5 M params, 335.3 M of it DepthAnything ViT-L** — 89.5% of
the weights for ~14% of the time. Fast-FoundationStereo distills that ViT away
and NAS-searches the cost filtering, which is exactly where the time actually
went.

**MEASURED on phantom13's Thor, 2026-08-24, GPU exclusive (no other pod), same
512×320, fp16, `optimize_build_volume=pytorch1`, 5 warmup + 15 timed passes,
median.** This is model-forward only (H2D → forward → D2H), the same bracket
the live node's `infer_ms` reports:

| run | params | iters | max_disp | median ms | range | peak MB | vs 462 ms |
|---|---|---|---|---|---|---|---|
| 23-36-37 | 17.65 M | 8 | 192 | **82.5** | 81.6–87.3 | 423 | 5.6× |
| 23-36-37 | 17.65 M | 4 | 192 | 69.2 | 68.6–71.6 | 422 | 6.7× |
| 23-36-37 | 17.65 M | 8 | 416 | 132.5 | 131.2–139.8 | 763 | 3.5× |
| 20-26-39 | 16.87 M | 8 | 192 | 76.5 | 71.3–77.9 | 420 | 6.0× |
| 20-30-48 | 15.42 M | 8 | 192 | 64.4 | 63.4–66.0 | 413 | 7.2× |
| 20-30-48 | 15.42 M | 4 | 192 | 54.0 | 53.3–55.2 | 413 | 8.6× |

**15.4–17.7 M params against 374.5 M (21× fewer), 413–423 MB peak against
2622 MB.** Add the ~30 ms of non-inference loop overhead the FoundationStereo
branch measured and the manifest default lands near **9 Hz end-to-end**, with
the fastest config plausibly at camera rate (15 Hz). Not yet confirmed in the
live node — see §4.

The `max_disp` 416 vs 192 row is worth keeping: **the same checkpoint, same
iterations, 132.5 → 82.5 ms for the disparity range alone (−38%)**, and peak
memory 763 → 423 MB. That is independent confirmation of the 2026-08-24
profile's conclusion that the cost-volume stack, not the backbone, is what
costs — and here it is a runtime flag rather than a host-config edit.

First frame is **7.7 s** (compile/warmup), noticeably worse than the
FoundationStereo branch's ~2.9 s. `readinessProbe.initialDelaySeconds` is 30,
so there is headroom, but do not shorten it.

## 1. State (end of 2026-08-24)

| what | value |
|---|---|
| branch head | **`2d5b0b9` — PUSHED.** CI: `base-*` and `build-*` GREEN, **`hold-publish` is PENDING — it needs manual approval before `publish-thor` runs, so NO IMAGE EXISTS FOR THIS COMMIT YET.** Approve it in CircleCI, then pull `thor-2d5b0b993c38eb819d216b60b2f0b90bbf655b95` |
| last PUBLISHED image | `thor-530ad3da45ea45759b8d16e789d17dacfabb9473` — pulled and selftested on the node. Has the LUT + GPU post-processing, TensorRT installed, but **NOT** the `--trt-engine` wiring (that is `2d5b0b9`) and not the slimmed base |
| base | branched from `fast/master` @ `a290ba0` (NVlabs/Fast-FoundationStereo), upstream history preserved. **The `fast` remote was removed after the import** — re-add to sync: `git remote add fast https://github.com/NVlabs/Fast-FoundationStereo.git` |
| robot | **NOTHING OF OURS IS RUNNING.** The depth pod was deleted at the end of the session; `/dev/shm/depth_image_fs` is correctly absent (clean tombstone + unlink). **`okvis2x` was deploying as of 18:0x PDT** — someone else has the node. It does not collide on port or ring (we use 9310 + `/depth_image_fs`, it uses `/depth_image` and declares no hostPorts) but it wants the same single Thor GPU. **Check who is on the robot before redeploying.** |
| weights | **STAGED AND VERIFIED.** `/etc/phantomos/foundationstereo-models/{23-36-37,20-26-39,20-30-48}/model_best_bp2_serialize.pth` + `cfg.yaml`, md5-matched. 62–71 MB each (vs 3.30 GB for FoundationStereo's `23-51-11`). Workstation copies in the gitignored `pretrained_models/fast-fs/` |
| 4th checkpoint | the zip also carries **`15-44-51`** (not in upstream's table) plus pre-exported ONNX at 320×736 / 576×960 — neither matches our 512×320. `15-44-51` is NOT staged and is unsupported: see §3 |
| **TensorRT engine** | **BUILT, VALIDATED, RUN LIVE.** `/data/foundationstereo/trt/ffs_23-36-37_320x512_it11_md192.{onnx,engine,yaml}` on the robot (mounted `/output`). Survives reboots. 69 MB engine, built in 343 s. **Live: 13.99 Hz, infer 57.7 ms** vs PyTorch's 9.22 Hz / 96.1 ms — see §8 |
| manifests | `deployment/foundationstereo.yaml`: `23-36-37`, `--valid-iters=11`, `--max-disp=192`, port 9310, queue `/depth_image_fs`, `--trt-engine` present but **COMMENTED OUT**. A durable copy lives on the robot at **`~/terrain_aware/deployment_manifests/`** (survives reboots, unlike `/tmp/fs-stream`) with a `MANIFESTS.md` — keep it in step with `deployment/` here |
| rate ladder | 15-sample medians, same rig, PyTorch backend: `23-36-37` @10 **9.51 Hz** / @11 **9.22** / @12 **8.97**; `20-26-39` @12 **10.00**; `20-30-48` @14 **10.69**. **The CHECKPOINT dominates the iteration count** — the smallest model at 14 iterations still beats the largest at 10. TensorRT (`23-36-37` @11): **13.99 Hz** |
| vs FoundationStereo | same rig, same 512×320: **2.03 → 13.99 Hz (6.9×)** on the TensorRT path, 462 → 57.7 ms, 2622 → 1226 MiB, 374.5 M → 17.65 M params. Coverage is comparable (`valid_frac` ~0.95–0.96 both) but the two models have **never been compared on one static scene** — see §4 |
| loop overhead | **30 ms → ~12–14 ms**, measured per stage then halved twice (§6) |

## 2. What actually differs from `feat/dma-live-depth`

These are the things that would silently break if you copied code between the
two branches:

- **The checkpoint is a SERIALIZED `nn.Module`, not a state_dict.**
  `model_best_bp2_serialize.pth`; `torch.load(..., weights_only=False)`
  returns the built model. There is no `FoundationStereo(cfg)` construction
  and `cfg.yaml` is not read by the live node at all.
  - Consequence: unpickling never calls `__init__`, so the timm/dinov2
    downloads the other branch had to pre-bake **cannot fire**. But every
    `core.*` class must be IMPORTABLE for the pickle to resolve — the image
    ships the repo, not just weights. The selftest checks this.
- **`max_disp` is a RUNTIME knob**, set on the loaded object
  (`model.args.max_disp = ...`) — no `cfg.yaml` edit, no host-config change.
  That was the FoundationStereo branch's most awkward pending experiment and
  here it is just a flag. Default 192 ⇒ **7.9 cm** minimum depth on the mk13
  rig (`fx·baseline ≈ 15.15 px·m`), versus the 416 px / 3.6 cm inherited
  before — 3.6 cm was physically inside the lens housing.
- **`forward()` takes `optimize_build_volume`** (`pytorch1` | `triton`). We
  pass `pytorch1`. **Triton is not installed and has no aarch64 wheel**;
  `core/submodule.py` guards the import with try/except and the triton builder
  raises if selected. Do not switch this flag on the robot without adding the
  dependency first.
- **Autocast is `torch.amp.autocast("cuda", dtype=Utils.AMP_DTYPE)`**, not the
  deprecated `torch.cuda.amp.autocast(True)`.
- **No ViT, no `depth_anything/`, no `dinov2/`.** `DepthAnythingFeature` in
  `core/extractor.py` survives as a bare config-dict stub. `Feature` is
  EdgeNeXt-small + deconv decoder + a 1×1 conv; `ContextNetSharedBackbone`
  reuses those features instead of a second backbone pass. The base image's
  dinov2 torch-hub prefetch is therefore GONE (the selftest asserts the stub
  is still not an `nn.Module`, so this cannot regress unnoticed).
- **Default `--valid-iters` is 8**, not 16 — upstream's reference setting.
- The three-pane viewer, calibration, rectification, `/depth_image_fs` wire
  format, publisher, sync logic and `stream` app are **byte-identical** to the
  other branch. `dma_live/video_queue_reader.py` is still vendored — never
  edit it here.

## 3. Landmines specific to this branch

- **`foundation_stereo_ori` does not exist upstream, and every checkpoint
  needs it. RESOLVED — do not delete `foundation_stereo_ori/`.**
  `core/distill_block.py` opens with `from foundation_stereo_ori.submodule
  import FeatureAtt`, a namespace upstream never shipped. Disassembling the
  released pickles (stdlib `zipfile` + `pickletools`, no torch) shows **all
  four checkpoints reference `core.distill_block.ForwardHelper` /
  `PostForwardHelper`**, so `torch.load` raises `ModuleNotFoundError` before
  restoring a single weight — the three documented checkpoints included.
  `foundation_stereo_ori/__init__.py` in this repo is an additive shim that
  ALIASES the missing namespace onto the real `core.*` module objects (no
  upstream file is edited, so `git rebase` onto upstream stays clean). The
  selftest asserts the alias identity, so this cannot regress silently.
  Verified 2026-08-24: all three documented checkpoints load and run.
- **`15-44-51` is a different case and is unsupported.** Its pickle names
  `foundation_stereo_ori.{submodule,update,extractor,foundation_stereo}`
  DIRECTLY for most of its layers, so the shim's aliased classes would
  actually be instantiated — which assumes this repo's `core.*` definitions
  are structurally identical to the original FoundationStereo ones it was
  pickled from. Untested, not staged on the robot, absent from the readme
  table. If you try it, verify the OUTPUT, not just that it loads.
- **A killed image pull can CORRUPT the ingest, and the retry never
  recovers.** Two writers on one ingest ref (a direct `ctr images pull` and
  the kubelet's pull, or two pods pulling the same image) produced a layer
  that downloaded to its full size but hashed wrong:
  `failed commit on ref "layer-sha256:ea7d07…": unexpected commit digest
  sha256:d1b7dabf…`. The kubelet then retried into the same poisoned ingest
  ~21 times. `ctr content prune` only handles references, so the fix is to
  delete the pod and `rm -rf` the ingest dirs under
  `/var/lib/k0s/containerd/io.containerd.content.v1.content/ingest/` (match
  them by their `ref` file), then re-apply. **Diagnose a slow pull by reading
  the pod's Failed event, not by assuming bandwidth.**
- **`kubectl run --rm -i` has a ~60 s attach timeout.** When it expires,
  `--rm` DELETES the pod — mid-pull if that is what it was doing. For anything
  that must survive (a multi-GB pull), create the pod detached: no `--rm`, no
  `-i`, then poll. This cost two aborted pulls and caused the corruption above.
- **phantom13 is on WiFi and all four `mgbe*` ethernet ports are DOWN.**
  Measured sustained egress **0.93 MB/s** on "Foundation Main1" (−67 dBm) and
  **0.31 MB/s** on "Foundation Main" (−86 dBm) — versus ~23 MB/s wired, which
  is what the ~5 min pull in the FoundationStereo branch's notes assumed. A
  5.75 GB pull is ~103 min on WiFi and ~4 min wired. Check
  `ip route get 1.1.1.1` before planning any pull. The robot also changes LAN
  subnet between the two SSIDs; the tailnet name is stable.
- **An engine is NOT a checkpoint.** `--ckpt-dir` and `--valid-iters` stop
  being live knobs the moment `--trt-engine` is set: weights, resolution,
  iterations, `max_disp`, GPU arch and TRT version are all compiled in, and
  the GRU loop is UNROLLED (17 187 layers for 11 iterations). `TrtStereo`
  reads the sidecar `.yaml` and refuses to start on a mismatch rather than
  silently serving a config nobody asked for.
- **The engine expects IMAGENET-NORMALISED input; the PyTorch path does not.**
  `make_single_onnx.py` patches `normalize_image` to the identity before
  tracing, so `TrtStereo` normalises and `model.forward()` still does its own.
  Feeding raw 0-255 to the engine gives plausible-looking, entirely wrong
  depth — no crash, no warning.
- **`kubectl run --rm -i` has a ~60 s attach timeout and `--rm` then DELETES
  the pod** — mid-pull if that is what it was doing. Twice this killed a
  multi-GB pull, and the second time it left a CORRUPTED containerd ingest
  (a layer that downloads to full size but hashes wrong), which the kubelet
  then retried ~21 times and could never recover. Create long-running pods
  DETACHED (no `--rm`, no `-i`) and poll. To clear a poisoned ingest: delete
  the pod, `rm -rf` the matching dir under
  `/var/lib/k0s/containerd/io.containerd.content.v1.content/ingest/`, re-apply.
- **Pod resource requests: the node runs ~83% of 14 CPU requested.** A 4-CPU
  request may not schedule (`Insufficient cpu`). Ask for 1–2 for probe pods.
- The root class is **`FastFoundationStereo`**, not `FoundationStereo` —
  `core/foundation_stereo.py` defines both, and the serialized models are the
  Fast one.
- Upstream's `.gitignore` ignores `cfg.yaml`, `*.pth` and `weights/*`. Do not
  fight it — models stay out of the repo and out of the image, same as before.
- Upstream's `docker/dockerfile` (lowercase, conda/x86) is theirs and unused;
  ours is `docker/Dockerfile` + `docker/base.Dockerfile`. Both files coexist
  on a case-sensitive filesystem. Do not "fix" the duplicate.
- Upstream ships `cpp/` (TensorRT C++ inference) and several
  `make_*_onnx.py` / `run_demo_*_trt.py` scripts. **None is wired into the
  entrypoint** (`live|stream|demo|selftest`), so none is reachable from the
  image. They are the obvious next lever if eager PyTorch is not fast enough.

## 4. Next actions, in order (as of end of 2026-08-24)

**FIRST: approve `hold-publish` on `2d5b0b9` in CircleCI.** Nothing below that
needs the new image can happen until an image exists for that commit.

1. **Pull and deploy `thor-2d5b0b9…`, then selftest it ON THE NODE.**
   The pull should be the smallest yet — the base is unchanged since
   `f17c2c2`, so only the app layer is new. Budget ~25 min for a full pull on
   the WiFi link, minutes for an app-layer-only one. Then:
   ```bash
   k0s kubectl apply -f ~/terrain_aware/deployment_manifests/foundationstereo.yaml
   ```
   That runs the **PyTorch** path (~9.2 Hz). Uncomment `--trt-engine` in the
   manifest for the **14 Hz** path. Check `okvis2x` is not using the GPU first.
2. **Compare Fast-FoundationStereo against the ORIGINAL FoundationStereo on
   ONE STATIC SCENE.** Still never done, and it is the only open question about
   quality. Everything today compared fast-vs-fast. The old image and manifest
   are both staged (`~/terrain_aware/deployment_manifests/foundationstereo-ORIGINAL-model.yaml`),
   so it is ~5 min: deploy one, capture a temporal median (15 frames — per-pixel
   frame-to-frame noise is 6–20 mm and swamps single frames), deploy the other,
   compare edge percentiles and look at the panes side by side with a SHARED
   colour span.
   **Do not compare captures taken across a camera move** — that invalidated
   two comparisons today. Verify with a co-validity diff first.
3. **Pipelining — the biggest remaining free win.** The loop is strictly
   serial, so period = infer + overhead. Double-buffering so the CPU renders
   frame N−1 while the GPU infers frame N makes it `max(infer, overhead)`:
   on TensorRT that is `max(57.7, 13.8)` → **~17 Hz, i.e. camera-limited**,
   and on PyTorch `max(96.1, 12.4)` → ~10.4 Hz. No quality cost.
4. **More engines, if the config needs to change.** One engine = one
   configuration (§8). Only `23-36-37 @ 320×512, iters=11, max_disp=192`
   exists. Any other checkpoint or iteration count needs its own export +
   build (~6 min, ~69 MB).
5. **Finish slimming the base** — `runtime` → `base` (another −1.6 GB) and the
   TensorRT lean-runtime split (up to −2 GB). `devel` → `runtime` is now PROVEN
   (CI green on `f17c2c2`), so torch demonstrably runs without the system CUDA
   toolkit — which is most of the evidence `base` needs too.
6. **`--max-disp` below 192 is still untested on this branch.** On the
   FoundationStereo model 416 → 192 cut 38% of inference. 192 px is a 7.9 cm
   minimum depth; 128 → 11.8 cm. Would need a new engine on the TRT path.

## 5. Going faster from 8.58 Hz — the ordering has CHANGED

The FoundationStereo branch's ordering does not carry over. There, inference
was 94% of the frame and the ~30 ms of loop overhead was noise. Here the model
is 86.6 ms and that **same ~30 ms is 26% of the 116.6 ms period** — so it is
now the second-largest block, and it sets a hard ceiling of **~33 Hz even if
inference were free**.

Camera rate is 15 Hz = **66.7 ms period**. With 30 ms of overhead that leaves
**36.7 ms for inference**. The fastest checkpoint measured is 54.0 ms, so
**checkpoint and iteration changes alone CANNOT reach camera rate** — the same
shape of conclusion the FoundationStereo branch reached about `--valid-iters`,
one level down.

Measured on Thor at 512×320 (§0), plus end-to-end projections at +30 ms:

| config | infer | projected period | projected Hz |
|---|---|---|---|
| 23-36-37 it=8 md=192 (**current**) | 86.6 (live) | 116.6 | **8.58** (measured) |
| 23-36-37 it=4 md=192 | 69.2 | ~103 | ~9.7 |
| 20-26-39 it=8 md=192 | 76.5 | ~110 | ~9.1 |
| 20-30-48 it=8 md=192 | 64.4 | ~98 | ~10.2 |
| 20-30-48 it=4 md=192 | 54.0 | ~88 | ~11.4 |

In order of value:

1. **Attack the ~30 ms overhead first — it is untouched and now material.**
   Nobody has ever profiled it; the 30 ms is inferred from period − infer, not
   measured per-stage. It contains NV12 decode, two `cv2.remap` rectifies, the
   numpy disparity→mm conversion, the publish, and — probably the biggest part
   — `render_depth_pane` building THREE 512×320 panes plus a JPEG encode at
   q80, every frame. Cheapest experiment in the whole list: run with `--port 0`
   (no viewer) or without `--show-left --show-right` and read the rate. If the
   panes are most of it, the fix is to encode only when a client is actually
   attached, which costs nothing in quality.
2. **`--max-disp` below 192 — untested here, but the branch has the strongest
   evidence of any knob.** 416 → 192 on the SAME checkpoint and iterations went
   132.5 → 82.5 ms (−38%) and 763 → 423 MB. 192 px is a 7.9 cm minimum depth on
   this rig; 128 → 11.8 cm, 96 → 15.8 cm. Keep it a multiple of 32. It is a
   runtime flag, so this is a one-line experiment — but it is the knob most
   likely to cost accuracy, so check `med_m`/`min_m`/`max_m` and not just rate.
3. **Cheaper checkpoint / fewer iterations** — measured, free, bounded: the
   table above tops out at ~11.4 Hz and gives up accuracy monotonically.
4. **TensorRT** — the only lever that reaches camera rate. Upstream's own table
   shows ~2.1–2.4× over PyTorch on a 3090 (49.4 → 23.4 ms; 29.3 → 14.0 ms). At
   2.1× the current 86.6 ms becomes ~41 ms → ~13.9 Hz, and 20-30-48 it=4 would
   clear 15 Hz outright. The branch already ships `cpp/` and
   `scripts/make_*_onnx.py`, and the zip carries pre-exported ONNX — but at
   **320×736 and 576×960 only**, neither of which is our 512×320, so it needs
   its own export. Per the FoundationStereo branch's notes, H/W and iters are
   BAKED at export, so each configuration needs its own engine, and engines are
   device-specific (build on the robot GPU).

Do 1 before 4: a TensorRT engine that drops inference to 41 ms still leaves a
30 ms tax, and at that point the overhead would be 42% of the frame.


## 6. The non-inference loop, measured and then halved (2026-08-24)

The FoundationStereo branch never profiled its ~30 ms of loop overhead — it was
6% of a 462 ms frame. Here it was 26%, so it was worth taking apart. Measured
per stage on an idle machine, 512×320:

| stage | ms | note |
|---|---|---|
| `render_depth_pane` | **21.8** | of which `colourise_depth` **16.7**, percentile span 4.3 |
| `cv2.imencode` jpg q80 | 2.9 | runs EVERY frame, watched or not |
| `rectify` (2× `cv2.remap`) | 2.1 | |
| `publish` (shm write) | 1.6 | |
| `get_frame` + `decode_to_rgb`, both eyes | **1.4** | |
| `disparity_to_depth_mm` | 0.6 | |

Two fixes, each measured live on phantom13 (medians of 15 `/stats.json`):

1. **Ramp LUT** — `_ramp` ran `np.interp` over 163 840 px × 3 channels every
   frame. Evaluated once at import into a 1024-entry table and gathered:
   16.7 → 2.4 ms. **8.58 → 9.62 Hz.**
2. **GPU post-processing** (`GpuDepthPost` in `run_live_dma.py`) — the model
   output is already on the device, so the mm conversion, the percentile span
   and the ramp gather all run there and only two finished buffers come back.
   **Overhead 26.2 → 13.7 ms, 8.36 → 9.58 Hz** at `--valid-iters=10`.

Both are display-identical, and that was PROVEN on a real frame, not assumed —
exact `_ramp` vs CPU-LUT vs GPU-LUT rendered from one live depth frame:
max 1 LSB against the original, **0 LSB between CPU-LUT and GPU-LUT**, zero
pixels differing by more than 1, and identical luminance-edge percentiles
(p99 11.00, p99.9 80.33, max 161) across all three. **The LUT cannot soften an
edge** — a claim worth keeping, because it was raised and tested twice.

`dma_live/viewer.py` stays torch-free on purpose (`stream_queues` has no CUDA;
vio_tuner shares the file), so the GPU pane is INJECTED through optional
`render_depth_pane(depth_rgb=, span=)` arguments.

**What is left in the 12.3 ms**: imencode ~2.9, rectify ~2.1, publish ~1.6,
decode 1.4, plus the CPU-side legend stats. The next structural win is NOT
another micro-optimisation — the loop is strictly serial, so period = infer +
overhead. Double-buffering so the CPU renders frame N−1 while the GPU infers
frame N would make it `max(infer, overhead)`: at `--valid-iters=12` that is
99.4 vs 12.3 ms, i.e. **8.95 → ~10.1 Hz for free**.

### The encoded-stream idea, and why it was dropped

dma-video's producer publishes **`RAW_NV12` at 1280×800, 46.0 MB/s** — already
decoded; there is no encoded shm queue, and `mediamtx`/`rtsp-streamer` are
CONSUMERS of the same queues that encode outward for viewers. Our "decode" is
one `cv2.cvtColor(NV12→RGB)` costing **1.43 ms per pair, ~5% of the overhead**.
Reading the RTSP stream instead would replace that with an H.264 decode plus
network receive, to recover data we already have. Not done, deliberately.

## 7. Checkpoint and iteration behaviour, measured on ONE static scene

All at `--max-disp=192` on the same static scene, temporal median over 15
frames per config — necessary because per-pixel frame-to-frame noise is
6–20 mm and swamps a single-frame comparison.

**Checkpoints at `--valid-iters=10`:**

| ckpt | rate | infer | valid_frac | temporal noise p50 | edge p99 | >5 cm steps |
|---|---|---|---|---|---|---|
| `23-36-37` | 9.52 Hz | 93.5 ms | 0.9602 | 8.8 mm | **34.0 mm** | 0.72% |
| `20-26-39` | 10.74 Hz | 80.4 ms | 0.9541 | 6.7 mm | 29.0 mm | 0.68% |
| `20-30-48` | 12.18 Hz | 68.7 ms | 0.9580 | 6.0 mm | 25.0 mm | 0.67% |

**Sharpness tracks accuracy exactly.** Rendered with a shared span, the stair
treads are distinct bands under `23-36-37` and largely smoothed away under
`20-30-48`. `23-36-37` → `20-30-48` buys +28% rate for −26% edge contrast.
Note `23-36-37` is also the NOISIEST temporally — the flip side of resolving
more detail. **The manifest default is the sharpest of the three; swapping
checkpoints can only soften edges.**

**Iterations** (`23-36-37`, cost is linear at ≈3.5 ms/iteration):

| iters | rate | infer |
|---|---|---|
| 8 | 10.02 Hz | 86.4 ms |
| **12 (default)** | **8.95 Hz** | **99.4 ms** |
| 16 | 6.88 Hz | 114.9 ms |
| 32 | 5.10 Hz | 169.8 ms |

Single-frame edge p99 rose 26 → 32 → 40 mm across 8 → 16 → 32, so more
iterations do sharpen, modestly. Those numbers predate the temporal-median
method and are noisier than the table above — do not mix the two.

## 8. TensorRT: WORKING, 1.5x end-to-end (2026-08-24)

`docker/base.Dockerfile` now installs `tensorrt-cu13` (pinned 11.2.1.2) and
`onnx` from NVIDIA's index — PyPI carries only redirect stubs. The runtime is
in the IMAGE because phantom13 has no TensorRT, no `trtexec` and no python
tensorrt, and host packages are out of bounds. The pip wheels omit `trtexec`,
which is fine: upstream's `scripts/build_plugin_trt.py` drives the Python API.

**Exported, built, validated and RUN LIVE on 2026-08-24.** Artifacts on the
robot under `/data/foundationstereo/trt/` (mounted `/output` in the pod):
`ffs_23-36-37_320x512_it11_md192.{onnx,engine,yaml}` — 76 MB ONNX, 69 MB
engine, built in 343 s.

| | PyTorch fp16 | TensorRT |
|---|---|---|
| inference | 96.1 ms | **57.7 ms** |
| end-to-end | 9.22 Hz | **13.99 Hz** (camera rate is 15) |
| GPU memory | 764 MiB | 1226 MiB |

Accuracy vs the PyTorch path on a real pair: **99.6% of pixels within 0.5 px**
of disparity, correlation 0.999946, median depth difference **0 mm** (p99
2 mm, max 56 mm, at the far edge where fp16 rounding bites). `valid_frac`
95.73% vs 95.74%.

`run_live_dma.py` gained `--trt-engine` and a `TrtStereo` runner;
`/stats.json` reports `backend`. The engine path is OFF by default in the
manifest — an engine is device- and TensorRT-version-specific and is not in
the image.

**An engine is a compiled artifact, not a checkpoint.** Weights, resolution,
`valid_iters`, `max_disp`, GPU arch and TRT version are all baked in; the GRU
loop is UNROLLED (17 187 layers for 11 iterations). So `--ckpt-dir` and
`--valid-iters` stop being live knobs whenever `--trt-engine` is set — the
afternoon's habit of swapping checkpoints costs a ~6 min rebuild each. Three
checkpoints × three iteration counts would be nine engines and ~620 MB.
`TrtStereo` reads the sidecar `.yaml` and REFUSES to start on a mismatch
rather than silently serving the wrong config.

Build traps are documented in `deployment/README.md` — the short version:
export FP32 and build WEAKLY TYPED, never convert the ONNX to fp16 (TRT 11 is
strongly typed and `PositionalEncodingFourier` generates a float32 tensor
inside the graph that no converter can reach), and `torch.onnx.export` needs
`dynamo=False` on torch >= 2.9.

`build-base` had NO `--cache-from`/`--cache-to`, so every `base.Dockerfile`
edit rebuilt from scratch and every layer got a fresh digest — that is why
pinning a tag twice cost the robot two ~3 GB re-pulls of a torch layer whose
content never changed. Fixed; the saving starts from the next base change.
