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

## 1. State

| what | value |
|---|---|
| base | branched from `fast/master` @ `a290ba0` (NVlabs/Fast-FoundationStereo), full upstream history preserved. **The `fast` remote was removed after the import** — re-add it to sync: `git remote add fast https://github.com/NVlabs/Fast-FoundationStereo.git` |
| weights | **STAGED AND VERIFIED 2026-08-24.** Three runs in `/etc/phantomos/foundationstereo-models/` on phantom13, md5-matched against the workstation: `23-36-37` `cbc5568e2e69033369c2bc20a588570e` (71 098 210 B), `20-26-39` `36857c43b8efaf55beb0b145cb6bb3a9`, `20-30-48` `95a5ff372d600f8e8f36e8b733bb1a10`. Each has `model_best_bp2_serialize.pth` + `cfg.yaml`. Workstation copies live in the FoundationStereo checkout's gitignored `pretrained_models/fast-fs/`, extracted from `drive-download-20260824T191053Z-1-001.zip`. **62–71 MB each, against 3.30 GB for `23-51-11`** |
| 4th checkpoint | the zip also carries **`15-44-51`** (not in upstream's readme table) and a tree of pre-exported ONNX at **320×736 and 576×960, iters 4 and 8** — neither resolution matches our 512×320, so TensorRT here needs its own export. `15-44-51` is NOT staged: see §3 |
| CI | superseded — see the row below. Historic: **GREEN on `07db2c2`, 2026-08-24** — base-thor, base-amd64, build-*, hold-publish (approved), publish-thor, publish-amd64, merge-branch all success. Both manifests pin `foundationbot/foundationstereo:thor-07db2c2a2d51c9f3d132be97881ca21091413d12` |
| selftest | **PASSED ON phantom13** for `thor-07db2c2`, 2026-08-24 — all seven checks, including `serialized-load path resolves`, the gate guarding the `foundation_stereo_ori` shim (§3) |
| **pinned tag** | **`thor-530ad3da45ea45759b8d16e789d17dacfabb9473`** — CI green on all eight contexts, PULLED and SELFTESTED on phantom13 (all eight checks, the GPU-vs-CPU one running rather than skipping). Carries the LUT (§6), the GPU post-processing (§6) and TensorRT+ONNX in the base (§7) |
| **running config** | `23-36-37`, **`--valid-iters=11`**, `--max-disp=192` → **9.22 Hz, infer 96.1 ms, overhead 12.4 ms**, `valid_frac` 0.9642. Deployed from the image with NO code overrides. A durable copy of the manifests lives on the robot at `~/terrain_aware/deployment_manifests/` (survives reboots, unlike `/tmp/fs-stream`) — keep it in step with `deployment/` here |
| rate ladder | measured 2026-08-24, 15-sample medians, same rig: `23-36-37` @10 **9.51 Hz** / @11 **9.22** / @12 **8.97**; `20-26-39` @12 **10.00**; `20-30-48` @14 **10.69**. The CHECKPOINT dominates the iteration count — the smallest model at 14 iterations still beats the largest at 10 |
| robot | **LIVE on phantom13 since 2026-08-24 14:09 PDT.** Pod `foundationstereo`, `1/1 Running`, publishing `/dev/shm/depth_image_fs` (1 311 424 B, head confirmed advancing). Median of 15 `/stats.json` samples: **8.58 Hz, infer 86.6 ms**, `valid_frac` 0.949, `med_m` 1.492 m, **0 sync rejects, 0 decode fails**. GPU 764 MiB at ~90%. First frame 7.6 s |
| vs FoundationStereo | same rig, same 512×320: **2.03 → 8.58 Hz (4.2×)**, **462 → 86.6 ms (5.3×)**, 2622 → 764 MiB, 374.5 M → 17.65 M params. `valid_frac` 0.951 → 0.949 and `med_m` 1.502 → 1.492 m — but the two ran hours apart, so that is SUGGESTIVE, not a controlled comparison (§4.5) |
| loop overhead | **30 ms → 12.3 ms**, measured per stage and then halved twice (§6). It was 6% of the frame on the FoundationStereo branch and 26% here, which is why it was worth attacking at all |
| manifest | `--valid-iters=8`, `--max-disp=192`, port **9310**, queue **`/depth_image_fs`** — the SAME port and ring as the FoundationStereo pod, so only one of the two may run at a time (deliberate, per the 2026-08-24 decision) |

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

## 4. Next actions, in order

1. ~~Download the weights.~~ DONE 2026-08-24, staged and md5-verified (§1).
2. ~~Verify the serialized load resolves.~~ DONE — it did NOT, and the fix is
   `foundation_stereo_ori/` (§3). All three documented checkpoints now load
   and run on the robot GPU.
3. **Slim the base image — 9.59 GB, and CUDA is in it TWICE.** Measured
   2026-08-24 inside `thor-07db2c2a`:

   | region | on disk | what |
   |---|---|---|
   | `/usr/local/cuda-13.0` | **4.95 GB** | the **devel** toolkit from the base image: `nvcc`, `libcublas-dev` 1.07 GB, `libcublas` 673 MB, **`nsight-compute` 514 MB**, `libcufft-dev`, `libcusolver`, `libnpp-dev`, `cuda-compat` |
   | `site-packages/nvidia/*` | **2.87 GB** | CUDA libs torch ships ITSELF as pip wheels (`cu13` 1.74 GB, `cudnn` 574 MB, `cusparselt` 262 MB, `nccl` 228 MB) — these are what torch actually loads |
   | `site-packages/triton` | **660 MB** | a torch dependency we never use: the node runs `--optimize-build-volume pytorch1`, and `core/submodule.py` already guards the import |
   | `site-packages/torch` | 921 MB | |
   | `tensorrt-cu13-libs` | 2.61 GB | added 2026-08-24, still unused (§8) |

   Nothing compiles at runtime, so `nvcc` and `nsight-compute` are pure weight
   on a robot. Candidate changes, best first:

   | change | saving | risk |
   |---|---|---|
   | `13.0.0-devel` → `13.0.0-base` (0.13 GB vs 3.84 GB compressed) | **−3.7 GB** | must verify torch's bundled `nvidia/*` libs are self-sufficient without the system toolkit |
   | safer first step: `devel` → `runtime` (1.73 GB) | −2.1 GB | low |
   | `pip uninstall triton` | −0.66 GB | low |
   | strip `torch/include` (63 MB) + static `*.a` (45 MB) | −0.1 GB | none |
   | TensorRT **lean** runtime in the deploy image, full builder only where engines are built | up to −2 GB | medium — needs the engine built in a separate step |

   Realistic target **9.59 → ~5.2 GB**; ~3.5 GB if the lean TensorRT split
   works. **Recommended first commit: `runtime` + drop triton (≈ −2.8 GB, low
   risk)**, and only try `base` once torch is confirmed to run without the
   system CUDA toolkit.

   **Cost:** any `base.Dockerfile` edit changes the content key, so the base
   rebuilds and EVERY layer gets a new digest — one more full-size pull before
   the smaller one. Budget ~25 min on the WiFi link as measured 2026-08-24
   (the 0.93 MB/s figure was pessimistic by ~4x for a real multi-layer pull).
   It pays back on the second pull.

4. ~~Push the branch, run CI, approve `hold-publish`, pin the tag~~ DONE
   2026-08-24 — `thor-530ad3da4…` is pinned, pulled, selftested and RUNNING
   (§1). For future tags the rule stands: **selftest the tag ON the node** — a green build is not
   proof (the FoundationStereo branch learned this the hard way). This is the
   only thing standing between here and a live pod.
5. **Confirm the benchmark end-to-end in the live node.** The 82.5 ms above is
   model-forward on synthetic input with the GPU to itself. The live node adds
   decode + rectify + publish + JPEG and shares nothing; the FoundationStereo
   branch measured that overhead at a constant ~30 ms. Sample `/stats.json`
   ~15× and take the MEDIAN, and repeat across pod restarts — `infer_ms` is
   precise within a lifetime and only ±22 ms across them.
6. **Check quality, not just rate — this is the real open question.** Nothing
   here has looked at a single real depth image; the benchmark ran on random
   noise, which exercises shapes and kernels but says NOTHING about accuracy.
   `valid_frac` counts non-zero pixels and can stay flat while disparities
   degrade, so compare `med_m`/`min_m`/`max_m` against the FoundationStereo
   branch on the SAME scene, and use one with far and thin structure — the
   close-range (0.10–1.75 m) sweep scene tested neither. Note `--max-disp 192`
   raises the minimum sensable depth to 7.9 cm from 3.6 cm; that is still
   inside the robot's useful range but it is a real change.
7. **Then, if more speed is wanted:** upstream ships `cpp/` (TensorRT C++) and
   `scripts/make_*_onnx.py`. The bundled ONNX exports are 320×736 / 576×960,
   so a 512×320 export is needed — and per the FoundationStereo branch's
   notes, H/W and iters are BAKED at export time.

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
