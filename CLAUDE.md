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
| CI | **GREEN on `07db2c2`, 2026-08-24** — base-thor, base-amd64, build-*, hold-publish (approved), publish-thor, publish-amd64, merge-branch all success. Both manifests pin `foundationbot/foundationstereo:thor-07db2c2a2d51c9f3d132be97881ca21091413d12` |
| selftest | **PASSED ON phantom13** for the pinned tag, 2026-08-24 — all seven checks, including `serialized-load path resolves`, the gate guarding the `foundation_stereo_ori` shim (§3) |
| robot | **LIVE on phantom13 since 2026-08-24 14:09 PDT.** Pod `foundationstereo`, `1/1 Running`, publishing `/dev/shm/depth_image_fs` (1 311 424 B, head confirmed advancing). Median of 15 `/stats.json` samples: **8.58 Hz, infer 86.6 ms**, `valid_frac` 0.949, `med_m` 1.492 m, **0 sync rejects, 0 decode fails**. GPU 764 MiB at ~90%. First frame 7.6 s |
| vs FoundationStereo | same rig, same 512×320: **2.03 → 8.58 Hz (4.2×)**, **462 → 86.6 ms (5.3×)**, 2622 → 764 MiB, 374.5 M → 17.65 M params. `valid_frac` 0.951 → 0.949 and `med_m` 1.502 → 1.492 m — but the two ran hours apart, so that is SUGGESTIVE, not a controlled comparison (§4.5) |
| loop overhead | period (116.6 ms at 8.58 Hz) − infer (86.6 ms) = **~30 ms**, the same constant the FoundationStereo branch measured. It was 6% of the frame there; here it is **26%**, which changes the optimisation ordering — see §5 |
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
3. **Push the branch, run CI, approve `hold-publish`, pin the tag** in both
   manifests, then **selftest the tag ON the node** — a green build is not
   proof (the FoundationStereo branch learned this the hard way). This is the
   only thing standing between here and a live pod.
4. **Confirm the benchmark end-to-end in the live node.** The 82.5 ms above is
   model-forward on synthetic input with the GPU to itself. The live node adds
   decode + rectify + publish + JPEG and shares nothing; the FoundationStereo
   branch measured that overhead at a constant ~30 ms. Sample `/stats.json`
   ~15× and take the MEDIAN, and repeat across pod restarts — `infer_ms` is
   precise within a lifetime and only ±22 ms across them.
5. **Check quality, not just rate — this is the real open question.** Nothing
   here has looked at a single real depth image; the benchmark ran on random
   noise, which exercises shapes and kernels but says NOTHING about accuracy.
   `valid_frac` counts non-zero pixels and can stay flat while disparities
   degrade, so compare `med_m`/`min_m`/`max_m` against the FoundationStereo
   branch on the SAME scene, and use one with far and thin structure — the
   close-range (0.10–1.75 m) sweep scene tested neither. Note `--max-disp 192`
   raises the minimum sensable depth to 7.9 cm from 3.6 cm; that is still
   inside the robot's useful range but it is a real change.
6. **Then, if more speed is wanted:** upstream ships `cpp/` (TensorRT C++) and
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
