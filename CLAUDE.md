# CLAUDE.md — FoundationStereo session handoff (2026-08-22, evening)

Live working context for this repo. Deeper reference lives in
**`docs/CLAUDE.md`** (wire contracts byte-for-byte, the full traps list, CI
lore) — where the two disagree on *state*, THIS file is newer and wins.
Robot facts and standing rules are in `../OKVIS2-X/CLAUDE.md` and **apply
here**: never modify `/etc/phantom*` host configs (exceptions:
`/etc/phantomos/okvis`, `okvis-models`, and now `foundationstereo-models`),
never deploy/restart anything without being asked, read-only probing is fine.

---

## 0. What this branch is

`feat/dma-live-depth`: NVlabs FoundationStereo + two apps over the phantom
DMA camera queues, both rectifying with the robot's own OKVIS rig calibration
and both serving an MJPEG view on **:9310** (only one can run — same hostPort):

- **`live`** (`scripts/run_live_dma.py`) — the depth node: model in,
  `/depth_image` out (ethercat_ipc::DepthImageData, uint16 mm, 0 = invalid),
  viewer showing **rectified left | rectified right | depth**.
- **`stream`** (`scripts/stream_queues.py`) — camera passthrough, added
  2026-08-22: queues → MJPEG, no checkpoint, no CUDA, no `/depth_image`
  writer. The bring-up tool for "are the cameras live and are these the right
  two eyes", and the only thing that runs when no checkpoint is staged.

CI (CircleCI) and k0s Pod manifests mirror OKVIS2-X.

Built on 2026-08-21 from three explorations: OKVIS2-X (build/deploy machinery
to mirror), DMA.common (the wire + `dma_ipc` pybind), DMA.streams (the
canonical Python video reader, vendored byte-identical); deployed for real on
2026-08-22.

## 1. State (as of the last action, 2026-08-22)

| what | value |
|---|---|
| remote | `git@github.com:foundationbot/FoundationStereo.git` (moved from the Ketan13294 fork this session) |
| branch head | **PUSHED through `c212df2`**, then three more local commits: the recalibration reference copy, the manifest cutover, and the depth-pane colouriser shared with vio_tuner. **The pinned tag `thor-c212df2…` predates the colouriser**, so the robot would still show the old TURBO pane — pushing and re-pinning is what makes the two tools match |
| CI | **fully green on `c212df2`** as well as `1d58549` — base-thor, base-amd64, build-*, hold-publish (approved), publish-thor, publish-amd64, merge-branch all success (read via `gh api .../commits/<sha>/status`; this workstation's Docker Hub user cannot pull the repo, so verify tags on the robot, not here) |
| artifact | repo guide (functionality, diagrams, runbook): https://claude.ai/code/artifact/a80fe9ea-2d57-49ea-b7ff-c3b4785db2a4 — published from `docs/foundationstereo-live.html`, republish from that same path |
| robot | phantom13. **NO foundationstereo pod is running** — it ran 18:57–~19:17 PDT at 2.12 Hz on the new calibration (three panes, `--show-left --show-right`), then the user deleted it and brought **okvis2x up instead**, which is running now. **OKVIS therefore owns `/depth_image`** (`ui_publish_depth: true`) — see §4.3. Only one of `foundationstereo` / `foundationstereo-stream` can run anyway (both bind hostPort 9310) |
| image on node | **BOTH tags in containerd**: the old `thor-1d58549d9953…` (selftested on the node) and the new **`thor-c212df24bec88963e6e3ac1840edbed8364616ab`** (`sha256:28edcebd…`), pulled 2026-08-22 evening with `k0s ctr -n k8s.io images pull` using the cluster's own `dockerhub-creds`. That pull moved only **2.1 MiB in 2.5 s** — every layer but the app layer is shared with the previous tag, so a same-branch retag is nearly free. **The new tag has NOT been selftested on the node** |
| calibration | **RECALIBRATED 2026-08-22** (cameras repositioned in the rigid head; IMU unmoved). `/etc/phantomos/okvis/mk13_stereo.yaml` on the node ALREADY carries it — it was not touched this session. Rectified **baseline 0.0790 m, fx 191.77** (was 0.0431 m / 186.34), raw relative rotation **21.34°** (was 0.60°), eyes/queues unchanged (left=cam2, right=cam1), still 512×320. Reference copy committed-to-be at `deployment/calib/mk13_stereo.yaml`; the old pre-move file is at `~/Desktop/calib-phantom13/pipeline/mk13_stereo.yaml` |
| models | **STAGED.** `23-51-11/{model_best_bp2.pth,cfg.yaml}` in `/etc/phantomos/foundationstereo-models/` — md5 `fed9cbbb6f139e64520153d1f469f698` / `56ab75b42a5424b36c9a0d5227d0e592`, identical to the workstation copy in `pretrained_models/` (gitignored). 3.30 GB, scp took 4m07s (~14 MiB/s over the LAN). `cfg.yaml` has **no `vit_size`** key — `load_model()` defaults it to `vitl`, which is right for this folder |

`git push` from this workstation is permitted (a permission rule was added
mid-session after the auto-mode classifier blocked it twice).

## 2. Verified this session (measured, not assumed)

- Rectified geometry from the real `mk13_stereo.yaml`, run through
  `dma_live/calib.py` itself: **baseline 0.0790 m, fx 191.77** at 512×320
  (post-recalibration; the pre-move file gave 0.0431 m / 186.34). Left = video
  queue **2**, right = queue **1** — unchanged. The new rig has **21.34°** of
  raw relative camera rotation, and `cv2.fisheye.stereoRectify` absorbs it
  completely: remapping an all-white source leaves **99.3% / 99.2%** of each
  rectified eye filled and **98.5% two-eye overlap** at 106.3°H × 79.7°V, so
  nothing downstream needed changing. Live log line confirms it:
  `left=cam2 right=cam1 -> 512x320 fx=191.77 baseline=0.0790 m`.
- The node's calibration and the robot's agree byte-for-byte in the blocks
  this node reads. The Desktop copy differs from `/etc/phantomos/okvis/`'s in
  exactly **three lines**, all OKVIS-only debug/visualisation toggles —
  `display_matches`, `use_rerun`, `ui_publish_vio_features`. Staging the
  Desktop file verbatim would silently flip OKVIS's Rerun on, so DON'T: check
  the diff before ever overwriting that host config.
- The depth pane is now colourised by the SAME code as OKVIS2-X's
  `tools/vio_tuner/depth.py`: the 8-stop near=warm→far=cool ramp is copied
  anchor-for-anchor (asserted against that file by parsing it), invalid is pure
  black, the burnt-in colorbar and 34 px legend match, and the JPEG quality
  dropped 85→80 to match `JPEG_Q`. Default span is now the tuner's per-frame
  2nd–98th percentile AUTOSCALE (`--viz-max-m 0`); pass `--viz-max-m N` for the
  old fixed 0..N m. Measured: percentile span rejects saturated pixels
  (0.86–3.94 m where min/max would say 0.80–60.0), a flat wall widens to a
  0.1 m band, and every ramp stop stays far from black (min channel sum 182).
- `/stats.json` gained a `depth` block — `valid_frac`, `min_m`/`med_m`/`max_m`,
  `intrinsics` — mirroring the tuner's `/api/status`. It exists because the
  pane is a JPEG: chroma subsampling smears exactly the depth boundaries the
  colour map encodes, so no number should ever be eyedropped off the stream.
- The ConfigMap era is OVER: `c212df2` is built into a published image, so
  both manifests now run the image's own `run_live_dma.py`, `viewer.py` and
  `stream_queues.py`. Verified by parsing both manifests — no `configMap`
  anywhere, and mounts↔volumes balance exactly (`shm`, `okvis-config`,
  `fs-models`, `output` for depth; `shm`, `okvis-config` for stream). The
  `fs-live-code` / `fs-stream-code` ConfigMaps are still in ns `positronic`,
  now unreferenced — they are the only way back to the interim shape, so they
  were left in place deliberately.
- `/depth_image` segment: **exactly 1 311 424 B**; pixel-exact publish/read
  round trip through the real `dma_ipc` binding; tombstone-then-unlink on
  `close()` confirmed (segment name gone afterwards).
- MJPEG viewer streamed multiple frames over HTTP in a live test;
  `/healthz`, `/stats.json`, `/` all served.
- **Depth live on Thor (2026-08-22, the number the TensorRT decision hangs
  on): 460–490 ms per inference → 2.0–2.1 Hz** at ViT-L, 512×320,
  `valid_iters=16`, fp16 autocast (two separate pod lifetimes agreed). First
  frame costs ~2.9 s (CUDA/cudnn warmup) both times. 98% of pixels valid on a
  staircase scene, sync delta 0.01–0.02 ms, 0 sync rejects, 0 decode fails;
  `/dev/shm/depth_image` is exactly **1 311 424 B** and its head advanced
  (129→132 in 1.5 s, 182→186 in 2 s). Cameras produce 15 Hz, so the node
  drops ~7 of every 8 frames (`read_next` skips ahead — no backlog builds).
- The three-pane frame was pulled off `/stream.mjpg` and LOOKED AT: the eyes
  are row-aligned, the depth ramp matches the scene (floor warm/near, doorway
  blue/far). `render_depth_pane` was unit-checked for all four pane
  combinations, including eyes at a different resolution than the depth.
- Camera passthrough live on phantom13 (2026-08-22): raw NV12 **1280×800**
  per eye, left=cam2/right=cam1 straight from the rig yaml, L/R capture delta
  **0.01 ms**, ~**10 Hz** through decode+JPEG at cpu limit 2, 0 decode fails.
  Centre-patch matching puts the right eye's content **11–14 px further
  left** → positive disparity, eyes not swapped. 29 complete JPEG frames
  pulled off `/stream.mjpg` in 3 s from the workstation.
- `foundationbot/dma-common:feat-AI-1125-latest` **and** `-aarch64` both
  resolve on Docker Hub; `circleci config validate` passes.
- The dma-common image ships `dma_ipc*.so` (links only librt) + the
  `dma_common` package, built on ubuntu 24.04 / **python3.12** — same
  interpreter as the `nvidia/cuda:13.0.0-devel-ubuntu24.04` base. (This
  workstation is python **3.14**; its own dma_ipc build lives at
  `~/workspace/trials/DMA.common/build/pybind`, useful for local wire tests.)

## 3. The one CI failure so far, and its lesson

`python3 tests/image_selftest.py` puts `tests/` at `sys.path[0]`, not the
repo root → `import dma_live` failed in the image. The giveaway in the log:
later checks passed only because check 4 imports `run_live_dma`, which
appends the repo root as a side effect. Fixed by pinning the root at the top
of the selftest. Lesson recorded because it will recur: **validate with the
exact invocation CI uses**, not a heredoc with hand-built sys.path.

## 4. Next actions, in order

Depth is NOT running right now — okvis2x has the robot (see §1). What is left:

1. **Decide on TensorRT.** 2.0 Hz is the whole question — if the consumer
   needs more, export via `scripts/make_onnx.py` (H/W and iters are BAKED at
   export; batch is the only dynamic axis), build the engine with
   `trtexec --fp16` **on the robot GPU** (engines are device-specific), load
   it from `/fs-models`. The shm/rectify/publish layers do not change.
   Cheaper knobs first: `--valid-iters` below 16, or the ViT-small checkpoint
   `11-33-40` (same Drive folder) — both trade accuracy for rate.
2. **Push the colouriser commits and re-pin both manifests** to the tag CI
   cuts from them — `thor-c212df2…` predates the shared ramp, so until then
   the robot's pane and the tuner's still disagree.
   Also still owed: selftest the tag **ON THE NODE** before trusting it —
   a green build is not proof (§5). The image is already pulled, so it is one
   command, the one in `deployment/README.md` under "Every deploy".
3. **`/depth_image` ownership is now LIVE, not hypothetical.** okvis2x is
   running with `ui_publish_depth: true`, so it is the writer. The depth
   manifest still says `--queue=/depth_image`; applying it as-is would put two
   writers on one ring. Either flip the manifest to `--queue=/depth_image_fs`
   (one line — and every consumer must follow) or turn OKVIS's depth publish
   off. Left unmade deliberately: it is a consumer-facing decision.
4. Only one of `foundationstereo` and `foundationstereo-stream` can run at a
   time (both take hostPort 9310). Swapping = delete one, apply the other.

## 5. Traps that bit or nearly bit this session (details in docs/CLAUDE.md §3)

- **Single writer on `/depth_image`**: OKVIS publishes it too when
  `ui_publish_depth`/`OKVIS_PUBLISH_DEPTH` is on (mk13 yaml: true). One
  publisher only, or `--queue /depth_image_fs`.
- **Green build ≠ your tag works**: verify the tag you deploy (step 4 above).
- **Orphaned shm segments read perfectly and lie** — sequence-progress or
  nothing.
- The two `Update readme.md` commits on origin were made in the GitHub web
  UI; anything committed there diverges this clone — fetch + rebase, as done
  for `4003276`.
- **The depth ramp is a CROSS-REPO contract.** `_RAMP_NEAR_TO_FAR` in
  `dma_live/viewer.py` and in OKVIS2-X `tools/vio_tuner/depth.py` must stay
  identical or the same depth reads differently in the two tools. The selftest
  pins the stop count and the near-warm/far-cool ordering, and it checks no
  stop approaches black — black is reserved for INVALID, and a far pixel that
  looked black would read as a hole.
- ~~BOTH pods run code from ConfigMaps~~ — RETIRED 2026-08-22 evening, but
  worth remembering how it read: a subPath mount over
  `/home/FoundationStereo/scripts/run_live_dma.py` wins no matter what the
  image holds, so bumping `image:` alone would have changed NOTHING. The mount
  and the tag had to move together. The now-unreferenced `fs-live-code` /
  `fs-stream-code` ConfigMaps still exist in the cluster.
- **A reboot deletes the pod outright.** `restartPolicy: Never` + bare Pod =
  nothing brings it back; after phantom13's 18:53 reboot the pod was simply
  absent from `get pods` and `/dev/shm/depth_image` was gone. What SURVIVES a
  reboot: the ConfigMaps (etcd) and the image in containerd (so no 5-minute
  re-pull). What does NOT: the pod, and `/tmp/fs-stream/` on the node. Recovery
  is just `scp` the manifest back and `k0s kubectl apply` — ~90 s to 2.1 Hz.
- A bare Pod's spec is immutable: `kubectl apply` on a changed args/mounts
  block fails with "pod updates may not change fields other than …image".
  Delete, then apply.
- Pulling this image on Thor takes ~**5 min** (6.95 GB): a pod stuck in
  `ContainerCreating` for minutes is normal the first time, and
  `k0s ctr -n k8s.io content active` also lists 18-hour-old stale ingests
  that have nothing to do with the current pull.
- `dma_live/video_queue_reader.py` is vendored — never edit it here.
- `Utils.py` heavy imports are deliberately lazy; a module-scope
  `import open3d` breaks the headless arm64 image.

## 6. Session infrastructure notes

- The 2026-08-22 session ran rooted in THIS checkout, so this file
  auto-loaded — keep launching sessions here.
- Per-project persistent memory is keyed by the launch directory, so this
  project's memory dir (`~/.claude/projects/-home-ketan-workspace-trials-FoundationStereo/memory/`)
  is EMPTY: the `foundationstereo-live-depth.md` mirror written on 2026-08-21
  lives under the **OKVIS2-X** project's memory dir, where that session was
  rooted. Nothing was written to either on 2026-08-22 — this file is the
  state, and it is committed, which a memory file is not.
- Robot-side scratch: the staged manifests + ConfigMap sources sit in
  `/tmp/fs-stream/` on phantom13 (not `/etc/phantom*`), which is where the
  `k0s kubectl apply` commands above were run from. **A reboot wipes it** —
  re-`scp` `deployment/foundationstereo.yaml` there before re-applying.
- This workstation CANNOT pull the image: `docker manifest inspect
  foundationbot/foundationstereo:amd64-…` returns `denied: requested access to
  the resource is denied`. Confirmed 2026-08-22 — the robot is the only place
  the image can be run, short of building it locally.
