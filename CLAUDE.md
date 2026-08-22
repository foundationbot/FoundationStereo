# CLAUDE.md — FoundationStereo session handoff (2026-08-22, afternoon)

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
| branch head | local `7824a73`; **four commits UNPUSHED** on top of pushed `1d58549` — `c83bc2c` passthrough app, `bb3d5da` handoff, `ea875c4` pinned tag + `--show-left`, `7824a73` three-pane viewer. Pushing triggers CI and another `hold-publish`, and is what finally retires the ConfigMap overrides in §5 |
| CI | **fully green on `1d58549`** — base-thor, base-amd64, build-*, hold-publish (approved), publish-thor, publish-amd64, merge-branch all success (read via `gh api .../commits/<sha>/status`; this workstation's Docker Hub user cannot pull the repo, so verify tags on the robot, not here) |
| artifact | repo guide (functionality, diagrams, runbook): https://claude.ai/code/artifact/a80fe9ea-2d57-49ea-b7ff-c3b4785db2a4 — published from `docs/foundationstereo-live.html`, republish from that same path |
| robot | phantom13 (rebooted ~14:08 PDT 2026-08-22). **`foundationstereo` (depth) pod RUNNING and Ready** — publishing `/depth_image` at **2.1 Hz** (re-applied 14:49 PDT for the three-pane view), viewer on :9310 showing **three panes — rectified left | rectified right | depth** (`--show-left --show-right`). The `foundationstereo-stream` passthrough pod was DELETED to free hostPort 9310 (both bind it; only one can run). OKVIS2-X is down, so this is the only `/depth_image` writer. Image `thor-1d58549d9953…` pulled (6.95 GB, 4m41s), selftest passed on the node |
| models | **STAGED.** `23-51-11/{model_best_bp2.pth,cfg.yaml}` in `/etc/phantomos/foundationstereo-models/` — md5 `fed9cbbb6f139e64520153d1f469f698` / `56ab75b42a5424b36c9a0d5227d0e592`, identical to the workstation copy in `pretrained_models/` (gitignored). 3.30 GB, scp took 4m07s (~14 MiB/s over the LAN). `cfg.yaml` has **no `vit_size`** key — `load_model()` defaults it to `vitl`, which is right for this folder |

`git push` from this workstation is permitted (a permission rule was added
mid-session after the auto-mode classifier blocked it twice).

## 2. Verified this session (measured, not assumed)

- Rectified baseline from the real `mk13_stereo.yaml`: **0.0431 m** (matches
  Kalibr cam-cam distance); left = video queue **2**, right = queue **1**;
  rectified output 512×320, fx≈186.3.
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

Depth is DEPLOYED and publishing (see §1). What is left:

1. **Decide on TensorRT.** 2.0 Hz is the whole question — if the consumer
   needs more, export via `scripts/make_onnx.py` (H/W and iters are BAKED at
   export; batch is the only dynamic axis), build the engine with
   `trtexec --fp16` **on the robot GPU** (engines are device-specific), load
   it from `/fs-models`. The shm/rectify/publish layers do not change.
   Cheaper knobs first: `--valid-iters` below 16, or the ViT-small checkpoint
   `11-33-40` (same Drive folder) — both trade accuracy for rate.
2. Push the four local commits so CI bakes both the `stream` app and the
   three-pane viewer into an image. Then BOTH manifests shed their interim
   overrides: `foundationstereo-stream.yaml` drops its ConfigMap and
   `command:` for `args: [stream, ...]`, `foundationstereo.yaml` drops the
   `fs-live-code` mounts. Verify the new tag on the node before switching.
3. Before OKVIS2-X comes back up: settle the `/depth_image` ownership split.
   The mk13 rig yaml has `ui_publish_depth: true`, so a restarted OKVIS makes
   two writers on one ring. Either turn that off there or run this pod with
   `--queue /depth_image_fs`.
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
- **BOTH pods now run code from ConfigMaps, not from the image** — the pinned
  tag predates `scripts/stream_queues.py` and the three-pane viewer.
  `fs-stream-code` (stream_queues.py + viewer.py) and `fs-live-code`
  (run_live_dma.py + viewer.py) are mounted subPath OVER the image copies.
  Editing a repo file changes NOTHING on the robot until the ConfigMap is
  regenerated AND the pod is deleted + re-applied; both recreate commands sit
  in the respective manifest headers. Keep viewer.py identical in both maps.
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
  `k0s kubectl apply` commands above were run from.
