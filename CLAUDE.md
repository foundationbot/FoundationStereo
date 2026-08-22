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

`feat/dma-live-depth`: NVlabs FoundationStereo + a live node that reads the
phantom DMA camera queues, rectifies with the robot's own OKVIS rig
calibration, runs the model, publishes `/depth_image`
(ethercat_ipc::DepthImageData, uint16 mm, 0 = invalid), and serves an MJPEG
view on **:9310**. CI (CircleCI) and a k0s Pod manifest mirror OKVIS2-X.

Built in one session on 2026-08-21 from three explorations: OKVIS2-X (build/
deploy machinery to mirror), DMA.common (the wire + `dma_ipc` pybind),
DMA.streams (the canonical Python video reader, vendored byte-identical).

## 1. State (as of the last action, 2026-08-22)

| what | value |
|---|---|
| remote | `git@github.com:foundationbot/FoundationStereo.git` (moved from the Ketan13294 fork this session) |
| branch head | local `c83bc2c` (camera passthrough app) on top of pushed `1d58549`; **`c83bc2c` is NOT pushed** — pushing it triggers CI + another `hold-publish` |
| CI | **fully green on `1d58549`** — base-thor, base-amd64, build-*, hold-publish (approved), publish-thor, publish-amd64, merge-branch all success (read via `gh api .../commits/<sha>/status`; this workstation's Docker Hub user cannot pull the repo, so verify tags on the robot, not here) |
| artifact | repo guide (functionality, diagrams, runbook): https://claude.ai/code/artifact/a80fe9ea-2d57-49ea-b7ff-c3b4785db2a4 — published from `docs/foundationstereo-live.html`, republish from that same path |
| robot | phantom13 (rebooted ~14:08 PDT 2026-08-22). **`foundationstereo-stream` pod RUNNING** — camera passthrough on :9310, ~10 Hz. OKVIS2-X pod is `Unknown`/not running, so `/depth_image` has no writer. dma-video producer up, queues cam0/1/2 advancing ~15 Hz. Image `thor-1d58549d9953…` pulled (6.95 GB, 4m41s) and its **selftest passed on the node** (all 6 checks) |
| models | **still the one blocker for depth.** Not staged on the robot (`/etc/phantomos/foundationstereo-models/` does not exist) AND not present anywhere on this workstation — `pretrained_models/` was never populated. Source is NVlabs' Google Drive folder (readme.md line 67), ~GB, interactive download |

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

Steps 1, 2 and 4 of the old list are DONE (CI green + published, tag
`thor-1d58549d99530d71a6dd471ecdc91433b24a21c8` selftested on phantom13).
What remains, in order:

1. **Get the checkpoint.** It exists nowhere we control: NVlabs' Google Drive
   folder (readme.md line 67) → `pretrained_models/23-51-11/`, then
   `scp pretrained_models/23-51-11/{model_best_bp2.pth,cfg.yaml} root@phantom13:/etc/phantomos/foundationstereo-models/23-51-11/`.
   Until this lands, the `live` app cannot start — `load_model()` is before
   the first frame.
2. Deploy depth: set `image:` in `deployment/foundationstereo.yaml` to
   `foundationbot/foundationstereo:thor-1d58549d99530d71a6dd471ecdc91433b24a21c8`
   (already on the node, `IfNotPresent` = no pull), delete the
   `foundationstereo-stream` pod first — it holds :9310 — then apply.
   `--queue /depth_image` is safe *while OKVIS2-X stays down*.
3. Trust `/depth_image` only when `head` (offset 64) ADVANCES between two
   reads; then open `http://phantom13:9310`.
4. Measure the Thor rate. If torch is too slow → TensorRT follow-up
   (`make_onnx.py` bakes H/W + iters at export; engines are device-specific,
   build on the robot GPU).
5. Push `c83bc2c` when convenient so CI bakes the `stream` app into an image;
   then simplify `deployment/foundationstereo-stream.yaml` to
   `args: [stream, ...]` and delete the ConfigMap + `command:` override.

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
- **The stream pod's code lives in a ConfigMap, not the image** (the pinned
  tag predates `scripts/stream_queues.py`). Editing the repo file changes
  NOTHING on the robot until the ConfigMap is regenerated and the pod
  deleted + re-applied; the recreate command is in the manifest header.
- Pulling this image on Thor takes ~**5 min** (6.95 GB): a pod stuck in
  `ContainerCreating` for minutes is normal the first time, and
  `k0s ctr -n k8s.io content active` also lists 18-hour-old stale ingests
  that have nothing to do with the current pull.
- `dma_live/video_queue_reader.py` is vendored — never edit it here.
- `Utils.py` heavy imports are deliberately lazy; a module-scope
  `import open3d` breaks the headless arm64 image.

## 6. Session infrastructure notes

- This conversation ran rooted in `../OKVIS2-X` (shell cwd resets there);
  all FoundationStereo work used absolute paths. Launch future sessions in
  the FoundationStereo checkout to get this file auto-loaded.
- Persistent memory (`~/.claude/.../memory/`) has
  `foundationstereo-live-depth.md` mirroring this state — update it when the
  state here moves.
