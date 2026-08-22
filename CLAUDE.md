# CLAUDE.md — FoundationStereo session handoff (2026-08-21, evening)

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

## 1. State (as of the last action this session)

| what | value |
|---|---|
| remote | `git@github.com:foundationbot/FoundationStereo.git` (moved from the Ketan13294 fork this session) |
| branch head | `4003276` — selftest fix, REBASED onto two web-UI `Update readme.md` commits (`b89be6b`, `2b84743`), pushed |
| CI | project enabled, secrets set. First run: **base-amd64 built clean** (content tag `amd64-kc6d8d61fcf5b6236bcdd`), wire assert green ("wire surface OK", ≥23 headers), test stage failed on a selftest sys.path bug — fixed in `4003276`. Rerun was in flight at handoff; thor base status unknown |
| artifact | repo guide (functionality, diagrams, runbook): https://claude.ai/code/artifact/a80fe9ea-2d57-49ea-b7ff-c3b4785db2a4 — published from `docs/foundationstereo-live.html`, republish from that same path |
| robot | phantom13, k0s/containerd. Manifest passed a **server-side dry-run**; `dockerhub-creds`, runtimeclass `nvidia`, node label all exist; port 9310 verified free; dma-video producer running |
| models | NOT yet staged on the robot (`/etc/phantomos/foundationstereo-models/23-51-11/` must get `model_best_bp2.pth` + `cfg.yaml`) |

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

1. Confirm CI green on `4003276` (amd64 base is content-cached, so
   build-amd64 is quick; thor pays its base build once, ~20–40 min).
2. Approve **hold-publish** → mints
   `foundationbot/foundationstereo:thor-feat-dma-live-depth-<yymmdd>.<n>.0`.
   (Shortcut: `bkimg-thor-<full-sha>` is pushed *before* approval and is
   byte-identical.)
3. Stage the checkpoint:
   `scp pretrained_models/23-51-11/{model_best_bp2.pth,cfg.yaml} root@phantom13:/etc/phantomos/foundationstereo-models/23-51-11/`
4. On-robot selftest of the exact tag (no docker on the robot):
   `k0s kubectl -n positronic run fs-selftest --rm -it --restart=Never --image=$IMG --overrides='{"spec":{"imagePullSecrets":[{"name":"dockerhub-creds"}],"runtimeClassName":"nvidia"}}' -- selftest`
5. Set the tag in `deployment/foundationstereo.yaml` (the `image:` line is a
   deliberate CHANGEME), `k0s kubectl apply`, tail the logs.
6. Trust `/depth_image` only when `head` (offset 64) ADVANCES between two
   reads; then open `http://phantom13:9310`.
7. Measure the Thor rate. If torch is too slow → TensorRT follow-up
   (`make_onnx.py` bakes H/W + iters at export; engines are device-specific,
   build on the robot GPU).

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
