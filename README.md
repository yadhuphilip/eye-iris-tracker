# Eye Iris Tracker

## Table of Contents

- [About](#about)
- [Features](#features)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
  - [Flags, defaults and allowed values](#flags-defaults-and-allowed-values)
  - [Keys](#keys)
- [Running while the Mac is locked or asleep](#running-while-the-mac-is-locked-or-asleep)
- [macOS camera permission](#macos-camera-permission)
- [How it works](#how-it-works)
- [Releases](#releases)
- [PR title suggestions](#pr-title-suggestions)
- [Contributing](#contributing)
- [Development and tests](#development-and-tests)
- [Notes](#notes)

## About

A Python + OpenCV app that uses the MacBook front camera to detect the eyes,
find each **iris/pupil center**, show **enlarged** eye views with the iris
center mapped, and plot the **left eye's movement** over time.

It runs locally on macOS, supports two detection engines (MediaPipe and pure
OpenCV), and writes nothing to disk unless `--record` is passed.

## Features

- Live capture from the front camera (macOS AVFoundation backend), mirror flip.
- **Two engines** via `--engine`:
  - `mediapipe` (default) — MediaPipe **FaceLandmarker** (Tasks API), 478-point
    face mesh; iris ring points `468–472` / `473–477`.
  - `opencv` — Haar face + eye cascades with a `HoughCircles` iris finder. The
    two eyes are searched **independently** (per face half), so covering/closing
    one eye still shows the other; the hidden side shows `not found` instead of
    blanking both.
- **On-screen left/right labelling** — sides are assigned by position after the
  mirror flip, so `L`/`R` match what you see.
- **Views** via `--view`:
  - `full` — full frame + combined eyes + movement graph (default)
  - `eyes` — combined eyes + graph (no full frame)
  - `eyes-split` — separate `Left eye` / `Right eye` windows + graph
- **Delay / lag** via `--delay SECONDS` — `0` is live; e.g. `10` shows what the
  camera saw 10 s ago (video, eye views and graph all in sync). Uses an
  in-memory JPEG ring buffer; **nothing is written to disk** unless recording.
- **Movement graph** — rolling time-series of the **left iris** deviation from a
  calibrated baseline: **dx (horizontal, green)** and **dy (vertical, orange)**.
  A still, centered eye plots as flat lines at the center; movement pushes the
  points away from center. Press **`c`** to re-center.
- **Optional recording** via `--record` — writes exactly one file,
  `recordings/eye_iris.mp4`, deleted/overwritten at the start of each run.

## Requirements

- macOS (Apple Silicon or Intel), Python 3.9+ (tested on **3.14.6 / arm64**).
- The MacBook front camera.

## Setup

```sh
cd eye-iris-tracker
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

> **Model download:** the `mediapipe` engine downloads a ~3.7 MB
> `face_landmarker.task` into `models/` automatically on first run. The
> `opencv` engine needs no model.

## Run

```sh
# Default: MediaPipe engine, full view, live (no delay)
.venv/bin/python eye_iris.py

# Eyes only, both eyes in one combined window, live
.venv/bin/python eye_iris.py --view eyes

# Eyes only, two separate Left/Right eye windows
.venv/bin/python eye_iris.py --view eyes-split

# Show what the camera saw 10 seconds ago (video + eyes + graph in sync)
.venv/bin/python eye_iris.py --delay 10

# Pure OpenCV engine + split eye windows + no graph
.venv/bin/python eye_iris.py --engine opencv --view eyes-split --no-graph

# Everything at once (see flags below for each option)
.venv/bin/python eye_iris.py --engine mediapipe --view eyes --delay 10 \
    --calibrate 2 --graph-seconds 15 --panel-size 320 --record
```

### Flags, defaults and allowed values

Boolean flags (`--record`, `--no-graph`, `--no-flip`) take **no value**; pass
them to turn the option on. Every other flag takes a value as shown.

| Flag | Default | Allowed values / range | Meaning |
|------|---------|------------------------|---------|
| `--engine` | `mediapipe` | `mediapipe`, `opencv` | Detection engine. `mediapipe` = FaceLandmarker (precise, needs model); `opencv` = Haar + HoughCircles (lightweight). |
| `--view` | `full` | `full`, `eyes`, `eyes-split` | `full` = frame + combined eyes + graph; `eyes` = combined eyes + graph; `eyes-split` = separate Left/Right windows + graph. |
| `--delay` | `0` | float `>= 0` (seconds); `0` = live | Show the camera feed this many seconds **behind** real time. Buffered **in memory** (JPEG ring buffer); nothing is saved. Larger values use more RAM — see the memory note below. |
| `--record` | off (absent) | on by passing the flag | Write exactly **one** file `recordings/eye_iris.mp4`; any previous one is deleted at the start of each run. |
| `--no-graph` | off (absent) | on by passing the flag | Hide the `Eye movement (left)` window. |
| `--calibrate` | `1.5` | float `>= 0` (seconds) | How long to average the left eye to set the graph's center baseline. `0` disables auto-baseline (a running average is used). Press `c` at runtime to recalibrate. |
| `--graph-seconds` | `10` | float `> 0` (seconds); values `< 1` are clamped to `1` | Width of the graph's rolling time window. |
| `--camera` | `0` | integer `>= 0` | Camera index. `0` is the default/front camera; try `1`, `2`, … for others. |
| `--width` | `1280` | integer `> 0` (pixels) | Requested capture width (the camera may negotiate a different actual size). |
| `--height` | `720` | integer `> 0` (pixels) | Requested capture height. |
| `--panel-size` | `256` | integer `> 0` (pixels); practical `64`–`1024` | Size of each enlarged eye panel. Combined view width = `2 × panel-size`. |
| `--no-flip` | off (absent) | on by passing the flag | Disable the mirror flip (by default the image is flipped for a natural selfie view). |

> **Delay memory:** the ring buffer is JPEG-compressed, so cost ≈
> `delay × fps × ~50–150 KB`. At 720p/30 fps a 10 s delay is roughly
> **30 MB**; 60 s ≈ **180 MB**; 10 min ≈ **1.8 GB**. There is currently no hard
> cap, so keep `--delay` modest (seconds, not many minutes).

### Keys

- **`q`** / **`Esc`** — quit
- **`c`** — recalibrate (re-center) the movement graph

## Running while the Mac is locked or asleep

- A **locked screen** (e.g. `Ctrl`+`Cmd`+`Q`) keeps the process and camera
  running — only the display is hidden.
- **Closing the lid, or pressing the power button, puts the Mac to sleep** by
  default. While asleep, all processing is suspended and the camera stops.
- To keep it running with the lid closed / unattended, prevent sleep:
  ```sh
  caffeinate -dimsu .venv/bin/python eye_iris.py --delay 10
  ```

## macOS camera permission

On first launch you'll get a camera-permission prompt. Grant it to your terminal
app. If previously denied: **System Settings → Privacy & Security → Camera** →
enable your terminal, then re-run. Without permission you only get empty frames.

## How it works

1. **Capture** — `cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)`, mirrored.
2. **Detect** — each engine returns per-eye bbox + iris center/radius, labelled
   `L`/`R` by on-screen position.
3. **Enlarge** — a square crop around each eye is upscaled and, in `full`/`eyes`
   view, composed into a fixed two-slot panel (missing eye → `not found`).
4. **Delay** (optional) — frames are JPEG-encoded into a ring buffer and the
   frame from `now - delay` is displayed together with its stored detections.
5. **Graph** — left-iris `(x, y)` are sampled every frame; deviations from the
   calibrated baseline are plotted against a rolling time window.

## Releases

Every push to `main` runs the unit tests in `.github/workflows/release.yml`.
When the merged PR title (or direct-push commit subject) contains one of these
keywords, a new `vX.Y.Z` tag is created after the tests pass:

| Keyword | Version change | Example |
|---------|----------------|---------|
| `major` | first number   | `v1.2.3` → `v2.0.0` |
| `minor` | second number  | `v1.2.3` → `v1.3.0` |
| `patch` | third number   | `v1.2.3` → `v1.2.4` |

If several keywords appear, `major` wins over `minor`, and `minor` over
`patch`. With no keyword, the tests still run but no tag is created. Tags are
the source of truth; there is no version file. The workflow uses the
short-lived `GITHUB_TOKEN` and only pushes the tag, so it does not need write
access to protected branches.

The workflow is split into three visible job blocks:

| Job block | Purpose |
|-----------|---------|
| **Validate** | Installs test dependencies and runs `pytest` (read-only). |
| **Generate release notes** | Resolves the bump and groups commits since the previous tag. |
| **Create annotated tag** | Runs only if the previous jobs succeed and a tag is needed. |

The annotated tag message contains the note, for example:

```text
Release v1.2.0 (minor)

Merged PR: feat: minor add gaze overlay

### Features
- add gaze overlay (`a1b2c3d`)

### Fixes
- camera fallback (`d4e5f6a`)
```

Commits are grouped by their conventional prefix: **Breaking changes**
(`!:` / `BREAKING CHANGE`), **Features** (`feat:`), **Fixes** (`fix:`),
**Documentation** (`docs:`), **Maintenance** (`chore:`, `ci:`, `test:`,
`refactor:`, `perf:`, `build:`, `style:`, `revert:`), and **Other** for anything
else. Squash-merged PRs give the cleanest notes because each merge becomes one
commit. The message can be read with `git tag -l --format='%(contents)' <tag>`.

## PR title suggestions

Put the release keyword in the **PR title** when opening a PR into `main`.
The title is what the release workflow reads after the merge (direct pushes use
the commit subject instead).

| Change type | Suggested PR title | Result from `v1.0.1` |
|-------------|--------------------|----------------------|
| Breaking change | `feat: major replace detection API` | `v2.0.0` |
| New feature | `feat: minor add gaze overlay` | `v1.1.0` |
| Fix / docs / chore | `fix: patch camera fallback` | `v1.0.2` |
| No release needed | `docs: update setup steps` | tests only, no tag |

Rules:

- Keywords are matched as whole words and are case-insensitive.
- If several appear, precedence is `major` > `minor` > `patch`.
- Keep the keyword in the title, not only in the description.
- Check the current version with `git tag --sort=-v:refname | head -1`.
- The workflow only pushes a tag; it never commits to `main`.

## Contributing

1. Branch from `main`:

   ```sh
   git checkout main
   git pull --ff-only
   git checkout -b feat/my-change
   ```

2. Make your change and run the camera-free tests:

   ```sh
   .venv/bin/python -m pytest -q
   ```

3. Commit and push:

   ```sh
   git add -A
   git commit -m "feat: minor describe your change"
   git push -u origin feat/my-change
   ```

4. Open a PR into `main`. Include `major`, `minor`, or `patch` in the title so
   the release workflow tags the merge (see
   [PR title suggestions](#pr-title-suggestions)).

Guidelines:

- Keep PRs focused: one change per PR.
- Do not commit `.venv/`, `__pycache__/`, `models/*.task`, or `recordings/`;
  they are already ignored.
- For camera or model issues, include your macOS version, Python version,
  engine (`--engine`), and the full traceback.
- Update this README when you add or change a flag.

## Development and tests

The release workflow runs on every push to `main` and before creating a tag.

Local setup:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -r requirements-dev.txt
```

Run the tests:

```sh
.venv/bin/python -m pytest -q
```

The tests are camera-free and cover `parse_args`, side assignment, eye
grouping, and `MovementGraph` calibration/pruning. They do not need a webcam,
MediaPipe, or the model download, so they also run quickly on a free Linux CI
runner.

## Notes

- The delay buffer costs memory proportional to `--delay` (JPEG-compressed, so
  ~10 s is a few tens of MB, not gigabytes).
- Lighting and glasses affect the pure-OpenCV engine more than MediaPipe.
