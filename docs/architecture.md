# Architecture — Eye Iris Tracker

Architecture and technology stack only. For behavior/algorithms see
[`logic.md`](logic.md); for project status and next steps see
[`../../sessions/eye-iris-handoff.md`](../../sessions/eye-iris-handoff.md).

---

## 1. Purpose

A single-process desktop app that reads the MacBook front camera, detects both
eyes, locates each iris/pupil center, renders enlarged eye views, and plots the
left eye's movement over time. It can also display the whole pipeline delayed
(e.g. 10 seconds behind) without writing anything to disk.

---

## 2. System architecture

```
                ┌──────────────────────────────────────────────┐
                │                 eye_iris.py                  │
                │                                              │
  Front camera  │  ┌────────────┐                              │
  (AVFoundation)│  │ VideoCapture│──► mirror flip ──► frame     │
      ──────────┼─►└────────────┘                              │
                │            │                                 │
                │            ▼                                 │
                │  ┌──────────────────────┐                    │
                │  │ Detection engine      │  MediaPipeEngine  │
                │  │ (--engine)            │  or OpenCVEngine  │
                │  └──────────┬───────────┘                    │
                │             │ list[EyeResult]                 │
                │             ▼                                │
                │  ┌──────────────────────┐                    │
                │  │ Side assignment       │  L / R by on-screen│
                │  │ (_finalize_sides)     │  x position        │
                │  └──────────┬───────────┘                    │
                │     ┌───────┴────────┬──────────────┐         │
                │     ▼                ▼              ▼         │
                │  ┌────────┐   ┌───────────┐  ┌────────────┐   │
                │  │ Delay  │   │ Movement  │  │ Rendering  │   │
                │  │ buffer │   │ graph     │  │ (panels,   │   │
                │  │(memory)│   │ (left eye)│  │  overlays) │   │
                │  └───┬────┘   └─────┬─────┘  └─────┬──────┘   │
                │      └──────────────┴──────────────┘          │
                │                     ▼                         │
                │            OpenCV HighGUI windows             │
                │      Frame / Eyes / Left / Right / Graph       │
                └──────────────────────────────────────────────┘
```

Optional side branch: `--record` writes one `recordings/eye_iris.mp4`.

---

## 3. Components

| Component | Responsibility |
|-----------|----------------|
| `EyeResult` (dataclass) | Per-eye result: `bbox`, `center` (or `None`), `radius`, on-screen `side`, `label`. |
| `_finalize_sides` | Assign `left`/`right` + `L`/`R` by on-screen x position (mirror-safe). |
| `MediaPipeEngine` | FaceLandmarker (Tasks API) setup, model auto-download, `detect()`. |
| `OpenCVEngine` | Haar face/eye cascades + HoughCircles/Otsu iris finder, per-half fallback. |
| `FrameRecord` / `DelayedVideo` | In-memory JPEG ring buffer for delayed display. |
| `MovementGraph` | Baseline calibration, sampling, pruning, and drawing of dx/dy over time. |
| `_square_crop`, `_label`, `render_slot` | Build one enlarged eye panel. |
| `compose_combined` | Two fixed L/R panels side by side. |
| `draw_frame`, `draw_hud` | Overlays for the full-frame view. |
| `parse_args`, `make_engine`, `open_camera`, `main` | CLI, engine selection/fallback, camera setup, main loop. |

---

## 4. Technology stack

| Layer | Choice | Version / note |
|-------|--------|----------------|
| Language | Python | 3.14.6 (tested, macOS arm64) |
| Camera I/O | OpenCV `VideoCapture` | `cv2.CAP_AVFOUNDATION` on macOS |
| Image ops | OpenCV + NumPy | `opencv-python` / `opencv-contrib-python` 5.1.0.95, `numpy` 2.5.5 |
| Face/iris (default) | MediaPipe Tasks API `FaceLandmarker` | `mediapipe` 1.3.0, 478-point mesh |
| Face/iris (fallback) | OpenCV Haar cascades + HoughCircles | Bundled cascades, no model file |
| Model | `face_landmarker.task` | ~3.6 MB, auto-downloaded, gitignored |
| GUI | OpenCV HighGUI (`imshow`, `waitKey`) | Desktop windows |
| Packaging | `requirements.txt` (pinned via `pip freeze`) | See file |

> MediaPipe 1.3.0 removed the legacy `mp.solutions` API, so the app uses the
> Tasks API (`mediapipe.tasks.python.vision`). See `logic.md` for the call flow.

---

## 5. Data model

- **`EyeResult`** — the only cross-component unit. Coordinates are full-frame
  pixels. `center`/`radius` are `None` when the iris is not found.
- **`FrameRecord`** — `(timestamp, JPEG bytes, list[EyeResult])`, used only by
  the delay buffer.
- **Graph samples** — `deque[(t, x, y)]` of the left iris center.

---

## 6. Runtime views

| `--view` | Windows |
|----------|---------|
| `full` (default) | `Frame` + `Eyes (combined)` + `Eye movement (left)` |
| `eyes` | `Eyes (combined)` + `Eye movement (left)` |
| `eyes-split` | `Left eye` + `Right eye` + `Eye movement (left)` |

`--no-graph` removes the graph window in every view.

---

## 7. Architectural constraints

- **Single process, single camera stream.** One `VideoCapture`, one engine.
- **Delay is memory-only.** No frame storage on disk; recording is opt-in.
- **Engine-agnostic downstream.** Everything after detection consumes
  `list[EyeResult]`, so both engines are interchangeable.
- **Fixed two-slot eye layout.** Combined view never reflows when an eye is
  missing.
- **Mirror-safe labeling.** Sides are derived from on-screen position, not
  anatomical landmark names.

---

## 8. Directory layout

```
AI-Workspace/
├── sessions/
│   └── eye-iris-handoff.md        # status / next steps (workspace-level)
└── eye-iris-tracker/
    ├── eye_iris.py                # application (single file)
    ├── README.md                  # user documentation
    ├── requirements.txt           # pinned dependencies
    ├── docs/
    │   ├── architecture.md        # this file
    │   └── logic.md               # behavior / algorithms
    ├── models/
    │   └── face_landmarker.task   # auto-downloaded, gitignored
    └── .venv/                     # local virtualenv, gitignored
```
