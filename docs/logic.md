# Logic — Eye Iris Tracker

Behavior and algorithms of `eye_iris.py`. For structure and dependencies see
[`architecture.md`](architecture.md); for project status see
[`../../sessions/eye-iris-handoff.md`](../../sessions/eye-iris-handoff.md).

---

## 1. Main loop

Per frame:

1. `cap.read()` → raw BGR frame (break with a warning if empty).
2. Mirror flip (`cv2.flip(raw, 1)`) unless `--no-flip`.
3. Create the `VideoWriter` lazily on the first frame if `--record`.
4. `engine.detect(frame)` → `list[EyeResult]`.
5. Group by side (`_eyes_by_side`) and take the left iris center.
6. `graph.add(now, left_center)`; periodically `graph.prune(...)`.
7. If `--record`, write the frame.
8. Display source:
   - `--delay 0` → live frame + live eyes.
   - `--delay > 0` → `delayed.submit(...)` then `delayed.frame_at(now)`.
     If not ready yet, show live and flag `warming` (buffering overlay).
9. Render the chosen view(s).
10. `cv2.waitKey(1)`: `q`/`Esc` quit, `c` restarts graph calibration.

Timestamp source: `time.monotonic()` everywhere (graph, delay, MediaPipe).

---

## 2. Detection — MediaPipe engine (default)

Setup (`MediaPipeEngine.__init__`):
- Ensures `models/face_landmarker.task` exists, else downloads it.
- Builds `FaceLandmarkerOptions` with `RunningMode.VIDEO`, `num_faces=1`,
  confidence thresholds `0.5`.
- Creates `FaceLandmarker`.

Per frame (`detect`):
1. BGR → RGB, wrap as `mp.Image(SRGB)`.
2. Timestamp = monotonic ms, forced strictly increasing (`ts = last + 1`).
3. `detect_for_video(mp_image, ts)`.
4. No face, or `< 478` landmarks → `[]`.
5. For each of `RIGHT_EYE`/`RIGHT_IRIS` and `LEFT_EYE`/`LEFT_IRIS`:
   - Iris center = mean of the 5 iris landmark points.
   - Radius = mean distance of iris points from that center.
   - Eye bbox = bounding box of (eye contour ∪ iris points).
6. Reference x = midpoint of the two eye bboxes (or frame center if one eye).
7. `_finalize_sides` assigns on-screen left/right.

Landmark index sets:
- Right iris `468–472`, left iris `473–477`.
- Eye contour lists are `MediaPipeEngine.RIGHT_EYE` / `LEFT_EYE`.

> The iris points are still present when an eye is closed, so MediaPipe
> generally returns two eyes; the OpenCV engine is the one that reports a
> missing eye.

---

## 3. Detection — OpenCV engine (fallback)

Setup: load `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`;
error if either is empty.

Per frame (`detect`):
1. Grayscale + `equalizeHist`.
2. Detect faces (`scaleFactor=1.15`, `minNeighbors=5`, `minSize=(120,120)`).
3. Use the first face; no face → `[]`.
4. `_eye_rects` (whole upper 60% of the face):
   - Collect eye detections.
   - If `< 2`, search the **left 58%** and **right 58%** halves
     independently (so one closed/covered eye still leaves the other).
   - Dedupe overlapping rectangles (centers within 50% of size).
   - Keep the largest candidate on each side of the face center.
5. For each chosen eye rect, `_iris_in_roi`:
   - Gaussian blur, then `HoughCircles` (`dp=1.2`,
     `minRadius=10%`, `maxRadius=50%` of the eye ROI).
   - If no circle: Otsu inverse threshold → darkest-blob centroid nearest the
     ROI center (area ≥ 12), radius from area.
6. Convert centers to full-frame coordinates; `_finalize_sides`.

Edge behaviour: a missing side yields no `EyeResult`; rendering shows
`L: not found` / `R: not found`.

---

## 4. Side assignment (both engines)

`_finalize_sides(eyes, ref_x)`:
- Use `center.x` if available, else bbox midpoint.
- `x < ref_x` → `side="left"`, `label="L"`; otherwise `right`/`R`.

Because this runs **after** the mirror flip, `L`/`R` match what is on screen.
This replaced the earlier anatomical-group mapping that swapped left/right.

---

## 5. Delay logic (`DelayedVideo`)

- `delay <= 0` → no-op (`submit` returns; `frame_at` returns `None`).
- `retention = delay + 2.0` seconds.
- `submit(t, frame, eyes)`:
  - JPEG-encode at quality 80; append `FrameRecord(t, jpeg, eyes)`.
  - Drop records older than `t - retention`.
- `frame_at(now)`:
  - Target = `now - delay`.
  - Walk the buffer newest→oldest; return the first record with `t <= target`
    as `(t, decoded_frame, eyes)`.
  - Return `None` while warming up (app then shows live + "buffering" text).

Memory cost ≈ `delay × fps × frame size` (JPEG-compressed; ~50–150 KB/frame at
720p). Nothing is written to disk.

---

## 6. Movement graph (`MovementGraph`)

- Fields: `window` (`--graph-seconds`, clamped `>= 1`), `calibrate`
  (`--calibrate`), `samples` deque of `(t, x, y)`, `baseline`.
- `start_calibration(now)` → baseline window `[now, now + calibrate]`,
  baseline cleared (called at startup and on `c`).
- `add(t, center)`:
  - Append sample when a left center exists.
  - Once `t >= calib_until` and baseline is `None`, average samples inside the
    calibration window to set `baseline` (needs ≥ 5 points).
- `prune(min_t)` drops samples older than `min_t`.
  Main loop keeps `delay + window + max(calibrate, 5) + 3` seconds.
- `draw(cutoff)`:
  - Dark canvas, border, center line, title
    `"Eye movement (left) - dx: green dy: orange"`.
  - Visible samples = `[cutoff - window, cutoff]`.
  - No baseline → "calibrating..."; `< 2` visible → "waiting for left eye...".
  - Deviation `(x - base.x, y - base.y)` per sample.
  - Auto-scale `max_dev >= 20` px; y-axis uses 46% of half-height.
  - Map time to x, deviation to y (inverted); draw dx green `(0,210,0)` and
    dy orange `(0,165,255)`.

Still, centered eye → flat lines at center; movement pushes points away.
Delayed mode draws with the delayed cutoff so graph and video stay in sync.

---

## 7. Rendering logic

`_square_crop(frame, center, side)` — clamped square crop; returns crop + its
actual box.

`render_slot(frame, eye, panel_size, side_label)`:
- `None` eye → dark placeholder with `"<L|R>: not found"`.
- Otherwise crop around iris center (fallback bbox center), side =
  `1.6 × max(bbox_w, bbox_h)`.
- Resize to `panel_size²` (cubic).
- Map iris center into panel coordinates; draw green cross; draw yellow circle
  if radius exists; label `"L (x,y)"` or `"<L|R>: no iris"`.
- 1 px border.

`compose_combined(frame, by_side, panel_size)` — `hstack` of the fixed left and
right slots (always two panels).

`draw_frame` — bbox + `L`/`R`, red cross at iris center, yellow iris circle.
`draw_hud` — per eye, pixel center + normalized `(nx, ny)` text.

---

## 8. CLI logic

- `--engine mediapipe|opencv` (default `mediapipe`).
- `--view full|eyes|eyes-split` (default `full`).
- `--delay` float seconds (`0` = live).
- `--record`, `--no-graph`, `--no-flip` are flags.
- `--calibrate` (default 1.5), `--graph-seconds` (default 10).
- `--camera` (0), `--width`/`--height` (1280×720), `--panel-size` (256).
- Invalid choices are rejected by argparse (e.g. bad `--view`).
- `make_engine`: if MediaPipe init fails, warn and fall back to OpenCV.

Camera open: `VideoCapture(index, CAP_AVFOUNDATION)`, fallback to
`VideoCapture(index)`. FPS is read from the camera; if outside `(1, 240]` it is
treated as 30 for recording.

---

## 9. Edge cases

| Case | Behaviour |
|------|-----------|
| No face | `detect()` → `[]`; panels show `not found`. |
| One eye covered (OpenCV) | Other eye still detected; missing slot `not found`. |
| Iris not found | `EyeResult.center/radius = None`; panel says `no iris`; graph skips the sample. |
| Delay warming up | Live frame + "buffering Ns delay..." overlay. |
| Graph before baseline | "calibrating..." / "waiting for left eye...". |
| Camera empty/unavailable | Warning, loop exits; permission hint printed. |
| Invalid CLI value | argparse error, process exits. |
