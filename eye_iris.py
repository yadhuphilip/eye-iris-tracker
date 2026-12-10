#!/usr/bin/env python3
"""Eye + iris tracker using the MacBook front camera.

Detects both eyes, finds each iris/pupil center, shows enlarged eye views with
the iris center mapped, and plots the left eye's movement over time.

Engines (``--engine``):
  * ``mediapipe`` (default) - MediaPipe FaceLandmarker (Tasks API), 478-point
    mesh; iris ring points 468-472 / 473-477. Model auto-downloads on first run.
  * ``opencv`` - pure OpenCV: Haar face + eye cascades with a HoughCircles iris
    finder. Detects each eye independently so a covered/closed eye still leaves
    the other eye visible.

Views (``--view``):
  * ``full``       - full frame + combined eyes + movement graph (default)
  * ``eyes``       - combined eyes + movement graph (no full frame)
  * ``eyes-split`` - separate Left / Right eye windows + graph

Delay (``--delay SECONDS``): 0 = live. e.g. 10 shows what the camera saw 10 s
ago (video, eye views and graph all in sync). Buffered in memory (JPEG ring
buffer) — nothing is written to disk unless ``--record`` is passed.

Recording (``--record``): writes exactly ONE file, ``recordings/eye_iris.mp4``,
deleted/overwritten at the start of each run.

Keys: `q`/`Esc` quit, `c` re-center (recalibrate) the movement graph.

macOS: grant camera access to your terminal on first launch
(System Settings -> Privacy & Security -> Camera).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "models" / "face_landmarker.task"


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
@dataclass
class EyeResult:
    """One detected eye. Coordinates are full-frame pixels.

    ``side`` is the on-screen side ("left"/"right"); ``label`` is "L"/"R".
    ``center``/``radius`` are ``None`` when the iris could not be located.
    """

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    center: tuple[int, int] | None
    radius: float | None
    label: str = ""
    side: str = ""


def _finalize_sides(eyes: list[EyeResult], ref_x: float) -> list[EyeResult]:
    """Assign on-screen left/right by x position (mirror-safe)."""
    for e in eyes:
        cx = e.center[0] if e.center is not None else (e.bbox[0] + e.bbox[2]) / 2.0
        e.side = "left" if cx < ref_x else "right"
        e.label = "L" if e.side == "left" else "R"
    return eyes


# --------------------------------------------------------------------------- #
# MediaPipe engine (Tasks API)
# --------------------------------------------------------------------------- #
class MediaPipeEngine:
    name = "mediapipe"

    RIGHT_IRIS = [468, 469, 470, 471, 472]
    LEFT_IRIS = [473, 474, 475, 476, 477]
    RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

    def __init__(self) -> None:
        os.environ.setdefault("GLOG_minloglevel", "3")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        model_path = self._ensure_model()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = 0

    @staticmethod
    def _ensure_model() -> Path:
        if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
            return MODEL_PATH
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[info] Downloading MediaPipe face model to {MODEL_PATH} ...")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not download the face model: {exc}. "
                f"Download it manually to {MODEL_PATH}: {MODEL_URL}"
            ) from exc
        print("[info] Model ready.")
        return MODEL_PATH

    def close(self) -> None:
        self._landmarker.close()

    @staticmethod
    def _pts(landmarks, indices, w, h) -> np.ndarray:
        return np.array(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in indices],
            dtype=np.float32,
        )

    def detect(self, frame: np.ndarray) -> list[EyeResult]:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.face_landmarks:
            return []
        lm = result.face_landmarks[0]
        if len(lm) < 478:
            return []

        eyes: list[EyeResult] = []
        for eye_contour, iris_ids in (
            (self.RIGHT_EYE, self.RIGHT_IRIS),
            (self.LEFT_EYE, self.LEFT_IRIS),
        ):
            iris_pts = self._pts(lm, iris_ids, w, h)
            center = iris_pts.mean(axis=0)
            radius = float(np.mean(np.linalg.norm(iris_pts - center, axis=1)))

            contour = self._pts(lm, eye_contour, w, h)
            all_pts = np.vstack([contour, iris_pts])
            x1, y1 = all_pts.min(axis=0)
            x2, y2 = all_pts.max(axis=0)
            eyes.append(
                EyeResult(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    center=(int(round(center[0])), int(round(center[1]))),
                    radius=radius,
                )
            )

        # Reference point = midpoint between the two eye centers, so labels
        # match what is on screen regardless of mirroring.
        if len(eyes) == 2:
            ref_x = (eyes[0].bbox[0] + eyes[0].bbox[2] + eyes[1].bbox[0] + eyes[1].bbox[2]) / 4.0
        else:
            ref_x = w / 2.0
        return _finalize_sides(eyes, ref_x)


# --------------------------------------------------------------------------- #
# Pure OpenCV engine
# --------------------------------------------------------------------------- #
class OpenCVEngine:
    name = "opencv"

    def __init__(self) -> None:
        base = cv2.data.haarcascades
        self._face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self._eye = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
        if self._face.empty() or self._eye.empty():
            raise RuntimeError("Could not load Haar cascades bundled with OpenCV.")

    def close(self) -> None:  # nothing to release
        pass

    @staticmethod
    def _iris_in_roi(gray_roi: np.ndarray) -> tuple[tuple[float, float] | None, float | None]:
        h, w = gray_roi.shape[:2]
        if h < 12 or w < 12:
            return None, None

        roi = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        circles = cv2.HoughCircles(
            roi,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=w,
            param1=60,
            param2=18,
            minRadius=int(min(h, w) * 0.10),
            maxRadius=int(min(h, w) * 0.50),
        )
        if circles is not None and len(circles):
            cx, cy, r = circles[0][0]
            return (float(cx), float(cy)), float(r)

        # Fallback: centroid of the darkest blob (pupil/iris) via Otsu.
        _, thr = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best, best_dist = None, None
        cx0, cy0 = w / 2.0, h / 2.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 12:
                continue
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            dist = (cx - cx0) ** 2 + (cy - cy0) ** 2
            if best_dist is None or dist < best_dist:
                best_dist, best = dist, (cx, cy, area)
        if best is None:
            return None, None
        cx, cy, area = best
        return (cx, cy), float(np.sqrt(area / np.pi))

    def _eye_rects(self, gray, fx, fy, fw, fh):
        """Detect eye rectangles per face half so one closed eye still leaves
        the other found. Returns (face_center_x, [(x,y,w,h), ...])."""
        upper_h = int(fh * 0.6)
        region = gray[fy : fy + upper_h, fx : fx + fw]
        rects = [
            (fx + a, fy + b, c, d)
            for (a, b, c, d) in self._eye.detectMultiScale(
                region, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
            )
        ]
        face_cx = fx + fw / 2.0

        # If we did not clearly get two eyes, search each half independently.
        if len(rects) < 2:
            for hx0, hx1 in ((0, int(fw * 0.58)), (int(fw * 0.42), fw)):
                half = gray[fy : fy + upper_h, fx + hx0 : fx + hx1]
                for a, b, c, d in self._eye.detectMultiScale(
                    half, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20)
                ):
                    rects.append((fx + hx0 + a, fy + b, c, d))

        # Dedupe overlapping candidates.
        unique: list[tuple[int, int, int, int]] = []
        for r in rects:
            rcx, rcy = r[0] + r[2] / 2.0, r[1] + r[3] / 2.0
            dup = False
            for u in unique:
                ucx, ucy = u[0] + u[2] / 2.0, u[1] + u[3] / 2.0
                if abs(rcx - ucx) < 0.5 * max(r[2], u[2]) and abs(rcy - ucy) < 0.5 * max(r[3], u[3]):
                    dup = True
                    break
            if not dup:
                unique.append(r)

        # Keep the best (largest) candidate on each side of the face center.
        best: dict[str, tuple[float, tuple[int, int, int, int]] | None] = {"left": None, "right": None}
        for r in unique:
            rcx = r[0] + r[2] / 2.0
            side = "left" if rcx < face_cx else "right"
            area = float(r[2] * r[3])
            if best[side] is None or area > best[side][0]:
                best[side] = (area, r)

        chosen = [best[s][1] for s in ("left", "right") if best[s] is not None]
        return face_cx, chosen

    def detect(self, frame: np.ndarray) -> list[EyeResult]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._face.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(120, 120)
        )
        if len(faces) == 0:
            return []

        fx, fy, fw, fh = faces[0]
        face_cx, rects = self._eye_rects(gray, fx, fy, fw, fh)

        out: list[EyeResult] = []
        for gx, gy, ew, eh in rects:
            roi = gray[gy : gy + eh, gx : gx + ew]
            center, radius = self._iris_in_roi(roi)
            abs_center = (
                (int(round(gx + center[0])), int(round(gy + center[1])))
                if center is not None
                else None
            )
            out.append(
                EyeResult(
                    bbox=(int(gx), int(gy), int(gx + ew), int(gy + eh)),
                    center=abs_center,
                    radius=radius,
                )
            )
        return _finalize_sides(out, face_cx)


# --------------------------------------------------------------------------- #
# Delay buffer (in-memory, JPEG-compressed)
# --------------------------------------------------------------------------- #
@dataclass
class FrameRecord:
    t: float
    jpeg: bytes
    eyes: list[EyeResult]


class DelayedVideo:
    def __init__(self, delay: float) -> None:
        self.delay = max(0.0, delay)
        self.records: deque[FrameRecord] = deque()
        self.retention = self.delay + 2.0

    def submit(self, t: float, frame: np.ndarray, eyes: list[EyeResult]) -> None:
        if self.delay <= 0:
            return
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        self.records.append(FrameRecord(t, buf.tobytes(), eyes))
        cutoff = t - self.retention
        while self.records and self.records[0].t < cutoff:
            self.records.popleft()

    def frame_at(self, now: float):
        """Return (t, frame, eyes) for roughly ``now - delay``, or None."""
        if self.delay <= 0:
            return None
        target = now - self.delay
        for rec in reversed(self.records):
            if rec.t <= target:
                arr = np.frombuffer(rec.jpeg, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    return rec.t, img, rec.eyes
        return None


# --------------------------------------------------------------------------- #
# Left-eye movement graph
# --------------------------------------------------------------------------- #
class MovementGraph:
    """Rolling time-series of left-iris deviation from a calibrated baseline.

    A steady, centered eye plots as flat lines at the vertical center.
    """

    def __init__(self, window: float = 10.0, calibrate: float = 1.5,
                 width: int = 720, height: int = 260) -> None:
        self.window = max(1.0, float(window))
        self.calibrate = max(0.0, float(calibrate))
        self.width = int(width)
        self.height = int(height)
        self.samples: deque[tuple[float, float, float]] = deque()  # (t, x, y)
        self.calib_start = 0.0
        self.calib_until = 0.0
        self.baseline: tuple[float, float] | None = None

    def start_calibration(self, now: float) -> None:
        self.calib_start = now
        self.calib_until = now + self.calibrate
        self.baseline = None

    def prune(self, min_t: float) -> None:
        while self.samples and self.samples[0][0] < min_t:
            self.samples.popleft()

    def add(self, t: float, center: tuple[int, int] | None) -> None:
        if center is not None:
            self.samples.append((t, float(center[0]), float(center[1])))
        if self.baseline is None and t >= self.calib_until:
            pts = [(x, y) for (tt, x, y) in self.samples if self.calib_start <= tt <= self.calib_until]
            if len(pts) >= 5:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                self.baseline = (float(np.mean(xs)), float(np.mean(ys)))

    def _baseline_for_draw(self, visible):
        if self.baseline is not None:
            return self.baseline
        if visible:
            return (
                float(np.mean([s[1] for s in visible])),
                float(np.mean([s[2] for s in visible])),
            )
        return None

    def draw(self, cutoff: float) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), (28, 28, 30), np.uint8)
        pad_l, pad_r, pad_t, pad_b = 10, 10, 30, 12
        x0, x1 = pad_l, self.width - pad_r
        y0, y1 = pad_t, self.height - pad_b
        mid = (y0 + y1) / 2.0

        visible = [s for s in self.samples if cutoff - self.window <= s[0] <= cutoff]
        base = self._baseline_for_draw(visible)

        # Frame + center line.
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 70, 70), 1)
        cv2.line(canvas, (x0, int(mid)), (x1, int(mid)), (90, 90, 90), 1)

        title = "Eye movement (left)  -  dx: green   dy: orange"
        cv2.putText(canvas, title, (pad_l, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (230, 230, 230), 1, cv2.LINE_AA)
        if base is None:
            cv2.putText(canvas, "calibrating...", (x0 + 12, int(mid) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
            return canvas

        devs = [(x - base[0], y - base[1]) for (_, x, y) in visible]
        if len(visible) < 2:
            cv2.putText(canvas, "waiting for left eye...", (x0 + 12, int(mid) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
            return canvas

        max_dev = max(20.0, max(abs(dx) for dx, _ in devs) if devs else 20.0,
                      max(abs(dy) for _, dy in devs) if devs else 20.0)
        span_x = x1 - x0
        half_y = (y1 - y0) * 0.46

        def map_pt(t: float, dev: float) -> tuple[int, int]:
            px = x0 + (t - (cutoff - self.window)) / self.window * span_x
            py = mid - (dev / max_dev) * half_y
            return int(np.clip(px, x0, x1)), int(np.clip(py, y0, y1))

        pts_dx = [map_pt(t, x - base[0]) for (t, x, y) in visible]
        pts_dy = [map_pt(t, y - base[1]) for (t, x, y) in visible]
        cv2.polylines(canvas, [np.array(pts_dx, np.int32)], False, (0, 210, 0), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(pts_dy, np.int32)], False, (0, 165, 255), 2, cv2.LINE_AA)

        cv2.putText(canvas, f"+/-{int(max_dev)}px", (pad_l, self.height - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        if self.baseline is None:
            cv2.putText(canvas, "calibrating", (x1 - 90, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        return canvas


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def _square_crop(frame: np.ndarray, center: tuple[int, int], side: int):
    h, w = frame.shape[:2]
    side = max(1, int(side))
    cx, cy = int(center[0]), int(center[1])
    half = side // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, x1 + side), min(h, y1 + side)
    x1, y1 = max(0, x2 - side), max(0, y2 - side)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def _label(img: np.ndarray, text: str, y: int) -> None:
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def render_slot(frame: np.ndarray, eye: EyeResult | None, panel_size: int, side_label: str) -> np.ndarray:
    """One enlarged eye panel (or a 'not found' placeholder)."""
    if eye is None:
        img = np.full((panel_size, panel_size, 3), (24, 24, 24), np.uint8)
        cv2.putText(img, f"{side_label}: not found", (10, panel_size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 110, 110), 1, cv2.LINE_AA)
        return img

    x1, y1, x2, y2 = eye.bbox
    anchor = eye.center if eye.center is not None else ((x1 + x2) // 2, (y1 + y2) // 2)
    side = int(max(x2 - x1, y2 - y1) * 1.6)
    crop, (cx1, cy1, cx2, cy2) = _square_crop(frame, anchor, side)
    if crop.size == 0:
        img = np.full((panel_size, panel_size, 3), (24, 24, 24), np.uint8)
        cv2.putText(img, f"{side_label}: not found", (10, panel_size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 110, 110), 1, cv2.LINE_AA)
        return img

    panel = cv2.resize(crop, (panel_size, panel_size), interpolation=cv2.INTER_CUBIC)
    if eye.center is not None and cx2 > cx1 and cy2 > cy1:
        sx = panel_size / (cx2 - cx1)
        sy = panel_size / (cy2 - cy1)
        px = int(np.clip((eye.center[0] - cx1) * sx, 0, panel_size - 1))
        py = int(np.clip((eye.center[1] - cy1) * sy, 0, panel_size - 1))
        cv2.drawMarker(panel, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 26, 2)
        if eye.radius:
            cv2.circle(panel, (px, py), int(eye.radius * sx), (0, 255, 255), 1)
        _label(panel, f"{side_label} ({eye.center[0]},{eye.center[1]})", panel_size - 10)
    else:
        _label(panel, f"{side_label}: no iris", panel_size - 10)

    cv2.rectangle(panel, (0, 0), (panel_size - 1, panel_size - 1), (70, 70, 70), 1)
    return panel


def compose_combined(frame: np.ndarray, by_side: dict, panel_size: int) -> np.ndarray:
    left = render_slot(frame, by_side.get("left"), panel_size, "L")
    right = render_slot(frame, by_side.get("right"), panel_size, "R")
    return np.hstack([left, right])


def draw_frame(frame: np.ndarray, eyes: list[EyeResult]) -> None:
    for e in eyes:
        x1, y1, x2, y2 = e.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(frame, e.label, (x1, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        if e.center is not None:
            cv2.drawMarker(frame, e.center, (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.circle(frame, e.center, 2, (0, 0, 255), -1)
            if e.radius:
                cv2.circle(frame, e.center, int(e.radius), (0, 255, 255), 1)


def draw_hud(frame: np.ndarray, eyes: list[EyeResult]) -> None:
    h, w = frame.shape[:2]
    y = 24
    for e in eyes:
        if e.center is None:
            continue
        nx, ny = e.center[0] / w, e.center[1] / h
        text = f"{e.label} center=({e.center[0]},{e.center[1]})  norm=({nx:.3f},{ny:.3f})"
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


# --------------------------------------------------------------------------- #
# CLI + main loop
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eye + iris tracker (front camera).")
    p.add_argument("--engine", choices=["mediapipe", "opencv"], default="mediapipe",
                   help="Detection engine (default: mediapipe).")
    p.add_argument("--view", choices=["full", "eyes", "eyes-split"], default="full",
                   help="What to display (default: full).")
    p.add_argument("--delay", type=float, default=0.0,
                   help="Display delay in seconds; 0 = live (default: 0).")
    p.add_argument("--record", action="store_true",
                   help="Record one mp4 to recordings/eye_iris.mp4 (deleted each run).")
    p.add_argument("--no-graph", action="store_true", help="Hide the movement graph.")
    p.add_argument("--calibrate", type=float, default=1.5,
                   help="Seconds used to baseline the graph (default: 1.5).")
    p.add_argument("--graph-seconds", type=float, default=10.0,
                   help="Graph time window in seconds (default: 10).")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    p.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280).")
    p.add_argument("--height", type=int, default=720, help="Capture height (default: 720).")
    p.add_argument("--panel-size", type=int, default=256,
                   help="Enlarged eye panel size in pixels (default: 256).")
    p.add_argument("--no-flip", action="store_true", help="Disable the mirror flip.")
    return p.parse_args(argv)


def make_engine(name: str):
    if name == "mediapipe":
        try:
            return MediaPipeEngine()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] MediaPipe unavailable ({exc}); falling back to OpenCV engine.",
                  file=sys.stderr)
    return OpenCVEngine()


def open_camera(index: int) -> cv2.VideoCapture:
    backend = getattr(cv2, "CAP_AVFOUNDATION", 0)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    return cap


def _eyes_by_side(eyes: list[EyeResult]) -> dict:
    by = {"left": None, "right": None}
    for e in eyes:
        if e.side in by:
            by[e.side] = e
    return by


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engine = make_engine(args.engine)
    print(f"[info] Engine: {engine.name}  view: {args.view}  delay: {args.delay:g}s")

    cap = open_camera(args.camera)
    if not cap.isOpened():
        print(
            "[error] Could not open the camera. Close other apps using it and check "
            "camera permission (System Settings -> Privacy & Security -> Camera).",
            file=sys.stderr,
        )
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 < fps <= 240.0):
        fps = 30.0

    graph = MovementGraph(window=args.graph_seconds, calibrate=args.calibrate)
    delayed = DelayedVideo(args.delay)
    graph.start_calibration(time.monotonic())

    # Optional recording (exactly one managed file).
    record_path = SCRIPT_DIR / "recordings" / "eye_iris.mp4"
    writer = None
    if args.record:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        if record_path.exists():
            record_path.unlink()
        print(f"[info] Recording to {record_path}")

    # Windows for the chosen view.
    created: set[str] = set()

    def ensure(name: str, w: int, h: int) -> None:
        if name not in created:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, w, h)
            created.add(name)

    panel = args.panel_size
    if args.view == "full":
        ensure("Frame", args.width, args.height)
    if args.view in ("full", "eyes"):
        ensure("Eyes (combined)", panel * 2, panel)
    if args.view == "eyes-split":
        ensure("Left eye", panel, panel)
        ensure("Right eye", panel, panel)
    if not args.no_graph:
        ensure("Eye movement (left)", graph.width, graph.height)

    print("[info] Press 'q'/Esc to quit, 'c' to recalibrate the graph.")
    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                print("[warn] Empty frame from camera. Grant camera permission and retry.",
                      file=sys.stderr)
                break

            frame = raw if args.no_flip else cv2.flip(raw, 1)
            h, w = frame.shape[:2]

            if writer is None and args.record:
                writer = cv2.VideoWriter(
                    str(record_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )

            eyes = engine.detect(frame)
            by = _eyes_by_side(eyes)
            left_center = by["left"].center if by["left"] is not None else None

            now = time.monotonic()
            graph.add(now, left_center)
            graph.prune(now - (args.delay + graph.window + max(args.calibrate, 5.0) + 3.0))

            if writer is not None:
                writer.write(frame)

            # Decide what to show (real-time or delayed).
            warming = False
            if args.delay > 0:
                delayed.submit(now, frame, eyes)
                got = delayed.frame_at(now)
                if got is None:
                    disp_t, disp_frame, disp_eyes = now, frame, eyes
                    warming = True
                else:
                    disp_t, disp_frame, disp_eyes = got
            else:
                disp_t, disp_frame, disp_eyes = now, frame, eyes

            dby = _eyes_by_side(disp_eyes)

            if args.view == "full":
                f = disp_frame.copy()
                draw_frame(f, disp_eyes)
                draw_hud(f, disp_eyes)
                if warming:
                    cv2.putText(f, f"buffering {args.delay:g}s delay...", (10, h - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.imshow("Frame", f)

            if args.view in ("full", "eyes"):
                cv2.imshow("Eyes (combined)", compose_combined(disp_frame, dby, panel))
            if args.view == "eyes-split":
                cv2.imshow("Left eye", render_slot(disp_frame, dby.get("left"), panel, "L"))
                cv2.imshow("Right eye", render_slot(disp_frame, dby.get("right"), panel, "R"))

            if not args.no_graph:
                cv2.imshow("Eye movement (left)", graph.draw(disp_t))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):  # Esc or q
                break
            if key == ord("c"):
                graph.start_calibration(time.monotonic())
                print("[info] Recalibrating graph baseline...")
    finally:
        if writer is not None:
            writer.release()
        engine.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
