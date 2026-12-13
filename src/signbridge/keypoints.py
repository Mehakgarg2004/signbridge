"""Landmark extraction with MediaPipe Tasks (PoseLandmarker + HandLandmarker).

Every frame becomes an array of shape (NUM_POINTS, 3):
    rows  0..24  upper-body pose (MediaPipe pose indices 0..24)
    rows 25..45  left hand (21 points)
    rows 46..66  right hand (21 points)
Missing landmarks are NaN. x is rescaled by width/height so that x and y
share the same units (pixels / image height).

Hands are assigned to "left"/"right" by distance to the pose wrists rather
than MediaPipe's handedness label, which is unreliable on non-mirrored video.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

NUM_POSE = 25
NUM_HAND = 21
LH_START = NUM_POSE
RH_START = NUM_POSE + NUM_HAND
NUM_POINTS = NUM_POSE + 2 * NUM_HAND  # 67

POSE_L_WRIST, POSE_R_WRIST = 15, 16  # signer's left / right

MODEL_URLS = {
    "pose_lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}

CACHE_DIR = Path(os.environ.get("SIGNBRIDGE_CACHE", Path.home() / ".cache" / "signbridge"))


def ensure_model(name: str) -> str:
    """Download a MediaPipe .task model once and return its local path."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.task"
    if not path.exists():
        print(f"[signbridge] downloading {name} model -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[name], tmp)
        tmp.rename(path)
    return str(path)


class KeypointExtractor:
    """Stateful per-video extractor (VIDEO running mode uses temporal tracking).

    Create one instance per video / camera stream and call `close()` when done
    (or use it as a context manager).
    """

    def __init__(self, pose_model: str = "pose_full", min_conf: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        mode = vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model(pose_model)),
                running_mode=mode,
                num_poses=1,
                min_pose_detection_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=ensure_model("hand")),
                running_mode=mode,
                num_hands=2,
                min_hand_detection_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        )
        self._last_ts = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.pose.close()
        self.hands.close()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Return (NUM_POINTS, 3) float32 landmarks for one BGR frame."""
        import cv2

        h, w = frame_bgr.shape[:2]
        ts = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        out = np.full((NUM_POINTS, 3), np.nan, dtype=np.float32)
        aspect = w / h

        pose_res = self.pose.detect_for_video(image, ts)
        if pose_res.pose_landmarks:
            lms = pose_res.pose_landmarks[0][:NUM_POSE]
            out[:NUM_POSE] = [(p.x * aspect, p.y, p.z * aspect) for p in lms]

        hand_res = self.hands.detect_for_video(image, ts)
        hands = [
            np.array([(p.x * aspect, p.y, p.z * aspect) for p in hand], dtype=np.float32)
            for hand in (hand_res.hand_landmarks or [])
        ]
        for side, arr in self._assign_hands(hands, out, aspect).items():
            start = LH_START if side == "left" else RH_START
            out[start:start + NUM_HAND] = arr
        return out

    @staticmethod
    def _assign_hands(hands: list[np.ndarray], frame: np.ndarray,
                      aspect: float) -> dict[str, np.ndarray]:
        if not hands:
            return {}
        lw, rw = frame[POSE_L_WRIST, :2], frame[POSE_R_WRIST, :2]
        if np.isnan(lw).any() or np.isnan(rw).any():
            # No pose: fall back to image position (signer faces camera,
            # so their right hand appears on the image's left side).
            hands = sorted(hands, key=lambda h: h[0, 0])
            if len(hands) == 1:
                return {"right" if hands[0][0, 0] < 0.5 * aspect else "left": hands[0]}
            return {"right": hands[0], "left": hands[1]}
        cost = lambda h, wr: float(np.linalg.norm(h[0, :2] - wr))  # noqa: E731
        if len(hands) == 1:
            h = hands[0]
            return {"left" if cost(h, lw) < cost(h, rw) else "right": h}
        a, b = hands[:2]
        if cost(a, lw) + cost(b, rw) <= cost(a, rw) + cost(b, lw):
            return {"left": a, "right": b}
        return {"left": b, "right": a}


def extract_video(path: str, start_frame: int = 0, end_frame: int = -1,
                  pose_model: str = "pose_full", max_side: int = 640) -> np.ndarray:
    """Extract landmarks from a video file -> (T, NUM_POINTS, 3) float32."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    idx = 0
    with KeypointExtractor(pose_model=pose_model) as ext:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= start_frame and (end_frame < 0 or idx <= end_frame):
                h, w = frame.shape[:2]
                s = max_side / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                frames.append(ext.process(frame, int(idx * 1000 / fps)))
            idx += 1
            if 0 <= end_frame < idx:
                break
    cap.release()
    if not frames:
        return np.full((0, NUM_POINTS, 3), np.nan, dtype=np.float32)
    return np.stack(frames)
