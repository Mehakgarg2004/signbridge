"""Live webcam translator: sign -> gloss -> sentence -> speech.

    python -m signbridge.realtime --model export/model.onnx [--gloss-backend llm] [--no-tts]

Keys:  q quit | c clear | space finish sentence now
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .keypoints import LH_START, NUM_HAND, NUM_POSE, RH_START


# --------------------------------------------------------------------------- #
# Sign segmentation (pure numpy -> unit-testable)
# --------------------------------------------------------------------------- #
@dataclass
class Segmenter:
    """Splits a landmark stream into individual signs.

    A sign starts once a hand has been visible for `start_frames` frames and
    ends when hands disappear (or stay still) for `end_frames` frames, or the
    segment reaches `max_frames`.
    """
    start_frames: int = 3
    end_frames: int = 6
    min_frames: int = 8
    max_frames: int = 90
    still_thresh: float = 0.004   # mean wrist speed (image-height units / frame)
    _buf: list = field(default_factory=list)
    _active: bool = False
    _seen: int = 0
    _quiet: int = 0
    _prev: np.ndarray | None = None

    @property
    def active(self) -> bool:
        return self._active

    def _motion(self, frame: np.ndarray) -> float:
        wrists = frame[[LH_START, RH_START], :2]
        if self._prev is None:
            self._prev = wrists
            return 0.0
        d = np.linalg.norm(wrists - self._prev, axis=-1)
        self._prev = np.where(np.isfinite(wrists), wrists, self._prev)
        d = d[np.isfinite(d)]
        return float(d.mean()) if d.size else 0.0

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        """Feed one (67,3) frame; returns a finished (T,67,3) segment or None."""
        hands = np.isfinite(frame[NUM_POSE:, 0]).any()
        moving = self._motion(frame) > self.still_thresh

        if not self._active:
            self._seen = self._seen + 1 if hands else 0
            self._buf.append(frame)
            self._buf = self._buf[-self.start_frames:]
            if self._seen >= self.start_frames:
                self._active, self._quiet = True, 0
            return None

        self._buf.append(frame)
        self._quiet = 0 if (hands and moving) else self._quiet + 1
        done = self._quiet >= self.end_frames or len(self._buf) >= self.max_frames
        if not done:
            return None
        seg = np.stack(self._buf[: len(self._buf) - min(self._quiet, len(self._buf) - 1)])
        self.reset()
        return seg if len(seg) >= self.min_frames else None

    def reset(self):
        self._buf, self._active, self._seen, self._quiet = [], False, 0, 0


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
_HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
               (18, 19), (19, 20), (0, 17)]
_POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def draw(frame, lms, h, w):
    import cv2
    aspect = w / h

    def pt(p):
        return int(p[0] / aspect * w), int(p[1] * h)

    for a, b in _POSE_EDGES:
        if np.isfinite(lms[[a, b], :2]).all():
            cv2.line(frame, pt(lms[a]), pt(lms[b]), (200, 200, 200), 2, cv2.LINE_AA)
    for start, color in ((LH_START, (80, 200, 255)), (RH_START, (255, 160, 60))):
        hand = lms[start:start + NUM_HAND]
        if not np.isfinite(hand[:, 0]).all():
            continue
        for a, b in _HAND_EDGES:
            cv2.line(frame, pt(hand[a]), pt(hand[b]), color, 2, cv2.LINE_AA)
        for p in hand:
            cv2.circle(frame, pt(p), 3, (255, 255, 255), -1, cv2.LINE_AA)


def put_text(frame, text, org, scale=0.8, color=(255, 255, 255)):
    import cv2
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="best.pt or model.onnx")
    ap.add_argument("--camera", default="0", help="camera index or video file")
    ap.add_argument("--threshold", type=float, default=0.45, help="min confidence to accept a sign")
    ap.add_argument("--sentence-pause", type=float, default=2.0, help="seconds idle -> sentence")
    ap.add_argument("--gloss-backend", default="rules", choices=["rules", "t5", "llm"])
    ap.add_argument("--gloss-model", default=None, help="path for the t5 backend")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--mirror", action="store_true", help="mirror the preview like a selfie cam")
    a = ap.parse_args(argv)

    import cv2

    from .gloss2text import GlossTranslator
    from .inference import Predictor
    from .keypoints import KeypointExtractor
    from .tts import Speaker

    predictor = Predictor(a.model)
    translator = GlossTranslator(a.gloss_backend, a.gloss_model)
    speaker = Speaker(enabled=not a.no_tts)
    seg = Segmenter()

    cap = cv2.VideoCapture(int(a.camera) if a.camera.isdigit() else a.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.camera}")

    glosses: list[str] = []
    last_pred, sentence = "", ""
    last_sign_t = time.time()
    fps_hist: deque[float] = deque(maxlen=30)
    t0 = time.time()

    with KeypointExtractor(pose_model="pose_lite") as ext:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tic = time.time()
            h, w = frame.shape[:2]
            lms = ext.process(frame, int((tic - t0) * 1000))
            finished = seg.push(lms)

            if finished is not None:
                top = predictor.predict(finished, top_k=3)
                label, p = top[0]
                last_pred = " | ".join(f"{l} {q:.0%}" for l, q in top)
                if p >= a.threshold:
                    glosses.append(label)
                    last_sign_t = time.time()

            if glosses and not seg.active and time.time() - last_sign_t > a.sentence_pause:
                sentence = translator(glosses)
                speaker.say(sentence)
                glosses = []

            view = cv2.flip(frame, 1) if a.mirror else frame
            if a.mirror:
                lms_draw = lms.copy()
                lms_draw[:, 0] = (w / h) - lms_draw[:, 0]
            else:
                lms_draw = lms
            draw(view, lms_draw, h, w)
            fps_hist.append(1.0 / max(time.time() - tic, 1e-6))
            put_text(view, f"{'SIGNING' if seg.active else 'ready'}  {np.mean(fps_hist):.0f} fps", (12, 30), 0.7,
                     (0, 220, 0) if seg.active else (200, 200, 200))
            put_text(view, f"last: {last_pred}", (12, 62), 0.6)
            put_text(view, "glosses: " + " ".join(glosses), (12, h - 50), 0.7, (80, 220, 255))
            put_text(view, sentence, (12, h - 16), 0.9, (255, 255, 255))
            cv2.imshow("SignBridge", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                glosses, sentence, last_pred = [], "", ""
                seg.reset()
            if key == ord(" ") and glosses:
                sentence = translator(glosses)
                speaker.say(sentence)
                glosses = []

    cap.release()
    cv2.destroyAllWindows()
    speaker.close()


if __name__ == "__main__":
    main()
