"""Record your own sign clips with a webcam (custom vocabulary / extra data).

    python scripts/record_signs.py --words hello thanks help water yes no \
        --clips 20 --out data/custom

For each word: a 3-2-1 countdown, then a fixed-length recording. Press
SPACE to start each clip, r to redo the last one, q to quit. Clips are saved
as data/custom/<word>/<n>.mp4; then run scripts/prepare_folder.py on it.
Vary distance, lighting, clothing and (if possible) signers for robustness.
"""
import argparse
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", nargs="+", required=True)
    ap.add_argument("--clips", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--out", default="data/custom")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def show(frame, text, color=(255, 255, 255)):
        v = cv2.flip(frame, 1)
        cv2.putText(v, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
        cv2.putText(v, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
        cv2.imshow("record", v)
        return cv2.waitKey(1) & 0xFF

    for word in a.words:
        folder = Path(a.out) / word
        folder.mkdir(parents=True, exist_ok=True)
        i = len(list(folder.glob("*.mp4")))
        while i < a.clips:
            ok, frame = cap.read()
            key = show(frame, f"'{word}' clip {i + 1}/{a.clips}  [SPACE] record  [r] redo  [q] quit")
            if key == ord("q"):
                return
            if key == ord("r") and i > 0:
                i -= 1
                (folder / f"{i:03d}.mp4").unlink(missing_ok=True)
                continue
            if key != ord(" "):
                continue
            for n in (3, 2, 1):
                t = time.time()
                while time.time() - t < 0.6:
                    ok, frame = cap.read()
                    show(frame, f"{word}: {n}", (0, 200, 255))
            writer = cv2.VideoWriter(str(folder / f"{i:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            t = time.time()
            while time.time() - t < a.seconds:
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(frame)
                show(frame, f"REC {word}", (0, 0, 255))
            writer.release()
            i += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
