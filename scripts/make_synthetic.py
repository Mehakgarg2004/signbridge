"""Generate a synthetic landmark dataset for smoke-testing the pipeline
(no videos or GPU needed). Each class is a distinct hand trajectory + shape.

    python scripts/make_synthetic.py --out data/synthetic --classes 10 --per-class 40
    python -m signbridge.train --config configs/smoke.yaml
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signbridge.keypoints import LH_START, NUM_HAND, NUM_POINTS, RH_START  # noqa: E402


def _body(rng):
    pose = np.zeros((25, 3), np.float32)
    cx, cy, sw = 0.9 + rng.normal(0, 0.05), 0.55 + rng.normal(0, 0.03), 0.3 * rng.uniform(0.85, 1.15)
    pose[:, 0], pose[:, 1] = cx, cy - 0.25          # head-ish default
    pose[11, :2] = (cx + sw / 2, cy)                 # signer's left shoulder (image right)
    pose[12, :2] = (cx - sw / 2, cy)
    pose[23, :2] = (cx + sw / 3, cy + 0.45)
    pose[24, :2] = (cx - sw / 3, cy + 0.45)
    return pose, (cx, cy, sw)


def _hand(center, curl, rng):
    base = np.zeros((NUM_HAND, 3), np.float32)
    for f in range(5):  # 5 fingers x 4 joints spread around the palm
        ang = -0.9 + f * 0.45
        for j in range(4):
            r = 0.02 + 0.012 * j * (1 - curl[f])
            base[1 + f * 4 + j, :2] = (np.sin(ang) * r, -np.cos(ang) * r)
    return base + np.array([*center, 0], np.float32) + rng.normal(0, 0.002, base.shape).astype(np.float32)


def make_clip(cls: int, rng) -> np.ndarray:
    T = int(rng.integers(30, 70))
    pose, (cx, cy, sw) = _body(rng)
    t = np.linspace(0, 1, T)
    crng = np.random.default_rng(1000 + cls)          # class-specific, sample-independent
    freq, amp = crng.uniform(0.5, 2.0), crng.uniform(0.05, 0.15)
    ang = crng.uniform(0, 2 * np.pi)
    two_hands = cls % 2 == 0
    curl = crng.uniform(0, 1, 5)
    seq = np.full((T, NUM_POINTS, 3), np.nan, np.float32)
    for k in range(T):
        seq[k, :25] = pose
        ph = 2 * np.pi * freq * t[k]
        off = np.array([np.cos(ang) * np.sin(ph), np.sin(ang) * np.sin(ph)]) * amp * (sw / 0.3)
        rc = np.array([cx - sw / 2, cy + 0.1]) + off
        seq[k, RH_START:RH_START + NUM_HAND] = _hand(rc, curl, rng)
        seq[k, 16, :2] = rc
        if two_hands:
            lc = np.array([cx + sw / 2, cy + 0.1]) + off * np.array([-1, 1])
            seq[k, LH_START:LH_START + NUM_HAND] = _hand(lc, curl[::-1], rng)
            seq[k, 15, :2] = lc
    return seq + rng.normal(0, 0.003, seq.shape).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    rows = []
    for c in range(a.classes):
        label = f"SIGN_{c:02d}"
        (out / label).mkdir(parents=True, exist_ok=True)
        for i in range(a.per_class):
            p = out / label / f"{i:03d}.npy"
            np.save(p, make_clip(c, rng).astype(np.float16))
            split = "test" if i % 10 == 0 else "val" if i % 10 == 1 else "train"
            rows.append([str(p.relative_to(out)), label, split])
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(rows)
    print(f"wrote {len(rows)} clips -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
