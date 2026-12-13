"""Measure per-sign inference latency: PyTorch vs ONNX (fp32 / int8).

    python scripts/benchmark.py --ckpt runs/wlasl100/best.pt --onnx-dir export --frames 48
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signbridge.inference import Predictor  # noqa: E402
from signbridge.keypoints import NUM_POINTS  # noqa: E402


def bench(pred, seq, n=200):
    for _ in range(10):
        pred.logits(seq)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        pred.logits(seq)
        ts.append((time.perf_counter() - t) * 1000)
    return np.median(ts), np.percentile(ts, 95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--onnx-dir")
    ap.add_argument("--frames", type=int, default=48)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    seq = rng.uniform(0.2, 0.8, (a.frames, NUM_POINTS, 3)).astype(np.float32)
    targets = []
    if a.ckpt:
        targets.append(("pytorch", a.ckpt))
    if a.onnx_dir:
        for name in ("model.onnx", "model.int8.onnx"):
            p = Path(a.onnx_dir) / name
            if p.exists():
                targets.append((f"onnx {name}", str(p)))
    print(f"{'backend':<24}{'median ms':>10}{'p95 ms':>10}   ({a.frames} frames, incl. feature building)")
    for name, path in targets:
        med, p95 = bench(Predictor(path), seq)
        print(f"{name:<24}{med:>10.2f}{p95:>10.2f}")


if __name__ == "__main__":
    main()
