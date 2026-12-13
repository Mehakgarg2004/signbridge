"""Evaluate a checkpoint on the test split and write a report.

    python -m signbridge.evaluate --ckpt runs/wlasl100/best.pt \
        --manifest data/keypoints/manifest.csv --split test
Outputs (next to the checkpoint): eval_<split>.json, confusion_<split>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import KeypointDataset, pad_collate, read_manifest
from .model import load_checkpoint
from .train import run_eval


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, labels, ckpt = load_checkpoint(args.ckpt, map_location=device)
    model.to(device)
    label2id = {l: i for i, l in enumerate(labels)}
    df = read_manifest(args.manifest)
    df = df[(df.split == args.split) & df.label.isin(label2id)]
    if len(df) == 0:
        raise SystemExit(f"no rows for split '{args.split}'")
    ds = KeypointDataset(df, label2id, ckpt.get("max_len", 64), augment=False, cache=False)
    dl = DataLoader(ds, args.batch_size, collate_fn=pad_collate)
    ev = run_eval(model, dl, device)

    C = len(labels)
    cm = np.zeros((C, C), dtype=int)
    for t, p in zip(ev["true"], ev["pred"]):
        cm[t, p] += 1
    per_class = {labels[i]: (cm[i, i] / cm[i].sum()) if cm[i].sum() else None for i in range(C)}
    confusions = [(labels[i], labels[j], int(cm[i, j]))
                  for i in range(C) for j in range(C) if i != j and cm[i, j] > 0]
    confusions.sort(key=lambda r: -r[2])

    report = {
        "split": args.split, "n": int(len(df)),
        "top1": ev["top1"], "top5": ev["top5"],
        "per_class_accuracy": per_class,
        "top_confusions": [{"true": a, "pred": b, "count": c} for a, b, c in confusions[:25]],
    }
    out_dir = Path(args.ckpt).parent
    json.dump(report, open(out_dir / f"eval_{args.split}.json", "w"), indent=2)
    print(f"[{args.split}] n={len(df)} top1={ev['top1']:.4f} top5={ev['top5']:.4f}")
    print("most confused:", ", ".join(f"{a}->{b}({c})" for a, b, c in confusions[:8]) or "none")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        size = max(6, C * 0.12)
        fig, ax = plt.subplots(figsize=(size, size))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        if C <= 60:
            ax.set_xticks(range(C), labels, rotation=90, fontsize=6)
            ax.set_yticks(range(C), labels, fontsize=6)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"Confusion ({args.split}) top-1 {ev['top1']:.1%}")
        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_{args.split}.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
