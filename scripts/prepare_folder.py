"""Build a video manifest from a folder-per-class layout.

Works for INCLUDE (Indian Sign Language), your own recordings
(scripts/record_signs.py) or any dataset laid out as:

    root/<label>/<clip>.mp4          or      root/<category>/<label>/<clip>.MOV

    python scripts/prepare_folder.py --root data/include --out data/include_videos.csv \
        --val 0.15 --test 0.15

The label is the clip's parent folder name (leading "12. " numbering is stripped).
Splits are stratified per class and reproducible (--seed).
"""
import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def clean(name: str) -> str:
    return re.sub(r"^\d+\.\s*", "", name).strip().lower().replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--min-clips", type=int, default=3, help="skip classes with fewer clips")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    by_label = defaultdict(list)
    for p in sorted(Path(a.root).rglob("*")):
        if p.suffix.lower() in VIDEO_EXT:
            by_label[clean(p.parent.name)].append(p.resolve())

    rng = random.Random(a.seed)
    rows, skipped = [], []
    for label, clips in sorted(by_label.items()):
        if len(clips) < a.min_clips:
            skipped.append(label)
            continue
        rng.shuffle(clips)
        n_test = max(1, round(len(clips) * a.test)) if a.test > 0 else 0
        n_val = max(1, round(len(clips) * a.val)) if a.val > 0 else 0
        for i, c in enumerate(clips):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            rows.append([str(c), label, split, 0, -1])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "split", "start_frame", "end_frame"])
        w.writerows(rows)
    print(f"{len(rows)} clips, {len(by_label) - len(skipped)} classes -> {a.out}")
    if skipped:
        print(f"skipped {len(skipped)} classes with < {a.min_clips} clips: {skipped[:10]}")


if __name__ == "__main__":
    main()
