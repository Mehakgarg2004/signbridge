"""Build a video manifest for WLASL (ASL, 2,000 glosses).

Download the processed videos, e.g. the Kaggle dataset "risangbaskoro/wlasl-processed",
which contains WLASL_v0.3.json and videos/<video_id>.mp4.

    python scripts/prepare_wlasl.py --json WLASL_v0.3.json --videos wlasl/videos \
        --top-k 100 --out data/wlasl100_videos.csv

WLASL100/300/1000/2000 = the first K glosses in the JSON (it is frequency ordered).
--extra adds named glosses on top (e.g. everyday words such as "thank you" that are
not in the top 100); --extra-preset everyday adds a built-in conversational list.
"""
import argparse
import csv
import json
from pathlib import Path

EVERYDAY = ["thank you", "hello", "please", "sorry", "good", "bad", "name", "my", "your",
            "love", "friend", "water", "more", "again", "understand", "bathroom", "father",
            "sister", "brother", "happy", "sad", "where", "why", "when", "nice", "learn",
            "sign", "slow", "home", "sleep", "go", "morning", "night", "today", "tomorrow"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--extra", nargs="*", default=[], help="additional gloss names to include")
    ap.add_argument("--extra-preset", choices=["everyday"], default=None)
    ap.add_argument("--min-clips", type=int, default=6, help="drop extra glosses with fewer usable clips")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-frame-range", action="store_true",
                    help="cut clips with frame_start/frame_end (only for raw, untrimmed videos)")
    a = ap.parse_args()

    vdir = Path(a.videos)
    all_entries = json.load(open(a.json))
    entries = all_entries[: a.top_k]
    wanted = [g.lower() for g in a.extra + (EVERYDAY if a.extra_preset == "everyday" else [])]
    have = {e["gloss"].lower() for e in entries}
    by_name = {e["gloss"].lower(): e for e in all_entries}
    added, not_found, too_few = [], [], []
    for g in dict.fromkeys(wanted):
        if g in have:
            continue
        e = by_name.get(g)
        if e is None:
            not_found.append(g)
            continue
        n = sum((vdir / f"{i['video_id']}.mp4").exists() for i in e["instances"])
        if n < a.min_clips:
            too_few.append(f"{g}({n})")
            continue
        entries.append(e); have.add(g); added.append(g)
    if wanted:
        print(f"extra glosses added ({len(added)}): {added}")
        print(f"not in WLASL: {not_found} | too few clips: {too_few}")
    rows, missing = [], 0
    for e in entries:
        for inst in e["instances"]:
            vp = vdir / f"{inst['video_id']}.mp4"
            if not vp.exists():
                missing += 1
                continue
            start = max(inst.get("frame_start", 1) - 1, 0) if a.use_frame_range else 0
            end = inst.get("frame_end", -1) if a.use_frame_range else -1
            end = end - 1 if end > 0 else -1
            rows.append([str(vp.resolve()), e["gloss"], inst["split"], start, end])

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "split", "start_frame", "end_frame"])
        w.writerows(rows)
    by_split = {s: sum(r[2] == s for r in rows) for s in ("train", "val", "test")}
    print(f"{len(rows)} clips over {len(entries)} glosses {by_split}; {missing} videos missing -> {a.out}")


if __name__ == "__main__":
    main()
