"""Run MediaPipe over every video in a manifest and save landmarks as .npy.

    python scripts/extract_keypoints.py --videos data/wlasl100_videos.csv \
        --out data/keypoints --workers 4

Produces data/keypoints/<label>/<clip>.npy  (T, 67, 3) float16 and
data/keypoints/manifest.csv  (path,label,split) for training.
Re-running skips clips that already exist, so it can be resumed.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _work(job):
    video, out_path, start, end, pose_model = job
    from signbridge.keypoints import extract_video
    try:
        if not Path(out_path).exists():
            seq = extract_video(video, int(start), int(end), pose_model=pose_model)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, seq.astype(np.float16))
        seq = np.load(out_path)
        hand_rate = float(np.isfinite(seq[:, 25:, 0]).any(-1).mean()) if len(seq) else 0.0
        return out_path, len(seq), hand_rate, None
    except Exception as e:  # keep going on corrupt videos
        return out_path, 0, 0.0, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, help="CSV: video,label,split[,start_frame,end_frame]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pose-model", default="pose_full", choices=["pose_full", "pose_lite"])
    ap.add_argument("--min-frames", type=int, default=4)
    a = ap.parse_args()

    from signbridge.keypoints import ensure_model
    ensure_model(a.pose_model)  # download once before forking workers
    ensure_model("hand")

    out = Path(a.out)
    rows = list(csv.DictReader(open(a.videos)))
    jobs, meta = [], {}
    for r in rows:
        stem = Path(r["video"]).stem
        op = out / r["label"] / f"{stem}_{r.get('start_frame', 0)}.npy"
        jobs.append((r["video"], str(op), r.get("start_frame", 0) or 0, r.get("end_frame", -1) or -1, a.pose_model))
        meta[str(op)] = r

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa: E731

    kept, failed, low_hand = [], [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="extract"):
            path, n, hand_rate, err = f.result()
            if err or n < a.min_frames:
                failed.append((path, err or f"{n} frames"))
                continue
            low_hand += hand_rate < 0.3
            r = meta[path]
            kept.append([str(Path(path).relative_to(out)), r["label"], r["split"]])

    kept.sort()
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(kept)
    print(f"kept {len(kept)} / {len(jobs)} clips -> {out / 'manifest.csv'}")
    print(f"{low_hand} clips have hands visible in < 30% of frames (check camera framing)")
    if failed:
        print(f"{len(failed)} failed, e.g. {failed[:3]}")


if __name__ == "__main__":
    main()
