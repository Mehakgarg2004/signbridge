"""Copy a trained model (Kaggle outputs folder or export dir) into web/model/.

    python scripts/install_web_model.py path/to/outputs

Expects model.onnx, labels.json, meta.json; uses summary.json / benchmark.txt /
best.pt when present to fill the stats shown on the site.
"""
import json
import re
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(__file__).resolve().parents[1] / "web" / "model"
dst.mkdir(parents=True, exist_ok=True)
for f in ("model.onnx", "labels.json", "meta.json"):
    shutil.copy(src / f, dst / f)

summary = json.load(open(src / "summary.json")) if (src / "summary.json").exists() else {}
if (src / "best.pt").exists():
    import torch
    sd = torch.load(src / "best.pt", map_location="cpu", weights_only=False)["state_dict"]
    summary["params"] = f"{sum(v.numel() for v in sd.values()) / 1e6:.1f}M"
bench = src / "benchmark.txt"
if bench.exists():
    m = re.search(r"onnx model\.onnx\s+([\d.]+)", bench.read_text())
    if m:
        summary["latency_ms"] = round(float(m.group(1)), 1)
json.dump(summary, open(dst / "summary.json", "w"), indent=2)
print("installed ->", dst, summary)
