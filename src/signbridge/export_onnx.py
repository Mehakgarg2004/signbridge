"""Export a checkpoint to ONNX (+ optional dynamic INT8 quantization).

    python -m signbridge.export_onnx --ckpt runs/wlasl100/best.pt --out export/ [--int8]
Writes model.onnx (and model.int8.onnx), labels.json, meta.json and checks
that ONNX Runtime matches PyTorch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .features import FEATURE_DIM
from .model import load_checkpoint


def export(ckpt_path: str, out_dir: str, opset: int = 17, int8: bool = False) -> Path:
    model, labels, ckpt = load_checkpoint(ckpt_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"

    T = 32
    x = torch.randn(1, T, FEATURE_DIM)
    mask = torch.zeros(1, T, dtype=torch.bool)
    torch.onnx.export(
        model, (x, mask), str(onnx_path),
        input_names=["x", "pad_mask"], output_names=["logits"],
        dynamic_axes={"x": {0: "batch", 1: "time"}, "pad_mask": {0: "batch", 1: "time"},
                      "logits": {0: "batch"}},
        opset_version=opset, dynamo=False,
    )
    json.dump(labels, open(out / "labels.json", "w"), indent=1)
    json.dump({"max_len": ckpt.get("max_len", 64), "feature_dim": FEATURE_DIM}, open(out / "meta.json", "w"))

    # parity check at a different sequence length than the trace
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x2 = torch.randn(2, 47, FEATURE_DIM)
    m2 = torch.zeros(2, 47, dtype=torch.bool)
    m2[1, 30:] = True
    with torch.no_grad():
        ref = model(x2, m2).numpy()
    got = sess.run(["logits"], {"x": x2.numpy(), "pad_mask": m2.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"[onnx] wrote {onnx_path} | max |torch - onnx| = {err:.2e}")
    if err > 1e-3:
        raise RuntimeError("ONNX output does not match PyTorch")

    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q_path = out / "model.int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
        q = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
        got_q = q.run(["logits"], {"x": x2.numpy(), "pad_mask": m2.numpy()})[0]
        agree = float((got_q.argmax(1) == ref.argmax(1)).mean())
        print(f"[onnx] wrote {q_path} | {q_path.stat().st_size / 1e6:.1f} MB "
              f"(fp32 {onnx_path.stat().st_size / 1e6:.1f} MB) | argmax agreement {agree:.0%}")
    return onnx_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="export")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args(argv)
    export(a.ckpt, a.out, a.opset, a.int8)


if __name__ == "__main__":
    main()
