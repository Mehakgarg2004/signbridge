"""Unified predictor over a PyTorch checkpoint or an exported ONNX model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import build_features, fit_length, trim_idle


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class Predictor:
    """predict(raw_landmarks (T,67,3)) -> list of (label, prob), best first.

    model_path: `best.pt` or `model.onnx` (ONNX expects `labels.json` and
    `meta.json` next to it, both written by export_onnx).
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        path = Path(model_path)
        self.backend = "onnx" if path.suffix == ".onnx" else "torch"
        if self.backend == "onnx":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
            self.labels = json.load(open(path.with_name("labels.json")))
            meta_p = path.with_name("meta.json")
            self.max_len = json.load(open(meta_p))["max_len"] if meta_p.exists() else 64
        else:
            import torch
            from .model import load_checkpoint
            self._torch = torch
            self.model, self.labels, ckpt = load_checkpoint(str(path), map_location=device)
            self.model.to(device)
            self.device = device
            self.max_len = ckpt.get("max_len", 64)

    def logits(self, seq: np.ndarray) -> np.ndarray:
        seq = fit_length(trim_idle(seq), self.max_len)
        feats = build_features(seq)
        if feats.shape[0] == 0:
            feats = np.zeros((1, feats.shape[1]), dtype=np.float32)
        x = feats[None]
        mask = np.zeros((1, feats.shape[0]), dtype=bool)
        if self.backend == "onnx":
            return self.sess.run(["logits"], {"x": x, "pad_mask": mask})[0][0]
        t = self._torch
        with t.no_grad():
            out = self.model(t.from_numpy(x).to(self.device), t.from_numpy(mask).to(self.device))
        return out[0].cpu().numpy()

    def predict(self, seq: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        p = _softmax(self.logits(seq))
        idx = np.argsort(-p)[:top_k]
        return [(self.labels[i], float(p[i])) for i in idx]
