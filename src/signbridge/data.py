"""Dataset over pre-extracted landmark files (.npy, shape (T, 67, 3)).

Keypoint manifest CSV columns: path,label,split   (split in train/val/test)
Relative paths are resolved against the manifest's folder.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import Augmenter, build_features, fit_length, trim_idle


def read_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"path", "label", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest {path} is missing columns {missing}")
    base = Path(path).resolve().parent
    df["path"] = [str(p if Path(p).is_absolute() else base / p) for p in df["path"]]
    df["label"] = df["label"].astype(str)
    return df


class KeypointDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label2id: dict[str, int], max_len: int = 64,
                 augment: bool = False, cache: bool = True, seed: int = 0,
                 aug_kwargs: dict | None = None):
        self.paths = df["path"].tolist()
        self.labels = [label2id[l] for l in df["label"]]
        self.max_len = max_len
        self.aug = Augmenter(rng=np.random.default_rng(seed), **(aug_kwargs or {})) if augment else None
        self._cache: dict[int, np.ndarray] | None = {} if cache else None

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, i: int) -> np.ndarray:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        seq = trim_idle(np.load(self.paths[i]).astype(np.float32))
        if self._cache is not None:
            self._cache[i] = seq
        return seq

    def __getitem__(self, i: int):
        seq = self._load(i)
        if self.aug is not None:
            seq = self.aug(seq)
        seq = fit_length(seq, self.max_len)
        feats = build_features(seq)
        if feats.shape[0] == 0:  # empty extraction -> single zero frame
            feats = np.zeros((1, feats.shape[1]), dtype=np.float32)
        return torch.from_numpy(feats), self.labels[i]


def pad_collate(batch):
    """Pad variable-length sequences; mask is True on padding."""
    seqs, labels = zip(*batch)
    T = max(s.shape[0] for s in seqs)
    F = seqs[0].shape[1]
    x = torch.zeros(len(seqs), T, F)
    mask = torch.ones(len(seqs), T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : s.shape[0]] = s
        mask[i, : s.shape[0]] = False
    return x, mask, torch.tensor(labels, dtype=torch.long)
