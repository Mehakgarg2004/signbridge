"""Landmark normalisation, augmentation and feature construction.

The *same* `build_features` is used for training, evaluation and live
inference, so the model always sees identical inputs.

Per-frame feature vector (FEATURE_DIM = 530):
    201  body-centred coordinates of all 67 points (shoulder-normalised)
    126  hand-local coordinates (relative to wrist, scaled by palm size)
    201  temporal velocity of the body-centred coordinates
      2  hand-present flags (left, right)
"""
from __future__ import annotations

import numpy as np

from .keypoints import LH_START, NUM_HAND, NUM_POINTS, NUM_POSE, RH_START

L_SHOULDER, R_SHOULDER = 11, 12
FEATURE_DIM = NUM_POINTS * 3 + 2 * NUM_HAND * 3 + NUM_POINTS * 3 + 2

# Left/right pose index pairs among the first 25 pose landmarks.
_POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
              (15, 16), (17, 18), (19, 20), (21, 22), (23, 24)]
FLIP_PERM = np.arange(NUM_POINTS)
for a, b in _POSE_SWAP:
    FLIP_PERM[a], FLIP_PERM[b] = b, a
FLIP_PERM[LH_START:LH_START + NUM_HAND] = np.arange(RH_START, RH_START + NUM_HAND)
FLIP_PERM[RH_START:RH_START + NUM_HAND] = np.arange(LH_START, LH_START + NUM_HAND)


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normalize_body(seq: np.ndarray) -> np.ndarray:
    """Centre on mid-shoulders and scale by shoulder width (per sequence).

    seq: (T, 67, 3) with NaNs. Returns a new array, NaNs preserved.
    """
    seq = seq.astype(np.float32, copy=True)
    ls, rs = seq[:, L_SHOULDER], seq[:, R_SHOULDER]
    valid = ~(np.isnan(ls).any(-1) | np.isnan(rs).any(-1))
    if valid.any():
        center = np.nanmean((ls[valid] + rs[valid]) / 2, axis=0)
        width = np.median(np.linalg.norm(ls[valid, :2] - rs[valid, :2], axis=-1))
    else:  # no pose at all: fall back to the mean of whatever exists
        center = np.nanmean(seq.reshape(-1, 3), axis=0) if np.isfinite(seq).any() else np.zeros(3)
        width = 0.0
    width = width if width > 1e-3 else 0.25
    seq -= np.nan_to_num(center)[None, None, :]
    seq /= width
    return seq


def hand_local(seq: np.ndarray) -> np.ndarray:
    """Hand shape features: (T, 42, 3), wrist at origin, unit palm size."""
    out = []
    for start in (LH_START, RH_START):
        hand = seq[:, start:start + NUM_HAND]
        wrist = hand[:, :1]
        rel = hand - wrist
        # palm size: wrist -> middle-finger MCP (landmark 9)
        size = np.linalg.norm(rel[:, 9, :2], axis=-1, keepdims=True)[..., None]
        size = np.where(np.isfinite(size) & (size > 1e-4), size, 1.0)
        out.append(rel / size)
    return np.concatenate(out, axis=1)


def build_features(seq: np.ndarray) -> np.ndarray:
    """(T, 67, 3) raw landmarks -> (T, FEATURE_DIM) float32, NaN-free."""
    if seq.shape[0] == 0:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32)
    body = normalize_body(seq)
    local = hand_local(body)
    vel = np.zeros_like(body)
    vel[1:] = body[1:] - body[:-1]
    flags = np.stack([
        np.isfinite(seq[:, LH_START:LH_START + NUM_HAND, 0]).all(-1),
        np.isfinite(seq[:, RH_START:RH_START + NUM_HAND, 0]).all(-1),
    ], axis=-1).astype(np.float32)
    T = seq.shape[0]
    feats = np.concatenate([
        body.reshape(T, -1), local.reshape(T, -1), vel.reshape(T, -1), flags
    ], axis=-1)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(feats, -10, 10).astype(np.float32)


# --------------------------------------------------------------------------- #
# Temporal sampling
# --------------------------------------------------------------------------- #
def trim_idle(seq: np.ndarray, pad: int = 2) -> np.ndarray:
    """Drop leading/trailing frames where no hand is visible."""
    has_hand = np.isfinite(seq[:, NUM_POSE:, 0]).any(-1)
    if not has_hand.any():
        return seq
    idx = np.where(has_hand)[0]
    return seq[max(idx[0] - pad, 0): idx[-1] + pad + 1]


def resample(seq: np.ndarray, length: int) -> np.ndarray:
    """Nearest-frame resampling to an exact length (keeps NaN semantics)."""
    T = seq.shape[0]
    if T == length or T == 0:
        return seq
    idx = np.linspace(0, T - 1, length).round().astype(int)
    return seq[idx]


def fit_length(seq: np.ndarray, max_len: int) -> np.ndarray:
    """Downsample sequences longer than max_len; shorter ones are kept."""
    return resample(seq, max_len) if seq.shape[0] > max_len else seq


# --------------------------------------------------------------------------- #
# Augmentation (applied to raw landmarks, before build_features)
# --------------------------------------------------------------------------- #
class Augmenter:
    def __init__(self, p_flip=0.5, rot_deg=15.0, scale=(0.85, 1.15), shear=0.15,
                 speed=(0.75, 1.3), p_frame_drop=0.1, p_hand_drop=0.1,
                 noise_std=0.003, rng: np.random.Generator | None = None):
        self.p_flip, self.rot, self.scale, self.shear = p_flip, rot_deg, scale, shear
        self.speed, self.p_frame_drop, self.p_hand_drop = speed, p_frame_drop, p_hand_drop
        self.noise_std = noise_std
        self.rng = rng or np.random.default_rng()

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        r = self.rng
        seq = seq.astype(np.float32, copy=True)
        T = seq.shape[0]
        if T == 0:
            return seq

        # temporal speed change
        new_len = max(4, int(round(T / r.uniform(*self.speed))))
        seq = resample(seq, new_len)

        # random frame dropout
        if self.p_frame_drop > 0 and seq.shape[0] > 8:
            keep = r.random(seq.shape[0]) > self.p_frame_drop
            if keep.sum() >= 4:
                seq = seq[keep]

        # spatial affine around the sequence centre (xy only)
        center = np.nanmean(seq[..., :2].reshape(-1, 2), axis=0)
        if np.isfinite(center).all():
            th = np.deg2rad(r.uniform(-self.rot, self.rot))
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            sh = np.array([[1, r.uniform(-self.shear, self.shear)], [0, 1]])
            sc = np.diag([r.uniform(*self.scale), r.uniform(*self.scale)])
            M = (rot @ sh @ sc).astype(np.float32)
            xy = seq[..., :2] - center
            seq[..., :2] = xy @ M.T + center

        # mirror (left-handed signer) with left/right landmark swap
        if r.random() < self.p_flip:
            cx = np.nanmean(seq[..., 0])
            seq[..., 0] = 2 * cx - seq[..., 0]
            seq = seq[:, FLIP_PERM]

        # occasional hand tracking loss for a short span
        if r.random() < self.p_hand_drop and seq.shape[0] > 4:
            start = r.integers(0, seq.shape[0] - 2)
            span = r.integers(1, max(2, seq.shape[0] // 4))
            hs = LH_START if r.random() < 0.5 else RH_START
            seq[start:start + span, hs:hs + NUM_HAND] = np.nan

        if self.noise_std > 0:
            seq = seq + r.normal(0, self.noise_std, seq.shape).astype(np.float32)
        return seq
