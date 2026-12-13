import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from signbridge.features import FEATURE_DIM, FLIP_PERM, Augmenter, build_features  # noqa: E402
from signbridge.gloss2text import rules  # noqa: E402
from signbridge.keypoints import NUM_POINTS, RH_START  # noqa: E402
from signbridge.model import SignTransformer  # noqa: E402
from signbridge.realtime import Segmenter  # noqa: E402
from make_synthetic import make_clip  # noqa: E402


@pytest.fixture
def clip():
    return make_clip(3, np.random.default_rng(0))


def test_features_shape_and_finite(clip):
    f = build_features(clip)
    assert f.shape == (len(clip), FEATURE_DIM)
    assert np.isfinite(f).all()


def test_features_handle_all_missing():
    seq = np.full((10, NUM_POINTS, 3), np.nan, np.float32)
    f = build_features(seq)
    assert f.shape == (10, FEATURE_DIM) and np.isfinite(f).all()


def test_translation_and_scale_invariance(clip):
    moved = clip.copy()
    moved = moved * 1.7 + np.array([0.3, 0.2, 0.0], np.float32)
    a, b = build_features(clip), build_features(moved)
    assert np.allclose(a, b, atol=1e-3)


def test_flip_perm_is_involution():
    assert (FLIP_PERM[FLIP_PERM] == np.arange(NUM_POINTS)).all()


def test_augmenter_keeps_shape(clip):
    aug = Augmenter(rng=np.random.default_rng(1))
    for _ in range(20):
        out = aug(clip)
        assert out.ndim == 3 and out.shape[1:] == (NUM_POINTS, 3) and len(out) >= 4
        assert np.isfinite(build_features(out)).all()


def test_model_padding_invariance():
    torch.manual_seed(0)
    m = SignTransformer(FEATURE_DIM, 7, d_model=64, n_heads=4, n_layers=2).eval()
    x = torch.randn(1, 20, FEATURE_DIM)
    mask = torch.zeros(1, 20, dtype=torch.bool)
    xp = torch.cat([x, torch.randn(1, 12, FEATURE_DIM)], 1)
    mp = torch.cat([mask, torch.ones(1, 12, dtype=torch.bool)], 1)
    with torch.no_grad():
        assert torch.allclose(m(x, mask), m(xp, mp), atol=1e-5)


def test_segmenter_splits_two_signs():
    rng = np.random.default_rng(0)
    idle = np.full((15, NUM_POINTS, 3), np.nan, np.float32)
    s1, s2 = make_clip(0, rng), make_clip(1, rng)
    stream = np.concatenate([idle, s1, idle, s2, idle])
    seg, found = Segmenter(), []
    for fr in stream:
        out = seg.push(fr)
        if out is not None:
            found.append(len(out))
    assert len(found) == 2
    assert abs(found[0] - len(s1)) <= 4 and abs(found[1] - len(s2)) <= 4


def test_segmenter_ends_on_stillness():
    rng = np.random.default_rng(0)
    s = make_clip(0, rng)
    still = np.repeat(s[-1:], 20, axis=0)  # hands visible but not moving
    seg, found = Segmenter(), []
    for fr in np.concatenate([s, still]):
        out = seg.push(fr)
        if out is not None:
            found.append(out)
    assert len(found) == 1


def test_rules_gloss2text():
    assert rules(["ME", "STORE", "GO"]) == "I store go."
    assert rules(["WHERE", "YOU", "LIVE"]).endswith("?")
    assert rules([]) == ""


def test_hand_present_flags(clip):
    f = build_features(clip)
    assert (f[:, -1] == 1).all()  # right hand always present in synthetic clips
    c = clip.copy()
    c[:, RH_START:] = np.nan
    assert (build_features(c)[:, -1] == 0).all()
