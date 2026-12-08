"""6단계 전처리·증강·분할·학습 테스트 (카메라 없이 가짜 시퀀스 사용)."""

import numpy as np
import pytest

from lip_dataset import (
    RAW_FEATURES,
    SEQ_LEN,
    add_velocity,
    augment,
    confusion_matrix,
    fill_missing,
    preprocess,
    stratified_split,
)
from lip_model import TrainConfig, build_tensor, predict, train_model

BASE_SHAPE = np.random.default_rng(42).normal(0, 0.3, size=(40, 2))


def fake_word(kind: int, frames: int, rng: np.random.Generator) -> np.ndarray:
    """클래스마다 입 벌림 패턴이 다른 가짜 시퀀스 (T, 80).

    0: 한 번 크게 벌림, 1: 두 번 벌림, 2: 거의 움직이지 않음
    """
    t = np.linspace(0, 1, frames)
    if kind == 0:
        open_ = np.sin(np.pi * t)
    elif kind == 1:
        open_ = np.abs(np.sin(2 * np.pi * t))
    else:
        open_ = np.zeros_like(t)
    # 한 사람의 입 모양은 거의 같으므로 기본 모양은 공유하고 약간만 흔든다
    base = BASE_SHAPE + rng.normal(0, 0.02, size=(40, 2))
    seq = np.repeat(base[None], frames, axis=0)
    seq[:, 20:, 1] *= 1 + 0.8 * open_[:, None]  # 안쪽 입술 세로 좌표가 벌어짐
    seq += rng.normal(0, 0.01, size=seq.shape)
    return seq.reshape(frames, RAW_FEATURES).astype(np.float32)


def test_preprocess_shape():
    seq = np.random.default_rng(0).normal(size=(47, RAW_FEATURES))
    assert preprocess(seq).shape == (SEQ_LEN, RAW_FEATURES * 2)


def test_add_velocity_first_frame_zero():
    seq = np.arange(6, dtype=np.float32).reshape(3, 2)
    out = add_velocity(seq)
    np.testing.assert_allclose(out[0, 2:], 0)
    np.testing.assert_allclose(out[1, 2:], [2, 2])


def test_fill_missing():
    a, b = np.ones(2), np.full(2, 3.0)
    out = fill_missing([None, a, None, b])
    np.testing.assert_allclose(out, [[1, 1], [1, 1], [1, 1], [3, 3]])
    assert fill_missing([None, None]) is None


def test_augment_keeps_feature_size_and_changes_values():
    rng = np.random.default_rng(0)
    seq = fake_word(0, 45, rng)
    out = augment(seq, rng)
    assert out.shape[1] == RAW_FEATURES
    assert 36 <= len(out) <= 45
    assert not np.allclose(out[: len(out)], seq[: len(out)])


def test_stratified_split_keeps_every_class_and_no_overlap():
    labels = np.repeat([0, 1, 2], 20)
    tr, va, te = stratified_split(labels, 0.15, 0.15)
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(labels)
    for part in (tr, va, te):
        assert set(labels[part]) == {0, 1, 2}


def test_confusion_matrix():
    cm = confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), 3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


@pytest.mark.slow
def test_training_learns_separable_patterns():
    rng = np.random.default_rng(1)
    seqs, ys = [], []
    for kind in range(3):
        for _ in range(12):
            seqs.append(fake_word(kind, int(rng.integers(40, 50)), rng))
            ys.append(kind)
    ys = np.array(ys)
    tr, va, te = stratified_split(ys, 0.15, 0.2, seed=0)
    pick = lambda idx: ([seqs[i] for i in idx], ys[idx])  # noqa: E731
    (xtr, ytr), (xva, yva), (xte, yte) = pick(tr), pick(va), pick(te)
    model, hist = train_model(
        xtr, ytr, xva, yva, 3, "cpu", TrainConfig(epochs=25, augment_copies=2), log=lambda _: None
    )
    acc = (predict(model, build_tensor(xte), "cpu").argmax(1) == yte).mean()
    assert acc >= 0.8
    assert hist.train_loss[-1] < hist.train_loss[0]
