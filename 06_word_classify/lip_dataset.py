"""입모양 시퀀스 데이터 전처리, 증강, 분할.

한 샘플은 (T_raw, 80) 배열이다. T_raw는 녹화 프레임 수, 80은 입술 40개 점 × (x, y).
MediaPipe나 OpenCV에 의존하지 않는 순수 NumPy 코드라 테스트하기 쉽다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.lip import resample_sequence

SEQ_LEN = 30  # 모델 입력 프레임 수 (녹화 길이와 무관하게 이 길이로 맞춘다)
NUM_POINTS = 40
RAW_FEATURES = NUM_POINTS * 2  # 80


def add_velocity(seq: np.ndarray) -> np.ndarray:
    """프레임 간 좌표 차이(속도)를 특징으로 덧붙인다 → (T, 160). 움직임 정보를 강조한다."""
    vel = np.diff(seq, axis=0, prepend=seq[:1])
    return np.concatenate([seq, vel], axis=1).astype(np.float32)


def preprocess(seq: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """녹화 시퀀스 → 길이 맞추기 → 속도 특징 추가. 결과 (seq_len, 160)."""
    return add_velocity(resample_sequence(seq, seq_len))


def fill_missing(frames: list[np.ndarray | None]) -> np.ndarray | None:
    """얼굴을 놓친 프레임(None)을 앞뒤 프레임 값으로 채운다. 전부 None이면 None."""
    valid = [f for f in frames if f is not None]
    if not valid:
        return None
    out: list[np.ndarray] = []
    last = valid[0]
    for f in frames:
        if f is not None:
            last = f
        out.append(last)
    return np.stack(out).astype(np.float32)


def augment(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """데이터 증강: 적은 데이터로 과적합을 줄이기 위해 조금씩 다른 샘플을 만든다.

    seq는 전처리 전 (T, 80) 원본 좌표 시퀀스.
    """
    pts = seq.reshape(len(seq), NUM_POINTS, 2).copy()
    # 1) 작은 회전 (고개 기울기) ±10도
    theta = np.deg2rad(rng.uniform(-10, 10))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    pts = pts @ rot.T
    # 2) 크기 ±5%
    pts *= rng.uniform(0.95, 1.05)
    # 3) 좌표 노이즈 (랜드마크 떨림 흉내)
    pts += rng.normal(0, 0.01, size=pts.shape)
    out = pts.reshape(len(seq), RAW_FEATURES)
    # 4) 시간 자르기: 앞뒤를 최대 10% 잘라 말하는 시점이 조금 달라진 효과
    t = len(out)
    cut = int(t * 0.1)
    if cut > 0:
        a = rng.integers(0, cut + 1)
        b = t - rng.integers(0, cut + 1)
        if b - a >= 2:
            out = out[a:b]
    return out.astype(np.float32)


@dataclass
class Dataset:
    sequences: list[np.ndarray]  # 각 (T_raw, 80)
    labels: np.ndarray  # (N,) 정수
    label_names: list[str]


def load_dataset(root: Path) -> Dataset:
    """root/<라벨>/*.npy 구조에서 데이터를 읽는다."""
    label_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if not label_dirs:
        raise SystemExit(f"데이터가 없습니다: {root} (먼저 collect를 실행하세요)")
    seqs, labels, names = [], [], []
    for i, d in enumerate(label_dirs):
        names.append(d.name)
        for f in sorted(d.glob("*.npy")):
            seqs.append(np.load(f))
            labels.append(i)
    return Dataset(seqs, np.array(labels, dtype=np.int64), names)


def stratified_split(
    labels: np.ndarray, val_ratio: float, test_ratio: float, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """클래스별 비율을 유지하며 학습/검증/테스트 인덱스로 나눈다."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        n_test = max(1, round(len(idx) * test_ratio)) if len(idx) >= 3 else 0
        n_val = max(1, round(len(idx) * val_ratio)) if len(idx) >= 3 else 0
        test += idx[:n_test].tolist()
        val += idx[n_test : n_test + n_val].tolist()
        train += idx[n_test + n_val :].tolist()
    return np.array(train), np.array(val), np.array(test)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """행 = 실제, 열 = 예측."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t, p] += 1
    return cm
