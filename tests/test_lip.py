"""common/lip.py 테스트: 카메라 없이 가짜 좌표로 계산을 확인한다."""

import numpy as np
import pytest

from common import lip


def make_face(mouth_open: float = 0.1, mouth_width: float = 0.2, offset=(0.0, 0.0), scale=1.0):
    """입 관련 점만 의미 있게 채운 478개 점 가짜 얼굴."""
    pts = np.full((478, 3), 0.5, dtype=np.float32)
    cx, cy = 0.5 + offset[0], 0.6 + offset[1]
    s = scale
    pts[lip.MOUTH_LEFT, :2] = (cx - mouth_width / 2 * s, cy)
    pts[lip.MOUTH_RIGHT, :2] = (cx + mouth_width / 2 * s, cy)
    pts[lip.UPPER_INNER, :2] = (cx, cy - mouth_open / 2 * s)
    pts[lip.LOWER_INNER, :2] = (cx, cy + mouth_open / 2 * s)
    pts[lip.FACE_LEFT, :2] = (cx - 0.3 * s, cy - 0.1)
    pts[lip.FACE_RIGHT, :2] = (cx + 0.3 * s, cy - 0.1)
    return pts


def test_mar_basic():
    assert lip.mouth_aspect_ratio(make_face(0.1, 0.2)) == pytest.approx(0.5)


def test_mar_scale_invariant():
    # 카메라에 가까워져도(크기 2배) MAR은 같아야 한다
    near = lip.mouth_aspect_ratio(make_face(0.05, 0.2, scale=2.0))
    far = lip.mouth_aspect_ratio(make_face(0.05, 0.2, scale=1.0))
    assert near == pytest.approx(far)


def test_width_ratio():
    assert lip.mouth_width_ratio(make_face(mouth_width=0.3)) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("mar", "width_rel", "expected"),
    [(0.01, 1.0, "닫힘"), (0.6, 1.0, "ㅏ"), (0.1, 0.8, "ㅜ"), (0.3, 0.8, "ㅗ"), (0.1, 1.2, "ㅣ")],
)
def test_guess_vowel(mar, width_rel, expected):
    assert lip.guess_vowel(mar, width_rel).startswith(expected)


def test_normalize_lips_position_and_scale_invariant():
    rng = np.random.default_rng(0)
    base = make_face()
    base[lip.LIPS_ALL, :2] += rng.normal(0, 0.01, size=(len(lip.LIPS_ALL), 2))
    moved = base.copy()
    moved[:, :2] = (moved[:, :2] - 0.5) * 1.7 + 0.5 + 0.1  # 크기 1.7배 + 위치 이동
    a, b = lip.normalize_lips(base), lip.normalize_lips(moved)
    assert a.shape == (40, 2)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_resample_sequence():
    seq = np.array([[0.0], [1.0], [2.0]])
    out = lip.resample_sequence(seq, 5)
    assert out.shape == (5, 1)
    np.testing.assert_allclose(out[:, 0], [0, 0.5, 1, 1.5, 2])


def test_resample_single_and_empty():
    assert lip.resample_sequence(np.array([[3.0, 4.0]]), 4).shape == (4, 2)
    with pytest.raises(ValueError):
        lip.resample_sequence(np.zeros((0, 2)), 4)
