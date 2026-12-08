"""손 규칙 계산과 디바운서 테스트 (가짜 손 좌표 사용)."""

import numpy as np
import pytest

from common.debounce import Debouncer

from hand_logic import angle_at, count_fingers, fingers_up, pinch


def make_hand(extended: set[str], scale: float = 1.0, offset=(0.5, 0.8)) -> np.ndarray:
    """손바닥이 위를 향한 가짜 손. extended에 든 손가락만 곧게 편다."""
    p = np.zeros((21, 3), dtype=np.float32)
    ox, oy = offset
    s = 0.1 * scale

    def put(i, x, y):
        p[i, :2] = (ox + x * s, oy - y * s)

    put(0, 0, 0)
    # 엄지: 오른쪽 옆으로 뻗거나, 손바닥 쪽으로 접힘
    put(1, 0.6, 0.4)
    put(2, 1.0, 0.8)
    if "엄지" in extended:
        put(3, 1.4, 1.2), put(4, 1.8, 1.6)
    else:
        put(3, 0.8, 1.2), put(4, 0.3, 1.3)
    for k, name in enumerate(["검지", "중지", "약지", "새끼"]):
        x = 0.6 - k * 0.4
        mcp = 5 + k * 4
        put(mcp, x, 2.0)
        put(mcp + 1, x, 2.8)  # PIP
        if name in extended:
            put(mcp + 2, x, 3.4), put(mcp + 3, x, 4.0)
        else:  # 접으면 끝이 손바닥 쪽으로 돌아옴
            put(mcp + 2, x, 2.3), put(mcp + 3, x, 1.8)
    return p


@pytest.mark.parametrize(
    ("extended", "count"),
    [
        (set(), 0),
        ({"검지"}, 1),
        ({"검지", "중지"}, 2),
        ({"엄지", "검지", "중지", "약지", "새끼"}, 5),
    ],
)
def test_count_fingers(extended, count):
    assert count_fingers(make_hand(extended)) == count


def test_fingers_up_thumb_only():
    up = fingers_up(make_hand({"엄지"}))
    assert up["엄지"] and not any(v for k, v in up.items() if k != "엄지")


def test_angle_straight_and_right():
    p = np.array([[0, 0], [1, 0], [2, 0], [1, 1]], dtype=np.float32)
    assert angle_at(p, 0, 1, 2) == pytest.approx(180)
    assert angle_at(p, 0, 1, 3) == pytest.approx(90)


def test_pinch_normalized_is_scale_invariant():
    near_raw, near_norm = pinch(make_hand({"엄지", "검지"}, scale=2.0))
    far_raw, far_norm = pinch(make_hand({"엄지", "검지"}, scale=1.0))
    assert near_raw == pytest.approx(far_raw * 2)  # 원본 거리는 카메라 거리에 따라 변하지만
    assert near_norm == pytest.approx(far_norm)  # 정규화 거리는 같다


def test_debouncer_requires_consecutive_frames():
    d = Debouncer(required_frames=3, cooldown_s=1.0)
    assert d.update("A", 0.0) is None
    assert d.update("A", 0.1) is None
    assert d.update("A", 0.2) == "A"  # 3프레임 연속 → 확정
    assert d.update("A", 0.3) is None  # 이미 확정된 상태는 다시 이벤트를 내지 않음


def test_debouncer_ignores_flicker():
    d = Debouncer(required_frames=3)
    for label in ["A", "B", "A", "B", "A"]:
        assert d.update(label, 0.0) is None


def test_debouncer_cooldown():
    d = Debouncer(required_frames=1, cooldown_s=1.0)
    assert d.update("A", 0.0) == "A"
    assert d.update(None, 0.1) is None
    assert d.update("A", 0.5) is None  # 쿨다운 중
    assert d.update(None, 0.6) is None
    assert d.update("A", 1.5) == "A"
