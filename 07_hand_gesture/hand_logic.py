"""손 랜드마크 21개 점으로 하는 규칙 기반 계산 (순수 NumPy).

점 번호: 0 손목 / 1~4 엄지 / 5~8 검지 / 9~12 중지 / 13~16 약지 / 17~20 새끼
"""

from __future__ import annotations

import numpy as np

WRIST = 0
THUMB_TIP, THUMB_IP, THUMB_MCP = 4, 3, 2
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17
# (손가락 끝, 둘째 마디 PIP)
FINGERS = {"검지": (8, 6), "중지": (12, 10), "약지": (16, 14), "새끼": (20, 18)}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]  # fmt: skip


def _d(p: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(p[a, :2] - p[b, :2]))


def palm_size(points: np.ndarray) -> float:
    """손 크기 기준값: 손목 ~ 중지 뿌리(MCP) 거리. 카메라 거리 정규화에 쓴다."""
    return _d(points, WRIST, MIDDLE_MCP)


def angle_at(points: np.ndarray, a: int, b: int, c: int) -> float:
    """점 b에서 a-b-c가 이루는 각도(도)."""
    ba = points[a, :2] - points[b, :2]
    bc = points[c, :2] - points[b, :2]
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def fingers_up(points: np.ndarray) -> dict[str, bool]:
    """손가락별 펴짐 여부.

    - 검지~새끼: 손가락 끝이 둘째 마디보다 손목에서 멀면 '펴짐'
      (손이 기울거나 뒤집혀도 동작하도록 y좌표 대신 손목 거리 사용)
    - 엄지: 방향이 달라서 따로 판정. 마디가 곧게 펴지고(160도 이상) 끝이 검지 뿌리에서 멀면 '펴짐'
    """
    result = {
        "엄지": angle_at(points, THUMB_MCP, THUMB_IP, THUMB_TIP) > 150
        and _d(points, THUMB_TIP, INDEX_MCP) > 0.5 * palm_size(points)
    }
    for name, (tip, pip) in FINGERS.items():
        result[name] = _d(points, WRIST, tip) > _d(points, WRIST, pip)
    return result


def count_fingers(points: np.ndarray) -> int:
    return sum(fingers_up(points).values())


def pinch(points: np.ndarray) -> tuple[float, float]:
    """(엄지-검지 끝 거리 원본, 손 크기로 나눈 정규화 거리)."""
    raw = _d(points, THUMB_TIP, 8)
    size = palm_size(points)
    return raw, (raw / size if size else 0.0)
