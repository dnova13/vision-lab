"""관절 각도 계산 (순수 NumPy, MediaPipe·OpenCV 의존 없음).

주의: 좌표는 반드시 '픽셀' 단위여야 한다.
MediaPipe의 0~1 정규화 좌표는 가로·세로 배율이 달라서(예: 640×480) 그대로 쓰면 각도가 왜곡된다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe Pose 33개 점 중 사용하는 번호
SHOULDER = {"left": 11, "right": 12}
HIP = {"left": 23, "right": 24}
KNEE = {"left": 25, "right": 26}
ANKLE = {"left": 27, "right": 28}


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """점 b에서 a-b-c가 이루는 각도 (0~180도).

    BA = A - B, BC = C - B 일 때  각도 = arccos( BA·BC / (|BA||BC|) )
    """
    ba = np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    bc = np.asarray(c, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0:
        return 0.0
    cos = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def lean_from_vertical(bottom: np.ndarray, top: np.ndarray) -> float:
    """bottom→top 선이 수직(위쪽)에서 몇 도 기울었는지. 이미지 좌표는 y가 아래로 커진다."""
    v = np.asarray(top, dtype=float)[:2] - np.asarray(bottom, dtype=float)[:2]
    norm = np.linalg.norm(v)
    if norm == 0:
        return 0.0
    cos = np.clip(np.dot(v, [0.0, -1.0]) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


@dataclass
class LegMeasure:
    side: str  # "left" / "right"
    knee_angle: float  # 엉덩이-무릎-발목 각도
    torso_lean: float  # 엉덩이→어깨 선의 수직 대비 기울기
    visibility: float  # 엉덩이·무릎·발목 가시성 중 최솟값


def side_visibility(visibility: np.ndarray, side: str) -> float:
    return float(min(visibility[HIP[side]], visibility[KNEE[side]], visibility[ANKLE[side]]))


def measure_leg(points_px: np.ndarray, visibility: np.ndarray) -> LegMeasure:
    """좌우 중 더 잘 보이는 다리로 무릎 각도와 상체 기울기를 잰다.

    옆에서 찍으면 카메라 반대쪽 다리는 가려지므로 가시성이 높은 쪽을 고른다.
    """
    side = max(("left", "right"), key=lambda s: side_visibility(visibility, s))
    knee = joint_angle(points_px[HIP[side]], points_px[KNEE[side]], points_px[ANKLE[side]])
    lean = lean_from_vertical(points_px[HIP[side]], points_px[SHOULDER[side]])
    return LegMeasure(side, knee, lean, side_visibility(visibility, side))
