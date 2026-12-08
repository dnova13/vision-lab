"""입술 랜드마크 계산 (5단계 관찰, 6단계 학습에서 공통 사용).

MediaPipe나 OpenCV에 의존하지 않는 순수 계산 코드라서 좌표값만으로 테스트할 수 있다.
입력 points는 Face Landmarker의 478개 점 (N, 2 또는 3) 정규화 좌표 배열이다.
"""

from __future__ import annotations

import numpy as np

# MediaPipe Face Mesh 입술 인덱스 (바깥쪽 20개 + 안쪽 20개 = 40개)
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
              291, 409, 270, 269, 267, 0, 37, 39, 40, 185]  # fmt: skip
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
              308, 415, 310, 311, 312, 13, 82, 81, 80, 191]  # fmt: skip
LIPS_ALL = LIPS_OUTER + LIPS_INNER

UPPER_INNER = 13  # 윗입술 안쪽 중앙
LOWER_INNER = 14  # 아랫입술 안쪽 중앙
MOUTH_LEFT = 61  # 왼쪽 입꼬리
MOUTH_RIGHT = 291  # 오른쪽 입꼬리
FACE_LEFT = 234  # 왼쪽 뺨 끝
FACE_RIGHT = 454  # 오른쪽 뺨 끝


def _dist(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """입 벌림 비율 MAR = 입술 세로 간격 / 입 너비.

    비율이라서 얼굴이 카메라에 가까워지거나 멀어져도 값이 거의 같다.
    """
    width = _dist(points, MOUTH_LEFT, MOUTH_RIGHT)
    if width == 0:
        return 0.0
    return _dist(points, UPPER_INNER, LOWER_INNER) / width


def mouth_width_ratio(points: np.ndarray) -> float:
    """입 너비 / 얼굴 너비. 옆으로 당기면(이) 커지고 오므리면(우) 작아진다."""
    face = _dist(points, FACE_LEFT, FACE_RIGHT)
    if face == 0:
        return 0.0
    return _dist(points, MOUTH_LEFT, MOUTH_RIGHT) / face


def guess_vowel(mar: float, width_rel: float) -> str:
    """입모양 두 가지 값으로 모음을 '대략' 추정하는 규칙.

    width_rel은 평소(입 다문 상태) 입 너비 대비 현재 입 너비 비율이다.
    사람·카메라 각도마다 값이 달라서 정확하지 않다. 비즘 이론을 체감하기 위한 예시이며,
    자음(ㅂ/ㅁ/ㅍ 등)은 이런 규칙으로 구분할 수 없다.
    """
    if mar < 0.06:
        return "닫힘 (ㅁ·ㅂ·ㅍ 구간)"
    if mar > 0.45:
        return "ㅏ"
    if width_rel < 0.90:
        return "ㅗ" if mar > 0.20 else "ㅜ"
    if width_rel > 1.08:
        return "ㅣ / ㅡ"
    return "?"


def normalize_lips(points: np.ndarray) -> np.ndarray:
    """입술 40개 점을 위치·크기 정규화해 (40, 2) 배열로 돌려준다 (6단계 학습 특징).

    - 위치: 입 중심을 원점으로 옮긴다 → 얼굴이 화면 어디에 있든 같은 값
    - 크기: 입꼬리 사이 거리로 나눈다 → 카메라와의 거리 영향 제거
    """
    lips = points[LIPS_ALL, :2].astype(np.float32)
    center = lips.mean(axis=0)
    width = np.linalg.norm(points[MOUTH_LEFT, :2] - points[MOUTH_RIGHT, :2])
    if width == 0:
        width = 1.0
    return (lips - center) / width


def resample_sequence(seq: np.ndarray, length: int) -> np.ndarray:
    """(T, F) 시퀀스를 선형 보간으로 (length, F)로 늘리거나 줄인다 (길이 맞추기)."""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) == 0:
        raise ValueError("빈 시퀀스는 리샘플할 수 없습니다.")
    if len(seq) == 1:
        return np.repeat(seq, length, axis=0)
    src = np.linspace(0, 1, len(seq))
    dst = np.linspace(0, 1, length)
    return np.stack([np.interp(dst, src, seq[:, i]) for i in range(seq.shape[1])], axis=1).astype(
        np.float32
    )
