"""MediaPipe Tasks API 공통 도우미."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODELS_DIR = Path("models")
MODEL_URLS = {
    "face_landmarker.task": "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    "gesture_recognizer.task": (
        "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
    ),
    "pose_landmarker_lite.task": (
        "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
}


def model_path(name: str) -> str:
    """모델 파일 경로를 돌려준다. 없으면 내려받는 방법을 안내하고 종료한다."""
    path = MODELS_DIR / name
    if not path.exists():
        url = "https://storage.googleapis.com/mediapipe-models/" + MODEL_URLS.get(name, name)
        raise SystemExit(
            f"모델 파일이 없습니다: {path}\n다음 명령으로 받으세요:\n  curl -L -o {path} {url}"
        )
    return str(path)


def to_mp_image(bgr: np.ndarray) -> mp.Image:
    """OpenCV(BGR) 프레임을 MediaPipe 이미지(RGB)로 바꾼다."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def landmarks_to_array(landmarks) -> np.ndarray:
    """MediaPipe 랜드마크 목록을 (N, 3) 배열(x, y, z 정규화 좌표)로 바꾼다."""
    return np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)


def to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """0~1 정규화 좌표를 픽셀 좌표 (N, 2) 정수 배열로 바꾼다."""
    return (points[:, :2] * np.array([width, height])).astype(np.int32)
