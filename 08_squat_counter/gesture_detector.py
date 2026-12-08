"""[비전 계층] MediaPipe Gesture Recognizer 래퍼 (7단계와 같은 모델)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    GestureRecognizer,
    GestureRecognizerOptions,
    RunningMode,
)

from common.mp_utils import model_path, to_mp_image


@dataclass
class GestureResult:
    name: str  # MediaPipe 제스처 이름 (Open_Palm, Closed_Fist, Thumb_Up …)
    score: float
    points_px: np.ndarray  # (21, 2) 손 랜드마크 픽셀 좌표


class MediaPipeGestureDetector:
    def __init__(self, model_name: str = "gesture_recognizer.task") -> None:
        options = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=model_path(model_name)),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
        )
        self._recognizer = GestureRecognizer.create_from_options(options)

    def detect(self, image: np.ndarray, timestamp_ms: int) -> GestureResult | None:
        result = self._recognizer.recognize_for_video(to_mp_image(image), timestamp_ms)
        if not result.hand_landmarks or not result.gestures or not result.gestures[0]:
            return None
        h, w = image.shape[:2]
        pts = np.array([(lm.x * w, lm.y * h) for lm in result.hand_landmarks[0]], np.float32)
        top = result.gestures[0][0]
        return GestureResult(top.category_name, top.score, pts)

    def close(self) -> None:
        self._recognizer.close()
