"""[비전 계층] MediaPipe Pose Landmarker 래퍼.

MediaPipe 결과를 프로젝트 자체 데이터(PoseResult)로 바꿔서 돌려준다.
로직 계층은 이 PoseResult만 알면 되므로, 나중에 YOLO Pose로 바꿔도
같은 형태(detect(image, timestamp_ms) -> PoseResult | None)만 지키면 된다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

from common.mp_utils import model_path, to_mp_image


@dataclass
class PoseResult:
    points_px: np.ndarray  # (33, 2) 픽셀 좌표
    visibility: np.ndarray  # (33,) 0~1, 가려졌는지 여부


class MediaPipePoseDetector:
    def __init__(self, model_name: str = "pose_landmarker_lite.task") -> None:
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(model_name)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,  # MediaPipe Pose는 한 사람 분석에 최적화
        )
        self._landmarker = PoseLandmarker.create_from_options(options)

    def detect(self, image: np.ndarray, timestamp_ms: int) -> PoseResult | None:
        result = self._landmarker.detect_for_video(to_mp_image(image), timestamp_ms)
        if not result.pose_landmarks:
            return None
        h, w = image.shape[:2]
        lms = result.pose_landmarks[0]
        # 각도 계산을 위해 정규화 좌표(0~1)를 픽셀로 바꾼다 (가로·세로 배율이 달라서 필수)
        pts = np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float32)
        vis = np.array([lm.visibility or 0.0 for lm in lms], dtype=np.float32)
        return PoseResult(pts, vis)

    def close(self) -> None:
        self._landmarker.close()
