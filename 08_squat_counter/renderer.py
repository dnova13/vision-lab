"""[출력 계층] 화면 그리기. 다른 모듈은 화면에 직접 그리지 않는다."""

from __future__ import annotations

import cv2
import numpy as np

from common.live_graph import LiveGraph
from common.text import draw_texts

from angle import ANKLE, HIP, KNEE, LegMeasure
from controller import Mode
from gesture_detector import GestureResult
from pose_detector import PoseResult
from settings import Settings
from squat_counter import FEEDBACK_GOOD, Phase, SquatStatus

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30),
    (30, 32), (28, 32),
]  # fmt: skip
GESTURE_KO = {"Open_Palm": "손바닥", "Closed_Fist": "주먹", "Thumb_Up": "엄지 위"}
COMMAND_KO = {"start": "시작", "pause": "일시정지", "save_set": "세트 저장"}
MODE_COLOR = {Mode.READY: (200, 200, 200), Mode.RUNNING: (0, 255, 0), Mode.PAUSED: (0, 200, 255)}


def _pt(p) -> tuple[int, int]:
    return int(p[0]), int(p[1])


class Renderer:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        sq = settings.squat
        self.graph = LiveGraph(
            {"knee": (0, 255, 255)}, y_range=(40, 185), guides=[sq.down_angle, sq.up_angle]
        )

    def draw(
        self,
        image: np.ndarray,
        pose: PoseResult | None,
        leg: LegMeasure | None,
        status: SquatStatus | None,
        mode: Mode,
        count: int,
        set_no: int,
        gesture: GestureResult | None,
        gesture_progress: float,
        message: str | None,
        fps: float,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        vis_min = self.s.squat.min_visibility

        if pose is not None:
            p, v = pose.points_px, pose.visibility
            for a, b in POSE_CONNECTIONS:
                if v[a] > vis_min and v[b] > vis_min:
                    cv2.line(image, _pt(p[a]), _pt(p[b]), (200, 200, 200), 2)
            if leg is not None:
                # 측정에 쓰는 다리를 강조
                hip, knee, ankle = p[HIP[leg.side]], p[KNEE[leg.side]], p[ANKLE[leg.side]]
                color = (0, 0, 255) if status and status.phase is Phase.DOWN else (0, 255, 255)
                cv2.line(image, _pt(hip), _pt(knee), color, 5)
                cv2.line(image, _pt(knee), _pt(ankle), color, 5)
                for q in (hip, knee, ankle):
                    cv2.circle(image, _pt(q), 7, (255, 255, 255), -1)

        if gesture is not None:
            for q in gesture.points_px:
                cv2.circle(image, _pt(q), 3, (255, 120, 0), -1)

        angle = (
            status.angle
            if status and status.angle is not None
            else (leg.knee_angle if leg else None)
        )
        self.graph.push(knee=angle)

        texts: list = [
            (f"{set_no}세트  {count}회", (10, 10), (255, 255, 255)),
            (f"상태: {mode.value}", (10, 60), MODE_COLOR[mode]),
        ]
        if angle is not None and leg is not None:
            texts.append((f"무릎 {angle:5.1f}°  상체 {leg.torso_lean:4.1f}°  ({leg.side})",
                          (10, 100), (0, 255, 255)))  # fmt: skip
        if status is not None:
            texts.append((f"자세: {status.phase.value}", (10, 135), (255, 255, 255)))
            if status.feedback:
                fb_color = (0, 255, 0) if status.feedback == FEEDBACK_GOOD else (0, 80, 255)
                texts.append((status.feedback, (10, h - 110), fb_color))
        if mode is Mode.READY:
            texts.append(("손바닥 = 시작 / 주먹 = 일시정지 / 엄지 위 = 세트 저장", (10, h - 75),
                          (200, 200, 200)))  # fmt: skip
        # 손 제스처와 명령 안내는 왼쪽 정보 아래에 둔다 (좁은 화면에서도 겹치지 않게)
        if gesture is not None and gesture.name != "None":
            cmd = self.s.gesture.mapping.get(gesture.name)
            label = GESTURE_KO.get(gesture.name, gesture.name)
            if cmd:
                label += f" → {COMMAND_KO.get(cmd, cmd)}"
            texts.append((f"손: {label} ({gesture.score:.2f})", (10, 175), (255, 160, 0)))
        if message:
            texts.append((message, (10, 245), (0, 255, 0)))
        texts.append((f"FPS {fps:4.1f}", (w - 120, h - 40), (0, 255, 0)))

        image = draw_texts(image, texts, size=26)
        if gesture_progress > 0:
            # 같은 제스처가 연속될수록 차오르는 확정 진행 막대
            x0, y0 = 10, 215
            cv2.rectangle(image, (x0, y0), (x0 + 200, y0 + 12), (80, 80, 80), 1)
            cv2.rectangle(image, (x0, y0), (x0 + int(200 * gesture_progress), y0 + 12),
                          (255, 160, 0), -1)  # fmt: skip
        return self.graph.attach(image)
