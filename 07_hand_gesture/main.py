"""7단계: 손 추적과 제스처 인식.

Gesture Recognizer로 손가락 관절 21개 점과 제스처 이름(주먹, 손바닥, 엄지 위, 브이 …)을 얻고,
좌표 계산(규칙)으로 손가락 개수와 엄지-검지 거리(핀치)를 구한다.
디바운싱(연속 프레임 + 쿨다운)으로 흔들리는 인식 결과를 '명령'으로 바꾸는 과정도 확인한다.

실행 예:
    uv run python 07_hand_gesture/main.py
    uv run python 07_hand_gesture/main.py --frames 8 --cooldown 1.5

키 조작: q 종료
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    GestureRecognizer,
    GestureRecognizerOptions,
    RunningMode,
)

from common.debounce import Debouncer
from common.fps import FpsMeter
from common.mp_utils import landmarks_to_array, model_path, to_mp_image, to_pixels
from common.text import draw_texts
from common.video_source import VideoSource

from hand_logic import HAND_CONNECTIONS, count_fingers, fingers_up, pinch

# 화면 글꼴(Apple SD 고딕 등)은 이모지를 그리지 못하므로 한글 이름만 쓴다
GESTURE_KO = {
    "None": "없음",
    "Closed_Fist": "주먹",
    "Open_Palm": "손바닥",
    "Pointing_Up": "검지 위로",
    "Thumb_Down": "엄지 아래",
    "Thumb_Up": "엄지 위",
    "Victory": "브이",
    "ILoveYou": "사랑해",
}
HAND_COLORS = [(0, 200, 255), (255, 120, 0)]
PINCH_RANGE = (0.15, 1.2)  # 정규화 핀치 거리 → 0~100% 로 바꿀 범위


def draw_hand(image: np.ndarray, px: np.ndarray, color: tuple[int, int, int]) -> None:
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, tuple(int(v) for v in px[a]), tuple(int(v) for v in px[b]), color, 2)
    for i, (x, y) in enumerate(px):
        r = 6 if i in (4, 8, 12, 16, 20) else 3  # 손가락 끝은 크게
        cv2.circle(image, (int(x), int(y)), r, (255, 255, 255), -1)
        cv2.circle(image, (int(x), int(y)), r, color, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="손 추적과 제스처 인식")
    parser.add_argument("--source", default="webcam")
    parser.add_argument("--frames", type=int, default=5, help="확정에 필요한 연속 프레임 수")
    parser.add_argument("--cooldown", type=float, default=1.0, help="같은 명령 재실행 대기(초)")
    parser.add_argument("--min-score", type=float, default=0.6, help="제스처 최소 신뢰도")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=model_path("gesture_recognizer.task")),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
    )
    debouncer = Debouncer(args.frames, args.cooldown)
    fps_meter = FpsMeter()
    events: list[tuple[float, str]] = []  # (시각, 확정된 제스처)
    start = time.monotonic()

    with (
        GestureRecognizer.create_from_options(options) as recognizer,
        VideoSource(args.source) as src,
    ):
        for frame in src:
            image = frame.image
            h, w = image.shape[:2]
            result = recognizer.recognize_for_video(to_mp_image(image), frame.timestamp_ms)
            fps = fps_meter.tick()
            now = time.monotonic() - start
            texts: list = [(f"FPS {fps:4.1f}", (10, 8), (0, 255, 0))]

            first_gesture: str | None = None
            for i, landmarks in enumerate(result.hand_landmarks):
                pts = landmarks_to_array(landmarks)
                px = to_pixels(pts, w, h)
                color = HAND_COLORS[i % 2]
                draw_hand(image, px, color)

                side = result.handedness[i][0].category_name  # "Left" / "Right"
                gesture = result.gestures[i][0] if result.gestures and result.gestures[i] else None
                g_name = gesture.category_name if gesture else "None"
                g_score = gesture.score if gesture else 0.0
                if i == 0 and g_score >= args.min_score and g_name != "None":
                    first_gesture = g_name

                up = fingers_up(pts)
                raw, norm = pinch(pts)
                level = np.clip((norm - PINCH_RANGE[0]) / (PINCH_RANGE[1] - PINCH_RANGE[0]), 0, 1)

                # 엄지 끝과 검지 끝을 잇는 선 (핀치)
                cv2.line(image, tuple(int(v) for v in px[4]), tuple(int(v) for v in px[8]),
                         (0, 0, 255), 2)  # fmt: skip

                y0 = 40 + i * 150
                side_ko = "왼손" if side == "Left" else "오른손"
                fingers = " ".join(k for k, v in up.items() if v) or "-"
                texts += [
                    (f"[{side_ko}] {GESTURE_KO.get(g_name, g_name)} ({g_score:.2f})", (10, y0),
                     color),
                    (f"손가락 {count_fingers(pts)}개: {fingers}", (10, y0 + 30), (255, 255, 255)),
                    (f"핀치 원본 {raw:.3f} / 정규화 {norm:.2f}", (10, y0 + 60), (200, 200, 255)),
                    (f"볼륨 {level * 100:3.0f}%", (10, y0 + 90), (0, 255, 255)),
                ]  # fmt: skip
                # 볼륨 막대
                bx, by = 200, y0 + 96
                cv2.rectangle(image, (bx, by), (bx + 200, by + 20), (80, 80, 80), 1)
                cv2.rectangle(image, (bx, by), (bx + int(200 * level), by + 20), (0, 255, 255), -1)

            # 디바운싱: 첫 번째 손의 제스처를 '명령'으로 확정
            fired = debouncer.update(first_gesture, now)
            if fired:
                events.append((now, fired))
                print(f"[{now:6.1f}s] 명령 확정: {GESTURE_KO.get(fired, fired)}")

            stable = GESTURE_KO.get(debouncer.stable or "None", "-")
            texts.append((f"확정 상태: {stable}", (10, h - 80), (0, 255, 255)))
            recent = " → ".join(GESTURE_KO.get(e, e) for _, e in events[-4:])
            texts.append((f"최근 명령: {recent or '-'}", (10, h - 45), (255, 255, 255)))
            image = draw_texts(image, texts, size=22)
            # 확정 진행 막대
            cv2.rectangle(image, (w - 220, h - 40), (w - 20, h - 20), (80, 80, 80), 1)
            cv2.rectangle(
                image, (w - 220, h - 40), (w - 220 + int(200 * debouncer.progress), h - 20),
                (0, 200, 0), -1,
            )  # fmt: skip

            if not args.no_show:
                cv2.imshow("hand gesture (q: quit)", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frame.index + 1 >= args.max_frames:
                break
    cv2.destroyAllWindows()
    print(f"\n[요약] 확정된 명령 {len(events)}개: {[GESTURE_KO.get(e, e) for _, e in events]}")


if __name__ == "__main__":
    main()
