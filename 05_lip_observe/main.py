"""5단계: 얼굴 랜드마크로 입모양 관찰.

Face Landmarker로 얼굴에 478개 점을 찍고, 입술 점으로 다음 두 값을 매 프레임 계산한다.
  - MAR (입 벌림 비율) = 입술 세로 간격 / 입 너비
  - 입 너비 변화 = 현재 입 너비 / 평소 입 너비 (옆으로 당김 ↑, 오므림 ↓)
두 값을 실시간 그래프로 보면서 "아/이/우"는 구분되고 "바/마/파"는 구분되지 않는 것을 체감한다.

실행 예:
    uv run python 05_lip_observe/main.py
    uv run python 05_lip_observe/main.py --source data/videos/webcam_record.mp4

키 조작: q 종료, c 기준(평소 입 너비) 다시 잡기, m 얼굴 점 전체 표시 켜기/끄기
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # 창 없이 그래프 파일만 저장
import matplotlib.pyplot as plt
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

from common import lip
from common.fps import FpsMeter
from common.live_graph import LiveGraph
from common.mp_utils import landmarks_to_array, model_path, to_mp_image, to_pixels
from common.text import draw_texts
from common.video_source import VideoSource

OUTPUT_DIR = Path("data/outputs/05_lip_observe")
BASELINE_FRAMES = 30  # 시작 후 이 프레임 수 동안의 입 너비 중앙값을 '평소 입 너비'로 사용
EMA = 0.5  # 지수 이동 평균 계수 (클수록 부드럽지만 반응이 늦음)


def main() -> None:
    parser = argparse.ArgumentParser(description="얼굴 랜드마크로 입모양 관찰")
    parser.add_argument("--source", default="webcam")
    parser.add_argument("--no-show", action="store_true", help="창 없이 실행 (측정용)")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
        running_mode=RunningMode.VIDEO,  # 영상 모드: 이전 프레임 정보를 활용해 빠르고 안정적
        num_faces=1,
    )
    graph = LiveGraph(
        {"MAR (open)": (0, 200, 255), "width x0.5": (255, 180, 0)},
        y_range=(0.0, 1.0),
        guides=[0.06, 0.45, 0.5],
    )
    fps_meter = FpsMeter()
    show_mesh = False
    baseline_samples: list[float] = []
    baseline: float | None = None
    mar_s = width_s = None  # 스무딩된 값
    records: list[tuple[float, float, float, float, float]] = []

    with FaceLandmarker.create_from_options(options) as landmarker, VideoSource(args.source) as src:
        start = time.monotonic()
        for frame in src:
            image = frame.image
            h, w = image.shape[:2]
            result = landmarker.detect_for_video(to_mp_image(image), frame.timestamp_ms)
            fps = fps_meter.tick()

            texts: list = [(f"FPS {fps:4.1f}", (10, 8), (0, 255, 0))]
            if result.face_landmarks:
                pts = landmarks_to_array(result.face_landmarks[0])
                px = to_pixels(pts, w, h)

                if show_mesh:
                    for x, y in px:
                        cv2.circle(image, (int(x), int(y)), 1, (160, 160, 160), -1)
                cv2.polylines(image, [px[lip.LIPS_OUTER]], True, (0, 200, 255), 1)
                cv2.polylines(image, [px[lip.LIPS_INNER]], True, (255, 180, 0), 1)
                for i in (lip.UPPER_INNER, lip.LOWER_INNER, lip.MOUTH_LEFT, lip.MOUTH_RIGHT):
                    cv2.circle(image, tuple(int(v) for v in px[i]), 3, (0, 0, 255), -1)

                mar = lip.mouth_aspect_ratio(pts)
                width = lip.mouth_width_ratio(pts)
                mar_s = mar if mar_s is None else EMA * mar_s + (1 - EMA) * mar
                width_s = width if width_s is None else EMA * width_s + (1 - EMA) * width

                # 평소 입 너비(기준) 자동 측정
                if baseline is None:
                    baseline_samples.append(width_s)
                    if len(baseline_samples) >= BASELINE_FRAMES:
                        baseline = float(np.median(baseline_samples))
                width_rel = width_s / baseline if baseline else 1.0

                graph.push(**{"MAR (open)": mar_s, "width x0.5": width_rel * 0.5})
                records.append((time.monotonic() - start, mar, width, mar_s, width_rel))

                if baseline is None:
                    texts.append(("입을 다물고 잠시 기다리세요 (기준 측정 중)", (10, 40),
                                  (0, 255, 255)))  # fmt: skip
                else:
                    vowel = lip.guess_vowel(mar_s, width_rel)
                    texts += [
                        (f"입 벌림 MAR: {mar_s:.2f}", (10, 40), (0, 200, 255)),
                        (f"입 너비 변화: {width_rel:.2f}배", (10, 72), (255, 180, 0)),
                        (f"추정: {vowel}", (10, 104), (255, 255, 255)),
                    ]
            else:
                graph.push()
                texts.append(("얼굴이 보이지 않습니다", (10, 40), (0, 0, 255)))

            canvas = graph.attach(draw_texts(image, texts, size=22))
            if not args.no_show:
                cv2.imshow("lip observe (q: quit, c: recalibrate, m: mesh)", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    baseline, baseline_samples = None, []
                if key == ord("m"):
                    show_mesh = not show_mesh
            if args.max_frames and frame.index + 1 >= args.max_frames:
                break
    cv2.destroyAllWindows()

    if not records:
        print("얼굴을 한 번도 찾지 못했습니다.")
        return
    save_outputs(records)


def save_outputs(records: list[tuple[float, float, float, float, float]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"lip_{stamp}.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "mar_raw", "width_raw", "mar_smooth", "width_rel"])
        wr.writerows(records)

    arr = np.array(records)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(arr[:, 0], arr[:, 1], alpha=0.35, label="MAR raw")
    ax[0].plot(arr[:, 0], arr[:, 3], label="MAR smoothed")
    ax[0].set_ylabel("mouth open (MAR)")
    ax[0].legend()
    ax[1].plot(arr[:, 0], arr[:, 4], color="tab:orange")
    ax[1].axhline(1.0, color="gray", lw=0.8)
    ax[1].set_ylabel("width / baseline")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    png_path = OUTPUT_DIR / f"lip_{stamp}.png"
    fig.savefig(png_path, dpi=120)
    print(f"[저장] 시계열 기록: {csv_path}")
    print(f"[저장] 그래프    : {png_path}")
    print(f"[요약] {len(records)}프레임, MAR 범위 {arr[:, 1].min():.2f} ~ {arr[:, 1].max():.2f}")


if __name__ == "__main__":
    main()
