"""3단계: 웹캠 실시간 객체 탐지 + FPS 측정.

2단계의 탐지를 '매 프레임' 반복하면 실시간 추론이 된다.
화면에 FPS, 추론 시간, 버려진 프레임 수를 띄워서 실시간 처리의 제약을 체감한다.

실행 예:
    # 웹캠 (기본)
    uv run python 03_realtime_detect/main.py

    # 최신 프레임만 처리하는 스레드 모드
    uv run python 03_realtime_detect/main.py --threaded

    # 3프레임마다 한 번만 추론 (프레임 스킵)
    uv run python 03_realtime_detect/main.py --skip 3

    # 영상 파일을 실시간 카메라처럼 흉내 내기
    uv run python 03_realtime_detect/main.py --source data/videos/sample.mp4 --threaded

키 조작: q 종료
"""

from __future__ import annotations

import argparse
import time

import cv2
from ultralytics import YOLO

from common.device import pick_device
from common.fps import FpsMeter, Stopwatch
from common.latest_frame import LatestFrameReader
from common.video_source import Frame, VideoSource

WINDOW = "realtime detect (q: quit)"


def draw_hud(image, lines: list[str]) -> None:
    """왼쪽 위에 상태 정보를 그린다 (영문이라 cv2.putText로 충분)."""
    y = 28
    for line in lines:
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += 28


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO 실시간 객체 탐지")
    parser.add_argument("--source", default="webcam", help="webcam / 장치번호 / 영상 파일 경로")
    parser.add_argument("--model", default="models/yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640, help="입력 크기 (작을수록 빠름)")
    parser.add_argument("--device", default=None, help="cuda / mps / cpu (기본: 자동)")
    parser.add_argument("--skip", type=int, default=1, help="N프레임마다 한 번만 추론")
    parser.add_argument("--threaded", action="store_true", help="최신 프레임만 처리하는 모드")
    parser.add_argument("--no-show", action="store_true", help="창 없이 실행 (측정용)")
    parser.add_argument("--max-frames", type=int, default=0, help="N프레임 처리 후 종료 (0=무제한)")
    args = parser.parse_args()

    device = pick_device(args.device)
    model = YOLO(args.model)
    fps_meter = FpsMeter()
    infer_timer = Stopwatch()

    source = VideoSource(args.source)
    reader = LatestFrameReader(source).start() if args.threaded else None
    print(
        f"[시작] 소스={args.source} ({source.width}x{source.height}, {source.fps:.0f}fps), "
        f"모델={args.model}, 장치={device}, imgsz={args.imgsz}, "
        f"skip={args.skip}, threaded={args.threaded}"
    )

    last_result = None
    processed = 0
    start = time.perf_counter()
    try:
        while True:
            frame: Frame | None = reader.get() if reader else source.read()
            if frame is None:
                break

            # 프레임 스킵: N장마다 한 번만 추론하고, 나머지는 이전 결과를 재사용
            if processed % args.skip == 0 or last_result is None:
                with infer_timer:
                    last_result = model.predict(
                        frame.image,
                        conf=args.conf,
                        imgsz=args.imgsz,
                        device=device,
                        verbose=False,
                    )[0]
            processed += 1

            fps = fps_meter.tick()
            annotated = last_result.plot(img=frame.image.copy())
            hud = [
                f"FPS: {fps:5.1f}",
                f"infer: {infer_timer.ms:5.1f} ms  (budget 33ms @30fps)",
                f"objects: {len(last_result.boxes)}",
                f"{args.model.split('/')[-1]} | {device} | imgsz {args.imgsz} | skip {args.skip}",
            ]
            if reader:
                hud.append(f"dropped frames: {reader.dropped}")
            draw_hud(annotated, hud)

            if not args.no_show:
                cv2.imshow(WINDOW, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        source.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print("\n[요약]")
    print(f"  처리한 프레임 : {processed}장 / {elapsed:.1f}초 → 평균 {processed / elapsed:.1f} FPS")
    print(f"  평균 추론 시간: {infer_timer.ms:.1f}ms")
    if reader:
        print(f"  소스에서 읽은 프레임: {reader.read_count}장, 버려진 프레임: {reader.dropped}장")


if __name__ == "__main__":
    main()
