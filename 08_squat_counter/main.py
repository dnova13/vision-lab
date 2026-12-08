"""8단계: 손 제스처로 조작하는 스쿼트 카운터.

  [비전]  pose_detector, gesture_detector   ← MediaPipe
     ↓ 좌표 (PoseResult, GestureResult)
  [로직]  angle → squat_counter → controller ← 순수 Python (tests/에서 검증)
     ↓ 상태, 횟수, 피드백
  [출력]  renderer (화면), recorder (CSV, 그래프)

실행 예:
    # 웹캠: 손바닥으로 시작, 주먹으로 일시정지, 엄지 위로 세트 저장
    uv run python 08_squat_counter/main.py

    # 녹화 영상 분석 (바로 카운트 시작 + 결과 영상 저장)
    uv run python 08_squat_counter/main.py --source data/videos/squat.mp4 --autostart --save-video

키 조작 (제스처 대신): s 시작, p 일시정지, w 세트 저장, q 종료
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from common.debounce import Debouncer
from common.fps import FpsMeter
from common.video_source import VideoSource

from angle import measure_leg
from controller import WorkoutController
from gesture_detector import GestureResult, MediaPipeGestureDetector
from pose_detector import MediaPipePoseDetector
from recorder import append_set, save_angle_plot
from renderer import Renderer
from settings import DEFAULT_CONFIG, load_settings

KEY_COMMANDS = {ord("s"): "start", ord("p"): "pause", ord("w"): "save_set"}
MESSAGE_SECONDS = 2.5


def main() -> None:
    parser = argparse.ArgumentParser(description="손 제스처로 조작하는 스쿼트 카운터")
    parser.add_argument("--source", default="webcam", help="webcam / 영상 파일 경로")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--autostart", action="store_true", help="제스처 없이 바로 카운트 시작")
    parser.add_argument("--save-video", action="store_true", help="화면 결과를 영상으로 저장")
    parser.add_argument("--no-show", action="store_true", help="창 없이 실행 (영상 분석용)")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    settings = load_settings(args.config)
    g = settings.gesture
    controller = WorkoutController(settings.squat)
    debouncer = Debouncer(g.required_frames, g.cooldown_s)
    renderer = Renderer(settings)
    fps_meter = FpsMeter()
    pose_detector = MediaPipePoseDetector(settings.pose_model)
    gesture_detector = MediaPipeGestureDetector()

    message: str | None = None
    message_until = 0.0
    times: list[float] = []
    angles: list[float | None] = []
    rep_times: list[float] = []
    saved_sets = 0
    writer = None
    gesture: GestureResult | None = None

    def run_command(cmd: str, now: float) -> None:
        nonlocal message, message_until, saved_sets
        msg, record = controller.handle(cmd, now)
        message, message_until = msg, now + MESSAGE_SECONDS
        print(f"[{now:6.1f}s] {msg}")
        if record is not None:
            append_set(settings.record_csv, record)
            saved_sets += 1
            print(f"         → {settings.record_csv}에 기록")

    with VideoSource(args.source) as src:
        # 녹화 영상은 영상 속 시간, 웹캠은 실제 시간을 기준으로 판정한다
        if args.autostart:
            run_command("start", 0.0)
        try:
            for frame in src:
                image = frame.image
                now = frame.timestamp_ms / 1000

                # 1) 비전: 자세 추정 (매 프레임), 제스처 (N프레임마다)
                pose = pose_detector.detect(image, frame.timestamp_ms)
                if frame.index % g.every_n_frames == 0:
                    gesture = gesture_detector.detect(image, frame.timestamp_ms)

                # 2) 로직: 제스처 → 명령 (디바운싱)
                gesture_cmd = None
                if gesture and gesture.score >= g.min_score:
                    gesture_cmd = g.mapping.get(gesture.name)
                fired = debouncer.update(gesture_cmd, now)
                if fired:
                    run_command(fired, now)

                # 3) 로직: 다리 각도 → 스쿼트 판정
                leg = measure_leg(pose.points_px, pose.visibility) if pose else None
                status = controller.update_pose(
                    leg.knee_angle if leg else None,
                    leg.torso_lean if leg else 0.0,
                    leg.visibility if leg else 0.0,
                    now,
                )
                if status is not None:
                    times.append(now)
                    angles.append(status.angle)
                    if status.new_rep:
                        rep_times.append(now)
                        print(
                            f"[{now:6.1f}s] {status.count}회 "
                            f"(최저 {status.new_rep.min_angle:.0f}°, "
                            f"{status.new_rep.duration_s:.1f}초)"
                        )

                # 4) 출력
                canvas = renderer.draw(
                    image,
                    pose,
                    leg,
                    status,
                    controller.mode,
                    controller.counter.count,
                    controller.set_no,
                    gesture,
                    debouncer.progress if gesture_cmd else 0.0,
                    message if now < message_until else None,
                    fps_meter.tick(),
                )
                if args.save_video:
                    if writer is None:
                        settings.output_dir.mkdir(parents=True, exist_ok=True)
                        out = settings.output_dir / f"squat_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                        ch, cw = canvas.shape[:2]
                        writer = cv2.VideoWriter(
                            str(out), cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (cw, ch)
                        )
                        print(f"[녹화] {out}")
                    writer.write(canvas)

                if not args.no_show:
                    cv2.imshow("squat counter (q: quit)", canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key in KEY_COMMANDS:
                        run_command(KEY_COMMANDS[key], now)
                if args.max_frames and frame.index + 1 >= args.max_frames:
                    break
        finally:
            if writer is not None:
                writer.release()
            pose_detector.close()
            gesture_detector.close()
            cv2.destroyAllWindows()

    # 종료할 때 저장하지 않은 횟수가 남아 있으면 마지막 세트로 저장
    if controller.counter.count > 0:
        run_command("save_set", times[-1] if times else 0.0)

    plot = save_angle_plot(settings.output_dir, times, angles, rep_times, settings.squat)
    print(f"\n[요약] 저장한 세트 {saved_sets}개, 기록 파일 {settings.record_csv}")
    if plot:
        print(f"[저장] 무릎 각도 그래프: {plot}")


if __name__ == "__main__":
    main()
