"""3-1단계: 영상 파일 추론 + 객체 추적 + 결과 영상 저장.

녹화된 영상을 처음부터 끝까지 빠짐없이 처리하는 '오프라인 추론'을 해 보고,
프레임 사이에서 같은 물체에 같은 ID를 붙이는 '추적(Tracking)'을 확인한다.

실행 예:
    uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4

    # 사람만 추적
    uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 --classes 0

    # 추적기 비교 (ByteTrack vs BoT-SORT)
    uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 --tracker botsort.yaml

    # 정확도가 높은 큰 모델 (오프라인이라 느려도 결과는 같음)
    uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 \
        --model models/yolo11m.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from common.device import pick_device
from common.video_source import VideoSource

OUTPUT_DIR = Path("data/outputs/03-1_video_detect")
TRAIL_LENGTH = 30  # 이동 경로를 최근 몇 프레임까지 그릴지


@dataclass
class TrackStats:
    """추적 ID 하나의 등장 기록."""

    name: str
    first_frame: int
    last_frame: int
    frames_seen: int = 0
    confs: list[float] = field(default_factory=list)


def id_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7 + 3)
    b, g, r = rng.integers(60, 255, size=3)
    return int(b), int(g), int(r)


def main() -> None:
    parser = argparse.ArgumentParser(description="영상 파일 객체 탐지 + 추적")
    parser.add_argument("--source", required=True, type=Path, help="영상 파일 경로")
    parser.add_argument("--model", default="models/yolo11n.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml / botsort.yaml")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--classes", type=int, nargs="*", default=None, help="추적할 클래스 번호")
    parser.add_argument("--device", default=None)
    parser.add_argument("--show", action="store_true", help="처리 중 화면 표시 (느려짐)")
    args = parser.parse_args()

    device = pick_device(args.device)
    model = YOLO(args.model)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_video = OUTPUT_DIR / f"{args.source.stem}_tracked.mp4"
    out_csv = OUTPUT_DIR / f"{args.source.stem}_tracks.csv"

    stats: dict[int, TrackStats] = {}
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))
    rows: list[list] = []

    with VideoSource(str(args.source), mirror=False) as src:
        fps = src.fps
        total_frames = src.frame_count or 0
        # 결과 영상은 원본과 같은 FPS·해상도로 저장해야 재생 속도가 맞다
        writer = cv2.VideoWriter(
            str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (src.width, src.height)
        )
        print(
            f"[입력] {args.source} ({src.width}x{src.height}, {fps:.1f}fps, {total_frames}프레임)"
        )
        print(f"[설정] 모델={args.model}, 추적기={args.tracker}, 장치={device}")

        start = time.perf_counter()
        processed = 0
        for frame in src:
            # persist=True: 이전 프레임의 추적 상태를 유지해야 ID가 이어진다
            result = model.track(
                frame.image,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                classes=args.classes,
                device=device,
                verbose=False,
            )[0]
            image = frame.image.copy()

            boxes = result.boxes
            if boxes.id is not None:
                for tid, cls, conf, xyxy in zip(
                    boxes.id.int().cpu().tolist(),
                    boxes.cls.int().cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.xyxy.cpu().numpy(),
                    strict=True,
                ):
                    name = result.names[cls]
                    st = stats.setdefault(tid, TrackStats(name, frame.index, frame.index))
                    st.last_frame = frame.index
                    st.frames_seen += 1
                    st.confs.append(conf)

                    x1, y1, x2, y2 = (int(v) for v in xyxy)
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    trails[tid].append(center)
                    rows.append(
                        [frame.index, frame.timestamp_ms, tid, name, f"{conf:.3f}", x1, y1, x2, y2]
                    )

                    color = id_color(tid)
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        image,
                        f"#{tid} {name}",
                        (x1, max(20, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                    )
                    # 최근 이동 경로
                    pts = np.array(trails[tid], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(image, [pts], False, color, 2)

            cv2.putText(
                image,
                f"frame {frame.index}  ids so far: {len(stats)}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            writer.write(image)
            processed += 1

            if args.show:
                cv2.imshow("tracking (q: stop)", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if total_frames and processed % 30 == 0:
                print(f"\r  진행: {processed}/{total_frames}", end="", flush=True)

        elapsed = time.perf_counter() - start
        writer.release()
    cv2.destroyAllWindows()

    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "timestamp_ms", "track_id", "class", "conf", "x1", "y1", "x2", "y2"])
        w.writerows(rows)

    video_seconds = processed / fps
    rtf = video_seconds / elapsed if elapsed else 0
    print("\n\n[처리 속도]")
    print(f"  영상 길이 {video_seconds:.1f}초 / 처리 시간 {elapsed:.1f}초")
    print(f"  실시간 배율 {rtf:.2f}배 → {'실시간 처리 가능' if rtf >= 1 else '실시간보다 느림'}")
    print(f"  평균 {processed / elapsed:.1f} FPS")

    print(f"\n[추적 결과] 등장한 ID 수: {len(stats)}개")
    print(
        f"  {'ID':>4}  {'클래스':<10}{'첫 프레임':>9}{'마지막':>8}"
        f"{'등장 프레임':>11}{'평균 신뢰도':>11}"
    )
    for tid, st in sorted(stats.items()):
        avg = sum(st.confs) / len(st.confs)
        print(
            f"  {tid:>4}  {st.name:<10}{st.first_frame:>9}{st.last_frame:>8}"
            f"{st.frames_seen:>11}{avg:>11.2f}"
        )

    counts: dict[str, int] = defaultdict(int)
    for st in stats.values():
        counts[st.name] += 1
    print(f"\n  클래스별 고유 개체 수: {dict(counts)}")
    short = [tid for tid, st in stats.items() if st.frames_seen < fps * 0.5]
    if short:
        print(f"  0.5초 미만으로 짧게 나타난 ID: {short} → ID 스위치나 오탐일 가능성")

    print(f"\n[저장] 결과 영상: {out_video}")
    print(f"[저장] 추적 기록: {out_csv}")


if __name__ == "__main__":
    main()
