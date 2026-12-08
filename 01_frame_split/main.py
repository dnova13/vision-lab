"""1단계: 영상을 프레임 이미지로 쪼개기.

영상이 실제로는 '사진 여러 장의 묶음 (T, H, W, C)'이라는 것을 확인한다.

실행 예:
    # 웹캠으로 3초 녹화한 뒤 쪼개기
    uv run python 01_frame_split/main.py --record 3

    # 가지고 있는 영상 파일 쪼개기
    uv run python 01_frame_split/main.py --source data/videos/sample.mp4

    # 5장마다 1장만 저장 (프레임 샘플링)
    uv run python 01_frame_split/main.py --source data/videos/sample.mp4 --every 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from common.video_source import VideoSource

DATA_DIR = Path("data")


def record_webcam(seconds: float, out_path: Path) -> Path:
    """웹캠으로 지정한 시간만큼 녹화해 mp4로 저장한다."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with VideoSource("webcam") as src:
        fps = src.fps
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (src.width, src.height)
        )
        print(f"[녹화] {seconds}초 동안 녹화합니다. (q: 중단)")
        start = time.monotonic()
        for frame in src:
            writer.write(frame.image)
            cv2.imshow("recording", frame.image)
            if cv2.waitKey(1) & 0xFF == ord("q") or time.monotonic() - start >= seconds:
                break
        writer.release()
    cv2.destroyAllWindows()
    print(f"[녹화] 저장 완료: {out_path}")
    return out_path


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f}{unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f}TB"


def split_frames(video_path: Path, out_dir: Path, every: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with VideoSource(str(video_path)) as src:
        print("\n[영상 정보]")
        print(f"  해상도      : {src.width} x {src.height}")
        print(f"  FPS         : {src.fps:.2f}")
        if src.frame_count:
            print(f"  전체 프레임 : {src.frame_count}장 (메타데이터 기준)")
            print(f"  길이        : {src.frame_count / src.fps:.2f}초")

        saved = 0
        total = 0
        saved_bytes = 0
        diffs: list[float] = []
        prev: np.ndarray | None = None
        first_shape: tuple[int, ...] | None = None

        for frame in src:
            img = frame.image
            total += 1
            if first_shape is None:
                first_shape = img.shape

            # 연속된 두 프레임이 얼마나 다른지: 픽셀값 차이의 평균 (0~255)
            if prev is not None:
                diffs.append(float(np.mean(cv2.absdiff(img, prev))))
            prev = img

            # every 장마다 1장만 저장 (프레임 샘플링)
            if frame.index % every == 0:
                path = out_dir / f"frame_{frame.index:05d}.jpg"
                cv2.imwrite(str(path), img)
                saved_bytes += path.stat().st_size
                saved += 1

    if first_shape is None:
        print("프레임을 하나도 읽지 못했습니다.")
        return

    h, w, c = first_shape
    raw_bytes = h * w * c  # 압축하지 않은 프레임 한 장 크기 (uint8 = 1바이트)
    video_bytes = video_path.stat().st_size

    print("\n[결과]")
    print(f"  실제로 읽은 프레임 : {total}장")
    print(f"  저장한 이미지      : {saved}장 ({every}장마다 1장) → {out_dir}")
    print(f"  영상 전체 배열 모양: (T, H, W, C) = ({total}, {h}, {w}, {c})")
    print(f"  프레임 1장 원본 크기 (H×W×C 바이트): {human_size(raw_bytes)}")
    print(f"  전체 원본 크기 (압축 안 했을 때)  : {human_size(raw_bytes * total)}")
    print(f"  영상 파일 크기 (압축됨)            : {human_size(video_bytes)}")
    print(f"  저장한 JPG 합계                    : {human_size(saved_bytes)}")
    if video_bytes:
        print(f"  → 영상 압축률: 원본 대비 약 1/{raw_bytes * total / video_bytes:.0f}")
    if diffs:
        print(
            f"  연속 프레임 평균 차이: {np.mean(diffs):.2f} / 255 "
            f"(최대 {np.max(diffs):.2f}) → 값이 작을수록 이웃 프레임이 거의 같다는 뜻"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="영상을 프레임 이미지로 쪼갭니다.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="쪼갤 영상 파일 경로")
    group.add_argument(
        "--record", type=float, metavar="SECONDS", help="웹캠으로 N초 녹화 후 쪼개기"
    )
    parser.add_argument("--every", type=int, default=1, help="N장마다 1장 저장 (기본 1 = 전부)")
    parser.add_argument("--out", type=Path, default=None, help="이미지 저장 폴더")
    args = parser.parse_args()

    if args.record:
        video_path = record_webcam(args.record, DATA_DIR / "videos" / "webcam_record.mp4")
    else:
        video_path = args.source

    out_dir = args.out or DATA_DIR / "frames" / video_path.stem
    split_frames(video_path, out_dir, max(1, args.every))


if __name__ == "__main__":
    main()
