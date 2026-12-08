"""2단계: 사진 한 장에서 물체 탐지 (YOLO).

박스 좌표(xyxy), 클래스, 신뢰도가 실제로 어떤 값인지 출력하고
YOLO의 그리기 기능 대신 직접 박스를 그려서 구조를 이해한다.

실행 예:
    # 기본 샘플 이미지(버스 사진)로 탐지
    uv run python 02_image_detect/main.py

    # 내 사진으로 탐지 + 창으로 보기
    uv run python 02_image_detect/main.py --source my_photo.jpg --show

    # 신뢰도 임계값 비교
    uv run python 02_image_detect/main.py --conf 0.1
    uv run python 02_image_detect/main.py --conf 0.7
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils import ASSETS

from common.device import pick_device

OUTPUT_DIR = Path("data/outputs/02_image_detect")


def color_for(class_id: int) -> tuple[int, int, int]:
    """클래스마다 고정된 색을 만든다 (같은 클래스는 항상 같은 색)."""
    rng = np.random.default_rng(class_id)
    b, g, r = rng.integers(60, 255, size=3)
    return int(b), int(g), int(r)


def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """박스와 이름표를 직접 그린다."""
    out = image.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["xyxy"])
        color = color_for(det["class_id"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{det['name']} {det['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO로 이미지 한 장의 물체를 탐지합니다.")
    parser.add_argument("--source", type=Path, default=Path(ASSETS) / "bus.jpg", help="이미지 경로")
    parser.add_argument("--model", default="models/yolo11n.pt", help="모델 (yolo11n/s/m/l/x.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="신뢰도 임계값 (0~1)")
    parser.add_argument("--imgsz", type=int, default=640, help="모델 입력 크기")
    parser.add_argument("--device", default=None, help="cuda / mps / cpu (기본: 자동)")
    parser.add_argument("--show", action="store_true", help="결과를 창으로 표시")
    args = parser.parse_args()

    image = cv2.imread(str(args.source))
    if image is None:
        raise SystemExit(f"이미지를 읽을 수 없습니다: {args.source}")

    device = pick_device(args.device)
    model = YOLO(args.model)  # 처음 실행 시 가중치를 자동으로 내려받음

    # 첫 추론은 모델 로딩·초기화 때문에 느리므로 한 번 미리 돌린다 (워밍업)
    model.predict(image, imgsz=args.imgsz, device=device, verbose=False)

    start = time.perf_counter()
    result = model.predict(image, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    # YOLO 결과를 이해하기 쉬운 dict 목록으로 바꾼다
    boxes = result.boxes
    detections = [
        {
            "class_id": int(cls),
            "name": result.names[int(cls)],
            "conf": float(conf),
            "xyxy": xyxy.tolist(),  # 왼쪽 위 (x1, y1), 오른쪽 아래 (x2, y2) 픽셀 좌표
            "xywhn": xywhn.tolist(),  # 중심 (x, y), 너비, 높이를 0~1로 정규화한 값
        }
        for cls, conf, xyxy, xywhn in zip(
            boxes.cls.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.xyxy.cpu().numpy(),
            boxes.xywhn.cpu().numpy(),
            strict=True,
        )
    ]

    h, w = image.shape[:2]
    print(f"\n[입력] {args.source} ({w}x{h}), 모델 {args.model}, 장치 {device}")
    print(f"[추론 시간] {elapsed_ms:.1f}ms (전처리·후처리 포함)")
    print(f"[탐지 결과] {len(detections)}개 (신뢰도 ≥ {args.conf})\n")
    print(f"  {'클래스':<12}{'신뢰도':>8}   {'xyxy (픽셀)':<30}{'xywhn (정규화)'}")
    for det in sorted(detections, key=lambda d: -d["conf"]):
        xyxy = ", ".join(f"{v:.0f}" for v in det["xyxy"])
        xywhn = ", ".join(f"{v:.2f}" for v in det["xywhn"])
        print(f"  {det['name']:<12}{det['conf']:>8.2f}   [{xyxy:<26}]  [{xywhn}]")

    counts: dict[str, int] = {}
    for det in detections:
        counts[det["name"]] = counts.get(det["name"], 0) + 1
    print(f"\n[클래스별 개수] {counts}")
    print(f"[모델이 아는 클래스 수] {len(result.names)}개 (COCO 데이터셋)")

    annotated = draw_detections(image, detections)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{args.source.stem}_conf{args.conf}.jpg"
    cv2.imwrite(str(out_path), annotated)
    print(f"[저장] {out_path}")

    if args.show:
        cv2.imshow("detections (아무 키나 누르면 종료)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
