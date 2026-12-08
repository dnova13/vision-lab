# 2단계: 이미지 객체 탐지

이론: [doc/02_image_detect.md](../doc/02_image_detect.md)

## 실행

기본 샘플 이미지(버스 사진)로 탐지:

```bash
uv run python 02_image_detect/main.py
```

내 사진으로 탐지하고 창으로 보기:

```bash
uv run python 02_image_detect/main.py --source my_photo.jpg --show
```

1단계에서 뽑은 프레임으로 탐지:

```bash
uv run python 02_image_detect/main.py --source data/frames/webcam_record/frame_00000.jpg --show
```

결과 이미지는 `data/outputs/02_image_detect/`에 저장됩니다.

## 옵션

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--source` | 이미지 경로 | Ultralytics 샘플 `bus.jpg` |
| `--model` | `models/yolo11n.pt` ~ `models/yolo11x.pt` (없으면 자동 다운로드) | `models/yolo11n.pt` |
| `--conf` | 신뢰도 임계값 | 0.25 |
| `--imgsz` | 모델 입력 크기 | 640 |
| `--device` | `cuda` / `mps` / `cpu` | 자동 |
| `--show` | 창으로 보기 | 끔 |

## 확인 포인트

- 출력되는 `xyxy`(픽셀)와 `xywhn`(정규화) 좌표가 어떻게 다른가?
- `--conf 0.1`과 `--conf 0.7`의 탐지 개수 차이는?
- `--model models/yolo11s.pt`로 바꾸면 신뢰도와 추론 시간이 어떻게 달라지는가?
- COCO 80개 클래스에 없는 물체는 어떻게 되는가?
