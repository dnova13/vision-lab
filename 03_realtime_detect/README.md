# 3단계: 스트리밍 실시간 추론

이론: [doc/03_realtime_detect.md](../doc/03_realtime_detect.md)

## 실행

웹캠 실시간 탐지:

```bash
uv run python 03_realtime_detect/main.py
```

최신 프레임만 처리하는 스레드 모드 (버려진 프레임 수 표시):

```bash
uv run python 03_realtime_detect/main.py --threaded
```

3프레임마다 한 번만 추론 (프레임 스킵):

```bash
uv run python 03_realtime_detect/main.py --skip 3
```

CPU로 강제해서 느린 환경 체험:

```bash
uv run python 03_realtime_detect/main.py --threaded --device cpu
```

영상 파일을 실시간 카메라처럼 재생하며 탐지 (`--threaded`일 때 원래 FPS 속도로 읽음):

```bash
uv run python 03_realtime_detect/main.py --source data/videos/sample.mp4 --threaded
```

`q`를 누르면 종료되고, 터미널에 평균 FPS와 추론 시간 요약이 출력됩니다.

## 옵션

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--source` | `webcam` / 장치 번호 / 영상 파일 | `webcam` |
| `--model` | YOLO 모델 | `models/yolo11n.pt` |
| `--imgsz` | 입력 크기 (320, 480, 640 …) | 640 |
| `--device` | `cuda` / `mps` / `cpu` | 자동 |
| `--skip` | N프레임마다 추론 | 1 |
| `--threaded` | 최신 프레임만 처리 | 끔 |
| `--no-show` | 창 없이 실행 (측정용) | 끔 |
| `--max-frames` | N프레임 처리 후 종료 | 무제한 |

## 확인 포인트

- 화면 FPS와 추론 시간(ms)은? 30fps 예산(33ms) 안에 들어오는가?
- 손을 빠르게 흔들면 박스가 늦게 따라오는가?
- `--imgsz 320`, `--model models/yolo11s.pt`로 바꾸면 FPS가 어떻게 변하는가?
- `--device cpu --threaded`에서 버려진 프레임이 얼마나 생기는가?
- `--skip 3`에서 FPS는 오르지만 박스가 어떻게 '뚝뚝' 끊기는가?

## 개발 중 측정 예 (Apple Silicon, 640×480 테스트 영상, yolo11n)

| 모드 | 평균 FPS | 추론 시간 | 버려진 프레임 |
|---|---|---|---|
| MPS, 순차 처리 | 약 48 | 약 5ms | — |
| CPU, `--threaded` | 약 21 | 약 19ms | 180장 중 54장 |

CPU는 30fps 소스를 따라가지 못해서 약 1/3의 프레임을 버리고 항상 최신 장면만 분석했습니다.
