# 3-1단계: 영상 파일 추론과 객체 추적

이론: [doc/03-1_video_detect.md](../doc/03-1_video_detect.md)

## 실행

영상 파일 전체를 탐지·추적하고 결과 영상 저장:

```bash
uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4
```

사람(클래스 0)만 추적:

```bash
uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 --classes 0
```

추적기 비교 (BoT-SORT):

```bash
uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 --tracker botsort.yaml
```

처리하면서 화면으로 보기:

```bash
uv run python 03-1_video_detect/main.py --source data/videos/sample.mp4 --show
```

1단계에서 녹화한 웹캠 영상을 넣어도 됩니다 (`data/videos/webcam_record.mp4`).

## 결과물

`data/outputs/03-1_video_detect/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `<이름>_tracked.mp4` | ID 번호, 박스, 최근 이동 경로가 그려진 영상 |
| `<이름>_tracks.csv` | 프레임별 ID·클래스·신뢰도·좌표 기록 |

터미널에는 **실시간 배율**(영상 길이 ÷ 처리 시간)과 **ID별 등장 기록**이 출력됩니다.

## 확인 포인트

- 실시간 배율이 1보다 큰가? (크면 실시간으로도 처리 가능한 속도)
- 같은 사람에게 ID가 끝까지 유지되는가?
- 사람이 가려졌다 다시 나타나면 ID가 바뀌는가?
- "짧게 나타난 ID" 목록은 오탐인가, ID 스위치인가? 결과 영상으로 확인해 보세요.
- `--tracker botsort.yaml`로 바꾸면 ID 수가 줄어드는가?
- `--model models/yolo11m.pt`처럼 큰 모델을 쓰면 오탐이 줄어드는가? 속도는?

## 개발 중 측정 예 (Apple Silicon MPS, 6초 테스트 영상, yolo11n + ByteTrack)

- 평균 약 35 FPS, 실시간 배율 1배 이상
- ID 12개 중 7개가 0.5초 미만으로 짧게 나타남 → 대부분 소화전·스케이트보드 같은 오탐
- `--conf`를 올리거나 `--classes 0`으로 사람만 추적하면 줄어듭니다.
