# 8단계: 손 제스처로 조작하는 스쿼트 카운터

이론: [doc/08_squat_counter.md](../doc/08_squat_counter.md)

## 사전 준비

`models/pose_landmarker_lite.task`, `models/gesture_recognizer.task`가 필요합니다 (루트 README의 모델 다운로드 참고).

## 실행

웹캠으로 운동:

```bash
uv run python 08_squat_counter/main.py
```

녹화한 영상 분석 (바로 카운트 시작 + 결과 영상 저장):

```bash
uv run python 08_squat_counter/main.py --source data/videos/squat.mp4 --autostart --save-video
```

## 조작

| 제스처 | 키 | 명령 |
|---|---|---|
| 손바닥 | `s` | 시작 / 다시 시작 |
| 주먹 | `p` | 일시정지 |
| 엄지 위 | `w` | 세트 저장 (횟수 초기화, 다음 세트로) |
| — | `q` | 종료 (남은 횟수는 마지막 세트로 자동 저장) |

제스처는 6프레임 연속으로 같아야 확정되고, 같은 명령은 1.5초 안에 다시 받지 않습니다 (`config.yaml`에서 변경).

## 촬영 가이드

- 카메라를 **옆에서** 비추세요. 정면에서는 무릎 각도가 2D 화면에 눌려서 부정확합니다.
- **머리부터 발끝까지** 화면에 들어와야 합니다. 발목이 잘리면 "전신이 보이게" 안내가 나옵니다.
- 밝은 조명, 몸에 붙는 옷이 유리합니다.

## 화면 구성

- **노란 다리**: 각도 측정에 쓰는 쪽 다리 (가시성이 높은 쪽 자동 선택), 앉으면 빨간색
- **왼쪽 위**: 세트·횟수, 운동 상태, 무릎·상체 각도, UP/DOWN, 손 제스처와 명령
- **왼쪽 아래**: 자세 피드백 ("더 앉으세요", "상체를 세우세요", "좋아요!")
- **아래 그래프**: 무릎 각도 시계열과 기준선(100°, 160°)

## 결과물

| 파일 | 내용 |
|---|---|
| `data/records.csv` | 세트별 날짜, 횟수, 운동 시간, 1회 평균 시간, 최저 무릎 각도, 최대 상체 기울기 |
| `data/outputs/08_squat_counter/knee_angle_*.png` | 무릎 각도 그래프 (스쿼트 1회 = 골짜기 1개, 주황 선 = 카운트 시점) |
| `data/outputs/08_squat_counter/squat_*.mp4` | `--save-video` 사용 시 화면 녹화 |

## 설정 (`config.yaml`)

| 값 | 기본 | 의미 |
|---|---|---|
| `squat.down_angle` | 100 | 이 각도 이하면 '앉음' |
| `squat.up_angle` | 160 | 앉은 뒤 이 각도 이상이면 '1회' |
| `squat.shallow_angle` | 135 | 여기까지만 내려갔다 올라오면 "더 앉으세요" |
| `squat.max_torso_lean` | 50 | 상체 기울기 한계 |
| `squat.smoothing` | 0.5 | 각도 스무딩 정도 |
| `gesture.mapping` | 손바닥/주먹/엄지 위 | 제스처 → 명령 |
| `pose.model` | lite | `pose_landmarker_full.task`, `heavy`로 바꾸면 더 정확 (파일 따로 다운로드) |

이론 문서의 예시는 90°지만, 2D 화면에서는 깊게 앉아도 90° 아래로 잘 안 내려가서 기본값을 100°로 두었습니다. 본인 동작에 맞게 조정하세요.

## 파일 구성 (눈과 머리의 분리)

| 계층 | 파일 | 역할 |
|---|---|---|
| 비전 | `pose_detector.py` | MediaPipe Pose → `PoseResult` (픽셀 좌표, 가시성) |
| 비전 | `gesture_detector.py` | MediaPipe Gesture → `GestureResult` |
| 로직 | `angle.py` | 관절 각도, 상체 기울기, 측정 다리 선택 |
| 로직 | `squat_counter.py` | 상태 머신, 히스테리시스, 스무딩, 피드백 |
| 로직 | `controller.py` | 시작·일시정지·세트 저장, 실제 운동 시간 |
| 출력 | `renderer.py` | 화면 그리기 |
| 출력 | `recorder.py` | CSV 기록, 각도 그래프 |
| 설정 | `settings.py`, `config.yaml` | 조정 가능한 값 |
| 테스트 | `tests/test_squat_logic.py` | 카메라 없이 각도 값만으로 로직 검증 |

자세 추정을 YOLO Pose로 바꾸려면 `pose_detector.py`에 같은 `detect(image, timestamp_ms) -> PoseResult | None` 형태의 클래스를 만들어 `main.py`에서 교체하면 됩니다. 로직 계층은 그대로 둡니다.

## 확인 포인트

- 옆모습과 정면에서 횟수 정확도가 어떻게 다른가?
- `config.yaml`에서 `up_angle`을 `down_angle`에 가깝게(예: 110) 줄이면 중복 카운트가 생기는가? (히스테리시스의 효과)
- `smoothing`을 0으로 하면 그래프가 얼마나 들쭉날쭉한가?
- 무릎 각도 그래프에서 스쿼트 한 번이 어떤 모양인가?
- 제스처를 잘못 인식해 의도치 않게 멈추는 경우가 있는가?

## 개발 중 검증

- 로직 테스트 14개 통과 (1회 카운트, 히스테리시스, 얕은 스쿼트, 상체 기울기, 가시성, 스무딩, 일시정지 시간 제외, 세트 저장)
- 사람이 서 있는 테스트 영상으로 전체 흐름(자세 추정 → 판정 → 화면 → 영상·그래프 저장)이 끝까지 동작하는 것을 확인
- 실제 스쿼트 영상과 웹캠 제스처 조작은 직접 확인이 필요합니다.
