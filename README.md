# Vision Lab

영상 비전(Video Vision)의 핵심 개념을 **1~8단계 코드 실습**으로 하나씩 익히는 학습 프로젝트입니다.
마지막 8단계에서는 앞에서 배운 기술을 묶어 **손 제스처로 조작하는 스쿼트 카운터**를 만듭니다.

- 각 단계의 이론은 [`doc/`](doc/) 폴더에 정리되어 있습니다.
- 작업 세션 기록은 [`log/`](log/) 폴더에 남깁니다.

---

## 학습 단계

| 단계 | 폴더 | 실습 내용 | 배우는 개념 | 주요 도구 | 이론 문서 |
|---|---|---|---|---|---|
| 1 | `01_frame_split` | 영상을 프레임 이미지로 쪼개기 | 영상 = 프레임 시퀀스 (T축) | OpenCV | [doc/01](doc/01_frame_split.md) |
| 2 | `02_image_detect` | 사진 한 장에서 물체 탐지 | 이미지 비전, 객체 탐지 | YOLO | [doc/02](doc/02_image_detect.md) |
| 3 | `03_realtime_detect` | 웹캠 실시간 탐지 + FPS | 스트리밍 실시간 추론 | YOLO, OpenCV | [doc/03](doc/03_realtime_detect.md) |
| 3-1 | `03-1_video_detect` | 영상 파일 탐지 + 추적 ID + 결과 저장 | 오프라인 추론, 객체 추적 | YOLO, ByteTrack | [doc/03-1](doc/03-1_video_detect.md) |
| 4 | `04_vlm_describe` | 몇 초마다 장면을 문장으로 설명 | 비전 언어 모델, 감지와 해석의 차이 | Ollama, `qwen3-vl:8b` | [doc/04](doc/04_vlm_describe.md) |
| 5 | `05_lip_observe` | 입술 랜드마크 표시 + 입 벌림 그래프 | 얼굴 랜드마크, 립리딩의 한계 | MediaPipe Face Landmarker | [doc/05](doc/05_lip_observe.md) |
| 6 | `06_word_classify` | 입모양으로 단어 3개 분류 | 데이터 수집 → 학습 → 예측 | MediaPipe, PyTorch | [doc/06](doc/06_word_classify.md) |
| 7 | `07_hand_gesture` | 손 제스처 인식 + 손가락 거리 측정 | 손 추적, 제스처 인식 | MediaPipe Gesture Recognizer | [doc/07](doc/07_hand_gesture.md) |
| 8 | `08_squat_counter` | **제스처 조작 스쿼트 카운터** | 자세 추정 + 상태 판정 | MediaPipe Pose, Gesture | [doc/08](doc/08_squat_counter.md) |

전체 개념 지도는 [doc/00_overview.md](doc/00_overview.md)를 참고하세요.

---

## 기술 스택

| 구분 | 도구 | 사용 단계 |
|---|---|---|
| 언어 | Python 3.11 ~ 3.12 | 전체 |
| 영상 입출력·그리기 | OpenCV | 전체 |
| 수치 계산 | NumPy | 전체 |
| 한글 출력 | Pillow | 5~8 |
| 그래프 | Matplotlib | 5, 6, 8 |
| 객체 탐지·추적 | Ultralytics YOLO (PyTorch 기반) | 2, 3, 3-1 |
| 얼굴·손·자세 추정 | MediaPipe Tasks API | 5~8 |
| 비전 언어 모델 | Ollama + `qwen3-vl:8b` | 4 |
| 딥러닝 학습 | PyTorch | 6 |
| 설정 | YAML | 8 |
| 패키지 관리 | uv | 전체 |
| 린트·포맷 | Ruff | 전체 |
| 테스트 | pytest | 6, 8 |

---

## 프로젝트 구조

```
vision-lab/
├── README.md
├── CLAUDE.md
├── pyproject.toml
├── doc/                     # 단계별 이론 문서
├── log/                     # 세션 대화 기록
├── common/                  # 공통 코드 (입력 소스, FPS, 한글 출력)
├── models/                  # 모델 파일 (git 제외)
├── data/                    # 테스트 영상, 수집 데이터, 결과물 (git 제외)
├── 01_frame_split/
├── 02_image_detect/
├── 03_realtime_detect/
├── 03-1_video_detect/
├── 04_vlm_describe/
├── 05_lip_observe/
├── 06_word_classify/
├── 07_hand_gesture/
└── 08_squat_counter/
```

---

## 시작하기

### 1. 의존성 설치

```bash
uv sync
```

### 2. MediaPipe 모델 다운로드

```bash
mkdir -p models
```

```bash
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

```bash
curl -L -o models/gesture_recognizer.task https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task
```

```bash
curl -L -o models/pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

YOLO 가중치(`models/yolo11n.pt` 등)는 처음 실행할 때 자동으로 내려받습니다.

### 3. Ollama 준비 (4단계)

```bash
ollama pull qwen3-vl:8b
```

### 4. 단계별 실행

```bash
uv run python 01_frame_split/main.py --record 3
```

```bash
uv run python 08_squat_counter/main.py
```

각 단계 폴더의 `README.md`에 실행 옵션과 확인 포인트가 있습니다.

### 5. 테스트

```bash
uv run pytest
```

카메라 없이 순수 로직(입술 계산, 6단계 전처리·학습, 손 규칙, 디바운서, 스쿼트 판정)을 검증합니다.

---

## 단계별 확인 포인트

| 단계 | 직접 확인할 것 |
|---|---|
| 1 | 3초 영상(30fps)에서 이미지가 약 90장 나오는가 |
| 2 | 사람·컵·의자에 박스와 이름표가 붙는가 |
| 3 | FPS가 몇인가, 손을 빠르게 흔들면 박스가 늦게 따라오는가 |
| 3-1 | 영상 길이 대비 처리 시간은 얼마인가, 가려졌다 나타난 사람의 ID가 바뀌는가 |
| 4 | 응답까지 몇 초 걸리는가, YOLO 결과와 무엇이 다른가 |
| 5 | "아/이/우"는 그래프가 다르고 "바/마/파"는 비슷한가 |
| 6 | 학습 데이터와 다른 조명·각도에서도 맞히는가 |
| 7 | 제스처 이름이 맞게 나오는가, 엄지-검지 거리가 손 크기에 따라 어떻게 변하는가 |
| 8 | 옆모습과 정면에서 횟수 정확도가 어떻게 다른가 |

---

## 확장 로드맵

- **YOLO Pose 교체**: 8단계 자세 추정을 YOLO Pose로 바꿔 여러 사람 동시 분석
- **운동 분류 모델 학습**: 관절 좌표 시퀀스로 스쿼트/런지/푸시업을 구분하는 PyTorch 모델
- **음성 안내**: "10회 완료" 같은 음성 피드백
- **운동 요약**: Ollama로 운동 기록 요약 문장 생성
