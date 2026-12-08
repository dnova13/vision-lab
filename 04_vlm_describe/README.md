# 4단계: 비전 언어 모델(VLM)로 장면 해석

이론: [doc/04_vlm_describe.md](../doc/04_vlm_describe.md)

## 사전 준비

Ollama 설치 (앱 설치 또는 Homebrew):

```bash
brew install ollama
```

서버 실행 (Ollama 앱으로 설치했다면 자동 실행되므로 생략):

```bash
ollama serve
```

비전 모델 받기 (약 6GB):

```bash
ollama pull qwen3-vl:8b
```

`ollama show qwen3-vl:8b`의 Capabilities에 `vision`이 있는지 확인하세요.

## 실행

이미지 한 장 설명 + 응답 시간 측정 (첫 호출과 두 번째 호출 비교):

```bash
uv run python 04_vlm_describe/main.py --image data/frames/webcam_record/frame_00000.jpg
```

웹캠, 3초마다 장면 설명:

```bash
uv run python 04_vlm_describe/main.py --interval 3
```

하이브리드: YOLO가 매 프레임 사람 수를 세다가 바뀌는 순간에만 VLM 호출:

```bash
uv run python 04_vlm_describe/main.py --hybrid
```

키 조작: `q` 종료, `스페이스` 즉시 설명 요청

## 옵션

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--image` | 이미지 한 장 모드 | — |
| `--source` | 스트림 모드 입력 | `webcam` |
| `--model` | Ollama 모델 | `qwen3-vl:8b` |
| `--interval` | 설명 주기(초) | 3 |
| `--max-side` | 전송 이미지 긴 변 크기 | 640 |
| `--hybrid` | YOLO 감시 + 이벤트 시 VLM | 끔 |
| `--host` | Ollama 주소 | `http://localhost:11434` |

## 구현 포인트

- **백그라운드 스레드**: VLM 호출이 수 초 걸려도 영상 화면은 멈추지 않습니다. 이전 요청이 끝나기 전에는 새 요청을 보내지 않습니다.
- **구조화된 출력**: JSON 스키마(`summary`, `people`, `danger`)로 답하게 해서 프로그램에서 바로 쓸 수 있습니다.
- **속도 최적화**: 이미지 축소(640px), 짧은 답변(`num_predict`), thinking 끄기

## 확인 포인트

- 첫 호출과 두 번째 호출의 응답 시간 차이는? (모델 로딩)
- `--max-side 320`과 `--max-side 1280`의 속도·설명 품질 차이는?
- VLM이 센 사람 수와 YOLO 박스 수가 같은가? (VLM의 숫자 세기 한계)
- 하이브리드 모드에서 사람이 화면에 들어오고 나갈 때만 설명이 갱신되는가?
- 화면은 계속 부드럽게 움직이는데 설명만 늦게 바뀌는 것을 확인 (빠른 감지 vs 느린 해석)

## 참고

개발 환경에는 Ollama가 설치되어 있지 않아 실제 모델 호출은 검증하지 못했습니다. 가짜 클라이언트로 요청 형식(JSON 스키마, 이미지 바이트, thinking 옵션)과 응답 처리만 확인했습니다.
