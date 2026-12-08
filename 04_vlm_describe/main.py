"""4단계: 비전 언어 모델(VLM)로 장면을 문장으로 해석.

YOLO는 박스와 이름만 주지만, VLM은 "무슨 상황인지"를 문장으로 설명한다.
대신 수백 ms~수 초가 걸리므로 매 프레임이 아니라 몇 초마다(또는 이벤트 발생 시) 호출한다.
VLM 호출은 백그라운드 스레드에서 처리해서 영상 화면이 멈추지 않게 한다.

사전 준비:
    ollama serve            # Ollama 서버 실행 (앱으로 설치했다면 자동 실행)
    ollama pull qwen3-vl:8b

실행 예:
    # 이미지 한 장 설명 + 응답 시간 측정
    uv run python 04_vlm_describe/main.py --image data/frames/webcam_record/frame_00000.jpg

    # 웹캠, 3초마다 장면 설명
    uv run python 04_vlm_describe/main.py --interval 3

    # 하이브리드: YOLO가 매 프레임 사람 수를 세다가, 바뀌는 순간 VLM 호출
    uv run python 04_vlm_describe/main.py --hybrid

키 조작: q 종료, 스페이스 즉시 설명 요청
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common.text import draw_texts
from common.video_source import VideoSource

DEFAULT_MODEL = "qwen3-vl:8b"
PROMPT = (
    "이 카메라 장면을 보고 한국어로 답해. 보이는 것만 말하고 추측하지 마. "
    "summary에는 한 문장 설명, people에는 보이는 사람 수, "
    "danger에는 넘어짐·싸움·화재 같은 위험 상황이면 true를 넣어."
)
# 답변 형식을 JSON 스키마로 강제하면 프로그램에서 다루기 쉽다 (구조화된 출력)
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "people": {"type": "integer"},
        "danger": {"type": "boolean"},
    },
    "required": ["summary", "people", "danger"],
}


@dataclass
class VlmAnswer:
    summary: str
    people: int | None
    danger: bool
    latency_s: float
    raw: str


def encode_frame(image: np.ndarray, max_side: int) -> bytes:
    """긴 변을 max_side로 줄여 JPEG 바이트로 만든다. 작을수록 이미지 토큰이 줄어 빨라진다."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return buf.tobytes()


def ask_vlm(client, model: str, image_bytes: bytes) -> VlmAnswer:
    start = time.perf_counter()
    request = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT, "images": [image_bytes]}],
        "format": RESPONSE_SCHEMA,
        "options": {"temperature": 0, "num_predict": 120},
    }
    try:
        # 생각 과정(thinking) 생성을 꺼서 지연 시간을 줄인다
        res = client.chat(**request, think=False)
    except Exception as e:
        # thinking 옵션을 지원하지 않는 모델이면 옵션 없이 다시 요청
        if "think" not in str(e).lower():
            raise
        res = client.chat(**request)
    latency = time.perf_counter() - start
    raw = res.message.content or ""
    try:
        data = json.loads(raw)
        return VlmAnswer(
            summary=str(data.get("summary", "")),
            people=data.get("people"),
            danger=bool(data.get("danger", False)),
            latency_s=latency,
            raw=raw,
        )
    except json.JSONDecodeError:
        return VlmAnswer(summary=raw.strip(), people=None, danger=False, latency_s=latency, raw=raw)


def make_client(host: str | None):
    import ollama

    client = ollama.Client(host=host) if host else ollama.Client()
    try:
        client.list()
    except Exception as e:  # 연결 실패를 친절하게 안내
        raise SystemExit(
            f"Ollama 서버에 연결할 수 없습니다: {e}\n"
            "  1) Ollama 설치: https://ollama.com 또는 `brew install ollama`\n"
            "  2) 서버 실행: `ollama serve` (앱 설치 시 자동)\n"
            f"  3) 모델 받기: `ollama pull {DEFAULT_MODEL}`"
        ) from e
    return client


def wrap(text: str, width: int) -> list[str]:
    """한글은 공백이 적어서 글자 수 기준으로 줄을 나눈다."""
    return [text[i : i + width] for i in range(0, len(text), width)] or [""]


class VlmWorker:
    """VLM 호출을 백그라운드에서 한 번에 하나씩 처리한다."""

    def __init__(self, client, model: str, max_side: int) -> None:
        self.client, self.model, self.max_side = client, model, max_side
        self.busy = False
        self.latest: VlmAnswer | None = None
        self.error: str | None = None
        self.history: list[VlmAnswer] = []

    def submit(self, image: np.ndarray) -> bool:
        if self.busy:
            return False  # 이전 요청이 끝나지 않았으면 건너뛴다
        self.busy = True
        data = encode_frame(image, self.max_side)
        threading.Thread(target=self._run, args=(data,), daemon=True).start()
        return True

    def _run(self, data: bytes) -> None:
        try:
            ans = ask_vlm(self.client, self.model, data)
            self.latest = ans
            self.history.append(ans)
            self.error = None
            flag = " ⚠️위험" if ans.danger else ""
            print(f"[VLM {ans.latency_s:.1f}s] {ans.summary} (사람 {ans.people}명){flag}")
        except Exception as e:
            self.error = str(e)
            print(f"[VLM 오류] {e}")
        finally:
            self.busy = False


def run_image(args) -> None:
    client = make_client(args.host)
    image = cv2.imread(str(args.image))
    if image is None:
        raise SystemExit(f"이미지를 읽을 수 없습니다: {args.image}")
    data = encode_frame(image, args.max_side)
    print(f"[입력] {args.image}, 전송 크기 {len(data) / 1024:.0f}KB, 모델 {args.model}")
    # 첫 호출은 모델을 메모리에 올리느라 느리므로 두 번 측정한다
    for i in range(2):
        ans = ask_vlm(client, args.model, data)
        tag = "첫 호출 (모델 로딩 포함)" if i == 0 else "두 번째 호출"
        print(f"\n[{tag}] {ans.latency_s:.2f}초")
        print(f"  설명: {ans.summary}")
        print(f"  사람 수: {ans.people}, 위험: {ans.danger}")
        print(f"  원본 응답: {ans.raw}")


def run_stream(args) -> None:
    client = make_client(args.host)
    worker = VlmWorker(client, args.model, args.max_side)

    yolo = None
    if args.hybrid:
        from ultralytics import YOLO

        from common.device import pick_device

        yolo = YOLO(args.yolo_model)
        device = pick_device(None)

    last_call = 0.0
    last_people = -1
    with VideoSource(args.source) as src:
        for frame in src:
            image = frame.image
            now = time.monotonic()
            trigger = False

            if yolo is not None:
                # 빠른 모델(YOLO)이 매 프레임 감시: 사람 수가 바뀌면 VLM에게 해석 요청
                res = yolo.predict(image, classes=[0], conf=0.4, device=device, verbose=False)[0]
                people = len(res.boxes)
                image = res.plot(img=image.copy())
                if people != last_people:
                    trigger = True
                    last_people = people
            elif now - last_call >= args.interval:
                trigger = True

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                trigger = True
            if trigger and worker.submit(frame.image):
                last_call = now

            lines: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []
            status = "해석 중..." if worker.busy else "대기"
            lines.append((f"VLM: {args.model} | {status}", (10, 10), (0, 255, 255)))
            if worker.latest:
                ans = worker.latest
                color = (0, 0, 255) if ans.danger else (255, 255, 255)
                y = 45
                for line in wrap(ans.summary, 28):
                    lines.append((line, (10, y), color))
                    y += 32
                lines.append(
                    (f"응답 {ans.latency_s:.1f}초 | 사람 {ans.people}명", (10, y), (0, 255, 0))
                )
            if worker.error:
                lines.append((f"오류: {worker.error[:40]}", (10, image.shape[0] - 40), (0, 0, 255)))
            image = draw_texts(image, lines, size=24)

            cv2.imshow("VLM describe (q: quit, space: ask now)", image)
            if key == ord("q"):
                break
    cv2.destroyAllWindows()

    if worker.history:
        lat = [a.latency_s for a in worker.history]
        print(
            f"\n[요약] VLM 호출 {len(lat)}회, "
            f"평균 {sum(lat) / len(lat):.2f}초, 최대 {max(lat):.2f}초"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ollama VLM으로 장면 설명")
    parser.add_argument("--image", type=Path, help="이미지 한 장 모드")
    parser.add_argument("--source", default="webcam", help="스트림 모드 입력 (webcam / 영상 파일)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=None, help="Ollama 주소 (기본 http://localhost:11434)")
    parser.add_argument("--interval", type=float, default=3.0, help="몇 초마다 설명할지")
    parser.add_argument("--max-side", type=int, default=640, help="전송 이미지 긴 변 크기")
    parser.add_argument("--hybrid", action="store_true", help="YOLO 감시 + 이벤트 시 VLM 호출")
    parser.add_argument("--yolo-model", default="models/yolo11n.pt")
    args = parser.parse_args()

    if args.image:
        run_image(args)
    else:
        run_stream(args)


if __name__ == "__main__":
    main()
