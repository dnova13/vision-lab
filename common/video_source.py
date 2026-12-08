"""웹캠과 영상 파일을 같은 방식으로 다루는 입력 소스.

실시간(웹캠)과 오프라인(파일)의 차이를 숨겨서, 각 단계 코드가
`for frame in source:` 한 가지 방식으로 프레임을 받을 수 있게 한다.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    """프레임 한 장과 그 부가 정보."""

    image: np.ndarray  # (H, W, 3) BGR, uint8
    index: int  # 0부터 시작하는 프레임 번호
    timestamp_ms: int  # 단조 증가하는 시간 (MediaPipe VIDEO 모드에 필요)


def parse_source(source: str) -> str | int:
    """'webcam' 또는 숫자 문자열은 웹캠 장치 번호로, 나머지는 파일 경로로 해석한다."""
    if source == "webcam":
        return 0
    if source.isdigit():
        return int(source)
    return source


class VideoSource:
    """웹캠 또는 영상 파일에서 프레임을 순서대로 읽는다.

    사용 예:
        with VideoSource("webcam") as src:
            for frame in src:
                ...
    """

    def __init__(self, source: str | int, mirror: bool | None = None) -> None:
        self.source = parse_source(source) if isinstance(source, str) else source
        self.is_webcam = isinstance(self.source, int)
        # 웹캠은 거울처럼 보이도록 기본적으로 좌우 반전한다
        self.mirror = self.is_webcam if mirror is None else mirror

        if not self.is_webcam and not Path(self.source).exists():
            raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {self.source}")

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            hint = " (macOS: 터미널 앱의 카메라 권한을 확인하세요)" if self.is_webcam else ""
            raise RuntimeError(f"입력 소스를 열 수 없습니다: {self.source}{hint}")

        self._index = 0
        self._start = time.monotonic()
        self._last_ts = -1

    # ---- 소스 정보 ---------------------------------------------------------
    @property
    def fps(self) -> float:
        """소스의 FPS. 웹캠은 장치가 알려 주는 값이라 실제와 다를 수 있다."""
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and fps > 0 else 30.0

    @property
    def width(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def frame_count(self) -> int | None:
        """전체 프레임 수. 웹캠은 끝이 없으므로 None."""
        if self.is_webcam:
            return None
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return count if count > 0 else None

    # ---- 읽기 --------------------------------------------------------------
    def read(self) -> Frame | None:
        ok, image = self.cap.read()
        if not ok:
            return None
        if self.mirror:
            image = cv2.flip(image, 1)

        if self.is_webcam:
            # 웹캠: 실제 흐른 시간
            ts = int((time.monotonic() - self._start) * 1000)
        else:
            # 파일: 프레임 번호와 FPS로 계산한 영상 속 시간
            ts = int(self._index * 1000 / self.fps)
        # MediaPipe는 타임스탬프가 반드시 증가해야 하므로 같은 값이면 1ms 올린다
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts

        frame = Frame(image=image, index=self._index, timestamp_ms=ts)
        self._index += 1
        return frame

    def __iter__(self) -> Iterator[Frame]:
        while (frame := self.read()) is not None:
            yield frame

    # ---- 정리 --------------------------------------------------------------
    def release(self) -> None:
        self.cap.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
