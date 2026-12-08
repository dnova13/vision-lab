"""최신 프레임만 유지하는 백그라운드 읽기 스레드.

추론이 느리면 카메라 버퍼에 프레임이 쌓여 '몇 초 전 화면'을 분석하게 된다.
읽기 스레드가 계속 프레임을 받아 가장 최근 것 하나만 보관하고,
추론 쪽은 그 최신 프레임만 가져가면 항상 '지금' 장면을 분석할 수 있다.
대신 처리하지 못한 프레임은 버려진다 (dropped).

영상 파일을 넣으면 원래 FPS 속도에 맞춰 읽어서 '실시간 카메라'처럼 흉내 낸다.
"""

from __future__ import annotations

import threading
import time

from common.video_source import Frame, VideoSource


class LatestFrameReader:
    def __init__(self, source: VideoSource) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._consumed_index = -1
        self._finished = False
        self.read_count = 0  # 소스에서 읽은 프레임 수
        self.consumed_count = 0  # 추론 쪽이 가져간 프레임 수
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> LatestFrameReader:
        self._thread.start()
        return self

    def _run(self) -> None:
        interval = 1.0 / self.source.fps
        next_time = time.monotonic()
        while True:
            frame = self.source.read()
            if frame is None:
                break
            with self._lock:
                self._latest = frame  # 이전 프레임은 덮어써서 버린다
                self.read_count += 1
            if not self.source.is_webcam:
                # 파일은 순식간에 읽히므로 원래 FPS에 맞춰 속도를 늦춘다
                next_time += interval
                time.sleep(max(0.0, next_time - time.monotonic()))
        self._finished = True

    def get(self, timeout: float = 2.0) -> Frame | None:
        """아직 가져가지 않은 최신 프레임을 돌려준다. 끝나면 None."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                frame = self._latest
                if frame is not None and frame.index > self._consumed_index:
                    self._consumed_index = frame.index
                    self.consumed_count += 1
                    return frame
            if self._finished or time.monotonic() > deadline:
                return None
            time.sleep(0.001)

    @property
    def dropped(self) -> int:
        """읽었지만 처리되지 못하고 버려진 프레임 수 (대략)."""
        return max(0, self.read_count - self.consumed_count - 1)
