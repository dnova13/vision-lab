"""FPS 측정 도구.

순간 FPS는 프레임마다 크게 흔들리므로 지수 이동 평균(EMA)으로 부드럽게 만든다.
"""

from __future__ import annotations

import time


class FpsMeter:
    """`tick()`을 프레임마다 한 번 호출하면 평균 FPS를 돌려준다."""

    def __init__(self, smoothing: float = 0.9) -> None:
        # smoothing이 1에 가까울수록 값이 천천히, 부드럽게 변한다
        self.smoothing = smoothing
        self._last: float | None = None
        self.fps = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                instant = 1.0 / dt
                if self.fps == 0.0:
                    self.fps = instant
                else:
                    self.fps = self.smoothing * self.fps + (1 - self.smoothing) * instant
        self._last = now
        return self.fps


class Stopwatch:
    """구간 처리 시간(ms)을 재는 도구. 추론 시간만 따로 측정할 때 쓴다."""

    def __init__(self, smoothing: float = 0.9) -> None:
        self.smoothing = smoothing
        self.ms = 0.0
        self._start = 0.0

    def __enter__(self) -> Stopwatch:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        elapsed = (time.perf_counter() - self._start) * 1000
        if self.ms == 0.0:
            self.ms = elapsed
        else:
            self.ms = self.smoothing * self.ms + (1 - self.smoothing) * elapsed
