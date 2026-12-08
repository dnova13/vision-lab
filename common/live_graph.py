"""OpenCV 화면 아래에 붙이는 실시간 선 그래프.

최근 N프레임의 값을 시간 축으로 그려서 '시간에 따른 변화'를 눈으로 확인한다.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class LiveGraph:
    def __init__(
        self,
        series: dict[str, tuple[int, int, int]],
        y_range: tuple[float, float],
        length: int = 150,
        height: int = 160,
        guides: list[float] | None = None,
    ) -> None:
        """series: {이름: BGR 색}, y_range: 세로축 범위, guides: 가로 기준선 값들."""
        self.colors = series
        self.y_min, self.y_max = y_range
        self.height = height
        self.guides = guides or []
        self.data = {name: deque(maxlen=length) for name in series}
        self.length = length

    def push(self, **values: float | None) -> None:
        for name in self.data:
            self.data[name].append(values.get(name))

    def render(self, width: int) -> np.ndarray:
        panel = np.full((self.height, width, 3), 30, dtype=np.uint8)

        def y_of(v: float) -> int:
            r = (v - self.y_min) / (self.y_max - self.y_min)
            return int(self.height - 10 - np.clip(r, 0, 1) * (self.height - 20))

        for g in self.guides:
            cv2.line(panel, (0, y_of(g)), (width, y_of(g)), (90, 90, 90), 1)
            cv2.putText(panel, f"{g:g}", (4, y_of(g) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 150, 150), 1)  # fmt: skip

        step = width / max(1, self.length - 1)
        for i, (name, values) in enumerate(self.data.items()):
            color = self.colors[name]
            pts = [(int(x * step), y_of(v)) for x, v in enumerate(values) if v is not None]
            if len(pts) > 1:
                cv2.polylines(panel, [np.array(pts, np.int32)], False, color, 2)
            cv2.putText(panel, name, (width - 160, 18 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        color, 1)  # fmt: skip
        return panel

    def attach(self, image: np.ndarray) -> np.ndarray:
        """영상 아래에 그래프를 붙인 새 이미지를 돌려준다."""
        return np.vstack([image, self.render(image.shape[1])])
