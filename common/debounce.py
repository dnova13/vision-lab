"""제스처 같은 흔들리는 인식 결과를 안정화(디바운싱)한다.

인식 결과는 프레임마다 깜빡이므로
  1) 같은 결과가 N프레임 연속으로 나와야 '확정'하고
  2) 확정 후 쿨다운 시간 동안은 같은 명령을 다시 내지 않는다.
순수 Python이라 시간값을 직접 넣어 테스트할 수 있다.
"""

from __future__ import annotations


class Debouncer:
    def __init__(self, required_frames: int = 5, cooldown_s: float = 1.0) -> None:
        self.required_frames = required_frames
        self.cooldown_s = cooldown_s
        self._candidate: str | None = None
        self._count = 0
        self._last_fired: dict[str, float] = {}
        self.stable: str | None = None  # 현재 확정된(안정된) 상태

    def update(self, label: str | None, now: float) -> str | None:
        """이번 프레임 결과를 넣는다. 새로 확정된 '이벤트'가 있으면 그 이름을 돌려준다."""
        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1

        if self._count < self.required_frames:
            return None

        changed = self.stable != label
        self.stable = label
        if label is None or not changed:
            return None
        last = self._last_fired.get(label)
        if last is not None and now - last < self.cooldown_s:
            return None
        self._last_fired[label] = now
        return label

    @property
    def progress(self) -> float:
        """후보 결과가 확정까지 얼마나 찼는지 (0~1). 화면 표시용."""
        return min(1.0, self._count / self.required_frames) if self._candidate else 0.0
