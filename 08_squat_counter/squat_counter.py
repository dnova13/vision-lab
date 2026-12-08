"""스쿼트 상태 머신: 무릎 각도의 '시간에 따른 변화'로 횟수를 센다 (순수 Python).

    UP ──(각도 ≤ down_angle)──▶ DOWN ──(각도 ≥ up_angle)──▶ UP  (+1회)

down_angle과 up_angle 사이(히스테리시스 구간)에서는 상태를 바꾸지 않아서
각도가 기준선 근처에서 떨려도 중복으로 세지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from settings import SquatSettings

FEEDBACK_SHALLOW = "더 앉으세요"
FEEDBACK_LEAN = "상체를 세우세요"
FEEDBACK_NOT_VISIBLE = "전신이 보이게 옆으로 서 주세요"
FEEDBACK_GOOD = "좋아요!"


class Phase(Enum):
    UP = "UP"
    DOWN = "DOWN"


@dataclass
class Rep:
    """완료된 1회 기록."""

    min_angle: float  # 가장 깊이 앉았을 때의 무릎 각도
    duration_s: float  # 내려가기 시작 ~ 다시 올라온 시간
    max_lean: float  # 그 동안 상체가 가장 많이 숙여진 각도


@dataclass
class SquatStatus:
    phase: Phase
    count: int
    angle: float | None  # 스무딩된 무릎 각도
    feedback: str | None
    new_rep: Rep | None = None  # 이번 업데이트에서 1회가 완료됐으면 그 기록


@dataclass
class SquatCounter:
    cfg: SquatSettings
    phase: Phase = Phase.UP
    count: int = 0
    reps: list[Rep] = field(default_factory=list)
    _angle: float | None = None
    _rep_start: float | None = None  # 내려가기 시작한 시각
    _min_angle: float = 180.0
    _max_lean: float = 0.0
    _feedback: str | None = None
    _feedback_until: float = 0.0

    def reset(self) -> None:
        self.phase, self.count, self.reps = Phase.UP, 0, []
        self._rep_start, self._min_angle, self._max_lean = None, 180.0, 0.0

    def _say(self, message: str, now: float) -> None:
        self._feedback = message
        self._feedback_until = now + self.cfg.feedback_seconds

    def update(
        self, knee_angle: float | None, torso_lean: float, visibility: float, now: float
    ) -> SquatStatus:
        """프레임마다 호출. knee_angle이 None이거나 가시성이 낮으면 판정하지 않는다."""
        if knee_angle is None or visibility < self.cfg.min_visibility:
            return SquatStatus(self.phase, self.count, self._angle, FEEDBACK_NOT_VISIBLE)

        # 지수 이동 평균으로 각도 떨림을 줄인다
        a = self.cfg.smoothing
        self._angle = knee_angle if self._angle is None else a * self._angle + (1 - a) * knee_angle
        angle = self._angle
        new_rep: Rep | None = None

        # 내려가기 시작하면 이번 회차 기록을 시작한다
        if self._rep_start is None and angle < self.cfg.shallow_angle:
            self._rep_start, self._min_angle, self._max_lean = now, angle, torso_lean
        if self._rep_start is not None:
            self._min_angle = min(self._min_angle, angle)
            self._max_lean = max(self._max_lean, torso_lean)
            if torso_lean > self.cfg.max_torso_lean:
                self._say(FEEDBACK_LEAN, now)

        if self.phase is Phase.UP and angle <= self.cfg.down_angle:
            self.phase = Phase.DOWN
        elif self.phase is Phase.DOWN and angle >= self.cfg.up_angle:
            # DOWN → UP: 1회 완료
            self.phase = Phase.UP
            self.count += 1
            new_rep = Rep(self._min_angle, now - (self._rep_start or now), self._max_lean)
            self.reps.append(new_rep)
            if new_rep.max_lean <= self.cfg.max_torso_lean:
                self._say(FEEDBACK_GOOD, now)
            self._rep_start = None
        elif self.phase is Phase.UP and self._rep_start is not None and angle >= self.cfg.up_angle:
            # 조금 내려갔다가 DOWN까지 못 가고 다시 일어남 → 카운트 없이 피드백
            self._say(FEEDBACK_SHALLOW, now)
            self._rep_start = None

        feedback = self._feedback if now < self._feedback_until else None
        return SquatStatus(self.phase, self.count, angle, feedback, new_rep)
