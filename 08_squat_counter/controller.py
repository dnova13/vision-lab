"""운동 진행 상태 관리: 제스처·키 명령(start / pause / save_set) 처리 (순수 Python).

READY ──start──▶ RUNNING ──pause──▶ PAUSED ──start──▶ RUNNING
                    └──── save_set: 현재 세트 저장 후 횟수 초기화 ────┘
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from settings import SquatSettings
from squat_counter import Rep, SquatCounter, SquatStatus


class Mode(Enum):
    READY = "준비"
    RUNNING = "운동 중"
    PAUSED = "일시정지"


@dataclass
class SetRecord:
    set_no: int
    reps: int
    duration_s: float
    rep_list: list[Rep]


class WorkoutController:
    def __init__(self, cfg: SquatSettings) -> None:
        self.counter = SquatCounter(cfg)
        self.mode = Mode.READY
        self.set_no = 1
        self._set_start: float | None = None
        self._active_time = 0.0  # 일시정지 시간을 뺀 실제 운동 시간
        self._resumed_at: float | None = None

    def handle(self, command: str, now: float) -> tuple[str, SetRecord | None]:
        """명령을 처리하고 (안내 메시지, 저장된 세트 기록 또는 None)을 돌려준다."""
        if command == "start":
            if self.mode is Mode.RUNNING:
                return "이미 운동 중입니다", None
            if self._set_start is None:
                self._set_start = now
            self._resumed_at = now
            self.mode = Mode.RUNNING
            return f"{self.set_no}세트 시작", None

        if command == "pause":
            if self.mode is not Mode.RUNNING:
                return "운동 중이 아닙니다", None
            self._accumulate(now)
            self.mode = Mode.PAUSED
            return "일시정지", None

        if command == "save_set":
            if self.counter.count == 0:
                return "저장할 횟수가 없습니다", None
            if self.mode is Mode.RUNNING:
                self._accumulate(now)
            record = SetRecord(
                self.set_no, self.counter.count, self._active_time, list(self.counter.reps)
            )
            self.set_no += 1
            self.counter.reset()
            self._set_start, self._active_time = None, 0.0
            self.mode = Mode.READY
            return f"{record.set_no}세트 저장 ({record.reps}회)", record

        return f"알 수 없는 명령: {command}", None

    def _accumulate(self, now: float) -> None:
        if self._resumed_at is not None:
            self._active_time += now - self._resumed_at
            self._resumed_at = None

    def update_pose(
        self, knee_angle: float | None, torso_lean: float, visibility: float, now: float
    ) -> SquatStatus | None:
        """운동 중일 때만 카운터를 움직인다. 아니면 None."""
        if self.mode is not Mode.RUNNING:
            return None
        return self.counter.update(knee_angle, torso_lean, visibility, now)
