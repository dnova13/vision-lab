"""config.yaml을 읽어 타입이 있는 설정 객체로 바꾼다."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


@dataclass
class SquatSettings:
    down_angle: float = 100
    up_angle: float = 160
    shallow_angle: float = 135
    max_torso_lean: float = 50
    min_visibility: float = 0.5
    smoothing: float = 0.5
    feedback_seconds: float = 2.0


def _default_mapping() -> dict[str, str]:
    return {"Open_Palm": "start", "Closed_Fist": "pause", "Thumb_Up": "save_set"}


@dataclass
class GestureSettings:
    min_score: float = 0.6
    required_frames: int = 6
    cooldown_s: float = 1.5
    every_n_frames: int = 2
    mapping: dict[str, str] = field(default_factory=_default_mapping)


@dataclass
class Settings:
    squat: SquatSettings = field(default_factory=SquatSettings)
    gesture: GestureSettings = field(default_factory=GestureSettings)
    pose_model: str = "pose_landmarker_lite.task"
    record_csv: Path = Path("data/records.csv")
    output_dir: Path = Path("data/outputs/08_squat_counter")


def load_settings(path: Path = DEFAULT_CONFIG) -> Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    s = Settings(
        squat=SquatSettings(**raw.get("squat", {})),
        gesture=GestureSettings(**raw.get("gesture", {})),
    )
    s.pose_model = raw.get("pose", {}).get("model", s.pose_model)
    rec = raw.get("record", {})
    s.record_csv = Path(rec.get("csv", s.record_csv))
    s.output_dir = Path(rec.get("output_dir", s.output_dir))
    if s.squat.down_angle >= s.squat.up_angle:
        raise ValueError("down_angle은 up_angle보다 작아야 합니다 (히스테리시스 구간 필요).")
    return s
