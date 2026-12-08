"""[출력 계층] 세트 기록 CSV 저장과 무릎 각도 그래프."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from controller import SetRecord
from settings import SquatSettings

CSV_HEADER = [
    "date", "set_no", "reps", "active_seconds", "avg_rep_seconds", "min_knee_angle", "max_lean",
]  # fmt: skip


def append_set(path: Path, record: SetRecord) -> None:
    """세트 하나를 CSV에 한 줄 추가한다. 파일이 없으면 헤더부터 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    reps = record.rep_list
    avg = sum(r.duration_s for r in reps) / len(reps) if reps else 0.0
    min_angle = min((r.min_angle for r in reps), default=0.0)
    max_lean = max((r.max_lean for r in reps), default=0.0)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(CSV_HEADER)
        w.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"), record.set_no, record.reps,
            f"{record.duration_s:.1f}", f"{avg:.2f}", f"{min_angle:.1f}", f"{max_lean:.1f}",
        ])  # fmt: skip


def save_angle_plot(
    out_dir: Path,
    times: list[float],
    angles: list[float | None],
    rep_times: list[float],
    cfg: SquatSettings,
) -> Path | None:
    """무릎 각도 시계열 그래프. 스쿼트 1회가 '골짜기' 하나로 보인다."""
    pairs = [(t, a) for t, a in zip(times, angles, strict=True) if a is not None]
    if not pairs:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    ts, angs = zip(*pairs, strict=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(ts, angs, label="knee angle (smoothed)")
    ax.axhline(cfg.up_angle, color="tab:green", ls="--", label=f"up {cfg.up_angle:g}")
    ax.axhline(cfg.down_angle, color="tab:red", ls="--", label=f"down {cfg.down_angle:g}")
    ax.axhspan(cfg.down_angle, cfg.up_angle, color="gray", alpha=0.08, label="hysteresis")
    for i, t in enumerate(rep_times):
        ax.axvline(t, color="tab:orange", alpha=0.5)
        ax.text(t, cfg.up_angle + 3, str(i + 1), color="tab:orange", ha="center")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("knee angle (deg)")
    ax.set_ylim(40, 185)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = out_dir / f"knee_angle_{time.strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
