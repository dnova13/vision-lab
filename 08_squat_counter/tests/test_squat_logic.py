"""8단계 순수 로직 테스트: 카메라 없이 각도 값만으로 판정을 검증한다."""

import numpy as np
import pytest

from angle import joint_angle, lean_from_vertical, measure_leg
from controller import Mode, WorkoutController
from settings import SquatSettings, load_settings
from squat_counter import (
    FEEDBACK_GOOD,
    FEEDBACK_LEAN,
    FEEDBACK_NOT_VISIBLE,
    FEEDBACK_SHALLOW,
    Phase,
    SquatCounter,
)

CFG = SquatSettings(smoothing=0.0)  # 테스트에서는 스무딩 없이 입력 각도를 그대로 사용


def feed(counter, angles, lean=10.0, vis=0.9, t0=0.0, dt=0.1):
    """각도 목록을 차례로 넣고 마지막 상태를 돌려준다."""
    status = None
    for i, a in enumerate(angles):
        status = counter.update(a, lean, vis, t0 + i * dt)
    return status


# ---- angle.py -------------------------------------------------------------
def test_joint_angle():
    assert joint_angle([0, 0], [1, 0], [2, 0]) == pytest.approx(180)
    assert joint_angle([1, 0], [0, 0], [0, 1]) == pytest.approx(90)
    assert joint_angle([0, 0], [0, 0], [1, 1]) == 0.0  # 길이 0 방어


def test_lean_from_vertical():
    assert lean_from_vertical([0, 10], [0, 0]) == pytest.approx(0)  # 똑바로 섬
    assert lean_from_vertical([0, 10], [10, 0]) == pytest.approx(45)


def test_measure_leg_picks_more_visible_side():
    pts = np.zeros((33, 2))
    vis = np.zeros(33)
    # 오른쪽 다리: 엉덩이(24) 위, 무릎(26) 앞으로, 발목(28) 아래 → 90도
    pts[12], pts[24], pts[26], pts[28] = (0, -100), (0, 0), (100, 0), (100, 100)
    vis[[24, 26, 28]] = 0.9
    vis[[23, 25, 27]] = 0.2
    m = measure_leg(pts, vis)
    assert m.side == "right"
    assert m.knee_angle == pytest.approx(90)
    assert m.visibility == pytest.approx(0.9)


# ---- squat_counter.py -----------------------------------------------------
def test_one_full_rep_counts():
    c = SquatCounter(CFG)
    status = feed(c, [175, 150, 120, 95, 90, 120, 150, 165, 175])
    assert c.count == 1
    assert status.phase is Phase.UP
    assert c.reps[0].min_angle == pytest.approx(90)


def test_hysteresis_prevents_double_count():
    # DOWN 진입 후 기준선 근처에서 각도가 떨려도 UP 기준(160)을 넘기 전에는 세지 않는다
    c = SquatCounter(CFG)
    feed(c, [175, 95, 105, 98, 110, 99, 150, 158, 155, 170])
    assert c.count == 1


def test_shallow_rep_not_counted_and_feedback():
    c = SquatCounter(CFG)
    status = feed(c, [175, 150, 125, 115, 125, 150, 170])
    assert c.count == 0
    assert status.feedback == FEEDBACK_SHALLOW


def test_lean_feedback():
    c = SquatCounter(CFG)
    status = feed(c, [175, 120, 95], lean=70)
    assert status.feedback == FEEDBACK_LEAN


def test_good_feedback_after_clean_rep():
    c = SquatCounter(CFG)
    status = feed(c, [175, 120, 95, 130, 170])
    assert status.feedback == FEEDBACK_GOOD
    assert status.new_rep is not None


def test_low_visibility_skips_judgement():
    c = SquatCounter(CFG)
    status = feed(c, [175, 95, 175], vis=0.1)
    assert c.count == 0
    assert status.feedback == FEEDBACK_NOT_VISIBLE


def test_smoothing_reduces_spikes():
    c = SquatCounter(SquatSettings(smoothing=0.8))
    feed(c, [175] * 5)
    status = c.update(60, 10, 0.9, 1.0)  # 한 프레임 튀는 값
    assert status.angle > 140
    assert status.phase is Phase.UP


# ---- controller.py ---------------------------------------------------------
def test_controller_counts_only_while_running():
    ctl = WorkoutController(CFG)
    for i, a in enumerate([175, 95, 175]):
        assert ctl.update_pose(a, 10, 0.9, i * 0.1) is None
    assert ctl.counter.count == 0

    ctl.handle("start", 1.0)
    assert ctl.mode is Mode.RUNNING
    for i, a in enumerate([175, 95, 175]):
        ctl.update_pose(a, 10, 0.9, 1.1 + i * 0.1)
    assert ctl.counter.count == 1


def test_controller_save_set_resets_and_tracks_active_time():
    ctl = WorkoutController(CFG)
    ctl.handle("start", 0.0)
    for i, a in enumerate([175, 95, 175, 95, 175]):
        ctl.update_pose(a, 10, 0.9, i * 0.5)
    ctl.handle("pause", 10.0)
    ctl.handle("start", 20.0)  # 일시정지 10초는 운동 시간에서 빠져야 함
    msg, record = ctl.handle("save_set", 25.0)
    assert record is not None
    assert record.reps == 2 and record.set_no == 1
    assert record.duration_s == pytest.approx(15.0)
    assert ctl.counter.count == 0 and ctl.set_no == 2 and ctl.mode is Mode.READY
    assert "저장" in msg


def test_controller_save_set_without_reps():
    ctl = WorkoutController(CFG)
    _, record = ctl.handle("save_set", 0.0)
    assert record is None


# ---- settings.py ------------------------------------------------------------
def test_default_config_loads():
    s = load_settings()
    assert s.squat.down_angle < s.squat.up_angle
    assert s.gesture.mapping["Open_Palm"] == "start"
