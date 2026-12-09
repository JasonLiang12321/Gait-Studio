"""Switching the running policy (gait_robot/switch.py): commands 0 throughout, a stand before
the hand-over in policy mode, the entry ramp after it, at once in damp; bad exports refused."""

import time
from pathlib import Path

import numpy as np
from gait_robot.runtime import Controller, GaitPhase, Input, RobotState
from gait_robot.switch import STAND_S, Switcher, list_exports

S = RobotState(np.full(2, 0.3), np.zeros(2), np.array([1.0, 0, 0, 0]), np.zeros(3))
DT = 0.02


class Pol:
    dt = DT
    num_actions = 2
    kp, kd = np.full(2, 10.0), np.full(2, 1.0)
    q_min, q_max = -np.ones(2) * 3, np.ones(2) * 3
    default_pos = np.zeros(2)

    def __init__(self, name="old", joints=("a_joint", "b_joint"), dt=DT):
        self.name, self.joint_names, self.dt = name, joints, dt
        self.twist = np.zeros(3)
        self.clock = GaitPhase(v0=1.0, cadence0=1.0, stand_ramp=0.1, accel=1.0)
        self.terms = {"gait_phase": self.clock}
        self.resets = 0

    def reset(self, s):
        self.resets += 1
        self.clock.reset(s, self)

    def observe(self, s, inp):  # as TwistCommand + GaitPhase: w held walks at 0.5
        self.twist[:] = (0.5 if "w" in inp.held else 0.0, 0.0, 0.0)
        self.clock.advance(self.twist[0], 0.0, self.dt)
        return {}

    def act(self, obs):
        return np.zeros(2)

    def target(self, a):
        return np.zeros(2)


def _setup(tmp_path, mode="policy", new=None):
    for n in ("old", "new"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "policy.yaml").write_text("{}")
        (tmp_path / n / "policy.onnx").write_text("")
    old = Pol()
    ctl = Controller(old)
    ctl.set_mode(mode, S)
    ctl.ramp = 0
    walk = lambda t: (None, Input(held={"w"}), "test")  # w held all along
    sw = Switcher(ctl, tmp_path / "old", walk, log=lambda m: None,
                  load=lambda p: new or Pol(name=Path(p).name))
    return ctl, sw


def _wait_loaded(sw):
    for _ in range(100):
        if sw._new is not None or sw._error is not None:
            return
        time.sleep(0.01)


def _steps(ctl, sw, n, t0=0.0):
    t = t0
    for _ in range(n):
        _, inp, *_ = sw(t)
        ctl.step(S, inp)
        sw.step(t, S)
        t += DT
    return t


def test_lists_deploy_folders(tmp_path):
    _setup(tmp_path)
    (tmp_path / "not_a_policy").mkdir()
    assert list_exports(tmp_path) == ["new", "old"]


def test_walking_robot_stands_then_ramps_in_the_new_policy(tmp_path):
    ctl, sw = _setup(tmp_path)
    old = ctl.policy
    t = _steps(ctl, sw, 50)  # walking at 0.5
    assert old.twist[0] == 0.5 and old.clock.v_ref > 0
    assert sw.request("new") is None
    _wait_loaded(sw)
    t = _steps(ctl, sw, 10, t)
    assert ctl.policy is old and old.twist[0] == 0.0  # commands 0, still the old one
    # v_ref 0.5 m/s eases to 0 at 1 m/s² (0.5 s), then STAND_S standing
    t = _steps(ctl, sw, int((0.5 + STAND_S) / DT) + 5, t)
    assert ctl.policy.name == "new" and sw.current.name == "new" and not sw.busy
    assert ctl.mode == "policy" and ctl.ramp > 0  # the entry ramp, from the last command
    assert ctl.policy.resets == 1
    _steps(ctl, sw, 1, t)
    assert ctl.policy.twist[0] == 0.0  # ramping: commands 0 although w is held


def test_no_hand_over_before_the_stand(tmp_path):
    ctl, sw = _setup(tmp_path)
    _steps(ctl, sw, 50)
    sw.request("new")
    _wait_loaded(sw)
    _steps(ctl, sw, int(0.5 / DT))  # still easing to a stop
    assert ctl.policy.name == "old" and sw.busy and "stopping" in sw.state


def test_damp_switches_at_once(tmp_path):
    ctl, sw = _setup(tmp_path, mode="damp")
    sw.request("new")
    _wait_loaded(sw)
    _steps(ctl, sw, 1)
    assert ctl.policy.name == "new" and ctl.mode == "damp" and not sw.busy


def test_other_robot_or_rate_is_refused(tmp_path):
    for bad in (Pol(joints=("x_joint", "b_joint")), Pol(dt=0.01)):
        for p in tmp_path.iterdir():
            for f in p.iterdir():
                f.unlink()
            p.rmdir()
        ctl, sw = _setup(tmp_path, new=bad)
        sw.request("new")
        _wait_loaded(sw)
        _steps(ctl, sw, 2)
        assert ctl.policy.name == "old" and not sw.busy and "failed" in sw.note


def test_same_or_missing_export_refused(tmp_path):
    _, sw = _setup(tmp_path)
    assert "already running" in sw.request("old")
    assert "no policy.yaml" in sw.request("nothing_here")
    assert not sw.busy
