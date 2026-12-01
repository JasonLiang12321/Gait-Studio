"""The stops and the policy preview: init / damp always act, a stalled loop damps, and the
preview never reaches the motors."""

import time

import numpy as np
import pytest
from gait_robot import runtime
from gait_robot.robot import Events
from gait_robot.runtime import Controller, Input, RobotState, run

S = RobotState(np.full(2, 0.3), np.zeros(2), np.array([1.0, 0, 0, 0]), np.zeros(3))


class Pol:
    dt = 0.02
    num_actions = 2
    kp, kd = np.full(2, 10.0), np.full(2, 1.0)
    q_min, q_max = -np.ones(2) * 3, np.ones(2) * 3
    default_pos = np.zeros(2)
    joint_names = ("a_joint", "b_joint")

    def __init__(self, hang_at=None):
        self.twist = np.zeros(3)
        self.calls, self.resets, self.hang_at = 0, 0, hang_at

    def reset(self, s):
        self.resets += 1

    def observe(self, s, inp):
        return {}

    def act(self, obs):
        self.calls += 1
        if self.calls == self.hang_at:
            time.sleep(0.3)  # a stuck inference
        return np.full(2, 2.0)

    def target(self, a):
        return np.full(2, 1.5)


class Backend:
    def __init__(self):
        self.sent = []

    def read(self):
        return S

    def send(self, q, kp, kd):
        self.sent.append((q.copy(), kp.copy()))

    def close(self):
        pass


def script(plan):
    """events(t) from {step: mode}."""
    return lambda t: (plan.get(round(t / Pol.dt)), Input(), "test")


def test_preview_runs_the_policy_but_sends_only_damping():
    pol, b = Pol(), Backend()
    ctl = Controller(pol, preview=True)
    run(b, ctl, script({}), until=5 * pol.dt, log=lambda *_: None, sleep=lambda x: None,
        watchdog=None)
    assert pol.calls == 5 and pol.resets == 1  # previewed every step, reset once
    assert ctl.policy_q.tolist() == [1.5, 1.5]
    assert all(kp.max() == 0 and q.tolist() == [0.3, 0.3] for q, kp in b.sent)


def test_init_acts_from_policy_and_restarts():
    pol, b = Pol(), Backend()
    ctl = Controller(pol)
    logs = []
    run(b, ctl, script({0: "init", 2: "policy", 5: "init", 7: "init"}), until=9 * pol.dt,
        log=logs.append, sleep=lambda x: None, watchdog=None)
    assert ctl.mode == "init"
    assert sum("init via" in m for m in logs) == 3  # pressing i again restarts it
    q, kp = b.sent[5]  # the step i was pressed in policy: init's blend, from the pose now
    assert kp.tolist() == [10.0, 10.0] and q == pytest.approx(0.3)  # progress 0: hold it


def test_init_blends_from_the_measured_pose():
    """tracking.py's "i": q + (default - q) * progress, progress 0 -> 1 over INIT_STEPS,
    each step from the pose measured then."""
    from gait_robot.runtime import INIT_STEPS, Input, RobotState

    pol = Pol()
    ctl = Controller(pol)
    at = lambda q: RobotState(joint_pos=np.full(2, q), joint_vel=np.zeros(2),
                              quat=np.array([1.0, 0, 0, 0]), gyro=np.zeros(3))
    ctl.set_mode("init", at(1.0))
    qs = [ctl.step(at(1.0), Input())[0][0] for _ in range(INIT_STEPS + 5)]
    assert qs[0] == pytest.approx(1.0) and qs[INIT_STEPS // 2] == pytest.approx(0.5)
    assert qs[-1] == pytest.approx(0.0)  # full: the default pose, wherever the joint is
    assert ctl.step(at(0.4), Input())[0][0] == pytest.approx(0.0)


def test_stalled_loop_is_damped_by_the_watchdog():
    pol, b = Pol(hang_at=3), Backend()
    ctl = Controller(pol)
    logs = []
    run(b, ctl, script({0: "policy"}), until=6 * pol.dt, log=logs.append, sleep=lambda x: None,
        watchdog=0.1)
    assert any("watchdog" in m for m in logs)
    hung = [kp.max() for _, kp in b.sent[2:]]
    assert 0.0 in hung[:-3]  # damping sent while the inference hung
    assert ctl.mode == "damp" and all(k == 0 for k in hung[hung.index(0.0):])  # stays damp


def test_events_merge_keyboard_and_viewer():
    kb = lambda t: (None, Input(presses=["w"]), "keyboard:")
    view = lambda t: ("policy", Input(held={"left"}), "viewer")
    stop = lambda t: ("damp", Input(), "keyboard:o")
    mode, inp, src = Events(kb, view)(0)
    assert (mode, inp.presses, inp.held, src) == ("policy", ["w"], {"left"}, "viewer")
    assert Events(view, stop)(0)[0] == "damp"  # the stop wins


def test_viewer_checks_flag_bad_inputs():
    from gait_robot.viewer import Viewer

    pol = Pol()
    snap = {"joint_pos": np.array([0.0, 3.5]), "joint_vel": np.array([0.5, 13.0]),
            "quat": np.array([0.9239, 0.3827, 0, 0]), "gyro": np.zeros(3),
            "policy_q": np.array([0.0, 3.5]), "action": np.array([0.1, 5.0]),
            "mode": "damp", "ramp": 0, "twist": np.zeros(3), "late": 0, "stale": 0,
            "refuse": None, "tripped": None, "perf": {"policy": (0.3, 0.9), "total": (1.0, 25.0)}}
    v = type("V", (), {"pol": pol, "checks": Viewer.checks})()
    rows = {name: (lv, val) for lv, name, val in Viewer.checks(v, snap)}
    assert rows["tilt (IMU)"][0] == 2  # 45° tilted
    assert rows["joints in range"] == (2, "b")  # b beyond its limit
    assert rows["max |action|"][0] == 2 and rows["gyro"][0] == 0
    assert rows["max joint speed"][0] == 2 and "b" in rows["max joint speed"][1]
    # the same rows whatever the state (the panel keeps its size)
    calm = {**snap, "policy_q": None, "tripped": "x", "joint_pos": np.zeros(2)}
    assert [r[1] for r in Viewer.checks(v, calm)] == list(rows)
    assert "<table" in Viewer.report(v, snap) and Viewer.joints(v, snap).count("<tr") == 3
    t = Viewer.timing(v, snap)
    assert t.count("<tr") == 1 + 8 and "0.30" in t and "#d32f2f" in t  # total over the step


def test_watchdog_constant_is_a_few_steps():
    assert 2 * Pol.dt < runtime.WATCHDOG_SECONDS < 0.5


def test_gravity_arrow_points_down_only_when_the_input_agrees():
    from types import SimpleNamespace

    from gait_robot.viewer import Viewer

    tilt = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])  # the pelvis, rolled 37°
    v = SimpleNamespace(pelvis=0, robot=SimpleNamespace(d=SimpleNamespace(
        xmat=tilt.reshape(1, 9), xpos=np.zeros((1, 3)))))

    def arrow(g_obs):
        q = np.array(Viewer._gravity_pose(v, {"gravity_obs": g_obs, "quat": None})[1])
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return R @ np.array([0, 0, -1.0])

    right = tilt.T @ np.array([0, 0, -1.0])  # gravity in the pelvis frame, as it should be
    assert arrow(right) == pytest.approx([0, 0, -1], abs=1e-9)
    assert arrow(np.array([0, 0, -1.0]))[2] > -0.9  # an input that ignores the tilt: tilted


class Wild(Pol):
    """A policy whose action goes out of range from step `at` on."""

    def __init__(self, size, at=3):
        super().__init__()
        self.size, self.at = size, at

    def act(self, obs):
        self.calls += 1
        return np.full(2, self.size if self.calls >= self.at else 1.0)


def _drive(pol, plan, steps, s=S):
    b, logs = Backend(), []
    b.read = lambda: s
    ctl = Controller(pol, preview=True)
    run(b, ctl, script(plan), until=steps * Pol.dt, log=logs.append, sleep=lambda x: None,
        watchdog=None)
    return ctl, b, logs


def test_guard_ignores_large_actions(monkeypatch):
    """Only joint speeds trip it: a policy pushing hard on a still robot does not."""
    monkeypatch.setattr(runtime, "RAMP_STEPS", 1)
    ctl, _, _ = _drive(Wild(30.0), {0: "policy"}, 10)
    assert ctl.mode == "policy" and ctl.tripped is None


def test_policy_refused_when_fallen():
    fallen = RobotState(S.joint_pos, S.joint_vel, np.array([0.7071, 0.7071, 0, 0]), S.gyro)
    ctl, _, logs = _drive(Pol(), {0: "policy"}, 3, s=fallen)
    assert ctl.mode == "damp" and any("refused" in m and "tilted 90" in m for m in logs)


def test_guard_damps_the_step_it_trips(monkeypatch):
    monkeypatch.setattr(runtime, "RAMP_STEPS", 1)
    fast = RobotState(S.joint_pos, np.array([0.0, 13.0]), S.quat, S.gyro)
    ctl, b, logs = _drive(Pol(), {0: "policy"}, 4, s=fast)
    assert ctl.mode == "damp" and any("t=0.02s: GUARD" in m and "b_joint" in m for m in logs)
    assert all(k.max() == 0 for _, k in b.sent[1:])  # from the 2nd fast step on: damping


def test_guard_trips_on_joint_speed(monkeypatch):
    monkeypatch.setattr(runtime, "RAMP_STEPS", 1)
    fast = RobotState(S.joint_pos, np.array([0.0, 13.0]), S.quat, S.gyro)
    ctl = Controller(Pol())
    ctl.set_mode("policy", S)
    ctl.step(fast, Input())
    assert ctl.mode == "policy"  # one fast step: not yet
    ctl.step(fast, Input())
    assert ctl.mode == "damp" and "joint speed" in ctl.tripped


def test_timing_breakdown_after_a_window(monkeypatch):
    monkeypatch.setattr(runtime, "PERF_WINDOW", 5)
    ctl, _, _ = _drive(Pol(), {0: "policy"}, 6)
    rep = ctl.perf.report
    assert set(rep) >= {"read state", "inputs", "observe", "policy", "control", "send",
                        "total", "period"}
    assert all(0 <= mean <= mx for mean, mx in rep.values())
