"""The deploy runtime's observation terms (gait_robot/runtime.py)."""

import math

import numpy as np
from gait_robot.runtime import (
    ActionHistory,
    GaitPhase,
    Input,
    JointPosRelHistory,
    RobotState,
    TwistCommand,
    projected_gravity,
)


class _Policy:
    def __init__(self, n=3):
        self.default_pos = np.arange(n, dtype=float)
        self.num_actions = n
        self.last_action = np.zeros(n, dtype=np.float32)
        self.twist = np.zeros(3)
        self.dt = 0.02


def _state(q):
    return RobotState(joint_pos=np.asarray(q, float), joint_vel=np.zeros(len(q)),
                      quat=np.array([1.0, 0, 0, 0]), gyro=np.zeros(3))


def test_projected_gravity_matches_a_rotation():
    assert np.allclose(projected_gravity(np.array([1.0, 0, 0, 0])), [0, 0, -1])
    a = 0.3  # pitch nose down by a: gravity tilts toward +x in the body frame
    q = np.array([math.cos(a / 2), 0, math.sin(a / 2), 0])
    assert np.allclose(projected_gravity(q), [math.sin(a), 0, -math.cos(a)])


def test_history_oldest_first_and_relative():
    p = _Policy()
    h = JointPosRelHistory(history_steps=[2, 1, 0])
    h.reset(_state([0, 1, 2]), p)  # at the default pose: all zeros
    assert not h.compute().any()
    h.update(_state([1, 1, 2]), Input(), p)
    assert h.compute().tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0]  # newest last


def test_action_history_starts_at_zero():
    p = _Policy()
    h = ActionHistory(history_steps=[1, 0])
    p.last_action[:] = 5.0  # an action from before policy mode
    h.reset(_state([0, 1, 2]), p)
    h.update(_state([0, 1, 2]), Input(), p)  # the first step: nothing pushed
    assert not h.compute().any()
    p.last_action[:] = 1.0
    h.update(_state([0, 1, 2]), Input(), p)
    assert h.compute().tolist() == [0, 0, 0, 1, 1, 1]


def test_twist_keys_and_clamp():
    p = _Policy()
    tw = TwistCommand(max_speed=0.12, max_turn=0.5)
    tw.update(None, Input(presses=["up", "e", "up"]), p)  # 0.15 -> clamped; w not held
    assert np.allclose(p.twist, [0, 0, 0]) and tw.speed == 0.12
    tw.update(None, Input(held={"w"}), p)  # walk at the set speed
    assert np.allclose(p.twist, [0.12, 0, 0])
    tw.update(None, Input(presses=["q"], held={"w", "a"}), p)
    assert np.allclose(p.twist, [0.07, 0, 0.5])
    tw.update(None, Input(held={"a"}), p)  # w let go: stop, still turning
    assert np.allclose(p.twist, [0, 0, 0.5])
    tw.reset(None, p)  # a mode change keeps the set speed
    assert tw.speed == 0.07
    tw.update(None, Input(presses=["space"], held={"right"}), p)
    assert np.allclose(p.twist, [0, 0, -0.5])
    tw.update(None, Input(stick=(0.5, 0.05)), p)  # half stick, inside the deadzone sideways
    assert np.allclose(p.twist, [0.06, 0, 0])


def test_gait_phase_holds_when_standing_and_ramps():
    p = _Policy()
    ph = GaitPhase(v0=1.0, cadence0=1.0, stand_ramp=0.3, accel=0.5)
    ph.update(None, Input(), p)  # first step after reset: no time passes
    for _ in range(50):
        ph.update(None, Input(), p)
    assert ph.phase == 0.0  # standing: the clock holds
    p.twist[:] = (1.0, 0, 0)
    ph.update(None, Input(), p)
    assert math.isclose(ph.v_ref, 0.01, rel_tol=1e-6)  # 0.5 m/s² * 0.02 s
    assert math.isclose(ph.phase, math.sqrt(0.3) * 0.02)  # cadence at stand_ramp


def test_twist_walks_backwards_only_when_trained():
    """q / e set a magnitude (0 .. max_speed); w walks forward at it, s backwards, capped at
    max_back_speed (back_capped); an export without backwards stays at 0 with s."""
    p = _Policy()
    old = TwistCommand(max_speed=0.5, max_turn=0.5)  # an export without max_back_speed
    old.update(None, Input(presses=["q", "q"], held={"w"}), p)
    assert old.speed == 0.0 and np.allclose(p.twist, [0, 0, 0])  # never below 0
    old.update(None, Input(presses=["e"], held={"s"}), p)
    assert np.allclose(p.twist, [0, 0, 0]) and old.back_capped  # no backwards: at its cap
    tw = TwistCommand(max_speed=0.5, max_turn=0.5, max_back_speed=0.12)
    tw.update(None, Input(presses=["e", "e"], held={"s"}), p)
    assert tw.speed == 0.1 and np.allclose(p.twist, [-0.1, 0, 0]) and not tw.back_capped
    tw.update(None, Input(presses=["e"], held={"s", "a"}), p)  # 0.15 > 0.12: held at the cap
    assert np.allclose(p.twist, [-0.12, 0, 0.5]) and tw.back_capped
    tw.update(None, Input(held={"w"}), p)  # forward: the same set speed, no cap
    assert np.allclose(p.twist, [0.15, 0, 0]) and not tw.back_capped
    tw.update(None, Input(held={"w", "s"}), p)  # both: stand
    assert np.allclose(p.twist, [0, 0, 0])
    tw.update(None, Input(presses=["q"] * 5, held={"s"}), p)  # q stops at 0, not below
    assert tw.speed == 0.0 and np.allclose(p.twist, [0, 0, 0]) and not tw.back_capped
    tw.update(None, Input(stick=(-0.5, 0.0)), p)  # stick back: the backwards range
    assert np.allclose(p.twist, [-0.06, 0, 0]) and not tw.back_capped
    tw.update(None, Input(stick=(-1.0, 0.0)), p)
    assert np.allclose(p.twist, [-0.12, 0, 0]) and tw.back_capped
    tw.update(None, Input(stick=(0.5, 0.0)), p)
    assert np.allclose(p.twist, [0.25, 0, 0])


def test_keyboard_keeps_s_held_while_turning():
    """The terminal repeats only the newest key: s (like w) stays held while a turn key
    repeats after it, and is let go with the turn key."""
    import time

    from gait_robot.robot import Keyboard
    kb = Keyboard(listen=False)
    kb.press("s")
    assert "s" in kb(0.0)[1].held
    kb._seen["s"] = (time.monotonic() - 5.0, 3)  # s no longer repeating ...
    kb.press("a")  # ... a is
    assert {"s", "a"} <= kb(0.0)[1].held
    kb._seen.clear()  # nothing held
    assert not kb(0.0)[1].held


def test_gait_phase_runs_backwards():
    p = _Policy()
    ph = GaitPhase(v0=1.0, cadence0=1.0, stand_ramp=0.3, accel=0.5, back_speed=0.4)
    ph.update(None, Input(), p)
    p.twist[:] = (-1.0, 0, 0)  # clamped to -0.4
    for _ in range(100):
        ph.update(None, Input(), p)
    assert math.isclose(ph.v_ref, -0.4, abs_tol=1e-6) and ph.direction == -1.0
    before = ph.phase
    ph.update(None, Input(), p)
    assert math.isclose((before - ph.phase) % 1.0, math.sqrt(0.4) * 0.02, rel_tol=1e-6)  # back at cadence
    p.twist[:] = (0.0, 0, 0)
    for _ in range(100):
        ph.update(None, Input(), p)
    held = ph.phase
    ph.update(None, Input(), p)
    assert ph.v_ref == 0.0 and ph.phase == held  # stopped: the clock holds
    no_back = GaitPhase(v0=1.0, cadence0=1.0, stand_ramp=0.3, accel=0.5)  # older export
    p.twist[:] = (-1.0, 0, 0)
    for _ in range(10):
        no_back.update(None, Input(), p)
    assert no_back.v_ref == 0.0 and no_back.phase == 0.0
