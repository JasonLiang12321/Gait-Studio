"""Decoupled arms (runtime.ArmOverride): the sliders take the arm joints over in policy mode,
smoothly and rate-limited; the legs stay the policy's; off hands them back."""

import numpy as np
from gait_robot.runtime import ARM_BLEND_S, ARM_RATE, ArmOverride, Controller, Input, RobotState

NAMES = ("left_knee_joint", "left_shoulder_pitch_joint", "right_elbow_joint")
S = RobotState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))


class Pol:
    dt = 0.02
    num_actions = 3
    kp, kd = np.full(3, 10.0), np.full(3, 1.0)
    q_min, q_max = -np.ones(3) * 3, np.ones(3) * 3
    default_pos = np.zeros(3)
    joint_names = NAMES

    def __init__(self):
        self.twist = np.zeros(3)

    def reset(self, s):
        pass

    def observe(self, s, inp):
        return {}

    def act(self, obs):
        self.last_action = np.full(3, 0.5, dtype=np.float32)
        return self.last_action

    def target(self, action):
        return np.asarray(action, float)  # the policy wants 0.5 everywhere


def test_only_arm_joints_are_taken():
    a = ArmOverride(Pol())
    assert a.names == ["left_shoulder_pitch_joint", "right_elbow_joint"]


def test_off_is_the_policy_exactly():
    a = ArmOverride(Pol())
    q = np.array([0.5, 0.5, 0.5])
    assert np.array_equal(a.apply(q, 0.02), q)


def test_hand_over_blends_and_rate_limits():
    a = ArmOverride(Pol())
    a.request(on=True, q={"left_shoulder_pitch_joint": 2.5, "right_elbow_joint": -9.0})
    assert a.want[1] == -3.0  # clipped to the joint limit
    q = np.array([0.5, 0.5, 0.5])
    out = [a.apply(q, 0.02) for _ in range(int(5 / 0.02))]
    steps = np.abs(np.diff([o[1:] for o in out], axis=0))
    assert steps.max() <= ARM_RATE * 0.02 + 1e-9 + 0.5 * 0.02 / ARM_BLEND_S * 6
    assert all(o[0] == 0.5 for o in out)  # the knee stays the policy's
    assert np.allclose(out[-1][1:], [2.5, -3.0])


def test_off_hands_back_to_the_policy():
    a = ArmOverride(Pol())
    a.request(on=True, q=[1.0, 1.0])
    q = np.array([0.5, 0.5, 0.5])
    for _ in range(100):
        a.apply(q, 0.02)
    a.request(on=False)
    for _ in range(int(ARM_BLEND_S / 0.02) + 1):
        out = a.apply(q, 0.02)
    assert np.allclose(out, q)


def test_controller_applies_it_in_policy_mode_only():
    ctl = Controller(Pol())
    ctl.arms.request(on=True, q=[2.0, 2.0])
    ctl.set_mode("init", S)
    q, _, _ = ctl.step(S, Input())
    assert np.allclose(q[1:], 0.0)  # init: the default pose, sliders ignored
    ctl.set_mode("policy", S)
    for _ in range(400):
        q, _, _ = ctl.step(S, Input())
    assert q[0] == 0.5 and np.allclose(q[1:], 2.0)


def test_mask_shows_the_policy_its_own_arm_targets():
    a = ArmOverride(Pol())
    s = RobotState(np.array([0.1, 2.0, -1.0]), np.array([1.0, 5.0, 5.0]),
                   np.array([1.0, 0, 0, 0]), np.zeros(3))
    target = np.array([0.5, 0.5, 0.5])
    assert a.masked(s, target) is s  # off: the measurements as they are
    a.request(on=True, mask=True)
    for _ in range(int(ARM_BLEND_S / 0.02) + 1):
        a.apply(target, 0.02)
    seen = a.masked(s, target)
    assert seen.joint_pos[0] == 0.1 and seen.joint_vel[0] == 1.0  # the knee: measured
    assert np.allclose(seen.joint_pos[1:], 0.5) and np.allclose(seen.joint_vel[1:], 0.0)
    assert s.joint_pos[1] == 2.0  # the measured state itself is untouched
    a.request(mask=False)
    assert a.masked(s, target) is s


def test_controller_observes_the_masked_arms():
    seen = []

    class P(Pol):
        def observe(self, s, inp):
            seen.append(np.array(s.joint_pos))
            return {}

    ctl = Controller(P())
    ctl.arms.request(on=True, mask=True, q=[2.0, 2.0])
    ctl.set_mode("policy", S)
    meas = RobotState(np.array([0.0, 2.0, 2.0]), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
    for _ in range(400):
        ctl.step(meas, Input())
    assert np.allclose(seen[-1][1:], 0.5)  # the policy's own target, not the measured 2.0
    assert seen[-1][0] == 0.0
