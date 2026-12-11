"""Go to distance (odometry.GoTo) and the leg odometry under it (odometry.LegOdometry)."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from gait_robot.odometry import LEG, MIN_SPEED, TOLERANCE, GoTo, LegOdometry
from gait_robot.ros_odom import STALE_S, TopicOdometry
from gait_robot.runtime import Controller, Input, RobotState, TwistCommand

S = RobotState(np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]), np.zeros(3))
MODEL = Path(__file__).resolve().parents[2] / "deploy" / "default"


class Odom:
    """A pose set by the test."""

    stance = 0

    def __init__(self):
        self.x = self.y = self.yaw = 0.0

    def update(self, joint_pos, quat):
        pass

    def pose(self):
        return self.x, self.y, self.yaw

    def problem(self):
        return None


class Pol:
    dt = 0.02
    num_actions = 3
    kp, kd = np.full(3, 10.0), np.full(3, 1.0)
    q_min, q_max = -np.ones(3) * 3, np.ones(3) * 3
    default_pos = np.zeros(3)
    joint_names = ("a", "b", "c")

    def __init__(self, back=0.35):
        self.twist = np.zeros(3)
        self.terms = {"command": TwistCommand(max_speed=0.7, max_turn=0.5, max_back_speed=back)}

    def reset(self, s):
        pass

    def observe(self, s, inp):
        self.terms["command"].update(s, inp, self)
        return {}

    def act(self, obs):
        self.last_action = np.zeros(3, dtype=np.float32)
        return self.last_action

    def target(self, action):
        return np.asarray(action, float)


def walking(pol=None):
    pol = pol or Pol()
    ctl = Controller(pol)
    odom = Odom()
    ctl.goto = GoTo(odom)
    ctl.set_mode("policy", S)
    ctl.ramp = 0
    return ctl, odom


def test_walks_to_the_goal_and_stops():
    ctl, odom = walking()
    ctl.goto.request(distance=1.0, speed=0.4)
    ctl.step(S, Input())
    assert ctl.goto.state == "running"
    assert ctl.policy.twist[0] == pytest.approx(0.4)  # far away: the top speed
    odom.x = 0.9
    ctl.step(S, Input())
    assert 0 < ctl.policy.twist[0] < 0.4  # braking
    assert ctl.policy.twist[0] >= MIN_SPEED
    odom.x = 1.0 - TOLERANCE / 2
    ctl.step(S, Input())
    assert ctl.goto.state == "arrived"
    assert ctl.policy.twist[0] == 0.0
    ctl.step(S, Input())
    assert not ctl.policy.twist.any()  # stays stopped


def test_goal_is_along_the_heading_then():
    ctl, odom = walking()
    odom.yaw = np.pi / 2  # facing +y
    ctl.goto.request(distance=2.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.goal == pytest.approx((0.0, 2.0))
    odom.x = 0.1  # drifted right of the line (facing +y, right is +x): steer left (+w)
    ctl.step(S, Input())
    assert ctl.policy.twist[2] > 0


def test_backwards():
    ctl, odom = walking()
    ctl.goto.request(distance=-1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.policy.twist[0] == pytest.approx(-0.3)
    odom.x = -1.0
    ctl.step(S, Input())
    assert ctl.goto.state == "arrived"


def test_backwards_refused_without_a_backwards_policy():
    ctl, _ = walking(Pol(back=0.0))
    ctl.goto.request(distance=-1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.state == "refused"
    assert not ctl.policy.twist.any()


def test_driver_takes_over():
    ctl, _ = walking()
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    ctl.step(S, Input(held={"a"}))
    assert ctl.goto.state == "cancelled"
    assert ctl.policy.twist[0] == 0.0  # the driver's command (turn only)


def test_refused_outside_policy_and_cancelled_by_a_mode_change():
    ctl = Controller(Pol())
    ctl.goto = GoTo(Odom())
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.state == "refused"
    ctl.set_mode("policy", S)
    ctl.ramp = 0
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.state == "running"
    ctl.set_mode("damp", S)
    assert ctl.goto.state == "cancelled"


def test_stop():
    ctl, _ = walking()
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    ctl.goto.request(stop=True)
    ctl.step(S, Input())
    assert ctl.goto.state == "cancelled"
    assert not ctl.policy.twist.any()


@pytest.mark.skipif(not (MODEL / "robot.mjb").is_file(), reason="no deploy/default export")
def test_leg_odometry_at_rest_and_its_sign():
    import yaml

    names = yaml.safe_load((MODEL / "policy.yaml").read_text())["joint_names"]
    odom = LegOdometry.from_export(MODEL, names)
    q = np.zeros(len(names))
    up = np.array([1.0, 0, 0, 0])
    for _ in range(10):
        odom.update(q, up)
    assert np.allclose(odom.pos, 0.0)
    # swing the left (stance: the right one lifted) foot back: the pelvis went forward
    q[names.index("right_knee_joint")] = 1.0  # right foot up
    odom.update(q, up)
    assert odom.stance == 0
    x0 = odom.pos[0]
    for k in range(1, 11):
        q[names.index("left_hip_pitch_joint")] = 0.03 * k  # positive pitch: leg back
        odom.update(q, up)
    assert odom.pos[0] - x0 > 0.05


def odom_msg(x, y, yaw_deg):
    h = np.radians(yaw_deg) / 2
    return NS(header=NS(frame_id="odom"), child_frame_id="pelvis",
              pose=NS(pose=NS(position=NS(x=x, y=y, z=0.8),
                              orientation=NS(x=0.0, y=0.0, z=np.sin(h), w=np.cos(h)))))


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def topic_odom():
    clock = Clock()
    return TopicOdometry("/g1/odom", take=list, clock=clock), clock


def test_topic_odometry_decodes_nav_msgs():
    od, clock = topic_odom()
    assert od.problem().startswith("no /g1/odom message yet")
    od.ingest(odom_msg(1.5, -0.5, 30.0))
    x, y, yaw = od.pose()
    assert (x, y) == (1.5, -0.5) and np.degrees(yaw) == pytest.approx(30.0)
    assert od.problem() is None and od.frames == ("odom", "pelvis")
    clock.t += STALE_S + 0.1
    assert "stale" in od.problem()
    od.close()


def walking_with_topic():
    ctl, leg = walking()
    od, clock = topic_odom()
    ctl.goto = GoTo(leg, {"/g1/odom": od})
    return ctl, leg, od, clock


def test_switch_source_and_steer_by_it():
    ctl, leg, od, _ = walking_with_topic()
    assert ctl.goto.source == LEG
    ctl.goto.request(source="/g1/odom")
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.state == "refused" and "no /g1/odom message" in ctl.goto.note
    od.ingest(odom_msg(5.0, 5.0, 90.0))  # facing +y in the topic's frame
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.source == "/g1/odom" and ctl.goto.state == "running"
    assert ctl.goto.goal == pytest.approx((5.0, 6.0))
    leg.x = 100.0  # the leg odometry is not used
    od.ingest(odom_msg(5.0, 6.0, 90.0))
    ctl.step(S, Input())
    assert ctl.goto.state == "arrived"


def test_switching_cancels_and_a_stale_topic_stops_it():
    ctl, _, od, clock = walking_with_topic()
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    ctl.goto.request(source="/g1/odom")
    ctl.step(S, Input())
    assert ctl.goto.state == "cancelled" and ctl.goto.note == "odometry switched"
    od.ingest(odom_msg(0.0, 0.0, 0.0))
    ctl.goto.request(distance=1.0, speed=0.3)
    ctl.step(S, Input())
    assert ctl.goto.state == "running"
    clock.t += STALE_S + 0.1
    ctl.step(S, Input())
    assert ctl.goto.state == "cancelled" and "stale" in ctl.goto.note
    assert not ctl.policy.twist.any()


def test_unknown_source_refused():
    ctl, _ = walking()
    ctl.goto.request(source="/nope")
    ctl.step(S, Input())
    assert ctl.goto.source == LEG and ctl.goto.state == "refused"
