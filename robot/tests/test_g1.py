"""The G1 backend and the remote mapping against a fake unitree_sdk2py."""

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from gait_robot import g1 as g1mod
from gait_robot.g1 import G1_JOINTS, KEY_BITS, G1Backend
from gait_robot.robot import Remote
from gait_robot.runtime import Controller, Input, RobotState, run


class FakeSDK:
    def __init__(self, mode_machine=5, modes=("ai_sport",)):
        self.modes = list(modes)
        self.released = 0
        self.subs, self.written = {}, []
        self.mode_machine = mode_machine
        sdk = self

        class MSC:
            def SetTimeout(self, t): pass
            def Init(self): pass
            def CheckMode(self): return 0, {"name": sdk.modes[0] if sdk.modes else ""}
            def ReleaseMode(self):
                sdk.modes.pop(0)
                sdk.released += 1
                return 0, None

        class Pub:
            def __init__(self, topic, typ): pass
            def Init(self): pass
            def Write(self, msg): sdk.written.append(
                [(m.q, m.kp, m.kd) for m in msg.motor_cmd[:29]] + [msg.crc, msg.mode_machine])

        class Sub:
            def __init__(self, topic, typ): self.topic = topic
            def Init(self, handler, n):
                sdk.subs[self.topic] = handler
                if self.topic == "rt/lowstate":
                    handler(sdk.state())

        self.d = {"MotionSwitcherClient": MSC, "ChannelFactoryInitialize": lambda d, i: None,
                  "ChannelPublisher": Pub, "ChannelSubscriber": Sub,
                  "LowCmd_default": lambda: SimpleNamespace(
                      mode_pr=None, mode_machine=None, crc=0,
                      motor_cmd=[SimpleNamespace() for _ in range(35)]),
                  "LowCmd_": object, "LowState_": object, "WirelessController_": object,
                  "CRC": lambda: SimpleNamespace(Crc=lambda msg: 1234)}

    def state(self, q=0.1):
        motors = [SimpleNamespace(q=q + i, dq=-i) for i in range(35)]
        return SimpleNamespace(mode_machine=self.mode_machine, motor_state=motors,
                               imu_state=SimpleNamespace(quaternion=[1, 0, 0, 0],
                                                         gyroscope=[0.1, 0.2, 0.3]))


def _backend(**kw):
    sdk = FakeSDK(**kw)
    return G1Backend(G1_JOINTS, sdk=sdk.d, log=lambda *_: None), sdk


def test_startup_releases_unitree_control_and_reads_state():
    b, sdk = _backend(modes=("ai_sport", "normal"))
    assert sdk.released == 2  # until no motion mode is active (release delay skipped below)
    s = b.read()
    assert s.joint_pos[3] == pytest.approx(3.1) and s.joint_vel[3] == -3
    assert s.gyro.tolist() == [0.1, 0.2, 0.3] and s.quat.tolist() == [1, 0, 0, 0]


def test_wrong_hardware_mode_refused():
    with pytest.raises(RuntimeError, match="mode_machine 15"):
        _backend(mode_machine=15)


def test_joint_order_must_be_the_motor_order():
    with pytest.raises(ValueError):
        G1Backend(G1_JOINTS[::-1], sdk=FakeSDK().d)


def test_send_fills_joints_and_crc():
    b, sdk = _backend()
    q, kp, kd = np.arange(29) * 0.1, np.full(29, 40.0), np.full(29, 2.0)
    b.send(q, kp, kd)
    out = sdk.written[-1]
    assert out[5] == pytest.approx((0.5, 40.0, 2.0))
    assert out[29] == 1234 and out[30] == 5  # crc, mode_machine as the robot reported


def test_stale_state_reads_none(monkeypatch):
    b, _ = _backend()
    t = [b._state_t + 1.0]
    monkeypatch.setattr(g1mod.time, "monotonic", lambda: t[0])
    assert b.read() is None


def test_close_leaves_motors_damping():
    b, sdk = _backend()
    b.send(np.zeros(29), np.full(29, 40.0), np.full(29, 2.0))
    b.close()
    assert all(kp == 0.0 and kd == 2.0 for _, kp, kd in sdk.written[-1][:29])


def test_remote_buttons_and_sticks():
    def joy(*buttons, ly=0.0, rx=0.0):
        return SimpleNamespace(keys=sum(1 << KEY_BITS[k] for k in buttons), lx=0, ly=ly,
                               rx=rx, ry=0)

    b, sdk = _backend()
    r = Remote(b)
    sdk.subs["rt/wirelesscontroller"](joy("A"))
    assert r(0)[0] == "init"
    assert r(0)[0] is None  # held, not pressed again
    sdk.subs["rt/wirelesscontroller"](joy("R1", ly=0.5, rx=-0.2))
    mode, inp, _ = r(0)
    assert mode == "policy" and inp.stick == (0.5, -0.2)
    sdk.subs["rt/wirelesscontroller"](joy("B"))
    assert r(0)[1].presses == ["space"]
    sdk.subs["rt/wirelesscontroller"](joy("R1", "R2"))
    mode, _, src = r(0)
    assert mode == "damp" and src == "remote:R2"  # the stop wins


class _Pol:
    dt = 0.0
    num_actions = 1
    kp, kd = np.ones(1), np.ones(1)
    q_min, q_max = -np.ones(1), np.ones(1)
    default_pos = np.zeros(1)

    def reset(self, s): pass
    def observe(self, s, inp): return {}
    def act(self, obs): return np.zeros(1)
    def target(self, a): return np.zeros(1)


def test_run_damps_when_the_state_goes_stale():
    s = RobotState(np.zeros(1), np.zeros(1), np.array([1.0, 0, 0, 0]), np.zeros(3))
    reads = iter([s, s, None, None])

    class B:
        sent: ClassVar[list] = []
        def read(self): return next(reads)
        def send(self, q, kp, kd): self.sent.append(kp[0])
        def close(self): pass

    pol = _Pol()
    pol.dt = 1.0
    ctl = Controller(pol)
    b = B()
    run(b, ctl, lambda t: ("policy", Input()), until=4.0, log=lambda *_: None,
        sleep=lambda x: None)
    assert ctl.mode == "damp" and ctl.stale == 2 and ctl.ramp == 0
    # the policy ramps its stiffness up from the damping held before, then damping only
    assert b.sent == [0.0, pytest.approx(0.01), 0.0, 0.0]


def test_policy_ramps_from_the_held_command(monkeypatch):
    from gait_robot import runtime

    monkeypatch.setattr(runtime, "RAMP_STEPS", 4)
    s = RobotState(np.zeros(1), np.zeros(1), np.array([1.0, 0, 0, 0]), np.zeros(3))
    pol = _Pol()
    pol.target = lambda a: np.ones(1)  # the policy wants 1 at stiffness 1
    seen = []
    pol.observe = lambda s, inp: seen.append(inp) or {}
    ctl = Controller(pol)
    ctl.sent = (np.zeros(1), np.full(1, 3.0), np.full(1, 2.0))  # e.g. held stiffer by init
    ctl.set_mode("policy", s)
    steps = [ctl.step(s, Input(presses=["up"])) for _ in range(6)]
    assert [q[0] for q, _, _ in steps] == pytest.approx([0, 0.25, 0.5, 0.75, 1, 1])
    assert [kp[0] for _, kp, _ in steps] == pytest.approx([3, 2.5, 2, 1.5, 1, 1])
    assert [i.presses for i in seen] == [[]] * 4 + [["up"]] * 2  # speed 0 while ramping



@pytest.fixture(autouse=True)
def _no_release_delay(monkeypatch):
    monkeypatch.setattr(g1mod, "RELEASE_DELAY", 0.0)


def test_keyboard_presses_and_holds():
    from gait_robot.robot import Keyboard

    k = Keyboard(listen=False)
    k.press("i", now=0.0)
    assert k(0)[0] == "init"
    for i in range(3):  # three quick taps of w: three steps
        k.press("w", now=1.0 + 0.02 * i)
    k.press("a", now=1.0)
    mode, inp, _ = k(0)
    assert mode is None and inp.presses == ["w", "w", "w", "a"]
    assert "a" in k.held(now=1.5)  # waiting for the terminal's auto-repeat
    assert "a" not in k.held(now=1.7)  # a single tap: let go
    for i in range(10):  # holding a: auto-repeat every 33 ms
        k.press("a", now=2.0 + 0.5 + 0.033 * i)
    assert "a" in k.held(now=2.9) and "a" not in k.held(now=3.0)  # released: 0.15 s
    k.press("m", now=3.0)
    assert k(0)[0] == "policy" and k.mode_key == "m"
    k.press("o", now=3.1)
    assert k(0)[0] == "damp"


def test_keyboard_reads_every_key_in_a_chunk():
    from gait_robot.robot import Keyboard

    assert Keyboard.keys("wwwwww") == ["w"] * 6
    assert Keyboard.keys("\x1b[A\x1b[Bx \x1b[D]") == ["up", "down", "x", "space", "left", "]"]
