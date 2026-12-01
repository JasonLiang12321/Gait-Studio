"""The G1 backend (MimicLite's inline path) and the remote mapping, against a fake
unitree_interface."""

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from gait_robot import g1 as g1mod
from gait_robot.g1 import G1_JOINTS, KEY_BITS, G1Backend
from gait_robot.robot import Remote
from gait_robot.runtime import Controller, Input, RobotState, run


class FakeRobot:
    def __init__(self, mode_machine=5):
        self.mode_machine, self.tick, self.q = mode_machine, 0, 0.1
        self.written, self.closed, self.control_mode = [], False, None

    def set_control_mode(self, m):
        self.control_mode = m

    def read_low_state(self):
        return SimpleNamespace(
            mode_machine=self.mode_machine, tick=self.tick,
            motor=SimpleNamespace(q=[self.q + i for i in range(35)], dq=[-i for i in range(35)]),
            imu=SimpleNamespace(quat=[1, 0, 0, 0], omega=[0.1, 0.2, 0.3]))

    def create_zero_command(self):
        return SimpleNamespace(q_target=None, dq_target=None, tau_ff=None, kp=None, kd=None)

    def write_low_command(self, c):
        self.written.append(c)

    def close(self):
        self.closed = True


def _backend(remote_msgs=None, **kw):
    robot = FakeRobot(**kw)
    calls = []
    iface = SimpleNamespace(
        create_robot=lambda i, r, m: calls.append(("create", i, r, m)) or robot,
        RobotType=SimpleNamespace(G1="G1"), MessageType=SimpleNamespace(HG="HG"),
        ControlMode=SimpleNamespace(PR="PR"))
    msgs = iter(remote_msgs or [])
    b = G1Backend(G1_JOINTS, "enP8p1s0", iface=iface, remote=remote_msgs is not None,
                  debug_mode=lambda d, i: calls.append(("debug", d, i)),
                  remote_reader=lambda d, i: lambda: next(msgs, None), log=lambda *_: None)
    return b, robot, calls


def test_startup_debug_mode_first_then_inline_pr_mode():
    b, robot, calls = _backend()
    assert calls == [("debug", 0, "enP8p1s0"), ("create", "enP8p1s0", "G1", "HG")]
    assert robot.control_mode == "PR"
    s = b.read()
    assert s.joint_pos[3] == pytest.approx(3.1) and s.joint_vel[3] == -3
    assert s.gyro.tolist() == [0.1, 0.2, 0.3] and s.quat.tolist() == [1, 0, 0, 0]


def test_wrong_hardware_mode_refused():
    with pytest.raises(RuntimeError, match="mode_machine 15"):
        _backend(mode_machine=15)


def test_joint_order_must_be_the_motor_order():
    with pytest.raises(ValueError):
        G1Backend(G1_JOINTS[::-1], debug_mode=lambda d, i: None)


def test_send_fills_the_command():
    b, robot, _ = _backend()
    q, kp, kd = np.arange(29) * 0.1, np.full(29, 40.0), np.full(29, 2.0)
    b.send(q, kp, kd)
    c = robot.written[-1]
    assert c.q_target[5] == pytest.approx(0.5) and c.kp[5] == 40.0 and c.kd[5] == 2.0
    assert not c.dq_target.any() and not c.tau_ff.any()


def test_stale_when_the_robot_tick_stops(monkeypatch):
    b, robot, _ = _backend()
    t = [100.0]
    monkeypatch.setattr(g1mod.time, "monotonic", lambda: t[0])
    robot.tick = 1
    assert b.read() is not None
    t[0] += 1.0  # the tick has not moved for 1 s
    assert b.read() is None
    robot.tick = 2
    assert b.read() is not None


def test_close_leaves_motors_at_zero(monkeypatch):
    monkeypatch.setattr(g1mod.time, "sleep", lambda s: None)
    b, robot, _ = _backend()
    b.send(np.zeros(29), np.full(29, 40.0), np.full(29, 2.0))
    b.close()
    zeros = robot.written[1:]
    assert len(zeros) == int(g1mod.CLOSE_SECONDS * g1mod.CLOSE_HZ)
    assert not robot.closed and b._robot is robot  # never destroyed mid-process: DDS aborts
    b.close()  # a second close sends nothing more
    assert len(robot.written) == 1 + len(zeros)
    assert all(max(c.kp) == 0 and max(c.kd) == 0 for c in zeros)


def test_remote_buttons_and_sticks():
    def joy(*buttons, ly=0.0, rx=0.0):
        return SimpleNamespace(keys=sum(1 << KEY_BITS[k] for k in buttons), lx=0, ly=ly,
                               rx=rx, ry=0)

    b, _, _ = _backend(remote_msgs=[])
    r = Remote(b)
    b._joy = None
    for msg, check in [
        (joy("A"), lambda out: out[0] == "init"),
        (joy("A"), lambda out: out[0] is None),  # held, not pressed again
        (joy("R1", ly=0.5, rx=-0.2), lambda out: out[0] == "policy" and out[1].stick == (0.5, -0.2)),
        (joy("B"), lambda out: out[1].presses == ["space"]),
        (joy("R1", "R2"), lambda out: out[0] == "damp" and out[2] == "remote:R2"),  # stop wins
    ]:
        keys = int(msg.keys)
        b._joy = g1mod.Joystick(frozenset(k for k, bit in KEY_BITS.items() if keys >> bit & 1),
                                msg.lx, msg.ly, msg.rx, msg.ry)
        assert check(r(0))
    b._stop.set()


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


def test_keyboard_walk_latches_through_turns(monkeypatch):
    """The terminal repeats only the newest key: w then a reads as a alone. w stays held
    while a repeats after it, and lets go with a."""
    from gait_robot import robot as rmod

    k = rmod.Keyboard(listen=False)
    now = [0.0]
    monkeypatch.setattr(rmod.time, "monotonic", lambda: now[0])
    for i in range(30):  # hold w: auto-repeat
        now[0] = 0.5 + 0.033 * i
        k.press("w")
    assert "w" in k(0)[1].held
    for i in range(30):  # then a (w still down, no longer repeating)
        now[0] = 1.5 + 0.033 * i
        k.press("a")
        assert {"w", "a"} <= k(0)[1].held
    now[0] = 3.0  # a let go
    assert k(0)[1].held == set()
    k.press("a"); now[0] = 3.05  # a alone: no walk
    assert k(0)[1].held == {"a"}


def test_browser_keys_over_http():
    """The page's requests reach take(): held keys per tab, expiring; presses once."""
    import json
    import socket
    import time
    import urllib.request

    from gait_robot import browser_keys as bk

    with socket.socket() as sock:  # a free port
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ks = bk.KeyServer(port, host="127.0.0.1")
    get = lambda q: json.loads(urllib.request.urlopen(
        f"http://127.0.0.1:{port}/keys?{q}", timeout=2).read())
    try:
        assert get("id=t1&held=w,a,x&press=e,e,rm") == {"ok": True}  # x, rm: not keys
        get("id=t2&held=d&press=o")
        presses, held = ks.take()
        assert presses == ["e", "e", "o"] and held == {"w", "a", "d"}
        assert ks.take()[0] == []  # presses once
        later = time.monotonic() + bk.KEY_TIMEOUT + 0.1
        assert ks.take(now=later) == ([], set())  # tabs not heard from: nothing held
    finally:
        ks.close()


def test_page_script_names_the_port():
    from gait_robot.browser_keys import page_script

    from gait_robot.browser_keys import toggle_script

    js = page_script(8092)
    assert ':8092/keys' in js and '"KeyW": "w"' in js and "stopImmediatePropagation" in js
    assert "__gaitKeysSet" in js and toggle_script(True).endswith("(true);")
