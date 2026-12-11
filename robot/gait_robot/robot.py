"""`gait-robot`: run an exported policy on a G1 -- the simulated one or the real one (as
~/sim2real's tracking.py / base_policy.py with --robot-io zmq / inline).

    uv run gait-robot deploy/<export> --robot sim                 (gait-robot-sim running)
    uv run --extra g1 gait-robot deploy/<export> --robot g1 [--interface enP8p1s0] [--remote]

The motors start damping (no stiffness); the robot hangs on the gantry.

    keyboard (this terminal)                     Unitree remote (--remote, real G1)
    i        init: to the default pose (2 s)        A
    m        policy: ramp 2 s from the held          R1
             command to the policy's, then walk
    o        damp: no stiffness -- the stop         R2  (also on lost state)
    w        walk at the set speed while held       left stick forward: speed
    e / up   set speed + 0.05 m/s (kept)            right stick sideways: turn
    q / down set speed - 0.05 m/s
    a / d    turn left / right while held
    space    set speed 0                            B

A terminal repeats only the newest key held: w stays held while a / d repeat after it, but
let go of a / d with w still down and the robot stops (press w again). The viewer's
"Keyboard teleop in the browser" takes the same keys from the browser, without that limit
(browser_keys.py).

The viewers' "Go to distance" folder walks a set distance straight ahead, closed loop on leg
odometry (odometry.py); any key, button or stick takes over. Its Odometry dropdown switches,
at runtime, to the robot stack's own estimate: --odom-topic (default /g1/odom), a ROS 2
nav_msgs/Odometry topic read straight off DDS (ros_odom.py: no ROS install, nothing to
source; needs cyclonedds, the g1 extra), on --odom-domain-id (ROS_DOMAIN_ID).

The viewers' "Decoupled arms (WBC)" folder hands the arm joints to sliders while the policy
keeps the legs (runtime.ArmOverride).

The viewer's Policy folder (and gait-robot-sim's) switches to another export under the same deploy folder (switch.py:
commands 0, the robot brought to a stand, the new policy ramped in).

The viewer (http://localhost:8091, --no-viewer to skip; viewer.py) draws the robot from
what the policy receives (encoders, IMU), a blue ghost of the pose the policy commands --
previewed while hanging in damp / init, nothing sent -- and green / orange / red checks of
its inputs and outputs. It has the same controls. Speed and turn changes print here as they
happen, the full status every 5 s.

Lower the robot onto its feet before "policy" (sim: gait-robot-sim's viewer, Elastic Band >
Length, then untick Enabled once it stands). --record saves every step.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from gait_robot.runtime import Controller, DeployPolicy, GaitPhase, Input, TwistCommand, run

BUTTON_MODES = {"A": "init", "R1": "policy", "R2": "damp"}
KEY_MODES = {"i": "init", "m": "policy", "o": "damp"}  # ~/sim2real's, m as tracking.py
TURN_KEYS = {"a", "d", "left", "right"}
DRIVE_KEYS = {"w", "s"}  # held: walk forward / backwards at the set speed
VIEWER_PORT = 8091  # (gait-robot-sim's viewer is on 8090)


class Remote:
    """Unitree remote -> (mode, Input) events, on button presses (edges)."""

    def __init__(self, backend):
        self.backend = backend
        self.prev: frozenset[str] = frozenset()

    def __call__(self, t: float):
        joy = self.backend.joystick()
        if joy is None:
            return None, Input()
        pressed = joy.buttons - self.prev
        self.prev = joy.buttons
        mode, src = None, "remote"
        for b, m in BUTTON_MODES.items():
            if b in pressed:
                mode, src = m, f"remote:{b}"
        if "R2" in joy.buttons:  # the stop wins over anything pressed with it
            mode, src = "damp", "remote:R2"
        if "B" in pressed:
            return mode, Input(presses=["space"]), src
        return mode, Input(stick=(joy.ly, joy.rx)), src


class Keyboard:
    """This terminal's keys -> (mode, Input) events. Every character is one press (so
    holding w keeps stepping the speed through auto-repeat); a key counts as held while its
    characters keep coming: HOLD_FIRST s after the first (the terminal's auto-repeat
    delay), HOLD_REPEAT s once repeating. ~/sim2real's mode keys (i, ], o).

    w (walk) and s (walk backwards) stay held while a turn key repeats after them: the
    terminal repeats only the newest key, so w + a would otherwise read as a alone."""

    HOLD_FIRST, HOLD_REPEAT = 0.6, 0.15
    ARROWS: ClassVar[dict[str, str]] = {"A": "up", "B": "down", "C": "right", "D": "left"}

    def __init__(self, listen: bool = True):
        self._lock = threading.Lock()
        self.mode: str | None = None
        self.mode_key = ""
        self.presses: list[str] = []
        self._seen: dict[str, tuple[float, int]] = {}  # key -> (last time, count)
        self._drive: set[str] = set()  # w / s held, or a turn key held since they were
        self._stop = threading.Event()
        self._saved = None
        if listen:
            threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        import os
        import select
        import sys
        import termios
        import tty

        fd = sys.stdin.fileno()
        if not sys.stdin.isatty():
            print("gait-robot: stdin is not a terminal; no keyboard control")
            return
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # keys without Enter, Ctrl-C still stops the program
        try:
            while not self._stop.is_set():
                if select.select([fd], [], [], 0.1)[0]:
                    for key in self.keys(os.read(fd, 256).decode(errors="ignore")):
                        self.press(key)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, self._saved)

    @classmethod
    def keys(cls, text: str) -> list[str]:
        """Key names in a chunk of terminal input (arrows are ESC [ A..D)."""
        out, i = [], 0
        while i < len(text):
            ch = text[i]
            if ch == "\x1b" and text[i + 1:i + 2] == "[" and i + 2 < len(text):
                key = cls.ARROWS.get(text[i + 2])
                if key:
                    out.append(key)
                i += 3
                continue
            if ch == " ":
                out.append("space")
            elif ch.isprintable():
                out.append(ch.lower())
            i += 1
        return out

    def press(self, key: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if key in KEY_MODES:
                self.mode, self.mode_key = KEY_MODES[key], key
                return
            self.presses.append(key)
            last, n = self._seen.get(key, (0.0, 0))
            repeat = now - last < self.HOLD_FIRST
            self._seen[key] = (now, n + 1 if repeat else 1)

    def held(self, now: float | None = None) -> set[str]:
        now = time.monotonic() if now is None else now
        with self._lock:
            return {k for k, (t, n) in self._seen.items()
                    if now - t < (self.HOLD_FIRST if n == 1 else self.HOLD_REPEAT)}

    def __call__(self, t: float):
        held = self.held()
        drive = DRIVE_KEYS & held
        if drive:
            self._drive = drive
        elif not TURN_KEYS & held:
            self._drive = set()
        held |= self._drive
        with self._lock:
            mode, self.mode = self.mode, None
            presses, self.presses = self.presses, []
        return mode, Input(presses=presses, held=held), f"keyboard:{self.mode_key}"

    def close(self) -> None:
        """Stop reading and give the terminal back its settings (here, not only in the
        reader thread: the program may exit first)."""
        self._stop.set()
        if self._saved is not None:
            import sys
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved)


class Events:
    """Several event sources (the keyboard or the remote, the viewer) as one: a damp from
    any of them wins, otherwise the first mode asked; presses and held keys add up; the
    remote's sticks pass through unless a key or button is in use."""

    def __init__(self, *sources):
        self.sources = [s for s in sources if s is not None]

    def __call__(self, t: float):
        mode, src, presses, held, stick = None, "", [], set(), None
        for source in self.sources:
            m, inp, *name = source(t)
            if m is not None and (mode is None or m == "damp"):
                mode, src = m, name[0] if name else ""
            presses += inp.presses
            held |= inp.held
            stick = inp.stick if inp.stick is not None else stick
        if stick is not None and (presses or held):
            stick = None
        return mode, Input(presses=presses, held=held, stick=stick), src


def command_terms(pol) -> tuple[TwistCommand | None, GaitPhase | None]:
    """The policy's twist command and gait clock terms (None if it has none)."""
    terms = getattr(pol, "terms", {}).values()
    return (next((t for t in terms if isinstance(t, TwistCommand)), None),
            next((t for t in terms if isinstance(t, GaitPhase)), None))


def policy_status(ctl: Controller, tw: TwistCommand | None, clock: GaitPhase | None,
                  switch: dict | None = None) -> dict:
    """What gait-robot-sim's viewer shows beside the robot (link.policy_status): the command,
    the set / top speeds (its speed bar), the gait clock (its reference ghost) and the
    running export (switch.Switcher.status: the ghost follows a switch)."""
    out = {"mode": ctl.mode, "twist": [float(x) for x in ctl.policy.twist], **(switch or {})}
    if tw is not None:
        out.update(set_speed=tw.speed, max_speed=tw.max_speed, max_back_speed=tw.max_back_speed,
                   back_capped=tw.back_capped)
    if clock is not None:
        out.update(phase=clock.phase, v_ref=float(clock.v_ref), direction=clock.direction)
    if getattr(ctl, "goto", None) is not None:
        out["goto"] = ctl.goto.status()
    return out


def status(ctl: Controller) -> str:
    mode = "policy (ramping)" if ctl.mode == "policy" and ctl.ramp > 0 else ctl.mode
    v, w = ctl.policy.twist[0], ctl.policy.twist[2]
    return (f"mode {mode}  speed {v:.2f} m/s  turn {w:+.2f} rad/s"
            f"  late {ctl.overruns}  stale {ctl.stale}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-robot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--robot", choices=("sim", "g1"), required=True)
    ap.add_argument("--remote", action="store_true",
                    help="drive with the Unitree remote instead of this terminal (g1)")
    ap.add_argument("--interface", default="enP8p1s0",  # the G1's onboard Jetson (~/sim2real's)
                    help="g1: the network interface wired to the robot (ip -br link)")
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--sim-host", default="127.0.0.1", help="sim: where gait-robot-sim runs")
    ap.add_argument("--record", type=Path, help="save every step to this .npz")
    ap.add_argument("--odom-topic", default="/g1/odom",
                    help="Go to distance's other odometry: the stack's nav_msgs/Odometry "
                         "ROS 2 topic, read off DDS (none: leg odometry only)")
    ap.add_argument("--odom-domain-id", type=int,
                    default=int(os.environ.get("ROS_DOMAIN_ID", "0")),
                    help="its DDS domain = ROS_DOMAIN_ID (default: that variable, else 0)")
    ap.add_argument("--odom-interface", default=None,
                    help="network interface for it (default: g1 --interface, sim any)")
    ap.add_argument("--odom-source", choices=("leg", "topic"), default="leg",
                    help="the odometry Go to distance starts with (switchable in the viewer)")
    ap.add_argument("--viewer-port", type=int, default=VIEWER_PORT)
    ap.add_argument("--no-viewer", action="store_true",
                    help="no viewer (and no policy preview in damp / init)")
    a = ap.parse_args()

    pol = DeployPolicy(a.export_dir)
    ctl = Controller(pol, preview=not a.no_viewer)
    if a.robot == "g1":
        from gait_robot.g1 import G1Backend
        backend = G1Backend(pol.joint_names, a.interface, a.domain_id, remote=a.remote)
    else:
        if a.remote:
            ap.error("--remote needs the real G1 (--robot g1)")
        from gait_robot.link import SimBackend
        backend = SimBackend(pol.joint_names, a.sim_host)
    # (after the G1 backend: its DDS participant must come first, g1.py)
    from gait_robot.odometry import LEG, GoTo, LegOdometry
    others = {}
    if a.odom_topic != "none":
        from gait_robot.ros_odom import TopicOdometry
        topic = TopicOdometry(a.odom_topic, a.odom_domain_id,
                              a.odom_interface or (a.interface if a.robot == "g1" else None))
        others[a.odom_topic] = topic
        print(f"odometry: {a.odom_topic} on DDS domain {a.odom_domain_id}"
              + (f" -- unavailable: {topic.error}" if topic.error else "") + "\r")
    source = LEG if a.odom_source == "leg" else a.odom_topic
    ctl.goto = GoTo(LegOdometry.from_export(a.export_dir, pol.joint_names), others,
                    source if source in others or source == LEG else LEG)
    from gait_robot.switch import Switcher
    switcher = Switcher(ctl, a.export_dir)
    viewer = None
    if not a.no_viewer:
        from gait_robot.viewer import Viewer, local_ips, snapshot
        hosts = None
        if a.robot == "g1":  # on the robot: its own addresses, to open from the laptop
            hosts = [ip for _, ip in local_ips()] or None
        viewer = Viewer(a.export_dir, pol, a.viewer_port, remote=a.remote, hosts=hosts,
                        switcher=switcher, arms=ctl.arms, goto=ctl.goto)
    inputs = Remote(backend) if a.remote else Keyboard()
    switcher.events = Events(inputs, viewer)  # commands 0 while switching
    events = switcher
    rec: list[tuple] = []
    last_print = [0.0]
    shown = [(0.0, 0.0, 0.0), -1.0]  # the command and set speed last printed, when
    publish = getattr(backend, "status", None)  # the sim's viewer (link.policy_status)

    requests = getattr(backend, "requests", None)  # the sim viewer's Policy > Switch

    def on_step(t, s, c):
        for msg in requests() if requests is not None else ():
            if isinstance(msg.get("goto"), dict):  # the sim viewer's Go to distance
                ctl.goto.request(**{k: v for k, v in msg["goto"].items()
                                    if k in ("distance", "speed", "stop", "source")})
            if isinstance(msg.get("arms"), dict):  # the sim viewer's Decoupled arms
                ctl.arms.request(**{k: v for k, v in msg["arms"].items() if k in ("on", "q", "mask")})
            if msg.get("switch"):
                why = switcher.request(msg["switch"])
                if why:
                    print(f"sim viewer: switch refused: {why}\r")
        switcher.step(t, s)
        pol = c.policy  # (a switch replaces it)
        tw, clock = command_terms(pol)
        if a.record:
            rec.append((time.time(), c.mode, s.joint_pos.copy(), s.joint_vel.copy(),
                        s.quat.copy(), s.gyro.copy(), pol.twist.copy(), c.action.copy()))
        if viewer is not None:
            viewer.show(snapshot(s, c))
        if publish is not None:
            publish(policy_status(c, tw, clock, switcher.status()))
        setp = round(tw.speed, 2) if tw is not None else 0.0
        capped = tw is not None and tw.back_capped
        cmd = (round(float(pol.twist[0]), 2), round(float(pol.twist[2]), 2), setp, capped)
        if cmd != shown[0] and t - shown[1] >= 0.1:  # changes, at most 10 a second
            shown[:] = [cmd, t]
            cap = ""
            if capped:
                cap = (f"  << BACK CAP {tw.max_back_speed:.2f} m/s" if tw.max_back_speed > 0
                       else "  << NO BACKWARDS (policy trained forward only)")
            print(f"t={t:6.1f}s  speed {cmd[0]:.2f} m/s (set {setp:.2f})"
                  f"  turn {cmd[1]:+.2f} rad/s{cap}\r")
        if t - last_print[0] >= 5.0:
            last_print[0] = t
            print(f"t={t:6.1f}s  {status(c)}  [{switcher.current.name}]\r")

    keys = ("A init, R1 policy, R2 damp (stop), B speed 0" if a.remote else
            "i init, m policy, o damp (stop), w walk / s walk back (held), q/e set speed, "
            "a/d turn, space set speed 0")
    print(f"policy {switcher.current.name}. motors damping. {keys}. "
          f"Ctrl-C quits (motors zero: limp).\r")
    s_last = [None]
    try:
        run(backend, ctl, events, float("inf"),
            lambda t, s, c: (s_last.__setitem__(0, s), on_step(t, s, c)))
    except KeyboardInterrupt:
        pass
    finally:
        if s_last[0] is not None:  # zero: no stiffness, no damping -- the motors go limp
            p = ctl.policy
            backend.send(s_last[0].joint_pos, np.zeros_like(p.kp), np.zeros_like(p.kd))
        backend.close()
        if isinstance(inputs, Keyboard):
            inputs.close()
        if viewer is not None:
            viewer.close()
        print("motors zero (no stiffness, no damping); exit")
        if a.record and rec:
            t, mode, q, dq, quat, gyro, cmd, act = zip(*rec)
            np.savez(a.record, t=np.array(t), mode=np.array(mode), joint_pos=np.array(q),
                     joint_vel=np.array(dq), quat=np.array(quat), gyro=np.array(gyro),
                     cmd=np.array(cmd), action=np.array(act),
                     joint_names=np.array(pol.joint_names))
            print(f"recorded {len(rec)} steps to {a.record}")


if __name__ == "__main__":
    main()
