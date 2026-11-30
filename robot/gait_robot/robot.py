"""`gait-robot`: run an exported policy on a G1 -- the simulated one or the real one (as
~/sim2real's base_policy.py with --robot-io zmq / inline).

    uv run gait-robot deploy/<export> --robot sim                 (gait-robot-sim running)
    uv run --extra g1 gait-robot deploy/<export> --robot g1 [--interface eth0] [--remote]

The motors start damping (no stiffness); the robot hangs on the gantry.

    keyboard (this terminal; ~/sim2real's keys)    Unitree remote (--remote, real G1)
    i        init: to the default pose (10 s)       A
    ]        policy: the walking policy             R1
    o        damp: no stiffness -- the stop         R2  (also on lost state / Ctrl-C)
    up / w   speed + 0.05 m/s (kept)                left stick forward: speed
    down / s speed - 0.05 m/s                       right stick sideways: turn
    a / d    turn left / right while held
    space    speed 0                                B

Lower the robot onto its feet before "policy" (sim: the viewer's Elastic Band > Length,
then untick Enabled once it stands). --record saves every step.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from gait_robot.runtime import Controller, DeployPolicy, Input, run

BUTTON_MODES = {"A": "init", "R1": "policy", "R2": "damp"}
KEY_MODES = {"i": "init", "]": "policy", "o": "damp"}  # as ~/sim2real's keyboard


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
        mode = None
        for b, m in BUTTON_MODES.items():
            if b in pressed:
                mode = m
        if "R2" in joy.buttons:  # the stop wins over anything pressed with it
            mode = "damp"
        if "B" in pressed:
            return mode, Input(presses=["space"])
        return mode, Input(stick=(joy.ly, joy.rx))


class Keyboard:
    """This terminal's keys -> (mode, Input) events. Every character is one press (so
    holding w keeps stepping the speed through auto-repeat); a key counts as held while its
    characters keep coming: HOLD_FIRST s after the first (the terminal's auto-repeat
    delay), HOLD_REPEAT s once repeating. ~/sim2real's mode keys (i, ], o)."""

    HOLD_FIRST, HOLD_REPEAT = 0.6, 0.15
    ARROWS: ClassVar[dict[str, str]] = {"A": "up", "B": "down", "C": "right", "D": "left"}

    def __init__(self, listen: bool = True):
        self._lock = threading.Lock()
        self.mode: str | None = None
        self.presses: list[str] = []
        self._seen: dict[str, tuple[float, int]] = {}  # key -> (last time, count)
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
                self.mode = KEY_MODES[key]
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
        with self._lock:
            mode, self.mode = self.mode, None
            presses, self.presses = self.presses, []
        return mode, Input(presses=presses, held=held)

    def close(self) -> None:
        """Stop reading and give the terminal back its settings (here, not only in the
        reader thread: the program may exit first)."""
        self._stop.set()
        if self._saved is not None:
            import sys
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved)


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-robot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--robot", choices=("sim", "g1"), required=True)
    ap.add_argument("--remote", action="store_true",
                    help="drive with the Unitree remote instead of this terminal (g1)")
    ap.add_argument("--interface", default="eth0",
                    help="g1: the network interface wired to the robot (ip -br link)")
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--sim-host", default="127.0.0.1", help="sim: where gait-robot-sim runs")
    ap.add_argument("--record", type=Path, help="save every step to this .npz")
    a = ap.parse_args()

    pol = DeployPolicy(a.export_dir)
    ctl = Controller(pol)
    if a.robot == "g1":
        from gait_robot.g1 import G1Backend
        backend = G1Backend(pol.joint_names, a.interface, a.domain_id)
    else:
        if a.remote:
            ap.error("--remote needs the real G1 (--robot g1)")
        from gait_robot.link import SimBackend
        backend = SimBackend(pol.joint_names, a.sim_host)
    events = Remote(backend) if a.remote else Keyboard()
    rec: list[tuple] = []
    last_print = [0.0]

    def on_step(t, s, c):
        if a.record:
            rec.append((time.time(), c.mode, s.joint_pos.copy(), s.joint_vel.copy(),
                        s.quat.copy(), s.gyro.copy(), pol.twist.copy(), c.action.copy()))
        if t - last_print[0] >= 1.0:
            last_print[0] = t
            print(f"t={t:6.1f}s  {c.mode:6s}  cmd v={pol.twist[0]:.2f} w={pol.twist[2]:+.2f}"
                  f"  late={c.overruns} stale={c.stale}\r")

    keys = ("A init, R1 policy, R2 damp (stop), B speed 0" if a.remote else
            "i init, ] policy, o damp (stop), w/s speed, a/d turn, space speed 0")
    print(f"motors damping. {keys}. Ctrl-C quits.\r")
    s_last = [None]
    try:
        run(backend, ctl, events, float("inf"),
            lambda t, s, c: (s_last.__setitem__(0, s), on_step(t, s, c)))
    except KeyboardInterrupt:
        pass
    finally:
        if s_last[0] is not None:  # leave the motors damping
            backend.send(s_last[0].joint_pos, np.zeros_like(pol.kp), pol.kd)
        backend.close()
        if isinstance(events, Keyboard):
            events.close()
        print("motors damping; exit")
        if a.record and rec:
            t, mode, q, dq, quat, gyro, cmd, act = zip(*rec)
            np.savez(a.record, t=np.array(t), mode=np.array(mode), joint_pos=np.array(q),
                     joint_vel=np.array(dq), quat=np.array(quat), gyro=np.array(gyro),
                     cmd=np.array(cmd), action=np.array(act),
                     joint_names=np.array(pol.joint_names))
            print(f"recorded {len(rec)} steps to {a.record}")


if __name__ == "__main__":
    main()
