"""Switching the running policy to another export while gait-robot runs (the viewers' Policy >
Switch).

A request loads the new export in its own thread (the loop keeps stepping). From the request
until the switch is done every command is 0: keys, buttons and the remote's sticks are
replaced by Input(). Then:

  damp / init   the new policy takes over at once (its preview starts over)
  policy        the old policy is first brought to a stand -- commands 0 until its gait clock
                has stopped and STAND_S more -- then the new one takes over through the usual
                entry ramp, as if "policy" were pressed while standing. A fallen robot
                (refuse_policy) is damped instead.

After the switch the set speed is the new policy's own (0): nothing moves until it is raised.
Only an export for the same robot switches in: the same joints in the same order and the same
control rate.

Connected to:
    uses     runtime.py (DeployPolicy, Controller)
    used by  robot.py (wraps the events), viewer.py + sim_overlay.py (Policy folder)
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from gait_robot.runtime import DeployPolicy, GaitPhase, Input

STAND_S = 1.0  # s standing (gait clock stopped) before the hand-over
STOP_TIMEOUT_S = 10.0  # s: the old policy never stood -- hand over anyway (logged)


def list_exports(root: Path) -> list[str]:
    """The deploy folders under `root` (policy.yaml and policy.onnx), by name."""
    return sorted(p.name for p in Path(root).iterdir()
                  if (p / "policy.yaml").is_file() and (p / "policy.onnx").is_file())


def incompatible(old, new) -> str | None:
    """Why `new` cannot replace `old` in a running loop, or None."""
    if list(new.joint_names) != list(old.joint_names):
        return "other joints (another robot model)"
    if abs(new.dt - old.dt) > 1e-9:
        return f"control rate {1 / new.dt:g} Hz, the loop runs at {1 / old.dt:g} Hz"
    return None


def gait_clock(policy) -> GaitPhase | None:
    return next((t for t in getattr(policy, "terms", {}).values()
                 if isinstance(t, GaitPhase)), None)


class Switcher:
    """An events source wrapping the others (zeroes their commands while switching), plus
    `step(t, s)` after every control step, which does the switch. `request(dir)` from any
    thread (the viewer's)."""

    def __init__(self, ctl, export_dir: Path, events=None, log=print, load=DeployPolicy):
        self.ctl, self.events, self.log, self._load = ctl, events, log, load
        self.current = Path(export_dir).resolve()
        self.root = self.current.parent
        self._lock = threading.Lock()
        self.target: Path | None = None  # the export being switched to
        self._new = None  # ... once loaded
        self._error: str | None = None
        self._t0 = self._stand_t = None
        self.state = ""  # what is happening (the viewer shows it)
        self.note = ""  # the last result (switched / failed / refused)
        self.on_switch: list = []  # callbacks(new_policy)

    @property
    def busy(self) -> bool:
        return self.target is not None

    def request(self, export_dir: Path | str) -> str | None:
        """Start switching to `export_dir` (a path, or a name under the deploy folder); why
        not, or None."""
        p = Path(export_dir)
        p = (p if p.is_absolute() or p.exists() else self.root / p).resolve()
        if self.busy:
            why = f"already switching to {self.target.name}"
        elif p == self.current:
            why = f"{p.name} is already running"
        elif not (p / "policy.yaml").is_file():
            why = f"{p.name}: no policy.yaml"
        else:
            why = None
        if why:
            self.note = why
            return why
        with self._lock:
            self.target, self._new, self._error = p, None, None
            self._t0 = self._stand_t = None
            self.state, self.note = f"loading {p.name} (commands 0)", ""
        self.log(f"switch to {p.name}: loading; commands 0 until it runs\r")
        threading.Thread(target=self._loader, args=(p,), daemon=True).start()
        return None

    def _loader(self, p: Path) -> None:
        try:
            pol = self._load(p)
            why = incompatible(self.ctl.policy, pol)
        except Exception as e:  # noqa: BLE001 -- a bad export must not stop the robot
            pol, why = None, repr(e)
        with self._lock:
            if why:
                self._error = why
            else:
                self._new = pol

    def __call__(self, t: float):
        mode, inp, *src = self.events(t)
        if self.busy:
            inp = Input()  # every command 0 while switching
            if getattr(self.ctl, "goto", None) is not None:
                self.ctl.goto.cancel("policy switch")
        return (mode, inp, *src)

    def step(self, t: float, s) -> None:
        if not self.busy:
            return
        with self._lock:
            new, err = self._new, self._error
        name = self.target.name
        if err:
            self.log(f"switch to {name} FAILED: {err}; still running {self.current.name}\r")
            self._finish(f"{name} failed: {err}")
            return
        ctl = self.ctl
        if ctl.mode != "policy":
            if new is not None:
                self._swap(new)
                ctl._preview_fresh = True  # the preview starts over with the new policy
            return
        if self._t0 is None:
            self._t0 = t
        clock = gait_clock(ctl.policy)
        standing = (ctl.ramp == 0 and not np.any(ctl.policy.twist)
                    and (clock is None or clock.v_ref == 0.0))
        if not standing:
            self._stand_t = None
        elif self._stand_t is None:
            self._stand_t = t
        ready = self._stand_t is not None and t - self._stand_t >= STAND_S
        if new is None or (not ready and t - self._t0 < STOP_TIMEOUT_S):
            self.state = (f"loading {name} (commands 0)" if new is None else
                          f"stopping before {name} (commands 0)")
            return
        if not ready:
            self.log(f"switch to {name}: not standing after {STOP_TIMEOUT_S:g} s, "
                     f"handing over anyway\r")
        why = ctl.refuse_policy(s)
        self._swap(new)
        if why:
            ctl.set_mode("damp", s)
            self.log(f"switch to {name}: policy refused ({why}) -> damp\r")
        else:
            ctl.set_mode("policy", s)  # the entry ramp, commands 0
            self.log(f"switch to {name}: ramping in (commands 0)\r")

    def _swap(self, new) -> None:
        ctl = self.ctl
        ctl.policy = new
        ctl.obs, ctl.policy_q = {}, None
        ctl.action = np.zeros(new.num_actions)
        old, self.current = self.current, self.target
        for f in self.on_switch:
            f(new)
        self.log(f"switched {old.name} -> {self.current.name}\r")
        self._finish(f"switched from {old.name}")

    def _finish(self, note: str) -> None:
        with self._lock:
            self.target, self._new, self._error = None, None, None
            self.state, self.note = "", note

    def status(self) -> dict:
        """For the viewers: the running export, a switch in progress, the last result."""
        return {"policy": self.current.name, "export": str(self.current),
                "switching": self.target.name if self.target is not None else None,
                "switch_state": self.state, "switch_note": self.note}
