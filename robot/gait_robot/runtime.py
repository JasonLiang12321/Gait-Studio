"""The deploy loop for an exported policy (gait-export's policy.onnx + policy.yaml).

Every control step (50 Hz):

    state   <- backend.read()                 joint angles / velocities, pelvis IMU
    obs     <- the policy.yaml terms           each one rebuilds a training observation term
    action  <- policy.onnx(obs)
    target  <- default pose + action * action scale, clipped to the joint range
    backend.send(target, kp, kd)              the motors' PD does the rest

Modes (Controller): "damp" (no stiffness, damping only: the robot sags; the start and the
safe stop), "init" (moves from the current pose to the default pose in INIT_SECONDS) and
"policy" (entering it resets the observation history, as at an episode start in training,
then ramps for RAMP_STEPS from the command being held to the policy's -- targets and gains
-- with the speed command held at 0, as ~/sim2real's tracking.py "m"; then it walks).

Observation terms (policy.yaml "type"), each the training env's term of the same name:

    ang_vel_history        base_ang_vel       pelvis gyro (body frame)
    gravity_history        projected_gravity  gravity in the pelvis frame, from its quaternion
    joint_pos_rel_history  joint_pos          joint angles minus the default pose
    joint_vel_history      joint_vel          joint velocities
    action_history         actions            the previous raw actions (zeros after a reset)
    twist_command          command            (forward speed, 0, yaw rate), from Input
    gait_phase             gait_phase         (sin, cos) of the gait phase clock

History indices: 0 = now; the yaml lists them oldest first, as mjlab stacks them. Joint
arrays are in the policy's joint order (policy.yaml "joint_names"), which for the G1 is
also its motor order.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

INIT_SECONDS = 10.0  # "init": current pose -> default pose (as ~/sim2real, proven on G1s)
RAMP_STEPS = 100  # "policy": held command -> the policy's, over 2 s (tracking.py's "m")
SPEED_STEP = 0.05  # m/s per speed key press
STICK_DEADZONE = 0.1


@dataclass
class RobotState:
    joint_pos: np.ndarray  # (J,) rad, policy joint order
    joint_vel: np.ndarray  # (J,) rad/s
    quat: np.ndarray  # (4,) pelvis orientation, w x y z
    gyro: np.ndarray  # (3,) pelvis angular velocity, body frame


@dataclass
class Input:
    """What the driver did this step: key presses (one-shot), keys held, a joystick."""
    presses: list[str] = field(default_factory=list)
    held: set[str] = field(default_factory=set)
    stick: tuple[float, float] | None = None  # (left stick forward, right stick right), -1..1


class Backend(Protocol):
    def read(self) -> RobotState | None: ...
    def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None: ...
    def close(self) -> None: ...


def projected_gravity(quat: np.ndarray) -> np.ndarray:
    """(0, 0, -1) in the body frame of a w x y z quaternion."""
    w, x, y, z = quat
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


# -- observation terms -----------------------------------------------------------------------

class _History:
    """A history of one measurement: index 0 is now; reset fills it with the current value."""

    def __init__(self, history_steps, **_):
        self.steps = list(history_steps)
        self.buf: np.ndarray | None = None

    def value(self, s: RobotState, policy: DeployPolicy) -> np.ndarray:
        raise NotImplementedError

    def reset(self, s, policy):
        v = self.value(s, policy)
        self.buf = np.repeat(v[None], max(self.steps) + 1, axis=0)

    def update(self, s, inp, policy):
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = self.value(s, policy)

    def compute(self):
        return self.buf[self.steps].reshape(-1)


class AngVelHistory(_History):
    def value(self, s, policy):
        return np.asarray(s.gyro, dtype=np.float64)


class GravityHistory(_History):
    def value(self, s, policy):
        return projected_gravity(np.asarray(s.quat, dtype=np.float64))


class JointPosRelHistory(_History):
    def value(self, s, policy):
        return np.asarray(s.joint_pos, dtype=np.float64) - policy.default_pos


class JointVelHistory(_History):
    def value(self, s, policy):
        return np.asarray(s.joint_vel, dtype=np.float64)


class ActionHistory(_History):
    """The previous raw actions. After a reset all zeros; the first update after it pushes
    nothing (in training the first observation of an episode has last_action 0)."""

    def value(self, s, policy):
        return policy.last_action.astype(np.float64)

    def reset(self, s, policy):
        self.buf = np.zeros((max(self.steps) + 1, policy.num_actions))
        self.fresh = True

    def update(self, s, inp, policy):
        if self.fresh:
            self.fresh = False
            return
        super().update(s, inp, policy)


class TwistCommand:
    """(forward speed, 0, yaw rate), clamped to the trained range.
    Keys: up / w and down / s step the speed by SPEED_STEP (kept, like cruise control),
    space stops, left / a and right / d turn while held. A joystick: left stick forward is
    the speed (proportional), right stick sideways turns."""

    def __init__(self, max_speed, max_turn, **_):
        self.max_speed, self.max_turn = float(max_speed), float(max_turn)
        self.speed = 0.0
        self.cmd = np.zeros(3)

    def reset(self, s, policy):
        self.speed = 0.0
        self.cmd[:] = 0.0

    def update(self, s, inp: Input, policy):
        if inp.stick is not None:
            dz = lambda x: 0.0 if abs(x) < STICK_DEADZONE else x
            v, w = max(dz(inp.stick[0]), 0.0) * self.max_speed, -dz(inp.stick[1]) * self.max_turn
        else:
            for k in inp.presses:
                if k in ("up", "w"):
                    self.speed += SPEED_STEP
                elif k in ("down", "s"):
                    self.speed -= SPEED_STEP
                elif k == "space":
                    self.speed = 0.0
            self.speed = min(max(round(self.speed, 6), 0.0), self.max_speed)
            turn = (bool({"left", "a"} & inp.held)) - (bool({"right", "d"} & inp.held))
            v, w = self.speed, turn * self.max_turn
        self.cmd[:] = (min(max(v, 0.0), self.max_speed), 0.0,
                       min(max(w, -self.max_turn), self.max_turn))
        policy.twist = self.cmd.copy()

    def compute(self):
        return self.cmd


class GaitPhase:
    """The gait phase clock (gait_studio GaitCommand): the reference speed follows the
    commanded speed at `accel` m/s²; the phase advances at
    cadence0 * sqrt(max(v_ref, stand_ramp) / v0) cycles/s and holds while standing (v_ref 0,
    no turn). No time passes on the first step after a reset (the training env's reset
    path). Reads the twist_command term, so it must come after it."""

    def __init__(self, v0, cadence0, stand_ramp, accel, **_):
        self.v0, self.cadence0 = float(v0), float(cadence0)
        self.stand_ramp, self.accel = float(stand_ramp), float(accel)
        self.phase, self.v_ref, self.fresh = 0.0, 0.0, True

    def reset(self, s, policy):
        self.phase, self.v_ref, self.fresh = 0.0, 0.0, True

    def advance(self, want: float, turn: float, dt: float) -> None:
        want = min(max(want, 0.0), self.v0)
        step = self.accel * dt
        self.v_ref += min(max(want - self.v_ref, -step), step)
        v = min(max(self.v_ref, 0.0), self.v0)
        rate = self.cadence0 * math.sqrt(max(v, self.stand_ramp) / self.v0)
        if not (self.v_ref > 0 or turn != 0):
            rate = 0.0
        self.phase = (self.phase + rate * dt) % 1.0

    def update(self, s, inp, policy):
        self.advance(float(policy.twist[0]), float(policy.twist[2]),
                     0.0 if self.fresh else policy.dt)
        self.fresh = False

    def compute(self):
        a = 2 * math.pi * self.phase
        return np.array([math.sin(a), math.cos(a)])


TERMS = {"ang_vel_history": AngVelHistory, "gravity_history": GravityHistory,
         "joint_pos_rel_history": JointPosRelHistory, "joint_vel_history": JointVelHistory,
         "action_history": ActionHistory, "twist_command": TwistCommand,
         "gait_phase": GaitPhase}


# -- policy ------------------------------------------------------------------------------------

class DeployPolicy:
    """policy.yaml + policy.onnx: observations from measurements, actions, joint targets."""

    def __init__(self, export_dir: Path | str):
        import onnxruntime as ort
        import yaml

        d = Path(export_dir)
        self.cfg = cfg = yaml.safe_load((d / "policy.yaml").read_text())
        self.joint_names = list(cfg["joint_names"])
        per_joint = lambda key: np.array([cfg[key][n] for n in self.joint_names], float)
        self.default_pos = per_joint("default_joint_pos")
        self.kp, self.kd = per_joint("joint_kp"), per_joint("joint_kd")
        self.action_scale = np.array(cfg["action_scale"], float)
        lim = cfg["joint_limits"]
        self.q_min = np.array([lim[n][0] for n in self.joint_names])
        self.q_max = np.array([lim[n][1] for n in self.joint_names])
        self.dt = 1.0 / cfg["control_hz"]
        self.num_actions = len(self.action_scale)
        self.terms = {name: TERMS[t["type"]](**{k: v for k, v in t.items() if k != "type"})
                      for name, t in cfg["observation"].items()}
        self.session = ort.InferenceSession(str(d / "policy.onnx"),
                                            providers=["CPUExecutionProvider"])
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.twist = np.zeros(3)

    def reset(self, s: RobotState) -> None:
        self.last_action[:] = 0.0
        self.twist[:] = 0.0
        for t in self.terms.values():
            t.reset(s, self)

    def observe(self, s: RobotState, inp: Input) -> dict[str, np.ndarray]:
        for t in self.terms.values():
            t.update(s, inp, self)
        return {name: t.compute() for name, t in self.terms.items()}

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        x = np.concatenate(list(obs.values())).astype(np.float32)
        (a,) = self.session.run(None, {"policy": x})
        self.last_action = np.asarray(a, dtype=np.float32).reshape(-1)
        return self.last_action

    def target(self, action: np.ndarray) -> np.ndarray:
        return np.clip(self.default_pos + action * self.action_scale, self.q_min, self.q_max)


# -- modes and the loop --------------------------------------------------------------------------

class Controller:
    """damp / init / policy around a DeployPolicy. Starts in "damp". Entering "policy"
    ramps first (self.ramp counts RAMP_STEPS down to 0)."""

    def __init__(self, policy: DeployPolicy):
        self.policy = policy
        self.mode = "damp"
        self.init_from: np.ndarray | None = None
        self.init_t = 0.0
        self.ramp = 0
        self.ramp_from: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.sent: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.obs: dict[str, np.ndarray] = {}
        self.action = np.zeros(policy.num_actions)

    def set_mode(self, mode: str, s: RobotState) -> None:
        if mode not in ("damp", "init", "policy"):
            raise ValueError(mode)
        self.ramp = 0
        if mode == "init":
            self.init_from, self.init_t = np.array(s.joint_pos, float), 0.0
        if mode == "policy":
            self.policy.reset(s)
            p = self.policy
            self.ramp_from = self.sent or (np.array(s.joint_pos, float), 0 * p.kp, p.kd)
            self.ramp = RAMP_STEPS
        self.mode = mode

    def step(self, s: RobotState, inp: Input) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.sent = out = self._target(s, inp)
        return out

    def _target(self, s: RobotState, inp: Input):
        p = self.policy
        if self.mode == "policy":
            ramping = self.ramp > 0
            self.obs = p.observe(s, Input() if ramping else inp)  # speed 0 while ramping
            self.action = p.act(self.obs)
            q, kp, kd = p.target(self.action), p.kp, p.kd
            if ramping:
                a = 1.0 - self.ramp / RAMP_STEPS  # 0 on the first step, as tracking.py
                q0, kp0, kd0 = self.ramp_from
                q, kp, kd = (q0 + a * (q - q0), kp0 + a * (kp - kp0), kd0 + a * (kd - kd0))
                self.ramp -= 1
            return q, kp, kd
        if self.mode == "init":
            self.init_t = min(self.init_t + p.dt, INIT_SECONDS)
            a = self.init_t / INIT_SECONDS
            q = (1 - a) * self.init_from + a * p.default_pos
            return np.clip(q, p.q_min, p.q_max), p.kp, p.kd
        return np.array(s.joint_pos, float), np.zeros_like(p.kp), p.kd  # damp


MODE_MESSAGES = {
    "init": "Control mode set to init via {src}",
    "damp": "Control mode set to damp via {src}",
    "policy": f"Ramping current pose -> policy over {RAMP_STEPS * 0.02:.0f} s via {{src}}",
}
RAMP_DONE = "Ramp done: policy in control, w / up to walk"


def run(backend: Backend, ctl: Controller, events, until: float, on_step=None,
        log=print, sleep=time.sleep) -> None:
    """The fixed-rate loop. `events(t)` returns (mode or None, Input[, source]) for time t
    (s since the start; the source names who asked, for the log); `on_step(t, state, ctl)` is called after each step. Late steps are counted in
    ctl.overruns. No fresh state (backend.read() is None) after the first one: the robot
    is switched to "damp" on its last known state (ctl.stale counts those steps)."""
    dt = ctl.policy.dt
    t0 = time.perf_counter()
    k = 0
    ctl.overruns = ctl.stale = 0
    s = None
    while k * dt < until:
        t = k * dt
        fresh = backend.read()
        if fresh is None and s is not None:
            ctl.stale += 1
            if ctl.mode != "damp":
                log(f"t={t:.2f}s: no fresh robot state -> damp")
                ctl.set_mode("damp", s)
        if fresh is not None:
            s = fresh
            mode, inp, *src = events(t)
            if mode is not None and mode != ctl.mode:
                ctl.set_mode(mode, s)
                log(f"t={t:.2f}s: " + MODE_MESSAGES[mode].format(src=src[0] if src else "?"))
        if s is not None:
            ramping = ctl.ramp > 0
            q, kp, kd = ctl.step(s, inp if fresh is not None else Input())
            if ramping and ctl.ramp == 0 and ctl.mode == "policy":
                log(f"t={t:.2f}s: {RAMP_DONE}")
            backend.send(q, kp, kd)
            if on_step is not None:
                on_step(t, s, ctl)
        k += 1
        wait = t0 + k * dt - time.perf_counter()
        if wait > 0:
            sleep(wait)
        else:
            ctl.overruns += 1
