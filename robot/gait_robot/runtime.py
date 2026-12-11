"""The deploy loop for an exported policy (gait-export's policy.onnx + policy.yaml).

Every control step (50 Hz):

    state   <- backend.read()                 joint angles / velocities, pelvis IMU
    obs     <- the policy.yaml terms           each one rebuilds a training observation term
    action  <- policy.onnx(obs)
    target  <- default pose + action * action scale, clipped to the joint range
    backend.send(target, kp, kd)              the motors' PD does the rest

Modes (Controller): "damp" (no stiffness, damping only: the robot sags; the start and the
safe stop), "init" (to the default pose over INIT_STEPS, as ~/sim2real's tracking.py "i":
each step from the pose measured then, q + (default - q) * progress) and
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

INIT_STEPS = 100  # "init": progress 0 -> 1 over 2 s, then holds (tracking.py's "i")
RAMP_STEPS = 100  # "policy": held command -> the policy's, over 2 s (tracking.py's "m")
# The guard: joint speeds only -> "damp". Normal walking and stopping (sim, ~400 s): up to
# 7.9 rad/s. Lifted or dropped mid-policy the flailing builds over ~0.4 s to 11-23 rad/s
# (tripped at +0.46 / +0.54 s); on a fallen robot 37-41 rad/s.
GUARD_WINDOW = 10  # steps (0.2 s)
GUARD_SPEED, GUARD_SPEED_N = 12.0, 2  # rad/s, any joint, in this many of the last GUARD_WINDOW
ENTRY_TILT_DEG = 30.0  # "policy" refused while tilted more than this (fallen)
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
    twist: tuple[float, float] | None = None  # (m/s, rad/s) as is: the go-to layer (odometry.py)


class Backend(Protocol):
    def read(self) -> RobotState | None: ...
    def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None: ...
    def close(self) -> None: ...


def projected_gravity(quat: np.ndarray) -> np.ndarray:
    """(0, 0, -1) in the body frame of a w x y z quaternion."""
    w, x, y, z = quat
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


# -- observation terms -----------------------------------------------------------------------

def tilt_deg(quat: np.ndarray) -> float:
    """The pelvis's tilt from upright (degrees), from its quaternion."""
    gz = projected_gravity(np.asarray(quat, dtype=np.float64))[2]
    return math.degrees(math.acos(max(-1.0, min(1.0, -gz))))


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
    """(forward speed, 0, yaw rate), clamped to the trained range: -max_back_speed (walking
    backwards, a policy trained with it; 0 in older exports) to max_speed.
    Keys: e / up and q / down step the set speed -- a magnitude, 0 .. max_speed -- by
    SPEED_STEP (kept, also across mode changes); w held walks forward at it, s held walks
    backwards at it (capped at max_back_speed: `back_capped`), neither (or both) stands;
    space sets it to 0; left / a and right / d turn while held. A joystick: left stick
    forward / back is the speed (proportional), right stick sideways turns."""

    def __init__(self, max_speed, max_turn, max_back_speed=0.0, **_):
        self.max_speed, self.max_turn = float(max_speed), float(max_turn)
        self.max_back_speed = float(max_back_speed)
        self.speed = 0.0  # the set speed (magnitude)
        self.back_capped = False  # asked to walk backwards at or past max_back_speed
        self.cmd = np.zeros(3)

    def reset(self, s, policy):  # the set speed is kept: nothing moves until w / s is held
        self.cmd[:] = 0.0
        self.back_capped = False

    def update(self, s, inp: Input, policy):
        if inp.twist is not None:
            want, w = inp.twist
        elif inp.stick is not None:
            dz = lambda x: 0.0 if abs(x) < STICK_DEADZONE else x
            x = dz(inp.stick[0])
            want = x * (self.max_speed if x >= 0 else self.max_back_speed)
            if x < 0 and self.max_back_speed <= 0:
                want = -1.0  # pushed back, no backwards: at the cap (0)
            w = -dz(inp.stick[1]) * self.max_turn
        else:
            for k in inp.presses:
                if k in ("up", "e"):
                    self.speed += SPEED_STEP
                elif k in ("down", "q"):
                    self.speed -= SPEED_STEP
                elif k == "space":
                    self.speed = 0.0
            self.speed = min(max(round(self.speed, 6), 0.0), self.max_speed)
            turn = (bool({"left", "a"} & inp.held)) - (bool({"right", "d"} & inp.held))
            drive = ("w" in inp.held) - ("s" in inp.held)
            want, w = self.speed * drive, turn * self.max_turn
        self.back_capped = want < 0 and -want >= self.max_back_speed - 1e-9
        self.cmd[:] = (min(max(want, -self.max_back_speed), self.max_speed), 0.0,
                       min(max(w, -self.max_turn), self.max_turn))
        policy.twist = self.cmd.copy()

    def compute(self):
        return self.cmd


class GaitPhase:
    """The gait phase clock (gait_studio GaitCommand): the signed reference speed follows the
    commanded speed (-back_speed .. v0) at `accel` m/s²; the phase advances at
    cadence0 * sqrt(max(|v_ref|, stand_ramp) / v0) cycles/s -- backwards while v_ref < 0 (the
    export with time reversed; at 0 the last direction is kept) -- and holds while standing
    (v_ref 0, no turn). No time passes on the first step after a reset (the training env's
    reset path). Reads the twist_command term, so it must come after it."""

    def __init__(self, v0, cadence0, stand_ramp, accel, back_speed=0.0, **_):
        self.v0, self.cadence0 = float(v0), float(cadence0)
        self.stand_ramp, self.accel = float(stand_ramp), float(accel)
        self.back_speed = float(back_speed)
        self.reset(None, None)

    def reset(self, s, policy):
        self.phase, self.v_ref, self.direction, self.fresh = 0.0, np.float32(0.0), 1.0, True

    def advance(self, want: float, turn: float, dt: float) -> None:
        # float32, as training's tensors: easing from -0.4 to 0 in 0.01 steps lands exactly
        # on 0 in float64 but a hair short in float32, one more clock step in training
        f = np.float32
        want = f(min(max(want, -self.back_speed), self.v0))
        step = f(self.accel) * f(dt)
        self.v_ref = f(self.v_ref + np.clip(want - f(self.v_ref), -step, step))
        if self.v_ref != 0.0:
            self.direction = 1.0 if self.v_ref > 0 else -1.0
        v = min(abs(self.v_ref), self.v0)
        rate = self.cadence0 * math.sqrt(max(v, self.stand_ramp) / self.v0)
        if not (v > 0 or turn != 0):
            rate = 0.0
        self.phase = (self.phase + self.direction * rate * dt) % 1.0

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

PERF_WINDOW = 100  # steps per timing report (2 s), as ~/sim2real's base_policy
PERF_KEYS = ("read state", "inputs", "observe", "policy", "control", "send", "total", "period")


class Perf:
    """The control loop's timing breakdown, as ~/sim2real's base_policy perf_dict: each part's
    mean and max (ms) over the last PERF_WINDOW steps, in `report`. "control" is the
    controller's step without the observation and the policy (reported apart), "total" the
    whole step without the wait, "period" the time from one step's start to the next."""

    def __init__(self):
        self.report: dict[str, tuple[float, float]] = {}
        self.steps = 0
        self._sums: dict[str, list[float]] = {}
        self._step: dict[str, float] = {}
        self._t0 = self._prev_t0 = None

    def time(self, key: str):
        perf = self

        class _Timer:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *exc):
                perf._step[key] = perf._step.get(key, 0.0) + time.perf_counter() - self.t

        return _Timer()

    def start_step(self) -> None:
        self._t0 = time.perf_counter()
        if self._prev_t0 is not None:
            self._step["period"] = self._t0 - self._prev_t0
        self._prev_t0 = self._t0

    def end_step(self) -> None:
        st = self._step
        st["total"] = time.perf_counter() - self._t0
        st["control"] = st.get("control", 0.0) - st.get("observe", 0.0) - st.get("policy", 0.0)
        for k, v in st.items():
            acc = self._sums.setdefault(k, [0.0, 0.0, 0])
            acc[0] += v
            acc[1] = max(acc[1], v)
            acc[2] += 1
        self._step = {}
        self.steps += 1
        if self.steps % PERF_WINDOW == 0:
            self.report = {k: (1e3 * a[0] / a[2], 1e3 * a[1]) for k, a in self._sums.items()}
            self._sums = {}


ARM_KEYS = ("shoulder", "elbow", "wrist")
ARM_RATE = 2.0  # rad/s: the most a decoupled arm target moves
ARM_BLEND_S = 1.0  # s to hand the arms over (policy -> sliders) and back


def arm_joints(joint_names) -> list[int]:
    """The 14 arm joints (shoulder, elbow, wrist), in policy order."""
    return [i for i, n in enumerate(joint_names) if any(k in n for k in ARM_KEYS)]


class ArmOverride:
    """Decoupled arms (a simple decoupled whole-body control): in policy mode the arm joints'
    targets come from the viewer's sliders instead of the policy. The policy itself runs
    unchanged: same observations (it measures the arms wherever they are), its own actions.

    request(on, q) is thread-safe (the viewers call it); apply() runs in the control loop:
    the hand-over weight moves 0 <-> 1 over ARM_BLEND_S, the arm target moves toward the
    sliders at most ARM_RATE rad/s, clipped to the joint limits."""

    def __init__(self, policy: DeployPolicy):
        import threading

        names = list(getattr(policy, "joint_names", ()))  # (none: no arms to take)
        self.idx = np.array(arm_joints(names), int)
        self.names = [names[i] for i in self.idx]
        self.lo, self.hi = policy.q_min[self.idx], policy.q_max[self.idx]
        self.want = np.asarray(policy.default_pos, float)[self.idx].copy()  # the sliders
        self.cur: np.ndarray | None = None  # the arm target sent (rate-limited)
        self.on = False
        self.mask = False  # show the policy its own arm targets instead of the measured arms
        self.weight = 0.0
        self._lock = threading.Lock()

    def request(self, on: bool | None = None, q=None, mask: bool | None = None) -> None:
        """on: decouple the arms or give them back; q: {joint name: rad} (or all, in order);
        mask: the policy sees its own arm targets, not the measured arms (masked())."""
        with self._lock:
            if on is not None:
                self.on = bool(on)
            if mask is not None:
                self.mask = bool(mask)
            if q is not None:
                if isinstance(q, dict):
                    for n, v in q.items():
                        if n in self.names:
                            self.want[self.names.index(n)] = float(v)
                else:
                    self.want[:] = np.asarray(q, float)
                self.want[:] = np.clip(self.want, self.lo, self.hi)

    def restart(self) -> None:
        """Entering policy mode: the hand-over starts again from the policy's arms."""
        self.weight, self.cur = 0.0, None

    def apply(self, q: np.ndarray, dt: float) -> np.ndarray:
        if not len(self.idx):
            return q
        with self._lock:
            on, want = self.on, self.want.copy()
        step = dt / ARM_BLEND_S
        self.weight = min(self.weight + step, 1.0) if on else max(self.weight - step, 0.0)
        pol = q[self.idx]
        if self.cur is None or self.weight == 0.0:
            self.cur = pol.copy()  # follow the policy while handed back
            if self.weight == 0.0:
                return q
        self.cur = self.cur + np.clip(want - self.cur, -ARM_RATE * dt, ARM_RATE * dt)
        out = q.copy()
        out[self.idx] = np.clip(pol + self.weight * (self.cur - pol), self.lo, self.hi)
        return out

    def masked(self, s: RobotState, policy_q: np.ndarray | None) -> RobotState:
        """What the policy is shown with the mask on: the arm joints where it last wanted them
        (its own target, policy_q) at rest, blended in with the hand-over weight -- arm
        poses it never saw in training otherwise throw its legs off. The guard, the viewer
        and the recording keep the measured state."""
        with self._lock:
            mask = self.mask
        if not mask or self.weight == 0.0 or policy_q is None or not len(self.idx):
            return s
        w, i = self.weight, self.idx
        pos, vel = np.array(s.joint_pos, float), np.array(s.joint_vel, float)
        pos[i] += w * (np.asarray(policy_q, float)[i] - pos[i])
        vel[i] *= 1.0 - w
        return RobotState(pos, vel, s.quat, s.gyro)

    def status(self) -> dict:
        with self._lock:
            return {"on": self.on, "mask": self.mask, "weight": self.weight,
                    "want": self.want.tolist()}


class Controller:
    """damp / init / policy around a DeployPolicy. Starts in "damp". Entering "policy"
    ramps first (self.ramp counts RAMP_STEPS down to 0).

    preview: in damp and init the policy runs too, on the same measurements, but nothing
    it says is sent -- self.policy_q is the pose it would command (the viewer's ghost), to
    check it before handing it the robot. In policy mode policy_q is its actual target
    (before the ramp's blend)."""

    def __init__(self, policy: DeployPolicy, preview: bool = False):
        self.policy = policy
        self.preview = preview
        self.mode = "damp"
        self.init_count = 0
        self.ramp = 0
        self.ramp_from: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.sent: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.obs: dict[str, np.ndarray] = {}
        self.action = np.zeros(policy.num_actions)
        self.policy_q: np.ndarray | None = None
        self._preview_fresh = True
        self.overruns = self.stale = 0
        self._hist: list[bool] = []  # joint speed over GUARD_SPEED, the last steps
        self.tripped: str | None = None  # the guard's last reason (for the log / viewer)
        self.trip_new = False  # tripped on the last step
        self.perf = Perf()  # the loop's timing breakdown (as ~/sim2real's perf_dict)
        self.arms = ArmOverride(policy)  # decoupled arms (the viewers' sliders)
        self.goto = None  # odometry.GoTo: walk a set distance (the viewers' Go to distance)

    def set_mode(self, mode: str, s: RobotState) -> None:
        if mode not in ("damp", "init", "policy"):
            raise ValueError(mode)
        self.ramp = 0
        if self.goto is not None:
            self.goto.cancel(f"mode {mode}")
        if mode == "init":
            self.init_count = 0
        self._hist = []
        if mode == "policy":
            self.tripped = None
            self.policy.reset(s)
            p = self.policy
            self.ramp_from = self.sent or (np.array(s.joint_pos, float), 0 * p.kp, p.kd)
            self.ramp = RAMP_STEPS
            self.arms.restart()
        else:
            self._preview_fresh = True  # the preview starts over, as an episode would
        self.mode = mode

    def step(self, s: RobotState, inp: Input) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.trip_new = False
        if self.goto is not None:
            self.goto.update(s)  # leg odometry, every step
        out = self._target(s, inp)
        if self.mode == "policy":
            why = self._guard(s)
            if why:  # this step's command is not sent: damping instead
                if self.goto is not None:
                    self.goto.cancel("guard")
                self.tripped, self.trip_new = why, True
                self.set_mode("damp", s)
                out = self._target(s, Input())
        self.sent = out
        return out

    def _guard(self, s: RobotState) -> str | None:
        v = np.abs(s.joint_vel)
        self._hist = [*self._hist[-(GUARD_WINDOW - 1):], bool(v.max() > GUARD_SPEED)]
        if sum(self._hist) >= GUARD_SPEED_N:
            return (f"joint speed {v.max():.1f} rad/s ({self.policy.joint_names[int(v.argmax())]}"
                    f"): > {GUARD_SPEED:g} in {GUARD_SPEED_N} of the last {GUARD_WINDOW} steps")
        return None

    def refuse_policy(self, s: RobotState) -> str | None:
        """Why "policy" must not start now, or None."""
        tilt = tilt_deg(s.quat)
        if tilt > ENTRY_TILT_DEG:
            return f"tilted {tilt:.0f}° (> {ENTRY_TILT_DEG:g}°): fallen?"
        return None

    def _preview(self, s: RobotState) -> None:
        """The policy on the current measurements, speed 0; never sent. A failure here only
        stops the preview."""
        p = self.policy
        try:
            if self._preview_fresh:
                p.reset(s)
                self._preview_fresh = False
            with self.perf.time("observe"):
                self.obs = p.observe(s, Input())
            with self.perf.time("policy"):
                self.action = p.act(self.obs)
            self.policy_q = p.target(self.action)
        except Exception as e:  # noqa: BLE001 -- the robot's own mode must go on
            self.preview = False
            self.policy_q = None
            print(f"policy preview stopped: {e!r}\r")

    def _target(self, s: RobotState, inp: Input):
        p = self.policy
        if self.goto is not None:  # walk a set distance: its twist instead of the driver's
            why = ("" if self.mode == "policy" and self.ramp == 0 else
                   "ramping" if self.mode == "policy" else f"mode {self.mode}: start policy")
            inp = self.goto.command(inp, p, ready=not why, why_not=why)
        if self.mode == "policy":
            ramping = self.ramp > 0
            with self.perf.time("observe"):
                seen = self.arms.masked(s, self.policy_q)  # (decoupled arms, mask on)
                self.obs = p.observe(seen, Input() if ramping else inp)  # speed 0 while ramping
            with self.perf.time("policy"):
                self.action = p.act(self.obs)
            self.policy_q = q = p.target(self.action)
            kp, kd = p.kp, p.kd
            if ramping:
                a = 1.0 - self.ramp / RAMP_STEPS  # 0 on the first step, as tracking.py
                q0, kp0, kd0 = self.ramp_from
                q, kp, kd = (q0 + a * (q - q0), kp0 + a * (kp - kp0), kd0 + a * (kd - kd0))
                self.ramp -= 1
            return self.arms.apply(q, p.dt), kp, kd
        if self.preview:
            self._preview(s)
        if self.mode == "init":
            # tracking.py's get_init_target: from the measured pose, not the start pose --
            # a target that never trails far behind a sagging joint, and reaches the
            # default pose itself once progress is 1
            a = min(self.init_count, INIT_STEPS) / INIT_STEPS
            self.init_count += 1
            q = np.asarray(s.joint_pos, float)
            q = q + (p.default_pos - q) * a
            return np.clip(q, p.q_min, p.q_max), p.kp, p.kd
        return np.array(s.joint_pos, float), np.zeros_like(p.kp), p.kd  # damp


MODE_MESSAGES = {
    "init": "Control mode set to init via {src}",
    "damp": "Control mode set to damp via {src}",
    "policy": f"Ramping current pose -> policy over {RAMP_STEPS * 0.02:.0f} s via {{src}}",
}
RAMP_DONE = "Ramp done: policy in control, hold w to walk (q / e: speed)"
WATCHDOG_SECONDS = 0.1  # a control step taking longer than this: damping, from a thread


class _Watchdog:
    """If the control loop stops stepping (a hung inference, a stuck read) for
    WATCHDOG_SECONDS while not damping, this thread sends damping itself, every control
    period, and trips: the loop goes to damp as soon as it runs again."""

    def __init__(self, backend: Backend, ctl: Controller, limit: float, log):
        import threading

        self.backend, self.ctl, self.limit, self.log = backend, ctl, limit, log
        self.lock = threading.Lock()  # one send at a time (the loop's or this thread's)
        self.beat_t = time.monotonic()
        self.tripped = False
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def beat(self) -> None:
        self.beat_t = time.monotonic()

    def send(self, q, kp, kd) -> None:
        with self.lock:
            self.backend.send(q, kp, kd)

    def _watch(self) -> None:
        ctl = self.ctl
        while not self._stop.wait(ctl.policy.dt / 2):
            late = time.monotonic() - self.beat_t
            if late < self.limit or ctl.sent is None:
                continue
            if not self.tripped and ctl.mode != "damp":
                self.tripped = True
                self.log(f"control loop stalled {late:.2f} s -> damp (watchdog)")
            if self.tripped:
                q = ctl.sent[0]
                self.send(q, np.zeros_like(ctl.policy.kp), ctl.policy.kd)

    def stop(self) -> None:
        self._stop.set()


def run(backend: Backend, ctl: Controller, events, until: float, on_step=None,
        log=print, sleep=time.sleep, watchdog: float | None = WATCHDOG_SECONDS) -> None:
    """The fixed-rate loop. `events(t)` returns (mode or None, Input[, source]) for time t
    (s since the start; the source names who asked, for the log); `on_step(t, state, ctl)`
    is called after each step. Late steps are counted in ctl.overruns.

    Stops, whatever the policy is doing: "init" and "damp" act on the next step ("init"
    always restarts its 2 s blend from the pose measured then); no fresh state
    (backend.read() is None) after the first one: "damp" on the last known state
    (ctl.stale counts those steps); the loop itself stalled: the watchdog damps."""
    dt = ctl.policy.dt
    t0 = time.perf_counter()
    k = 0
    ctl.overruns = ctl.stale = 0
    s = None
    wd = _Watchdog(backend, ctl, watchdog, log) if watchdog else None
    send = wd.send if wd else backend.send
    try:
        perf = ctl.perf
        while k * dt < until:
            t = k * dt
            if wd:
                wd.beat()
            perf.start_step()
            with perf.time("read state"):
                fresh = backend.read()
            if fresh is None and s is not None:
                ctl.stale += 1
                if ctl.mode != "damp":
                    age = getattr(backend, "state_age", None)
                    since = f" (last state {1000 * age():.0f} ms ago)" if age else ""
                    log(f"t={t:.2f}s: no fresh robot state{since} -> damp")
                    ctl.set_mode("damp", s)
            if fresh is not None:
                s = fresh
                with perf.time("inputs"):
                    mode, inp, *src = events(t)
                if mode is not None and (mode != ctl.mode or mode == "init"):
                    why = ctl.refuse_policy(s) if mode == "policy" else None
                    if why:
                        log(f"t={t:.2f}s: policy refused: {why}")
                    else:
                        ctl.set_mode(mode, s)
                        log(f"t={t:.2f}s: " + MODE_MESSAGES[mode].format(src=src[0] if src else "?"))
            if s is not None:
                ramping = ctl.ramp > 0
                with perf.time("control"):  # observe and policy are reported apart
                    q, kp, kd = ctl.step(s, inp if fresh is not None else Input())
                if wd and wd.tripped:  # stalled meanwhile: damp, not the stale step's command
                    wd.tripped = False
                    ctl.set_mode("damp", s)
                    q, kp, kd = ctl.step(s, Input())
                elif ctl.trip_new:
                    log(f"t={t:.2f}s: GUARD -> damp: {ctl.tripped}")
                elif ramping and ctl.ramp == 0 and ctl.mode == "policy":
                    log(f"t={t:.2f}s: {RAMP_DONE}")
                with perf.time("send"):
                    send(q, kp, kd)
                perf.end_step()
                if on_step is not None:
                    on_step(t, s, ctl)
            k += 1
            wait = t0 + k * dt - time.perf_counter()
            if wait > 0:
                sleep(wait)
            else:
                ctl.overruns += 1
    finally:
        if wd:
            wd.stop()
