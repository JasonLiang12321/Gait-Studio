"""Leg odometry and "go to distance": walk a set distance straight ahead, closed loop.

LegOdometry -- the standard stance-foot method (the measurement model of e.g. the MIT Cheetah
and Pronto estimators, without their IMU-acceleration fusion):

    forward kinematics (robot.mjb and the encoders), with the pelvis at the origin turned by
    the IMU orientation, gives every sole point relative to the pelvis. A foot on the ground
    does not move, so the pelvis moved by minus what that foot's contact point moved:
    p += -(c_now - c_before), the same foot-fixed point at both instants.

The stance foot is the lower one (with STANCE_HYST of hysteresis); its contact point is its
lowest sole point (heel or toe). Heading is the IMU's yaw. It cannot see a foot that slips,
nor the IMU yaw's own drift (on the real G1, a fraction of a degree a minute at rest).
Position is relative to wherever it was last reset.

GoTo -- the distance layer. Execute(distance, speed) fixes the goal `distance` ahead of
(negative: behind) the pose measured then, along the heading then. Each control step it gives
the policy a speed / turn command, as a joystick would:

    v = sign * clip(sqrt(2 * DECEL * remaining), MIN_SPEED, speed)     (braking profile)
    w = K_YAW * (heading error + K_LAT * sideways error)                (stay on the line)

and stops (command 0) once within TOLERANCE, or past the goal. Any key, button or stick from
the driver, a mode change, the guard, a policy switch, an odometry switch or a stale topic
cancels it.

The pose it steers by can be switched at runtime (the viewers' Odometry dropdown): this leg
odometry, or a pose the robot's stack already publishes (ros_odom.TopicOdometry, a ROS 2
nav_msgs/Odometry topic such as /g1/odom).

Connected to:
    uses     runtime.py (Input, the twist term), robot.mjb from the export
    used by  robot.py (builds GoTo), runtime.Controller (update, command each step),
             goto_panel.py (requests, status); switches to ros_odom.TopicOdometry
"""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
STANCE_HYST = 0.005  # m: the other foot must be this much lower to become the stance foot

DECEL = 0.25  # m/s²: the braking profile (the gait clock eases its own speed at 0.5)
MIN_SPEED = 0.06  # m/s: the command while still short of the goal
TOLERANCE = 0.03  # m: arrived
K_YAW = 1.5  # rad/s per rad of heading error
K_LAT = 1.0  # rad of heading per m sideways off the line (capped at MAX_LAT_STEER)
MAX_LAT_STEER = 0.3  # rad
MAX_TURN_FRAC = 0.6  # of the policy's max_turn
STICK_DEADZONE = 0.1  # (runtime's): a stick past this is the driver taking over


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(quat) -> float:
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _twist_term(policy):
    """The policy's twist_command term (runtime.TwistCommand), or None."""
    return next((t for t in getattr(policy, "terms", {}).values() if hasattr(t, "max_turn")),
                None)


class LegOdometry:
    """Pelvis position (x, y, z, world-aligned, from the last reset) and yaw (the IMU's)."""

    def __init__(self, model_path: Path | str, joint_names):
        import mujoco

        self.mj = mj = mujoco
        self.m = m = mj.MjModel.from_binary_path(str(model_path))
        self.d = mj.MjData(m)
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in joint_names]
        self.qadr = m.jnt_qposadr[jid]
        feet = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"robot/{n}") for n in FEET]
        # the sole: the feet's collision capsules (their two ends: heel ... toe)
        self.soles = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b
                       and m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE
                       and m.geom_contype[g] | m.geom_conaffinity[g]] for b in feet]
        if not all(self.soles):
            raise ValueError(f"{model_path}: no sole capsules on {FEET}")
        self.reset()

    @classmethod
    def from_export(cls, export_dir: Path | str, joint_names) -> LegOdometry:
        return cls(Path(export_dir) / "robot.mjb", joint_names)

    def reset(self) -> None:
        self.pos = np.zeros(3)
        self.yaw = 0.0
        self.stance: int | None = None  # 0 left, 1 right
        self._last: np.ndarray | None = None  # the stance contact point, pelvis-relative
        self._point: tuple[int, int] | None = None  # (geom, end) of that point
        self.steps = 0

    def _sole_points(self, foot: int) -> list[tuple[tuple[int, int], np.ndarray]]:
        d, m = self.d, self.m
        out = []
        for g in self.soles[foot]:
            axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g, 1]
            out.append(((g, 0), d.geom_xpos[g] - axis))
            out.append(((g, 1), d.geom_xpos[g] + axis))
        return out

    def update(self, joint_pos, quat) -> None:
        m, d, mj = self.m, self.d, self.mj
        d.qpos[:3] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = joint_pos
        mj.mj_kinematics(m, d)
        self.yaw = yaw_of(quat)
        pts = [self._sole_points(f) for f in (0, 1)]
        low = [min(p[2] for _, p in pts[f]) for f in (0, 1)]
        if self.stance is None:
            self.stance = int(low[1] < low[0])
        elif low[1 - self.stance] < low[self.stance] - STANCE_HYST:
            self.stance = 1 - self.stance
        # the same foot-fixed point now and before: its motion relative to the pelvis
        if self._point is not None and self._last is not None:
            now = dict(pts[0] + pts[1]).get(self._point)
            if now is not None:
                self.pos -= now - self._last
        key, c = min(pts[self.stance], key=lambda kp: kp[1][2])  # the contact point now
        self._point, self._last = key, c.copy()
        self.steps += 1

    def pose(self) -> tuple[float, float, float]:
        return float(self.pos[0]), float(self.pos[1]), self.yaw

    def problem(self) -> str | None:  # (always usable)
        return None


LEG = "leg odometry"


class GoTo:
    """The distance layer (module doc). `request()` from any thread (the viewers);
    `command()` from the control loop.

    Odometry sources: LEG (LegOdometry) and any others given, by name (ros_odom.TopicOdometry,
    e.g. "/g1/odom": the stack's own estimate). Every source is updated every step; the
    selected one drives (request(source=name), at any time: a go-to under way is cancelled,
    the two frames differ). A source with a problem() (a silent or stale topic) cannot be
    selected for a start, and cancels a go-to under way (command 0)."""

    def __init__(self, odom: LegOdometry, others: dict | None = None, source: str = LEG):
        self.sources = {LEG: odom, **(others or {})}
        if source not in self.sources:
            raise ValueError(f"odometry source {source!r}: not one of {list(self.sources)}")
        self.source = source
        self._lock = threading.Lock()
        self._asks: list[dict] = []
        self.state = "idle"  # idle / running / arrived / cancelled / refused
        self.note = ""
        self.id = 0  # counts executes (the sim viewer's ground truth follows it)
        self.goal = self.start = None
        self.distance = self.speed = 0.0
        self.remaining = self.lateral = 0.0
        self.travelled = 0.0

    @property
    def odom(self):
        """The selected odometry source."""
        return self.sources[self.source]

    # -- the viewers' side -----------------------------------------------------------------
    def request(self, distance: float | None = None, speed: float | None = None,
                stop: bool = False, source: str | None = None) -> None:
        with self._lock:
            if source is not None:
                self._asks.append({"source": str(source)})
            if stop:
                self._asks.append({"stop": True})
            elif distance is not None:
                self._asks.append({"distance": float(distance), "speed": float(speed)})

    def cancel(self, why: str) -> None:
        """From the control loop's own thread (mode change, guard, switch)."""
        if self.state == "running":
            self.state, self.note = "cancelled", why

    # -- the control loop's side -------------------------------------------------------------
    def update(self, s) -> None:
        for src in self.sources.values():
            src.update(s.joint_pos, s.quat)

    def command(self, inp, policy, ready: bool, why_not: str = ""):
        """The Input the policy gets this step: the driver's, or the go-to's twist."""
        from gait_robot.runtime import Input

        with self._lock:
            asks, self._asks = self._asks, []
        for ask in asks:
            if "source" in ask:
                self._select(ask["source"])
            elif ask.get("stop"):
                self.cancel("stopped")
            elif not ready:
                self.state, self.note = "refused", why_not or "not walking"
            else:
                self._start(ask["distance"], ask["speed"], policy)
        if self.state != "running":
            return inp
        if inp.presses or inp.held or (inp.stick is not None
                                       and max(map(abs, inp.stick)) > STICK_DEADZONE):
            self.cancel("driver took over")
            return inp
        why = self.odom.problem()
        if why:  # lost the odometry: stand
            self.cancel(why)
            return Input(twist=(0.0, 0.0))
        return Input(twist=self._twist(policy))

    def _select(self, name: str) -> None:
        if name not in self.sources:
            self.note = f"no odometry {name!r} (have: {', '.join(self.sources)})"
            if self.state != "running":
                self.state = "refused"
            return
        if name != self.source:
            self.cancel("odometry switched")
            self.source = name
            self.start = None  # (its figures stay as they were: the new frame is another)

    def _start(self, distance: float, speed: float, policy) -> None:
        tw = _twist_term(policy)
        top = (tw.max_speed if distance >= 0 else tw.max_back_speed) if tw else 0.0
        if top <= 0:
            self.state, self.note = "refused", "this policy does not walk backwards"
            return
        why = self.odom.problem()
        if why:
            self.state, self.note = "refused", why
            return
        x, y, yaw = self.odom.pose()
        self.start = (x, y, yaw)
        self.goal = (x + distance * math.cos(yaw), y + distance * math.sin(yaw))
        self.distance, self.speed = distance, min(max(abs(speed), MIN_SPEED), top)
        self.remaining, self.lateral, self.travelled = abs(distance), 0.0, 0.0
        self.state, self.note = "running", ""
        self.id += 1
        if abs(distance) < TOLERANCE:
            self.state, self.note = "arrived", ""

    def _measure(self) -> None:
        """remaining (along the line, signed toward the goal), lateral, travelled."""
        if self.start is None:
            return
        x, y, _ = self.odom.pose()
        x0, y0, yaw0 = self.start
        h = np.array([math.cos(yaw0), math.sin(yaw0)])
        e = np.array(self.goal) - (x, y)
        sign = 1.0 if self.distance >= 0 else -1.0
        self.remaining = float(e @ h) * sign
        self.lateral = float(h[0] * e[1] - h[1] * e[0])  # + : the line is to the left
        self.travelled = float(np.array([x - x0, y - y0]) @ h)

    def _twist(self, policy) -> tuple[float, float]:
        self._measure()
        yaw, yaw0 = self.odom.pose()[2], self.start[2]
        sign = 1.0 if self.distance >= 0 else -1.0
        along = self.remaining
        if along < TOLERANCE:
            self.state, self.note = "arrived", ""
            return 0.0, 0.0
        v = min(max(math.sqrt(2 * DECEL * along), MIN_SPEED), self.speed)
        steer = max(-MAX_LAT_STEER, min(MAX_LAT_STEER, K_LAT * self.lateral)) * sign
        tw = _twist_term(policy)
        w_max = MAX_TURN_FRAC * (tw.max_turn if tw else 0.0)
        w = max(-w_max, min(w_max, K_YAW * _wrap(yaw0 + steer - yaw)))
        return sign * v, w

    def status(self) -> dict:
        """(after the goal: still measured, so an overshoot shows)"""
        if self.state != "running":
            self._measure()
        x, y, yaw = self.odom.pose()
        info = getattr(self.odom, "info", None)
        return {"state": self.state, "note": self.note, "id": self.id,
                "source": self.source, "sources": list(self.sources),
                "source_info": info() if info else None,
                "distance": self.distance, "speed": self.speed,
                "remaining": self.remaining, "lateral": self.lateral,
                "travelled": self.travelled,
                "odom": [x, y, math.degrees(yaw)],
                "stance": "LR"[self.odom.stance] if self.odom.stance is not None else "-"}
