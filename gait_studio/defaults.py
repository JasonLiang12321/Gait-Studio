"""The built-in default gait: a working G1 walk to start editing from, instead of a blank pose.

The feet are planned on the floor first -- heel strike, foot flat, toe push-off, no slip --
then each key pose's legs are solved to reach them (ik.LimbIK). The pelvis and upper body
follow simple symmetric formulas, so the right step is exactly the left step half a cycle
later, mirrored.

Connected to:
    uses     ik.py (solves the legs), robot.py (the G1 model), engine.py + gait.py (the motion
             format and timing it fills in)
    used by  app.py, editor.py (the gait to start from); writes gaits/default.yaml


Entry point:
    uv run python -m gait_studio.defaults        rewrites gaits/default.yaml
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from gait_studio.g1 import JOINT_INDEX, SIDES
from gait_studio.gait import (Anchor, Gait, Keyframe, Timing, contact_state, foot_offset,
                              MOTION, WALK_SPEED, key_pose_phases, save)
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot, mat_from_quat, quat_from_rpy

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "gaits" / "default.yaml"



@dataclasses.dataclass(frozen=True)
class StyleParams:
    name: str
    speed: float
    cadence: float
    timing: Timing
    pelvis_z: float
    bob: float  # pelvis height amplitude (lowest at "down", highest at "up")
    sway: float  # lateral pelvis amplitude, toward the stance foot
    pelvis_pitch: float  # forward lean
    pelvis_yaw: float  # pelvic rotation amplitude (counter-rotated by the waist)
    clearance: float  # swing sole-centre lift
    arm_swing: float  # shoulder pitch amplitude


DEFAULT_STYLES = (
    StyleParams("in_place", 0.0, 0.9, Timing.flat(liftoff=0.62), 0.755, 0.004, 0.035,
                0.02, 0.0, 0.06, 0.06),
    StyleParams("slow", 0.35, 0.85,
                Timing(liftoff=0.62, foot_flat=0.06, heel_off=0.46, heel_strike_angle=0.08,
                       toe_off_angle=0.15),
                0.75, 0.008, 0.03, 0.04, 0.05, 0.07, 0.18),
    StyleParams("walk", 0.7, 0.95,
                Timing(liftoff=0.6, foot_flat=0.06, heel_off=0.42, heel_strike_angle=0.15,
                       toe_off_angle=0.3),
                0.735, 0.012, 0.022, 0.06, 0.08, 0.08, 0.3),
)


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s)


class FootPlanner:
    """World-frame foot plan for one anchor. Positions are for the pelvis track x = L*phi."""

    def __init__(self, robot: Robot, p: StyleParams, nominal_sole: dict[str, np.ndarray]):
        self.robot, self.p = robot, p
        self.L = p.speed / p.cadence
        self.nominal = nominal_sole  # sole-centre position relative to pelvis, neutral stance

    def _stance(self, side: str, u: float, cycle_x: float):
        """(pivot, pivot_world, rot) for local phase u during stance."""
        fg, t = self.robot.foot[side], self.p.timing
        c = contact_state(t, u + foot_offset(side), side)
        sole_x = cycle_x + self.L * t.liftoff / 2 + self.nominal[side][0]
        sole_flat = np.array([sole_x, self.nominal[side][1], 0.0])
        origin_flat = sole_flat - fg.sole  # flat foot: identity rotation
        pivot_world = origin_flat + fg.pivot_local(c.pivot)
        return c.pivot, pivot_world, mat_from_quat(quat_from_rpy(0, c.sole_pitch, 0)), c.sole_pitch

    def foot_target(self, side: str, phase: float):
        """(ik_pivot, target_pos, target_quat, in_contact) for this foot at gait phase."""
        fg, t = self.robot.foot[side], self.p.timing
        u = (phase - foot_offset(side)) % 1.0
        cycle_x = self.L * (phase - u)  # pelvis x at this foot's last touchdown
        if u < t.liftoff:
            pivot, pw, _, pitch = self._stance(side, u, cycle_x)
            return pivot, pw, quat_from_rpy(0, pitch, 0), True
        # Swing: interpolate sole centre + pitch from liftoff pose to next touchdown pose.
        def sole_pose(uu, cx):
            pivot, pw, rot, pitch = self._stance(side, uu, cx)
            origin = fg.origin_from_point(fg.pivot_local(pivot), pw, rot)
            return fg.point_world(fg.sole, origin, rot), pitch
        p0, a0 = sole_pose(t.liftoff - 1e-9, cycle_x)
        p1, a1 = sole_pose(0.0, cycle_x + self.L)
        s = (u - t.liftoff) / (1.0 - t.liftoff)
        k = min_jerk(s)
        pos = p0 + (p1 - p0) * k
        pos[2] += self.p.clearance * np.sin(np.pi * s) ** 2
        pitch = a0 + (a1 - a0) * k
        return "sole", pos, quat_from_rpy(0, pitch, 0), False


def pelvis_offset(p: StyleParams, phase: float) -> np.ndarray:
    # lowest at "down" (back foot lifts off), highest half a step later
    z = p.pelvis_z - p.bob * np.cos(4 * np.pi * (phase - p.timing.double_support))
    y = p.sway * np.sin(2 * np.pi * phase)
    yaw = -p.pelvis_yaw * np.cos(2 * np.pi * phase)
    return np.array([0.0, y, z, 0.0, p.pelvis_pitch, yaw])


def upper_body(robot: Robot, p: StyleParams, phase: float, q: np.ndarray) -> np.ndarray:
    q = q.copy()
    c = np.cos(2 * np.pi * phase)
    q[JOINT_INDEX["waist_yaw_joint"]] = 0.8 * p.pelvis_yaw * c  # keep chest facing forward
    q[JOINT_INDEX["left_shoulder_pitch_joint"]] = 0.2 + p.arm_swing * c
    q[JOINT_INDEX["right_shoulder_pitch_joint"]] = 0.2 - p.arm_swing * c
    q[JOINT_INDEX["left_elbow_joint"]] = 0.6 + 0.3 * p.arm_swing * (1 - c)
    q[JOINT_INDEX["right_elbow_joint"]] = 0.6 + 0.3 * p.arm_swing * (1 + c)
    return q


def nominal_sole(robot: Robot) -> dict[str, np.ndarray]:
    """Neutral-stance sole-centre position relative to the pelvis (x, y), symmetrised."""
    d = robot.fk(robot.qpos_from_pose(robot.neutral_pelvis(), robot.neutral_joints()))
    xl, yl = robot.foot_pivot_world(d, "left", "flat")[:2]
    xr, yr = robot.foot_pivot_world(d, "right", "flat")[:2]
    x, y = 0.5 * (xl + xr), 0.5 * (yl - yr)
    return {"left": np.array([x, y]), "right": np.array([x, -y])}


def solve_pose(robot: Robot, p: StyleParams, phase: float, planner: FootPlanner, ik: LimbIK,
               where: str = "") -> tuple[np.ndarray, np.ndarray]:
    """(pelvis offset, joints) of the default style at any phase in [0, 1)."""
    pelvis = pelvis_offset(p, phase)
    joints = upper_body(robot, p, phase, robot.neutral_joints())
    base_x = planner.L * phase
    qpos = robot.qpos_from_pose(pelvis, joints, base_x=base_x)
    for side in SIDES:
        pivot, pos, quat, _ = planner.foot_target(side, phase)
        res = ik.solve_foot(qpos, side, pivot, pos, quat, iters=200)
        if not res.converged:
            raise RuntimeError(f"default gait {p.name}{where}/{side}: IK failed "
                               f"(pos {res.pos_err:.4f} m, rot {res.rot_err:.4f} rad)")
        qpos = res.qpos
    return robot.pose_from_qpos(qpos, base_x=base_x)


def make_anchor(robot: Robot, p: StyleParams, ik: LimbIK | None = None) -> Anchor:
    ik = ik or LimbIK(robot)
    planner = FootPlanner(robot, p, nominal_sole(robot))
    kfs = []
    for label, phase in key_pose_phases(p.timing).items():
        pelvis, joints = solve_pose(robot, p, phase, planner, ik, f"/{label}")
        kfs.append(Keyframe(phase=phase, pelvis=pelvis, joints=joints, label=label))
    a = Anchor(p.name, p.speed, p.cadence, p.timing, kfs)
    # The stored speed is the one the poses walk at (as the editor matches it), which the
    # style's nominal speed only approximates (splines between the key poses).
    from gait_studio.engine import matched_speed  # engine imports nothing from here
    a.speed = round(matched_speed(robot, a), 3)
    return a


def default_gait(robot: Robot | None = None) -> Gait:
    robot = robot or Robot.load()
    ik = LimbIK(robot)
    style = min(DEFAULT_STYLES, key=lambda p: abs(p.speed - WALK_SPEED))
    a = make_anchor(robot, style, ik)
    a.name = MOTION
    return Gait(anchors=[a])


def main() -> None:
    g = default_gait()
    DEFAULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save(g, DEFAULT_PATH)
    print(f"wrote {DEFAULT_PATH}")


if __name__ == "__main__":
    main()
