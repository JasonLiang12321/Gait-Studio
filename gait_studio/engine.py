"""Motion engine: keyframes -> dense, foot-locked, looping trajectory (contracts A8, A9).

    Stage A  anchor -> Signals        periodic C2 spline over keyframes + mirror
    Stage B  {Signals}, v -> Signals  speed blending (Goal 4; identity for one anchor)
    Stage C  Signals -> Trajectory    pivot lock (stance), C1-matched swing correction,
                                      floor clamp, per-leg IK, soft-limit clamp

The stance foot is never taken from the keyframes. At touchdown it is placed where the
splined pose puts its heel, then held: heel pivot -> flat -> toe pivot (A6), so it cannot
slip. The swing foot follows the splined pose plus a cubic Hermite correction that
matches position and velocity at liftoff and touchdown. How large that correction is at
liftoff is the *stride mismatch* (the poses disagree with speed / cadence).
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from gait_studio import gait as G
from gait_studio.g1 import JOINT_NAMES, SIDES
from gait_studio.gait import Anchor, Timing
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot, mat_from_quat, quat_from_rpy, rpy_from_quat

NUM_SAMPLES = 200
_FD = 1e-4  # phase step for finite differences of continuous signals


# ---------------------------------------------------------------------------------------------
# Stage A: Signals
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Signals:
    """Continuous (splined) gait signals for one speed. Evaluate at any phase."""

    speed: float
    cadence: float
    timing: Timing
    pelvis: CubicSpline  # phase -> (6,)
    joints: CubicSpline  # phase -> (29,)

    @property
    def stride(self) -> float:
        return self.speed / self.cadence


def periodic_spline(phases: np.ndarray, values: np.ndarray) -> CubicSpline:
    """C2-periodic cubic spline over [0, 1) through (phases, values)."""
    order = np.argsort(phases)
    x = np.append(phases[order], phases[order][0] + 1.0)
    y = np.vstack([values[order], values[order][:1]])
    if len(x) < 3:  # a single keyframe: constant signal
        x = np.array([x[0], x[0] + 0.5, x[0] + 1.0])
        y = np.vstack([y[0], y[0], y[0]])
    return CubicSpline(x, y, bc_type="periodic", axis=0, extrapolate="periodic")


def anchor_signals(robot: Robot, anchor: Anchor) -> Signals:
    cyc = G.full_cycle(anchor, robot.mirror_pose)
    phases = np.array([k.phase for k in cyc])
    pelvis = np.array([k.pelvis for k in cyc])
    joints = np.array([k.joints for k in cyc])
    return Signals(anchor.speed, anchor.cadence, anchor.timing,
                   periodic_spline(phases, pelvis), periodic_spline(phases, joints))


# ---------------------------------------------------------------------------------------------
# Stage C: foot planning
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FootPose:
    """Sole-site world position + foot-frame roll/pitch/yaw (rad)."""

    pos: np.ndarray
    rpy: np.ndarray

    def vec(self) -> np.ndarray:
        return np.concatenate([self.pos, self.rpy])

    @staticmethod
    def from_vec(v: np.ndarray) -> FootPose:
        return FootPose(v[:3].copy(), v[3:].copy())


class FootPlanner:
    """World-frame foot targets for one `Signals` (pelvis track x = stride * phase)."""

    def __init__(self, robot: Robot, sig: Signals):
        self.robot, self.sig = robot, sig
        self._data = robot.new_data()
        self._foot_body = {s: robot.model.body(robot.foot[s].body).id for s in SIDES}
        self._sole_site = {s: robot.model.site(f"{s}_sole").id for s in SIDES}
        # Touchdown landmarks of the cycle starting at phase 0 (left) / 0.5 (right).
        self._touchdown: dict[str, tuple[np.ndarray, float]] = {}
        for s in SIDES:
            d = self._fk(G.foot_offset(s))
            heel = robot.foot_pivot_world(d, s, "heel")
            yaw = rpy_from_quat(self._body_quat(d, s))[2]
            self._touchdown[s] = (np.array([heel[0], heel[1], robot.foot[s].radius]), yaw)
        self._swing_cache: dict[str, tuple] = {}

    # -- splined pose ---------------------------------------------------------------------------

    def qpos_at(self, phase: float) -> np.ndarray:
        """Splined (unlocked) whole-body pose; pelvis x = stride * phase + dx (phase unwrapped)."""
        sig = self.sig
        return self.robot.qpos_from_pose(sig.pelvis(phase), sig.joints(phase),
                                         base_x=sig.stride * phase)

    def _fk(self, phase: float) -> mujoco.MjData:
        return self.robot.fk(self.qpos_at(phase), self._data)

    def _body_quat(self, d: mujoco.MjData, side: str) -> np.ndarray:
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, d.xmat[self._foot_body[side]])
        return q

    def spline_foot(self, side: str, phase: float) -> FootPose:
        d = self._fk(phase)
        return FootPose(d.site_xpos[self._sole_site[side]].copy(),
                        rpy_from_quat(self._body_quat(d, side)))

    # -- stance --------------------------------------------------------------------------------

    def stance_foot(self, side: str, u: float, cycle: int) -> FootPose:
        """Locked foot at local phase u (< liftoff) of the stance that began in `cycle`."""
        fg = self.robot.foot[side]
        c = G.contact_state(self.sig.timing, u + G.foot_offset(side), side)
        heel, yaw = self._touchdown[side]
        heel = heel + np.array([self.sig.stride * cycle, 0.0, 0.0])
        r_flat = mat_from_quat(quat_from_rpy(0, 0, yaw))
        rot = mat_from_quat(quat_from_rpy(0, c.sole_pitch, yaw))
        if c.pivot == "toe":
            toe = fg.point_world(fg.toe, fg.origin_from_point(fg.heel, heel, r_flat), r_flat)
            origin = fg.origin_from_point(fg.toe, toe, rot)
        else:  # heel pivot, or flat (= heel pivot at pitch 0)
            origin = fg.origin_from_point(fg.heel, heel, rot)
        return FootPose(fg.point_world(fg.sole, origin, rot), np.array([0.0, c.sole_pitch, yaw]))

    # -- swing ---------------------------------------------------------------------------------

    def _swing_ends(self, side: str):
        """Correction (target - spline) and its 1st/2nd phase derivatives at both swing ends."""
        if side not in self._swing_cache:
            lo = self.sig.timing.liftoff
            off = G.foot_offset(side)
            h = 1e-3

            def stance(u, cyc):
                return self.stance_foot(side, u, cyc).vec()

            def spline(ph):
                return self.spline_foot(side, ph).vec()

            # Stance ends: one-sided 2nd-order differences (stance is only defined inside).
            a, b, c = stance(lo - 1e-9, 0), stance(lo - h, 0), stance(lo - 2 * h, 0)
            p0, v0, a0 = a, (3 * a - 4 * b + c) / (2 * h), (a - 2 * b + c) / h**2
            a, b, c = stance(0.0, 1), stance(h, 1), stance(2 * h, 1)
            p1, v1, a1 = a, -(3 * a - 4 * b + c) / (2 * h), (a - 2 * b + c) / h**2
            ends = []
            for ph in (off + lo, off + 1.0):
                m, lft, rgt = spline(ph), spline(ph - h), spline(ph + h)
                ends.append((m, (rgt - lft) / (2 * h), (rgt - 2 * m + lft) / h**2))
            (w0, w0d, w0dd), (w1, w1d, w1dd) = ends
            self._swing_cache[side] = (p0 - w0, v0 - w0d, a0 - w0dd, p1 - w1, v1 - w1d, a1 - w1dd)
        return self._swing_cache[side]

    def stride_mismatch(self, side: str) -> float:
        """Horizontal gap (m) between the locked liftoff foot and the splined foot."""
        return float(np.linalg.norm(self._swing_ends(side)[0][:2]))

    def swing_foot(self, side: str, u: float, cycle: int) -> FootPose:
        """Splined foot + cubic Hermite correction matching position and velocity at both ends.

        Acceleration is deliberately not matched: forcing the (momentarily still) toe-off foot's
        zero acceleration onto a sparse-keyframe swing inflates the correction and drives the
        foot into the floor. A touchdown acceleration jump is physically an impact anyway.
        """
        lo = self.sig.timing.liftoff
        T = 1.0 - lo
        s = (u - lo) / T
        d0, dd0, _, d1, dd1, _ = self._swing_ends(side)
        s2, s3 = s * s, s**3
        corr = ((2 * s3 - 3 * s2 + 1) * d0 + (s3 - 2 * s2 + s) * T * dd0
                + (-2 * s3 + 3 * s2) * d1 + (s3 - s2) * T * dd1)
        phase = G.foot_offset(side) + cycle + u
        return FootPose.from_vec(self.spline_foot(side, phase).vec() + corr)

    def foot(self, side: str, phase: float) -> tuple[FootPose, G.FootContact]:
        """Target for `side` at unwrapped phase (any real number)."""
        off = G.foot_offset(side)
        cycle = int(np.floor(phase - off))
        u = phase - off - cycle
        c = G.contact_state(self.sig.timing, phase % 1.0, side)
        if c.in_contact:
            return self.stance_foot(side, u, cycle), c
        return self.swing_foot(side, u, cycle), c


def lift_above_floor(robot: Robot, side: str, fp: FootPose) -> tuple[FootPose, float]:
    """Raise a swing target so heel/toe capsule ends stay at or above the floor."""
    fg = robot.foot[side]
    rot = mat_from_quat(quat_from_rpy(*fp.rpy))
    origin = fg.origin_from_point(fg.sole, fp.pos, rot)
    low = min(fg.point_world(fg.heel, origin, rot)[2], fg.point_world(fg.toe, origin, rot)[2])
    lift = max(0.0, fg.radius - low)
    return FootPose(fp.pos + np.array([0, 0, lift]), fp.rpy), lift


# ---------------------------------------------------------------------------------------------
# Trajectory (one row of the reference table, A9)
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Diagnostics:
    ik_pos_err: np.ndarray  # (P, 2) m
    ik_rot_err: np.ndarray  # (P, 2) rad
    floor_lift: np.ndarray  # (P, 2) m pushed up by the floor clamp
    stride_mismatch: np.ndarray  # (2,) m per foot

    def warnings(self) -> list[str]:
        out = []
        if self.stride_mismatch.max() > 0.03:
            out.append(f"Stride mismatch {self.stride_mismatch.max() * 100:.1f} cm: the poses' "
                       "stance feet don't travel speed/cadence. Adjust the keyframes, speed or "
                       "cadence.")
        if self.ik_pos_err.max() > 1e-3 or self.ik_rot_err.max() > 1e-2:
            out.append(f"Foot unreachable (IK error {self.ik_pos_err.max() * 1000:.0f} mm): "
                       "leg too short or joint limit hit; lower the pelvis.")
        if self.floor_lift.max() > 0.005:
            out.append(f"Swing foot went {self.floor_lift.max() * 100:.1f} cm into the floor "
                       "and was lifted.")
        return out


@dataclasses.dataclass
class Trajectory:
    speed: float
    cadence: float
    phase: np.ndarray  # (P,)
    joint_pos: np.ndarray  # (P, 29)
    joint_vel: np.ndarray  # (P, 29) rad/s
    pelvis_pos: np.ndarray  # (P, 3) treadmill frame (x minus speed * t)
    pelvis_quat: np.ndarray  # (P, 4) wxyz
    pelvis_lin_vel: np.ndarray  # (P, 3) world, includes the forward speed
    pelvis_ang_vel: np.ndarray  # (P, 3) world
    foot_pos: np.ndarray  # (P, 2, 3) sole-site position, treadmill frame
    foot_quat: np.ndarray  # (P, 2, 4) foot (ankle-roll link) orientation, wxyz
    contact: np.ndarray  # (P, 2) bool
    heel_contact: np.ndarray  # (P, 2) bool
    toe_contact: np.ndarray  # (P, 2) bool
    diagnostics: Diagnostics
    joint_names: tuple[str, ...] = JOINT_NAMES

    TABLE_FIELDS = ("joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat", "pelvis_lin_vel",
                    "pelvis_ang_vel", "foot_pos", "foot_quat", "contact", "heel_contact",
                    "toe_contact")

    @property
    def num_samples(self) -> int:
        return len(self.phase)

    @property
    def period(self) -> float:
        return 1.0 / self.cadence

    def qpos(self, i: int, base_x: float = 0.0) -> np.ndarray:
        """Full qpos of sample i; base_x shifts the treadmill frame into the world."""
        q = np.zeros(7 + len(self.joint_names))
        q[0:3] = self.pelvis_pos[i] + np.array([base_x, 0, 0])
        q[3:7] = self.pelvis_quat[i]
        q[7:] = self.joint_pos[i]
        return q

    def sample_index(self, phase: float) -> tuple[int, int, float]:
        """(i0, i1, alpha) for linear interpolation at phase in [0, 1)."""
        x = (phase % 1.0) * self.num_samples
        i0 = int(x) % self.num_samples
        return i0, (i0 + 1) % self.num_samples, x - int(x)

    def qpos_at(self, phase: float, base_x: float = 0.0) -> np.ndarray:
        i0, i1, a = self.sample_index(phase)
        q0, q1 = self.qpos(i0, base_x), self.qpos(i1, base_x)  # treadmill x is periodic
        q = (1 - a) * q0 + a * q1
        q[3:7] = _slerp(q0[3:7], q1[3:7], a)
        return q


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - a) * q0 + a * q1
    return q / np.linalg.norm(q)


def _periodic_derivative(x: np.ndarray, dt: float) -> np.ndarray:
    return (np.roll(x, -1, axis=0) - np.roll(x, 1, axis=0)) / (2 * dt)


def _angular_velocity(quats: np.ndarray, dt: float) -> np.ndarray:
    """World angular velocity from a periodic quaternion sequence (central differences)."""
    out = np.zeros((len(quats), 3))
    for i in range(len(quats)):
        qa, qb = quats[i - 1], quats[(i + 1) % len(quats)]
        if np.dot(qa, qb) < 0:
            qb = -qb
        dq = np.empty(3)
        mujoco.mju_subQuat(dq, qb, qa)  # in qa's local frame
        out[i] = mat_from_quat(quats[i]) @ (dq / (2 * dt))
    return out


def solve_trajectory(robot: Robot, sig: Signals, num_samples: int = NUM_SAMPLES,
                     ik: LimbIK | None = None) -> Trajectory:
    """Stage C over a full cycle."""
    ik = ik or LimbIK(robot)
    planner = FootPlanner(robot, sig)
    P = num_samples
    phases = np.arange(P) / P
    nj = len(JOINT_NAMES)
    joint_pos = np.zeros((P, nj))
    pelvis_pos = np.zeros((P, 3))
    pelvis_quat = np.zeros((P, 4))
    foot_pos = np.zeros((P, 2, 3))
    foot_quat = np.zeros((P, 2, 4))
    contact = np.zeros((P, 2), bool)
    heel_c = np.zeros((P, 2), bool)
    toe_c = np.zeros((P, 2), bool)
    pos_err = np.zeros((P, 2))
    rot_err = np.zeros((P, 2))
    lift = np.zeros((P, 2))
    data = robot.new_data()
    prev_legs: np.ndarray | None = None

    for i, ph in enumerate(phases):
        base_x = sig.stride * ph
        qpos = planner.qpos_at(ph)
        if prev_legs is not None:  # warm start legs from the previous sample (continuity)
            qpos[robot.qpos_adr[:12]] = prev_legs
        for k, side in enumerate(SIDES):
            fp, c = planner.foot(side, ph)
            if not c.in_contact:
                fp, lift[i, k] = lift_above_floor(robot, side, fp)
            res = ik.solve_foot(qpos, side, "sole", fp.pos, quat_from_rpy(*fp.rpy), iters=60,
                                tol=1e-7)
            qpos = res.qpos
            pos_err[i, k], rot_err[i, k] = res.pos_err, res.rot_err
            contact[i, k], heel_c[i, k], toe_c[i, k] = c.in_contact, c.heel_contact, c.toe_contact
        prev_legs = qpos[robot.qpos_adr[:12]].copy()
        joint_pos[i] = np.clip(qpos[robot.qpos_adr], *robot.soft_range.T)
        qpos[robot.qpos_adr] = joint_pos[i]
        pelvis_pos[i] = qpos[0:3] - np.array([base_x, 0, 0])
        pelvis_quat[i] = qpos[3:7]
        robot.fk(qpos, data)
        for k, side in enumerate(SIDES):
            pos, _ = robot.site_pose(data, f"{side}_sole")
            foot_pos[i, k] = pos - np.array([base_x, 0, 0])
            mujoco.mju_mat2Quat(foot_quat[i, k], data.xmat[robot.model.body(robot.foot[side].body).id])

    dt = 1.0 / (sig.cadence * P)
    lin_vel = _periodic_derivative(pelvis_pos, dt) + np.array([sig.speed, 0, 0])
    diag = Diagnostics(pos_err, rot_err, lift,
                       np.array([planner.stride_mismatch(s) for s in SIDES]))
    return Trajectory(
        speed=sig.speed, cadence=sig.cadence, phase=phases, joint_pos=joint_pos,
        joint_vel=_periodic_derivative(joint_pos, dt), pelvis_pos=pelvis_pos,
        pelvis_quat=pelvis_quat, pelvis_lin_vel=lin_vel,
        pelvis_ang_vel=_angular_velocity(pelvis_quat, dt), foot_pos=foot_pos,
        foot_quat=foot_quat, contact=contact, heel_contact=heel_c, toe_contact=toe_c,
        diagnostics=diag)


def anchor_trajectory(robot: Robot, anchor: Anchor, num_samples: int = NUM_SAMPLES,
                      ik: LimbIK | None = None) -> Trajectory:
    return solve_trajectory(robot, anchor_signals(robot, anchor), num_samples, ik)
