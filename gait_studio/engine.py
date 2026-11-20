"""Motion engine: keyframes -> dense, looping trajectory (contracts A8, A9).

    Stage A  anchor -> Signals        periodic, local (Akima) interpolation over keyframes +
                                      mirror
    Stage B  {anchors}, v -> Signals  speed blending: each anchor's phase is warped so the
                                      foot events (touchdowns, liftoffs) line up, then
                                      poses, cadence and timing are interpolated linearly
                                      between the two anchors around v
    Stage C  Signals -> Trajectory    the poses as authored (soft-limit clamp only), with the
                                      pelvis carried forward at the speed: x = v * t + dx

What you author is what plays. Nothing pins the feet or bends the legs: if the poses' planted
feet don't move back with the ground, they slide, and the diagnostics say by how much and
what speed the poses actually step at. (`plant_feet=True` keeps the original Goal 2 solver,
which locks each stance foot and IK-corrects the legs; the viewer doesn't use it.)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import mujoco
import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from gait_studio import gait as G
from gait_studio.g1 import JOINT_NAMES, SIDES
from gait_studio.gait import Anchor, Timing
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot, mat_from_quat, quat_from_rpy, rpy_from_quat

NUM_SAMPLES = 200
SLIP_WARN = 0.015  # m a planted foot may slide before it's reported
HOVER_WARN = 0.01  # m a planted foot may float
IK_WARN = SLIP_WARN  # m a locked foot may miss its spot (leg too short / joint limit) unreported
SINK_WARN = 0.01  # m a foot may sink into the floor (splines between poses dip ~6 mm)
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
    pelvis: Callable[[float], np.ndarray]  # phase -> (6,)
    joints: Callable[[float], np.ndarray]  # phase -> (29,)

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


def periodic_keys(phases: np.ndarray, values: np.ndarray) -> Callable[[float], np.ndarray]:
    """Periodic interpolation through keyframes: Akima (C1, *local*). Each piece depends only
    on the nearest keyframes, so editing one pose changes the motion around that pose only:
    a swing-leg edit at Passing doesn't make the planted foot slide (a C2 spline spreads
    every edit over the whole cycle; high knees made the stance foot slide 3.7 cm)."""
    order = np.argsort(phases)
    x, y = phases[order], values[order]
    if len(x) < 2:
        return lambda ph: y[0].copy()
    xe = np.concatenate([x - 1.0, x, x + 1.0])
    ye = np.concatenate([y, y, y])
    f = Akima1DInterpolator(xe, ye, axis=0)
    return lambda ph: f(np.mod(ph, 1.0))


def anchor_signals(robot: Robot, anchor: Anchor) -> Signals:
    cyc = G.full_cycle(anchor, robot.mirror_pose)
    phases = np.array([k.phase for k in cyc])
    pelvis = np.array([k.pelvis for k in cyc])
    joints = np.array([k.joints for k in cyc])
    return Signals(anchor.speed, anchor.cadence, anchor.timing,
                   periodic_keys(phases, pelvis), periodic_keys(phases, joints))


# ---------------------------------------------------------------------------------------------
# Stage B: blending between anchors
# ---------------------------------------------------------------------------------------------


def _event_phases(liftoff: float) -> np.ndarray:
    """Foot events over one cycle: L touchdown, R liftoff, R touchdown, L liftoff, wrap."""
    return np.array([0.0, liftoff - 0.5, 0.5, liftoff, 1.0])


def phase_warp(liftoff_from: float, liftoff_to: float) -> Callable[[float], float]:
    """Piecewise-linear phase map taking the foot events of a cycle with `liftoff_from` onto
    those of a cycle with `liftoff_to` (periodic)."""
    src, dst = _event_phases(liftoff_from), _event_phases(liftoff_to)

    def warp(phase: float) -> float:
        cyc = np.floor(phase)
        return float(cyc + np.interp(phase - cyc, src, dst))

    return warp


def _lerp_timing(a: Timing, b: Timing, w: float) -> Timing:
    return Timing(*[(1 - w) * x + w * y for x, y in
                    zip(dataclasses.astuple(a), dataclasses.astuple(b))])


SPEED_TIE = 0.01  # m/s: motions closer than this count as the same speed


def blend_anchors(anchors: Sequence[Anchor]) -> list[Anchor]:
    """The motions used for blending, by speed. Of motions at the same speed (within
    SPEED_TIE) only the oldest is used, so a stride still being authored (e.g. a new standing
    one, at 0 m/s) never disturbs the others."""
    out: list[Anchor] = []
    for a in sorted(anchors, key=lambda a: (a.speed, a.created)):
        same = [b for b in out if abs(b.speed - a.speed) < SPEED_TIE]
        if not same:
            out.append(a)
        elif a.created < same[0].created:
            out[out.index(same[0])] = a
    return sorted(out, key=lambda a: a.speed)


def blend_weights(speeds: Sequence[float], v: float) -> tuple[int, int, float]:
    """(lower anchor, upper anchor, weight of upper) for speed v; clamps outside the range."""
    if v <= speeds[0] or len(speeds) == 1:
        return 0, 0, 0.0
    if v >= speeds[-1]:
        return len(speeds) - 1, len(speeds) - 1, 0.0
    hi = int(np.searchsorted(speeds, v, side="right"))
    lo = hi - 1
    return lo, hi, (v - speeds[lo]) / (speeds[hi] - speeds[lo])


def blend_signals(robot: Robot, anchors: Sequence[Anchor], v: float) -> Signals:
    """Signals at speed v from the anchors (sorted by speed). At an anchor's speed this is
    exactly that anchor. Between two anchors, each one's phase is warped so the foot events
    coincide, then poses, cadence and timing are interpolated. Outside the anchors' range the
    nearest anchor's motion is used, carried at speed v."""
    anchors = blend_anchors(anchors)
    lo, hi, w = blend_weights([a.speed for a in anchors], v)
    a, b = anchors[lo], anchors[hi]
    sa = anchor_signals(robot, a)
    if lo == hi or w == 0.0:
        return dataclasses.replace(sa, speed=float(v))
    sb = anchor_signals(robot, b)
    if w == 1.0:
        return dataclasses.replace(sb, speed=float(v))
    timing = _lerp_timing(a.timing, b.timing, w)
    wa, wb = phase_warp(timing.liftoff, a.timing.liftoff), phase_warp(timing.liftoff,
                                                                        b.timing.liftoff)

    def mix(fa, fb):
        return lambda ph: (1 - w) * fa(wa(ph)) + w * fb(wb(ph))

    return Signals(float(v), (1 - w) * a.cadence + w * b.cadence, timing,
                   mix(sa.pelvis, sb.pelvis), mix(sa.joints, sb.joints))


# ---------------------------------------------------------------------------------------------
# Stage C: foot planning (the optional foot-locking solver, plant_feet=True)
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


SWING_BLEND = 0.25  # fraction of the swing at each end where the locked foot's motion blends in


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
        """Splined foot + a correction that meets the locked foot at both swing ends.

        Positions blend with a cubic over the swing (the gap is millimetres). The velocity
        mismatch (the planted foot moves back with the ground and rolls off its toe; the
        posed foot doesn't quite) is matched only within SWING_BLEND of each end and fades to
        zero there, so the middle of the swing is exactly as posed: a correction spread over
        the whole swing lowered the default walk's swinging foot 2.3 cm at its peak and its
        knee by 7°. Acceleration is not matched (a touchdown acceleration jump is an impact).
        """
        lo = self.sig.timing.liftoff
        T = 1.0 - lo
        s = (u - lo) / T
        d0, dd0, _, d1, dd1, _ = self._swing_ends(side)
        s2, s3 = s * s, s**3
        tau = SWING_BLEND
        a = s * (1 - s / tau) ** 2 if s < tau else 0.0  # slope 1 at s=0, gone by tau
        r = 1.0 - s
        b = -r * (1 - r / tau) ** 2 if r < tau else 0.0  # slope 1 at s=1, gone by 1-tau
        corr = (2 * s3 - 3 * s2 + 1) * d0 + (-2 * s3 + 3 * s2) * d1 + T * (a * dd0 + b * dd1)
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
    # Pose playback (the default): how the authored poses meet the ground.
    played: bool = False
    speed: float = 0.0
    slip: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2))  # m per foot
    hover: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2))  # m per foot
    sink: float = 0.0  # m, deepest any foot goes below the floor
    step_speed: float = 0.0  # m/s the planted feet actually move back at

    def warnings(self) -> list[str]:
        if self.played:
            return self._played_warnings()
        out = []
        if self.stride_mismatch.max() > 0.03:
            out.append(f"Stride mismatch {self.stride_mismatch.max() * 100:.1f} cm: the poses' "
                       "stance feet don't travel speed/cadence. Adjust the keyframes, speed or "
                       "cadence.")
        if self.ik_pos_err.max() > IK_WARN:
            out.append(f"A planted foot can't stay on its spot (misses by "
                       f"{self.ik_pos_err.max() * 100:.1f} cm): the leg can't reach it there "
                       "(a joint at its limit, or the leg straight); raise the body (Height) "
                       "or take shorter steps (Step length).")
        if self.floor_lift.max() > 0.005:
            out.append(f"Swing foot went {self.floor_lift.max() * 100:.1f} cm into the floor "
                       "and was lifted.")
        return out

    def _played_warnings(self) -> list[str]:
        out = []
        if self.step_speed < -0.02:
            out.append(f"The planted feet move forward ({-self.step_speed:.2f} m/s): these "
                       "poses walk backward.")
        if self.slip.max() > SLIP_WARN:
            if abs(self.step_speed - self.speed) > 0.02:
                why = (f"at {self.speed:.2f} m/s a planted foot must move back under the body "
                       f"at that speed, and these poses step at about "
                       f"{self.step_speed:.2f} m/s")
            else:
                why = ("they don't move back at a steady pace through the stance; even out "
                       "the steps (in-betweens help)")
            out.append(f"Planted feet slide up to {self.slip.max() * 100:.1f} cm on the "
                       f"ground: {why}.")
        if self.hover.max() > HOVER_WARN:
            out.append(f"A planted foot floats up to {self.hover.max() * 100:.1f} cm above the "
                       "floor.")
        if self.sink > SINK_WARN:
            out.append(f"A foot goes {self.sink * 100:.1f} cm into the floor.")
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
    timing: Timing | None = None  # the contact timing these samples follow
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


def _ground_contact(robot: Robot, contact: np.ndarray, pivot: np.ndarray,
                    pivot_pos: np.ndarray, dt: float, speed: float | None
                    ) -> tuple[np.ndarray, np.ndarray, float]:
    """(slip per foot, hover per foot, step speed) of the planted pivots (treadmill frame).
    Slip is measured against the ground moving back at `speed` (None: the step speed)."""
    P = len(contact)
    pairs = []  # (foot, sample i, sample j) where the same pivot stays planted from i to j
    hover = np.zeros(2)
    for k, side in enumerate(SIDES):
        fg = robot.foot[side]
        for i in range(P):
            j = (i + 1) % P
            if contact[i, k]:
                hover[k] = max(hover[k], pivot_pos[i, k][2] - fg.pivot_height(pivot[i, k]))
                if contact[j, k] and pivot[j, k] == pivot[i, k]:
                    pairs.append((k, i, j))
    back = [(pivot_pos[i, k][0] - pivot_pos[j, k][0]) / dt for k, i, j in pairs]
    step_speed = float(np.mean(back)) if back else 0.0
    advance = (step_speed if speed is None else speed) * dt  # ground travel per sample
    slip = np.zeros(2)
    for k in range(2):
        start = None  # where the pivot touched down, carried back with the ground
        for n in range(P + 1):  # one extra step closes a window that wraps
            i, j = n % P, (n + 1) % P
            if contact[i, k] and contact[j, k] and pivot[j, k] == pivot[i, k] and n < P:
                if start is None:
                    start = pivot_pos[i, k].copy()
                start[0] -= advance
                rel = pivot_pos[j, k] - start
                slip[k] = max(slip[k], float(np.linalg.norm(rel[:2])))
            else:
                start = None
    return slip, np.maximum(hover, 0.0), step_speed


def pose_metrics(robot: Robot, anchor: Anchor, num_samples: int = 100
                 ) -> tuple[float, float, float]:
    """(slip m, peak joint speed per cycle rad/cycle, step speed m/s) of the poses as they
    play at the speed they walk at. One pass."""
    sig = anchor_signals(robot, anchor)
    tr = play_poses(robot, sig, num_samples)
    d = tr.diagnostics
    dt = 1.0 / (sig.cadence * num_samples)
    pivot = np.array([[G.contact_state(sig.timing, ph, s).pivot for s in SIDES]
                      for ph in tr.phase], dtype=object)
    data = robot.new_data()
    pivot_pos = np.zeros((num_samples, 2, 3))
    for i in range(num_samples):
        robot.fk(tr.qpos(i), data)
        for k, s in enumerate(SIDES):
            if tr.contact[i, k]:
                pivot_pos[i, k] = robot.foot_pivot_world(data, s, pivot[i, k])
    slip, _, step = _ground_contact(robot, tr.contact, pivot, pivot_pos, dt, None)
    peak = float(np.abs(tr.joint_vel).max()) / sig.cadence  # rad per cycle
    return float(slip.max()), peak, step


def play_poses(robot: Robot, sig: Signals, num_samples: int = NUM_SAMPLES) -> Trajectory:
    """Stage C, default: the splined poses as authored (soft limits clamped), the pelvis
    carried at the speed. Contacts are the timing's (A6); diagnostics measure how the poses
    meet the ground."""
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
    pivot = np.full((P, 2), "", dtype=object)
    pivot_pos = np.zeros((P, 2, 3))  # treadmill frame
    low = np.inf
    data = robot.new_data()
    for i, ph in enumerate(phases):
        joints = np.clip(sig.joints(ph), *robot.soft_range.T)
        qpos = robot.qpos_from_pose(sig.pelvis(ph), joints, base_x=0.0)
        joint_pos[i] = joints
        pelvis_pos[i], pelvis_quat[i] = qpos[0:3], qpos[3:7]
        robot.fk(qpos, data)
        for k, side in enumerate(SIDES):
            c = G.contact_state(sig.timing, ph, side)
            contact[i, k], heel_c[i, k], toe_c[i, k] = c.in_contact, c.heel_contact, c.toe_contact
            foot_pos[i, k] = robot.site_pose(data, f"{side}_sole")[0]
            mujoco.mju_mat2Quat(foot_quat[i, k],
                                data.xmat[robot.model.body(robot.foot[side].body).id])
            fg = robot.foot[side]
            for end in ("heel", "toe"):
                low = min(low, robot.foot_pivot_world(data, side, end)[2] - fg.radius)
            if c.in_contact:
                pivot[i, k] = c.pivot  # heel / flat (sole) / toe
                pivot_pos[i, k] = robot.foot_pivot_world(data, side, c.pivot)

    dt = 1.0 / (sig.cadence * P)
    slip, hover, step_speed = _ground_contact(robot, contact, pivot, pivot_pos, dt, sig.speed)
    diag = Diagnostics(np.zeros((P, 2)), np.zeros((P, 2)), np.zeros((P, 2)), np.zeros(2),
                       played=True, speed=sig.speed, slip=slip, hover=np.maximum(hover, 0.0),
                       sink=max(0.0, -low), step_speed=step_speed)
    lin_vel = _periodic_derivative(pelvis_pos, dt) + np.array([sig.speed, 0, 0])
    return Trajectory(
        speed=sig.speed, cadence=sig.cadence, phase=phases, joint_pos=joint_pos,
        joint_vel=_periodic_derivative(joint_pos, dt), pelvis_pos=pelvis_pos,
        pelvis_quat=pelvis_quat, pelvis_lin_vel=lin_vel,
        pelvis_ang_vel=_angular_velocity(pelvis_quat, dt), foot_pos=foot_pos,
        foot_quat=foot_quat, contact=contact, heel_contact=heel_c, toe_contact=toe_c,
        diagnostics=diag, timing=sig.timing)


def solve_trajectory(robot: Robot, sig: Signals, num_samples: int = NUM_SAMPLES,
                     ik: LimbIK | None = None, plant_feet: bool = False) -> Trajectory:
    """Stage C over a full cycle: the poses as authored (default), or with each stance foot
    locked to the ground and the legs IK-corrected (`plant_feet`, the Goal 2 solver)."""
    if not plant_feet:
        return play_poses(robot, sig, num_samples)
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
        diagnostics=diag, timing=sig.timing)


def anchor_trajectory(robot: Robot, anchor: Anchor, num_samples: int = NUM_SAMPLES,
                      ik: LimbIK | None = None, plant_feet: bool = False) -> Trajectory:
    return solve_trajectory(robot, anchor_signals(robot, anchor), num_samples, ik, plant_feet)


def matched_speed(robot: Robot, anchor: Anchor) -> float:
    """The speed this motion's poses walk at: how fast its planted feet move back under the
    body (least-squares over the stance samples), so carrying the pelvis at it makes the
    feet slide least. Never below 0."""
    return max(0.0, play_poses(robot, anchor_signals(robot, anchor)).diagnostics.step_speed)


def speed_trajectory(robot: Robot, anchors: Sequence[Anchor], v: float,
                     num_samples: int = NUM_SAMPLES) -> Trajectory:
    """The motion at any speed v, interpolated between the anchors (Stage B + C)."""
    return solve_trajectory(robot, blend_signals(robot, anchors, v), num_samples)


# ---------------------------------------------------------------------------------------------
# Stage B': one authored motion -> every speed (what the viewer uses)
# ---------------------------------------------------------------------------------------------

CADENCE_MIN = 0.5  # slowest step rate generated, as a fraction of the authored one
MIN_STRIDE_SPEED = 0.05  # m/s: slower authored motions have no stride to scale
MAX_SPEED_FACTOR = 2.5  # the top speed is searched up to this times the authored speed
STAND_RAMP = 0.3  # m/s: below this the steps fade into standing still at 0 m/s


def cadence_at(anchor: Anchor, v: float) -> float:
    """Cycles/s at speed v. Speed = step length / step time, and the motion keeps its *walk
    ratio* (step length / step rate, nearly constant across a person's walking speeds): both
    the step length and the step rate scale with sqrt(v / authored speed), so at its own
    speed the motion takes exactly its own steps. Never below CADENCE_MIN of the authored
    rate (stepping in place at 0 m/s keeps a pace)."""
    if anchor.speed < MIN_STRIDE_SPEED:
        return anchor.cadence
    return anchor.cadence * max(float(np.sqrt(max(v, 0.0) / anchor.speed)), CADENCE_MIN)


def stride_scale(anchor: Anchor, v: float) -> float:
    """How much longer (fore-aft) the feet travel at v than in the authored motion."""
    return (v / cadence_at(anchor, v)) / anchor.stride


def retarget_signals(robot: Robot, anchor: Anchor, v: float,
                     num_samples: int = NUM_SAMPLES, ik: LimbIK | None = None) -> Signals:
    """The authored motion at another speed v, in the same style.

    Everything is kept (pelvis, waist, arms, foot heights and angles, the swing's shape,
    timing) except how far each planted foot travels fore-aft under the body: that is scaled
    about the foot's average position by `stride_scale` (the swing is shifted to match, see
    `_stride_shift`), and the legs are re-solved with IK to put the feet there.
    The cadence follows `cadence_at`. Stance feet scaled with the stride still move back at
    exactly the new speed, so they don't slide more than in the authored motion. At v = 0
    the motion steps in place (e.g. high knees in place)."""
    sig = anchor_signals(robot, anchor)
    if anchor.speed < MIN_STRIDE_SPEED or abs(v - anchor.speed) < 1e-9:
        return dataclasses.replace(sig, speed=float(v))
    k = stride_scale(anchor, v)
    ik = ik or LimbIK(robot)
    P = num_samples
    phases = np.arange(P) / P
    data = robot.new_data()
    q_all = np.zeros((P, 7 + len(JOINT_NAMES)))
    feet = np.zeros((P, 2, 3))
    quats = np.zeros((P, 2, 4))
    for i, ph in enumerate(phases):
        q_all[i] = robot.qpos_from_pose(sig.pelvis(ph), sig.joints(ph), base_x=0.0)
        robot.fk(q_all[i], data)
        for s, side in enumerate(SIDES):
            feet[i, s] = robot.site_pose(data, f"{side}_sole")[0] - q_all[i, 0:3] * [1, 0, 0]
            mujoco.mju_mat2Quat(quats[i, s],
                                data.xmat[robot.model.body(robot.foot[side].body).id])
    neutral = feet[:, :, 0].mean(axis=0)  # each foot's average fore-aft place (pelvis-relative)
    shift = _stride_shift(anchor.timing, phases, feet[:, :, 0], neutral, k)
    joints = np.zeros((P, len(JOINT_NAMES)))
    legs = robot.qpos_adr[:12]
    prev = None
    for i in range(P):
        q = q_all[i].copy()
        if prev is not None:  # warm start: the previous sample's legs are a few mrad away
            q[legs] = prev + (q_all[i, legs] - q_all[i - 1, legs])
        for s, side in enumerate(SIDES):
            target = feet[i, s].copy()
            target[0] = q[0] + target[0] + shift[i, s]
            res = ik.solve_foot(q, side, "sole", target, quats[i, s], iters=40, tol=1e-6)
            q = res.qpos
        prev = q[legs].copy()
        joints[i] = q[robot.qpos_adr]
    pelvis = np.array([sig.pelvis(ph) for ph in phases])
    return Signals(float(v), cadence_at(anchor, v), anchor.timing,
                   periodic_spline(phases, pelvis), periodic_spline(phases, joints))


def _stride_shift(timing: Timing, phases: np.ndarray, x: np.ndarray, neutral: np.ndarray,
                  k: float) -> np.ndarray:
    """Fore-aft shift (P, 2) of each foot for a stride scaled by k.

    Planted: the foot's distance from its average place is scaled, (k - 1)(x - neutral), so
    it moves back under the body at the new speed. In the air: the swing keeps its authored
    shape (knee lift, heel kick) and is only shifted, by a cubic Hermite blend that matches
    the planted shift and its rate at liftoff and touchdown. Scaling the swing itself would
    pull a high-knee foot back under the hip and lower the knee."""
    P = len(phases)
    dt = 1.0 / P
    out = np.zeros((P, 2))
    for s, side in enumerate(SIDES):
        stance = np.array([G.contact_state(timing, ph, side).in_contact for ph in phases])
        d = (k - 1.0) * (x[:, s] - neutral[s])
        rate = (np.roll(d, -1) - np.roll(d, 1)) / (2 * dt)
        out[stance, s] = d[stance]
        # each swing run: from the last planted sample before it to the first one after it
        swing = np.flatnonzero(~stance)
        if len(swing) == 0:
            continue
        start = swing[np.flatnonzero(np.diff(np.concatenate([[swing[-1] - P], swing])) > 1)]
        for i0 in start:
            a = (i0 - 1) % P  # last planted
            n = 0
            while not stance[(i0 + n) % P]:
                n += 1
            b = (i0 + n) % P  # first planted again
            T = (n + 1) * dt
            for m in range(1, n + 1):
                u = m / (n + 1)
                h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
                h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
                out[(a + m) % P, s] = (h00 * d[a] + h10 * T * rate[a] + h01 * d[b]
                                       + h11 * T * rate[b])
    return out


def standing_signals(robot: Robot, sig: Signals, w: float) -> Signals:
    """`sig` faded toward the robot's standing pose: w = 1 is `sig`, w = 0 stands still."""
    stand_p, stand_j = robot.neutral_pelvis(), robot.neutral_joints()
    return dataclasses.replace(
        sig, pelvis=lambda ph: stand_p + w * (sig.pelvis(ph) - stand_p),
        joints=lambda ph: stand_j + w * (sig.joints(ph) - stand_j))


def motion_at_speed(robot: Robot, anchor: Anchor, v: float, num_samples: int = NUM_SAMPLES,
                    ik: LimbIK | None = None, stand_still: bool = True,
                    plant_feet: bool = False) -> Trajectory:
    """The one authored motion, generated at speed v (Stage B' + C; `plant_feet`: planted
    feet locked, see solve_trajectory).

    `stand_still`: at 0 m/s the robot stands still (the robot's standing pose) instead of
    stepping in place. Below STAND_RAMP the steps fade into it: the motion generated at the
    ramp speed, blended toward standing by v / ramp, with the cadence corrected so the planted
    feet still move back at exactly v."""
    ramp = min(STAND_RAMP, anchor.speed)
    if not stand_still or ramp < MIN_STRIDE_SPEED or v >= ramp:
        return solve_trajectory(robot, retarget_signals(robot, anchor, v, num_samples, ik),
                                num_samples, ik, plant_feet)
    base = retarget_signals(robot, anchor, ramp, num_samples, ik)
    w = v / ramp
    sig = dataclasses.replace(standing_signals(robot, base, w), speed=float(v))
    # The feet's heel-toe roll fades with the steps (at 0 m/s both feet stay flat).
    t = sig.timing
    sig = dataclasses.replace(sig, timing=dataclasses.replace(
        t, heel_strike_angle=t.heel_strike_angle * w, toe_off_angle=t.toe_off_angle * w))
    if v <= 1e-9:  # standing: nothing moves, nothing to lock; both feet flat on the floor
        tr = play_poses(robot, sig, num_samples)
        down = np.ones_like(tr.contact)
        return dataclasses.replace(tr, contact=down, heel_contact=down.copy(),
                                   toe_contact=down.copy())
    step = play_poses(robot, sig, num_samples).diagnostics.step_speed
    if step > 1e-6:
        sig = dataclasses.replace(sig, cadence=sig.cadence * v / step)
    return solve_trajectory(robot, sig, num_samples, ik, plant_feet)


def top_speed(robot: Robot, anchor: Anchor, ik: LimbIK | None = None,
              slip_limit: float | None = None, max_joint_speed: float | None = None
              ) -> tuple[float, str]:
    """(fastest speed generated from this motion, what stops it). Faster speeds take faster
    steps, so the limit is whichever comes first: "reach" -- the legs can't reach the longer
    steps (the planted feet slide past `slip_limit`: SLIP_WARN, or a quarter more than the
    motion's own slide) -- or "joints" -- a joint would move faster than `max_joint_speed`
    (rad/s). Bisection, ~8 generations."""
    if anchor.speed < MIN_STRIDE_SPEED:
        return anchor.speed, "steps"
    own = anchor_trajectory(robot, anchor).diagnostics.slip.max()
    limit = slip_limit if slip_limit is not None else max(SLIP_WARN, 1.25 * own)

    def why_not(v: float) -> str | None:
        tr = motion_at_speed(robot, anchor, v, ik=ik)
        if max_joint_speed is not None and np.abs(tr.joint_vel).max() > max_joint_speed:
            return "joints"
        if tr.diagnostics.slip.max() > limit:
            return "reach"
        return None

    lo, hi = anchor.speed, MAX_SPEED_FACTOR * anchor.speed
    reason = why_not(hi)
    if reason is None:
        return round(hi, 2), "range"
    if (r0 := why_not(lo)) is not None:  # already over at its own speed (joints)
        return float(np.floor(lo * 100) / 100), r0
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        r = why_not(mid)
        if r is None:
            lo = mid
        else:
            hi, reason = mid, r
    return float(np.floor(lo * 100) / 100), reason


# ---------------------------------------------------------------------------------------------
# Harshness: where a motion is fast or reverses hard (the phase bar's red strip)
# ---------------------------------------------------------------------------------------------

HARSH_ACC = 400.0  # rad/s²: joint acceleration that counts as fully harsh


@dataclasses.dataclass
class Harshness:
    level: np.ndarray  # (P,) max over joints of max(|vel| / max speed, |acc| / HARSH_ACC)
    joint: np.ndarray  # (P,) the joint index setting the level
    vel: np.ndarray  # (P, 29) rad/s
    acc: np.ndarray  # (P, 29) rad/s²


def harshness(tr: Trajectory, max_joint_speed: float, max_acc: float = HARSH_ACC
              ) -> Harshness:
    dt = 1.0 / (tr.cadence * tr.num_samples)
    acc = _periodic_derivative(tr.joint_vel, dt)
    ratio = np.maximum(np.abs(tr.joint_vel) / max_joint_speed, np.abs(acc) / max_acc)
    return Harshness(ratio.max(axis=1), ratio.argmax(axis=1), tr.joint_vel, acc)
