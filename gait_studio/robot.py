"""The G1 MuJoCo model, built in one place for the editor, the engine and exports.

The robot is mjlab's G1 compiled through mjlab.entity.Entity, so actuators, rotor inertia,
effort limits and collisions match the training task exactly. Only a floor plane and foot
landmark sites (heel / toe / sole, from the foot collision capsules) are added; sites have no
mass and do not change the dynamics.

Connected to:
    uses     g1.py (joint order), mjlab's G1
    used by  every module that needs the model: ik.py, engine.py, defaults.py, editor.py,
             export.py, viz.py, app.py, rl/symmetry.py (mirror permutation)
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gait_studio.g1 import FOOT_BODY, JOINT_NAMES, NUM_JOINTS, PELVIS_BODY, SIDES

SOFT_LIMIT_FACTOR = 0.9  # mjlab G1_ARTICULATION.soft_joint_pos_limit_factor
REFLECT = np.diag([1.0, -1.0, 1.0])  # mirror across the sagittal (xz) plane

# mjlab's KNEES_BENT_KEYFRAME, used as IK seed / neutral pose.
NEUTRAL_JOINTS = {
    "left_hip_pitch_joint": -0.312, "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669, "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363, "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
}
NEUTRAL_PELVIS_Z = 0.76


# ---------------------------------------------------------------------------------------------
# Rotation helpers (quaternions are wxyz, MuJoCo convention)
# ---------------------------------------------------------------------------------------------


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic Z-Y-X (yaw, then pitch, then roll)."""
    x, y, z, w = Rotation.from_euler("ZYX", [yaw, pitch, roll]).as_quat()
    return np.array([w, x, y, z])


def rpy_from_quat(q: np.ndarray) -> np.ndarray:
    yaw, pitch, roll = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("ZYX")
    return np.array([roll, pitch, yaw])


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


# ---------------------------------------------------------------------------------------------
# Foot geometry
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FootGeometry:
    """Foot landmarks in the ankle-roll-link frame (contract A6 pivots)."""

    body: str
    heel: np.ndarray  # heel capsule end-sphere centre
    toe: np.ndarray  # toe capsule end-sphere centre
    sole: np.ndarray  # sole-centre point on the contact plane
    radius: float  # capsule radius = height of heel/toe pivot above floor when touching

    @property
    def length(self) -> float:
        return float(self.toe[0] - self.heel[0])

    def pivot_local(self, pivot: str) -> np.ndarray:
        """Point locked to the floor for a given pivot ("flat" locks the sole centre)."""
        return {"heel": self.heel, "toe": self.toe, "flat": self.sole}[pivot]

    def pivot_height(self, pivot: str) -> float:
        """World z of the pivot point when it touches the floor."""
        return 0.0 if pivot == "flat" else self.radius

    def origin_from_point(self, local: np.ndarray, world: np.ndarray, rot: np.ndarray
                          ) -> np.ndarray:
        """Foot-frame origin such that foot-local point `local` sits at `world` (rotation rot)."""
        return world - rot @ local

    @staticmethod
    def point_world(local: np.ndarray, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
        return origin + rot @ local


def _foot_geometry(model: mujoco.MjModel, side: str) -> FootGeometry:
    ends, radii = [], []
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if name.startswith(f"{side}_foot") and name.endswith("_collision"):
            assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE, name
            axis = mat_from_quat(model.geom_quat[gid])[:, 2] * model.geom_size[gid, 1]
            ends += [model.geom_pos[gid] + axis, model.geom_pos[gid] - axis]
            radii.append(model.geom_size[gid, 0])
    assert ends, f"no foot capsules for {side}"
    ends = np.array(ends)
    r = float(np.max(radii))
    zc = float(np.mean(ends[:, 2]))
    assert np.allclose(ends[:, 2], zc, atol=1e-6), "foot capsules expected coplanar"
    heel = np.array([ends[:, 0].min(), 0.0, zc])
    toe = np.array([ends[:, 0].max(), 0.0, zc])
    sole = np.array([0.5 * (heel[0] + toe[0]), 0.0, zc - r])
    return FootGeometry(FOOT_BODY[side], heel, toe, sole, r)


# ---------------------------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------------------------


def _build_spec() -> mujoco.MjSpec:
    # Imported lazily: mjlab pulls in torch (~5 s).
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
    from mjlab.entity import Entity

    return Entity(get_g1_robot_cfg()).spec


class Robot:
    """G1 model + joint table + foot geometry + mirror map. Build once via `Robot.load()`."""

    def __init__(self, spec: mujoco.MjSpec):
        spec.worldbody.add_geom(
            name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
            rgba=[0.35, 0.37, 0.4, 1], contype=1, conaffinity=1,
        )
        raw = spec.compile()
        self.foot = {s: _foot_geometry(raw, s) for s in SIDES}
        for s in SIDES:
            body = spec.body(FOOT_BODY[s])
            fg = self.foot[s]
            for tag in ("heel", "toe", "sole"):
                body.add_site(name=f"{s}_{tag}", pos=getattr(fg, tag), size=[0.008, 0, 0],
                              rgba=[1, 0.6, 0.1, 1], group=4)
        self.spec = spec
        self.model = spec.compile()
        m = self.model

        names = [m.joint(j).name for j in range(m.njnt)
                 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        if tuple(names) != JOINT_NAMES:
            raise RuntimeError(f"mjlab G1 joint order changed: {names}")
        self.joint_names = JOINT_NAMES
        jids = np.array([m.joint(n).id for n in JOINT_NAMES])
        self.joint_ids = jids
        self.qpos_adr = m.jnt_qposadr[jids].copy()
        self.dof_adr = m.jnt_dofadr[jids].copy()
        self.joint_range = m.jnt_range[jids].copy()
        mid = self.joint_range.mean(axis=1)
        half = 0.5 * (self.joint_range[:, 1] - self.joint_range[:, 0]) * SOFT_LIMIT_FACTOR
        self.soft_range = np.stack([mid - half, mid + half], axis=1)

        self.effort_limit = np.zeros(NUM_JOINTS)
        jid_to_idx = {int(j): i for i, j in enumerate(jids)}
        for a in range(m.nu):
            assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
            self.effort_limit[jid_to_idx[int(m.actuator_trnid[a, 0])]] = m.actuator_forcerange[a, 1]
        if np.any(self.effort_limit <= 0):
            raise RuntimeError("every joint must have an actuator effort limit")

        self.pelvis_body_id = m.body(PELVIS_BODY).id
        self.mirror_perm, self.mirror_sign = self._build_mirror()

    @staticmethod
    @functools.cache
    def load() -> Robot:
        return Robot(_build_spec())

    # -- poses ---------------------------------------------------------------------------------

    def neutral_joints(self) -> np.ndarray:
        q = np.zeros(NUM_JOINTS)
        for n, v in NEUTRAL_JOINTS.items():
            q[JOINT_NAMES.index(n)] = v
        return q

    def neutral_pelvis(self) -> np.ndarray:
        return np.array([0.0, 0.0, NEUTRAL_PELVIS_Z, 0.0, 0.0, 0.0])

    def standing_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(pelvis, joints): the neutral pose with both soles level and resting on the floor
        (mjlab's spawn pose leaves them ~3 mm up and 0.3° toe-down), i.e. exactly what the
        foot lock makes of it -- so standing still is the limit of the slowest steps."""
        p, j = self.neutral_pelvis(), self.neutral_joints()
        d = self.fk(self.qpos_from_pose(p, j))
        for s in ("left", "right"):
            j[JOINT_NAMES.index(f"{s}_ankle_pitch_joint")] -= self.sole_pitch_world(d, s)
        d = self.fk(self.qpos_from_pose(p, j))
        p[2] -= np.mean([self.foot_pivot_world(d, s, "flat")[2] for s in ("left", "right")])
        return p, j

    def qpos_from_pose(self, pelvis: np.ndarray, joints: np.ndarray,
                       base_x: float = 0.0) -> np.ndarray:
        """pelvis = (dx, y, z, roll, pitch, yaw); world pelvis x = base_x + dx."""
        qpos = np.zeros(self.model.nq)
        qpos[0:3] = [base_x + pelvis[0], pelvis[1], pelvis[2]]
        qpos[3:7] = quat_from_rpy(*pelvis[3:6])
        qpos[self.qpos_adr] = joints
        return qpos

    def pose_from_qpos(self, qpos: np.ndarray, base_x: float = 0.0
                       ) -> tuple[np.ndarray, np.ndarray]:
        pelvis = np.concatenate([[qpos[0] - base_x, qpos[1], qpos[2]], rpy_from_quat(qpos[3:7])])
        return pelvis, qpos[self.qpos_adr].copy()

    def within_soft_limits(self, joints: np.ndarray, tol: float = 1e-6) -> np.ndarray:
        return (joints >= self.soft_range[:, 0] - tol) & (joints <= self.soft_range[:, 1] + tol)

    # -- mirror (A5) ---------------------------------------------------------------------------

    def _build_mirror(self) -> tuple[np.ndarray, np.ndarray]:
        """perm/sign so that mirrored[perm[i]] = sign[i] * q[i].

        A rotation about axis a reflects (y -> -y) into a rotation about -R a (angular
        velocity is a pseudo-vector), so sign = dot(axis_partner, -R axis).
        """
        m = self.model
        perm = np.zeros(NUM_JOINTS, dtype=int)
        sign = np.zeros(NUM_JOINTS)
        for i, n in enumerate(JOINT_NAMES):
            if n.startswith("left_"):
                partner = "right_" + n[5:]
            elif n.startswith("right_"):
                partner = "left_" + n[6:]
            else:
                partner = n
            j = JOINT_NAMES.index(partner)
            a = m.jnt_axis[self.joint_ids[i]]
            b = m.jnt_axis[self.joint_ids[j]]
            s = float(np.dot(b, -REFLECT @ a))
            if not np.isclose(abs(s), 1.0, atol=1e-6):
                raise RuntimeError(f"joint {n} has no mirror-compatible partner axis")
            perm[i], sign[i] = j, np.sign(s)
        return perm, sign

    def mirror_joints(self, joints: np.ndarray) -> np.ndarray:
        out = np.empty_like(joints)
        out[..., self.mirror_perm] = joints * self.mirror_sign
        return out

    @staticmethod
    def mirror_pelvis(pelvis: np.ndarray) -> np.ndarray:
        return pelvis * np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

    def mirror_pose(self, pelvis: np.ndarray, joints: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
        return self.mirror_pelvis(pelvis), self.mirror_joints(joints)

    def mirror_body_index(self) -> np.ndarray:
        """body id -> mirrored partner body id (by left_/right_ name swap)."""
        m = self.model
        out = np.arange(m.nbody)
        for b in range(m.nbody):
            n = m.body(b).name
            if n.startswith("left_"):
                out[b] = m.body("right_" + n[5:]).id
            elif n.startswith("right_"):
                out[b] = m.body("left_" + n[6:]).id
        return out

    # -- kinematics ----------------------------------------------------------------------------

    def new_data(self) -> mujoco.MjData:
        return mujoco.MjData(self.model)

    def fk(self, qpos: np.ndarray, data: mujoco.MjData | None = None) -> mujoco.MjData:
        d = data if data is not None else self.new_data()
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, d)
        return d

    def site_pose(self, data: mujoco.MjData, name: str) -> tuple[np.ndarray, np.ndarray]:
        sid = self.model.site(name).id
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, data.site_xmat[sid])
        return data.site_xpos[sid].copy(), q

    def foot_pivot_world(self, data: mujoco.MjData, side: str, pivot: str) -> np.ndarray:
        tag = {"heel": "heel", "toe": "toe", "flat": "sole"}[pivot]
        return data.site_xpos[self.model.site(f"{side}_{tag}").id].copy()

    def sole_pitch_world(self, data: mujoco.MjData, side: str) -> float:
        """Pitch of the foot frame's x axis (positive = toe down)."""
        x_axis = data.xmat[self.model.body(FOOT_BODY[side]).id].reshape(3, 3)[:, 0]
        return float(np.arctan2(-x_axis[2], np.hypot(x_axis[0], x_axis[1])))
