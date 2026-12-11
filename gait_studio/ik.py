"""Inverse kinematics for one limb: damped least squares on MuJoCo's Jacobians.

The pelvis stays fixed; only the limb's own joints move to put a foot (position and
orientation) or a hand where it is asked. Used for the default gait's legs, the editor's drag
handles and the engine's optional foot planting.

Connected to:
    uses     robot.py (the model), g1.py
    used by  defaults.py (legs), editor.py (drags), engine.py (foot planting), export.py, app.py
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from gait_studio.g1 import ARM_JOINTS, FOOT_BODY, HAND_SITE, JOINT_INDEX, LEG_JOINTS
from gait_studio.robot import Robot

PIVOT_SITE = {"heel": "heel", "toe": "toe", "flat": "sole", "sole": "sole"}


@dataclasses.dataclass
class IKResult:
    qpos: np.ndarray
    pos_err: float  # m
    rot_err: float  # rad (0 for position-only targets)
    iters: int
    converged: bool


class LimbIK:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.model = robot.model
        self.data = robot.new_data()
        m = self.model

        def idx(names):
            ji = np.array([JOINT_INDEX[n] for n in names])
            return ji, robot.qpos_adr[ji], robot.dof_adr[ji]

        self._leg = {s: idx(LEG_JOINTS[s]) for s in LEG_JOINTS}
        self._arm = {s: idx(ARM_JOINTS[s]) for s in ARM_JOINTS}
        self._foot_body = {s: m.body(FOOT_BODY[s]).id for s in FOOT_BODY}
        self._hand_site = {s: m.site(HAND_SITE[s]).id for s in HAND_SITE}
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    def _limits(self, ji: np.ndarray, soft: bool) -> np.ndarray:
        return (self.robot.soft_range if soft else self.robot.joint_range)[ji]

    def _forward(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def solve_foot(self, qpos: np.ndarray, side: str, pivot: str, target_pos: np.ndarray,
                   target_quat: np.ndarray, *, iters: int = 100, tol: float = 1e-6,
                   damping: float = 1e-4, soft_limits: bool = True,
                   fixed: tuple[str, ...] = (), move_pelvis: bool = False,
                   posture: np.ndarray | None = None, posture_gain: float = 0.2) -> IKResult:
        """Move `side` leg so the pivot site reaches target_pos and the foot frame target_quat.

        `fixed` leg joints keep their values; `move_pelvis` also lets the pelvis translate
        (its orientation stays), which is how a planted leg's joints can be set directly.
        `posture` (qpos) pulls the free joints toward it in the task's null space, so redundant
        solutions stay near that pose instead of drifting to extremes."""
        m, d = self.model, self.data
        ji, qadr, dadr = self._leg[side]
        keep = np.array([n not in fixed for n in LEG_JOINTS[side]])
        ji, qadr, dadr = ji[keep], qadr[keep], dadr[keep]
        n = len(ji)
        cols = np.concatenate([dadr, [0, 1, 2]]).astype(int) if move_pelvis else dadr
        lo, hi = self._limits(ji, soft_limits).T
        sid = m.site(f"{side}_{PIVOT_SITE[pivot]}").id
        bid = self._foot_body[side]
        q = qpos.copy()
        cur_quat = np.empty(4)
        err_rot = np.empty(3)
        q_post = None if posture is None else posture[qadr]
        pe = re = np.inf
        for it in range(1, iters + 1):
            self._forward(q)
            e_pos = target_pos - d.site_xpos[sid]
            mujoco.mju_mat2Quat(cur_quat, d.xmat[bid])
            mujoco.mju_subQuat(err_rot, target_quat, cur_quat)
            e_rot = d.xmat[bid].reshape(3, 3) @ err_rot
            pe, re = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pe < tol and re < tol:
                return IKResult(q, pe, re, it, True)
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, sid)
            J = np.vstack([self._jacp[:, cols], self._jacr[:, cols]])
            e = np.concatenate([e_pos, e_rot])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
            dq = J_pinv @ e
            if q_post is not None:  # null-space pull: never fights the foot target
                pull = np.zeros(len(cols))
                pull[:n] = posture_gain * (q_post - q[qadr])
                dq += (np.eye(len(cols)) - J_pinv @ J) @ pull
            dq *= min(1.0, 0.3 / (np.abs(dq).max() + 1e-12))
            q[qadr] = np.clip(q[qadr] + dq[:n], lo, hi)
            if move_pelvis:
                q[0:3] += dq[n:]
        return IKResult(q, pe, re, iters, False)

    def solve_orientation(self, qpos: np.ndarray, joints: tuple[str, ...], body: str,
                          target_quat: np.ndarray, *, iters: int = 60, tol: float = 1e-7,
                          damping: float = 1e-6) -> IKResult:
        """Turn `joints` so `body` gets `target_quat` (world). Other joints don't move.

        `rot_err` counts only the part of the error these joints could remove (for a hinge,
        rotation about its axis), so a target that's exact up to off-axis noise converges."""
        m, d = self.model, self.data
        ji = np.array([JOINT_INDEX[n] for n in joints])
        qadr, dadr = self.robot.qpos_adr[ji], self.robot.dof_adr[ji]
        lo, hi = self._limits(ji, True).T
        bid = m.body(body).id
        q = qpos.copy()
        cur, err = np.empty(4), np.empty(3)
        re, it = np.inf, 0
        for it in range(1, iters + 1):
            self._forward(q)
            mujoco.mju_mat2Quat(cur, d.xmat[bid])
            mujoco.mju_subQuat(err, target_quat, cur)
            e = d.xmat[bid].reshape(3, 3) @ err
            mujoco.mj_jacBody(m, d, self._jacp, self._jacr, bid)
            J = self._jacr[:, dadr]
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(3))
            re = float(np.linalg.norm(J @ (J_pinv @ e)))  # the part these joints can remove
            if re < tol:
                return IKResult(q, 0.0, re, it, True)
            dq = J_pinv @ e
            dq *= min(1.0, 0.3 / (np.abs(dq).max() + 1e-12))
            q_new = np.clip(q[qadr] + dq, lo, hi)
            if np.allclose(q_new, q[qadr], atol=1e-10):  # pinned at a limit
                break
            q[qadr] = q_new
        return IKResult(q, 0.0, re, it, False)

    def solve_hand(self, qpos: np.ndarray, side: str, target_pos: np.ndarray, *,
                   posture: np.ndarray | None = None, posture_gain: float = 0.1,
                   iters: int = 100, tol: float = 1e-5, damping: float = 1e-4,
                   soft_limits: bool = True) -> IKResult:
        """Move `side` arm so the palm site reaches target_pos; pulls toward `posture` (qpos)."""
        m, d = self.model, self.data
        ji, qadr, dadr = self._arm[side]
        lo, hi = self._limits(ji, soft_limits).T
        sid = self._hand_site[side]
        q = qpos.copy()
        q_ref = (posture if posture is not None else qpos)[qadr]
        n = len(ji)
        pe = np.inf
        for it in range(1, iters + 1):
            self._forward(q)
            e = target_pos - d.site_xpos[sid]
            pe = float(np.linalg.norm(e))
            if pe < tol:
                return IKResult(q, pe, 0.0, it, True)
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, sid)
            J = self._jacp[:, dadr]
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(3))
            null = np.eye(n) - J_pinv @ J  # posture pull never fights the hand target
            dq = J_pinv @ e + null @ (posture_gain * (q_ref - q[qadr]))
            dq *= min(1.0, 0.3 / (np.abs(dq).max() + 1e-12))
            q[qadr] = np.clip(q[qadr] + dq, lo, hi)
        return IKResult(q, pe, 0.0, iters, False)
