"""The "gait" command: each robot's gait clock and its reference target from the export.

For each robot, every step:

    v_signed <- the commanded forward speed, rate-limited to ACCEL m/s² (a speed change
              eases in; the reference never jumps to another stride); negative walks
              backwards (down to -back_speed). v_ref = |v_signed|, direction = its sign.
    phase  <- (phase + direction * cadence(v_ref) * dt) % 1    random at each episode start;
              held while standing (v_ref 0, no turn)
    target <- Reference.lookup(v_ref, phase)               joints, pelvis, key bodies
    ref_contact, contact_weight(v_ref), turn_in_place      for the style rewards

Walking backwards plays the same motion in reverse: the clock runs back through the cycle,
so every pose and planted foot is the export's, and the target's velocities (pelvis, joints,
angular momentum, torso rate) change sign.

The policy observes (sin 2π·phase, cos 2π·phase). The command reads the speed / turn command
("twist"), so it must come after it in the command dict. With debug_vis on it also draws the
reference as a ghost robot in the viewer.

Connected to:
    uses     ../reference.py (lookup, cadence, contacts)
    used by  task.py (the "gait" command), style_rewards.py + trust_rewards.py (the target),
             export.py
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from gait_studio.reference import Reference

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

ACCEL = 0.5  # m/s²: how fast the reference speed follows the command
TURN_SPEED = 0.3  # m/s: below this a turn command counts as turning in place ...
TURN_RATE = 0.2  # rad/s: ... fully from this yaw rate up
_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# target fields that are rates: negated when the clock runs backwards (step 19)
_VELOCITY_FIELDS = ("pelvis_lin_vel", "pelvis_ang_vel", "joint_vel", "angmom", "torso_ang_vel")


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    h = 0.5 * yaw
    z = torch.zeros_like(h)
    return torch.stack((torch.cos(h), z, z, torch.sin(h)), dim=-1)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw), dim=-1)


def _add_reference_angmom(ref: Reference, mj_model, robot, sensor: str) -> None:
    """Step 17: the reference's own whole-body angular momentum (the training model's
    `sensor`, about the centre of mass, travel frame), per table row and phase and for
    stepping in place, added as an "angmom" field so lookups interpolate it; step 17c: the
    torso's angular velocity too (travel frame), as "torso_ang_vel"."""
    import mujoco

    d = mujoco.MjData(mj_model)
    idx = robot.indexing
    fq, fv = idx.free_joint_q_adr.cpu().numpy(), idx.free_joint_v_adr.cpu().numpy()
    jq, jv = idx.joint_q_adr.cpu().numpy(), idx.joint_v_adr.cpu().numpy()
    cols = [ref.joint_names.index(n) for n in robot.joint_names]
    adr = mj_model.sensor_adr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, sensor)]
    torso = int(robot.indexing.body_ids[list(robot.body_names).index("torso_link")])
    R = np.zeros(9)
    vel6 = np.zeros(6)

    def angmom(t: dict[str, np.ndarray]) -> np.ndarray:  # fields (..., k) -> (..., 6)
        lead = t["pelvis_quat"].shape[:-1]
        flat = {k: v.reshape(-1, v.shape[-1]) for k, v in t.items()}
        out = np.zeros((len(flat["pelvis_quat"]), 6))
        for i in range(len(out)):
            d.qpos[:], d.qvel[:] = 0.0, 0.0
            d.qpos[fq[0:3]] = flat["pelvis_pos"][i]
            d.qpos[fq[3:7]] = flat["pelvis_quat"][i]
            d.qpos[jq] = flat["joint_pos"][i, cols]
            mujoco.mju_quat2Mat(R, flat["pelvis_quat"][i])
            d.qvel[fv[0:3]] = flat["pelvis_lin_vel"][i]
            d.qvel[fv[3:6]] = R.reshape(3, 3).T @ flat["pelvis_ang_vel"][i]  # local
            d.qvel[jv] = flat["joint_vel"][i, cols]
            mujoco.mj_forward(mj_model, d)
            out[i, :3] = d.sensordata[adr:adr + 3]
            mujoco.mj_objectVelocity(mj_model, d, mujoco.mjtObj.mjOBJ_BODY, torso, vel6, 0)
            out[i, 3:] = vel6[:3]  # world angular velocity (the reference travels along x)
        return out.reshape(*lead, 6)

    keys = ("pelvis_pos", "pelvis_quat", "joint_pos", "pelvis_lin_vel", "pelvis_ang_vel",
            "joint_vel")
    as_np = lambda tab: {k: tab[k].double().cpu().numpy() for k in keys}
    f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=ref.device)
    both = angmom(as_np(ref.table))
    ref.table["angmom"], ref.table["torso_ang_vel"] = f32(both[..., :3]), f32(both[..., 3:])
    if ref.in_place is not None:
        both = angmom(as_np(ref.in_place))
        ref.in_place["angmom"] = f32(both[..., :3])
        ref.in_place["torso_ang_vel"] = f32(both[..., 3:])


class GaitCommand(CommandTerm):
    cfg: GaitCommandCfg

    def __init__(self, cfg: GaitCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.ref = Reference(cfg.reference, device=self.device)
        self.robot = env.scene[cfg.entity_name]
        n = self.num_envs
        self.phase = torch.zeros(n, device=self.device)
        self.v_ref = torch.zeros(n, device=self.device)  # the reference speed, |v_signed|
        self.v_signed = torch.zeros(n, device=self.device)  # negative: walking backwards
        self.direction = torch.ones(n, device=self.device)  # +1 forward, -1 backwards
        self._dt: float | torch.Tensor = 0.0
        self.target: dict[str, torch.Tensor] = {}
        self.ref_contact = torch.zeros(n, 2, dtype=torch.bool, device=self.device)
        self.contact_weight = torch.zeros(n, device=self.device)
        self.turn_in_place = torch.zeros(n, device=self.device)
        self._ghost_model = None
        if cfg.angular_momentum:
            _add_reference_angmom(self.ref, env.sim.mj_model, self.robot, cfg.angmom_sensor)
        self._lookup()

    # -- command interface -------------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:
        a = 2 * math.pi * self.phase
        return torch.stack((torch.sin(a), torch.cos(a)), dim=-1)

    def compute(self, dt, env_ids=None) -> None:
        self._dt = dt  # (scalar, or per env: 0 for robots reset this step)
        super().compute(dt, env_ids)

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only at episode start (the resampling time is longer than any episode): a random
        # point in the cycle, and the reference starts from standing, like the robot.
        self.phase[env_ids] = torch.rand(len(env_ids), device=self.device)
        self.v_ref[env_ids] = 0.0
        self.v_signed[env_ids] = 0.0
        self.direction[env_ids] = 1.0

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        twist = self._env.command_manager.get_command(self.cfg.twist_command)
        dt = 0.0 if env_ids is not None else self._dt  # reset path: no time passes
        if not isinstance(dt, torch.Tensor):
            dt = torch.full_like(self.v_ref, float(dt))
        want = twist[:, 0].clamp(-self.cfg.back_speed, self.ref.v0)
        step = ACCEL * dt
        self.v_signed = self.v_signed + torch.maximum(torch.minimum(want - self.v_signed, step),
                                                      -step)
        self.v_ref = self.v_signed.abs()
        # (at 0 the last direction is kept: a turn in place doesn't flip the clock)
        self.direction = torch.where(self.v_signed > 0, 1.0,
                                     torch.where(self.v_signed < 0, -1.0, self.direction))
        rate = self.ref.cadence(self.v_ref)
        if self.cfg.hold_clock_when_standing:  # step 6: a still clock for a still robot
            rate = rate * ((self.v_ref > 0) | (twist[:, 2] != 0)).float()
        self.phase = (self.phase + self.direction * rate * dt) % 1.0
        slow = 1.0 - (self.v_ref / TURN_SPEED).clamp(max=1.0)
        self.turn_in_place = slow * (twist[:, 2].abs() / TURN_RATE).clamp(max=1.0)
        self._lookup()

    def _lookup(self) -> None:
        self.target = self.ref.lookup(self.v_ref, self.phase)
        self.ref_contact = self.ref.contact(self.v_ref, self.phase)
        if self.ref.in_place is not None:  # step 9: turning in place steps in place
            t = self.turn_in_place
            ip = self.ref.lookup_in_place(self.phase)
            for k, val in ip.items():
                w = t.reshape((-1,) + (1,) * (val.dim() - 1))
                walk = self.target[k]
                if k in ("pelvis_quat", "body_quat"):
                    val = torch.where((val * walk).sum(-1, keepdim=True) < 0, -val, val)
                    mix = (1 - w) * walk + w * val
                    self.target[k] = mix / mix.norm(dim=-1, keepdim=True)
                else:
                    self.target[k] = (1 - w) * walk + w * val
            self.ref_contact = torch.where((t >= 0.5)[:, None],
                                           self.ref.contact_in_place(self.phase),
                                           self.ref_contact)
        self.contact_weight = self.ref.contact_weight(self.v_ref)
        back = self.direction < 0
        if back.any():  # time reversed: every velocity changes sign
            for k in _VELOCITY_FIELDS:
                if k in self.target:
                    val = self.target[k]
                    sgn = self.direction.reshape((-1,) + (1,) * (val.dim() - 1))
                    self.target[k] = val * sgn

    def travel_heading(self) -> torch.Tensor:
        """(N,) the direction each robot travels: its pelvis heading minus the reference's
        own pelvis yaw at this phase (a style's hip twist is not a change of direction)."""
        q = self.target["pelvis_quat"]
        w, x, y, z = q.unbind(-1)
        ref_yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return self.robot.data.heading_w - ref_yaw

    # -- ghost ---------------------------------------------------------------------------------

    def ghost_qpos(self, env_id: int) -> np.ndarray:
        """The reference pose drawn at this robot: its spot and heading, the reference's
        height, tilt and joint angles."""
        mj = self._env.sim.mj_model
        idx = self.robot.indexing
        q = np.zeros(mj.nq)
        heading = self.travel_heading()[env_id:env_id + 1]
        root = self.robot.data.root_link_pos_w[env_id]
        quat = _quat_mul(_yaw_quat(heading), self.target["pelvis_quat"][env_id:env_id + 1])[0]
        free = idx.free_joint_q_adr.cpu().numpy()
        q[free[0:2]] = root[:2].cpu().numpy()
        q[free[2]] = float(self.target["pelvis_pos"][env_id, 2])
        q[free[3:7]] = quat.cpu().numpy()
        names = list(self.robot.joint_names)
        cols = [self.ref.joint_names.index(n) for n in names]
        q[idx.joint_q_adr.cpu().numpy()] = self.target["joint_pos"][env_id, cols].cpu().numpy()
        return q

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        envs = visualizer.get_env_indices(self.num_envs)
        if not envs:
            return
        if self._ghost_model is None:
            m = copy.deepcopy(self._env.sim.mj_model)
            for g in range(m.ngeom):  # visual geoms only, tinted
                if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0:
                    m.geom_rgba[g, 3] = 0
                else:
                    m.geom_rgba[g] = self.cfg.ghost_color
            self._ghost_model = m
        feet = [self.robot.body_names.index(n) for n in _FEET]
        for e in envs:
            visualizer.add_ghost_mesh(self.ghost_qpos(e), model=self._ghost_model,
                                      label=f"gait_ghost_{e}")
            for k, b in enumerate(feet):  # reference contact under each foot
                p = self.robot.data.body_link_pos_w[e, b].cpu().numpy().copy()
                p[2] = 0.01
                down = bool(self.ref_contact[e, k])
                visualizer.add_sphere(p, 0.03, (0.1, 0.8, 0.2, 0.9) if down
                                      else (0.6, 0.6, 0.6, 0.4), label=f"gait_contact_{e}_{k}")


@dataclass(kw_only=True)
class GaitCommandCfg(CommandTermCfg):
    reference: str
    """The export (.npz) from Gait Studio."""
    entity_name: str = "robot"
    twist_command: str = "twist"
    resampling_time_range: tuple[float, float] = (1e9, 1e9)  # only at episode start
    ghost_color: tuple[float, float, float, float] = (0.35, 0.6, 1.0, 0.45)
    hold_clock_when_standing: bool = True
    """Step 6: the phase stops while standing (speed 0, no turn), so the observed clock
    gives the policy nothing to move to."""
    angular_momentum: bool = False
    """Step 17: add the reference's own angular momentum to its table ("angmom" target),
    for trust_rewards.angular_momentum_vs_reference."""
    angmom_sensor: str = "robot/root_angmom"
    back_speed: float = 0.0
    """Step 19: the fastest backwards speed (m/s); 0: forward only. Backwards plays the
    export with time reversed."""

    def build(self, env: ManagerBasedRlEnv) -> GaitCommand:
        return GaitCommand(self, env)
