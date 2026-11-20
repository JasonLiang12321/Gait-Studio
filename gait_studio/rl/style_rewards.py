"""Style rewards: how closely each robot matches its reference target (the "gait" command).

Every term is an exponential kernel exp(-error / std²) in [0, 1]. They compare things that
don't depend on where the robot is or which way it faces: joint angles, key-body positions
relative to the pelvis in the robot's direction of travel, pelvis height and tilt, and foot contacts.

Turning (decided with the user):
- walking while turning keeps the full style; only the hip-yaw joints, which must rotate
  to steer, are left out of the joint reward in proportion to the turn rate;
- turning in place (slow and turning, the command's `turn_in_place` weight t) relaxes the
  *legs* (joints, leg bodies, contacts) by (1 - t); the upper body (waist, arms, torso)
  keeps its style.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

    from gait_studio.rl.gait_command import GaitCommand

LEG_JOINTS = slice(0, 12)  # left and right hip, knee, ankle (joint order, see README)
UPPER_JOINTS = slice(12, 29)  # waist and arms
HIP_YAW = (2, 8)  # left / right hip yaw, within LEG_JOINTS
LEG_BODIES = slice(0, 6)  # hip roll, knee, ankle roll links (export KEY_BODIES order)
UPPER_BODIES = slice(6, 13)  # torso, shoulders, elbows, wrists
FULL_TURN = 0.5  # rad/s: hip yaw is fully left out from this turn rate up


def _gait(env: ManagerBasedRlEnv, command_name: str) -> GaitCommand:
    return env.command_manager.get_term(command_name)


def _legs_weight(g: GaitCommand) -> torch.Tensor:
    return 1.0 - g.turn_in_place


def joint_pos(env: ManagerBasedRlEnv, command_name: str, group: str, std: float
              ) -> torch.Tensor:
    """Joint angles vs the reference. Legs: hip yaw fades out with the turn rate, and the
    whole term is relaxed while turning in place. Upper: always."""
    g = _gait(env, command_name)
    err = (g.robot.data.joint_pos - g.target["joint_pos"]) ** 2
    if group == "legs":
        err = err[:, LEG_JOINTS]
        twist = env.command_manager.get_command(g.cfg.twist_command)
        turning = (twist[:, 2].abs() / FULL_TURN).clamp(max=1.0)
        w = torch.ones_like(err)
        for j in HIP_YAW:
            w[:, j] = 1.0 - turning
        e = (w * err).sum(-1) / w.sum(-1)
        return _legs_weight(g) * torch.exp(-e / std**2)
    return torch.exp(-err[:, UPPER_JOINTS].mean(-1) / std**2)


def joint_vel(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    """Joint velocities vs the reference (legs relaxed while turning in place)."""
    g = _gait(env, command_name)
    err = (g.robot.data.joint_vel - g.target["joint_vel"]) ** 2
    legs = torch.exp(-err[:, LEG_JOINTS].mean(-1) / std**2)
    upper = torch.exp(-err[:, UPPER_JOINTS].mean(-1) / std**2)
    return 0.5 * (_legs_weight(g) * legs + upper)


def body_pos(env: ManagerBasedRlEnv, command_name: str, group: str, std: float
             ) -> torch.Tensor:
    """Key-body positions relative to the pelvis, in the robot's heading, vs the
    reference's (relative to its pelvis, x along the walking direction)."""
    g = _gait(env, command_name)
    ids = _body_ids(g)
    d = g.robot.data
    rel_w = d.body_link_pos_w[:, ids] - d.root_link_pos_w[:, None]
    h = 0.5 * g.travel_heading()
    z = torch.zeros_like(h)
    heading = torch.stack((torch.cos(h), z, z, torch.sin(h)), -1)[:, None]
    rel = quat_apply_inverse(heading.expand(-1, len(ids), -1), rel_w)
    sel = LEG_BODIES if group == "legs" else UPPER_BODIES
    e = ((rel - g.target["body_pos"]) ** 2).sum(-1)[:, sel].mean(-1)
    r = torch.exp(-e / std**2)
    return _legs_weight(g) * r if group == "legs" else r


def pelvis_height(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    g = _gait(env, command_name)
    e = (g.robot.data.root_link_pos_w[:, 2] - g.target["pelvis_pos"][:, 2]) ** 2
    return torch.exp(-e / std**2)


def pelvis_tilt(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    """Pelvis roll / pitch vs the reference's: gravity as seen from the pelvis."""
    g = _gait(env, command_name)
    down = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    # gravity in the pelvis frame: unchanged by heading, so only roll / pitch count
    ref = quat_apply_inverse(g.target["pelvis_quat"], down)
    robot = quat_apply_inverse(g.robot.data.root_link_quat_w, down)
    e = ((robot - ref) ** 2).sum(-1)
    return torch.exp(-e / std**2)


def foot_contact(env: ManagerBasedRlEnv, command_name: str, sensor_name: str
                 ) -> torch.Tensor:
    """Share of feet whose ground contact matches the reference, counted only as much as
    the steps matter: contact_weight (0 standing still, 1 from 0.3 m/s) and relaxed while
    turning in place."""
    g = _gait(env, command_name)
    found = env.scene[sensor_name].data.found > 0
    match = (found == g.ref_contact).float().mean(-1)
    return g.contact_weight * _legs_weight(g) * match


def _body_ids(g: GaitCommand) -> list[int]:
    ids = getattr(g, "_style_body_ids", None)
    if ids is None:
        names = list(g.robot.body_names)
        ids = [names.index(n) for n in g.ref.body_names]
        g._style_body_ids = ids
    return ids
