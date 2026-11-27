"""Left/right mirror symmetry for training (rsl_rl's symmetry data augmentation).

Every PPO mini-batch also gets its mirror image: observations and actions reflected across
the robot's sagittal plane, with the same advantages. A habit only one side has (veering one
way, one wrist bent) then cannot survive: the policy is trained on both. The reference is
itself symmetric (the right foot is the left foot half a cycle later, mirrored), so the
mirrored sample is just as valid.

Mirroring, per observation term (pelvis frame: x forward, y left, z up):

  base_lin_vel, projected_gravity   y -> -y          (vectors)
  base_ang_vel                      x, z -> -x, -z   (a pseudo-vector)
  joint_pos, joint_vel, actions     left <-> right with the joint axes' signs
                                    (Robot.mirror_perm / mirror_sign; the default pose
                                    and the action scale are themselves symmetric)
  command (vx, vy, wz)              vy, wz -> -vy, -wz
  gait_phase (sin, cos 2πφ)         φ -> φ + 0.5 (the other foot leads): both negate
  foot_* (critic)                   left <-> right; forces: y -> -y as well

A term with history (step 11) is that many copies of its layout, each mirrored alike.
An observation term not listed here is an error: adding an observation means deciding
how it mirrors.

`GaitRunner` is mjlab's runner with this switched on (mjlab's PPO config has no field for
it); the task registers it, so `gait-train` uses it. Playing / evaluating a policy needs
nothing: the networks are unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.rl import MjlabOnPolicyRunner

if TYPE_CHECKING:
    from tensordict import TensorDict

_VECTOR = {"base_lin_vel": (1, -1, 1), "projected_gravity": (1, -1, 1),
           "base_ang_vel": (-1, 1, -1), "command": (1, -1, -1), "gait_phase": (-1, -1)}
_JOINTS = ("joint_pos", "joint_vel", "actions")
_FEET = ("foot_height", "foot_air_time", "foot_contact")
_FEET_XYZ = ("foot_contact_forces",)

SYMMETRY_CFG = {"use_data_augmentation": True, "use_mirror_loss": False,
                "mirror_loss_coeff": 0.0,
                "data_augmentation_func": "gait_studio.rl.symmetry:mirror"}


def _joint_map(device) -> tuple[torch.Tensor, torch.Tensor]:
    """(index, sign): mirrored[:, i] = sign[i] * q[:, index[i]]."""
    from gait_studio.robot import Robot

    rb = Robot.load()
    perm = torch.as_tensor(rb.mirror_perm, device=device)
    sign = torch.as_tensor(rb.mirror_sign, dtype=torch.float32, device=device)
    index = torch.empty_like(perm)
    index[perm] = torch.arange(len(perm), device=device)  # mirrored[perm[i]] = sign[i] q[i]
    return index, sign[index]


def _group_map(env, group: str, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(index, sign) over a whole concatenated observation group."""
    om = env.observation_manager
    j_index, j_sign = _joint_map(device)
    idx, sgn, at = [], [], 0
    cfgs = om._group_obs_term_cfgs[group]
    for name, dims, tc in zip(om.active_terms[group], om.group_obs_term_dim[group], cfgs,
                              strict=True):
        n = dims[0]
        hist = max(tc.history_length, 1) if tc.flatten_history_dim else 1
        k = n // hist  # one step's values; a history is `hist` such blocks, oldest first
        r = torch.arange(k, device=device)
        if name in _VECTOR:
            i, s = r, torch.tensor(_VECTOR[name], dtype=torch.float32, device=device)
        elif name in _JOINTS:
            i, s = j_index, j_sign
        elif name in _FEET:  # (left, right)
            i, s = r.flip(0), torch.ones(k, device=device)
        elif name in _FEET_XYZ:  # (left xyz, right xyz)
            i = torch.cat((r[3:], r[:3]))
            s = torch.tensor((1, -1, 1, 1, -1, 1), dtype=torch.float32, device=device)
        else:
            raise KeyError(f"observation '{name}' has no mirror rule (gait_studio/rl/symmetry.py)")
        if len(i) != k or k * hist != n:
            raise ValueError(f"observation '{name}': {n} values, mirror rule for {len(i)}"
                             f" x {hist}")
        idx += [at + b * k + i for b in range(hist)]
        sgn += [s] * hist
        at += n
    return torch.cat(idx), torch.cat(sgn)


def _maps(env, groups, device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    cache = getattr(env, "_gait_mirror_maps", None)
    if cache is None:
        cache = {}
        env._gait_mirror_maps = cache
    for g in groups:
        if g not in cache:
            cache[g] = _group_map(env, g, device)
    return cache


def mirror_obs(env, group: str, x: torch.Tensor) -> torch.Tensor:
    index, sign = _maps(env, [group], x.device)[group]
    return x[..., index] * sign


def mirror_actions(x: torch.Tensor) -> torch.Tensor:
    index, sign = _joint_map(x.device)
    return x[..., index] * sign


def mirror(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """rsl_rl's data_augmentation_func: (original; mirrored) stacked along the batch."""
    env = getattr(env, "unwrapped", env)
    if obs is not None:
        m = obs.clone()
        for group in obs.keys():
            m[group] = mirror_obs(env, group, obs[group])
        obs = torch.cat((obs, m), dim=0)
    if actions is not None:
        actions = torch.cat((actions, mirror_actions(actions)), dim=0)
    return obs, actions


class GaitRunner(MjlabOnPolicyRunner):
    """mjlab's runner, with left/right mirror symmetry in PPO."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu",
                 **kwargs) -> None:
        train_cfg["algorithm"]["symmetry_cfg"] = dict(SYMMETRY_CFG)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
