"""Trust rewards (step 6): the robot does exactly what it is told, and nothing else.

Not falling is not enough: a policy that slips, drifts sideways, veers or fidgets when told
to stand is not one to trust. These terms reward reliability directly, and are weighted to
win over the style terms where the two conflict (trust first, then style).

Each is an exponential kernel in [0, 1]:

  standing_still   speed 0 and no turn: every joint still              (always 1 otherwise)
  no_slip          feet on the ground don't slide                       (always on)
  holds_line       averaged over ~1 s, no sideways drift / no veering   (always on)
  turn_steps       turning in place: step to the slow walk's foot timing, don't pivot

Step 7 (a policy that drags its feet at low speed: the contact style term fades below
0.3 m/s and the no_slip kernel saturates, so a late liftoff cost almost nothing):

  no_drag          penalty, linear in the sliding speed of each foot on the ground (never
                   saturates: a 30 cm/s drag costs 15x a 2 cm/s creep)
  lifts_on_time    penalty, feet on the ground while the reference has that foot clearly
                   in the air (>= LIFT above the floor) -- at every walking speed, no fade
  holds_line       axis="speed": averaged forward speed matches the reference speed (no
                   shuffling in place when told to walk slowly)

Step 7b (a step-7 fine-tune crabbed right at ~5 cm/s and marched in place when told to
stand: the tight kernels of no_drift / no_veer / standing_still had saturated, so a worse
error cost nothing more). Wide twins of the same kernels keep a gradient far from the target
while staying positive and bounded -- unbounded linear penalties were tried and made falling
pay (a pushed robot ending its episode beat a large negative reward):

  holds_line / standing_still   a second term with a wide std (registered in task.py)
  stands_planted   penalty, told to stand: feet off the ground (bounded: at most 2)

Every penalty here is bounded: no_drag clips each foot's speed at `cap`.

`holds_line` averages because a style may sway the pelvis from side to side within a
stride; the drift that matters is what is left after averaging over strides (two 1 s
averages in series: a ±10 cm/s sway at one stride per second leaves ~2.5 mm/s, while a
steady crab shows in full within a few seconds).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

    from gait_studio.rl.gait_command import GaitCommand

FOOT_SITES = ("left_foot", "right_foot")
STILL = 1e-3  # m/s, rad/s: a command (and reference speed) below this is "stand still"


def _gait(env: ManagerBasedRlEnv, command_name: str) -> GaitCommand:
    return env.command_manager.get_term(command_name)


def standing(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """(N,) bool: told to stand (speed and turn 0) and the reference is standing too."""
    g = _gait(env, command_name)
    twist = env.command_manager.get_command(g.cfg.twist_command)
    return (twist[:, :2].norm(dim=-1) < STILL) & (twist[:, 2].abs() < STILL) & (g.v_ref < STILL)


def standing_still(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    """Told to stand: all joints (legs, waist, arms) at rest. 1 when not standing."""
    g = _gait(env, command_name)
    r = torch.exp(-(g.robot.data.joint_vel ** 2).mean(-1) / std**2)
    return torch.where(standing(env, command_name), r, torch.ones_like(r))


def no_slip(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, std: float
            ) -> torch.Tensor:
    """Feet on the ground don't slide: horizontal speed of each foot (sole site) in contact."""
    g = _gait(env, command_name)
    ids = getattr(g, "_trust_site_ids", None)
    if ids is None:
        ids = [list(g.robot.site_names).index(n) for n in FOOT_SITES]
        g._trust_site_ids = ids
    on = (env.scene[sensor_name].data.found > 0).float()
    v2 = (g.robot.data.site_lin_vel_w[:, ids, :2] ** 2).sum(-1)
    return torch.exp(-(on * v2).sum(-1) / std**2)


def turn_steps(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
    """Turning in place: share of feet whose contact matches the slowest walk's (stand_ramp)
    timing at the current phase, so turns are stepped, not pivoted. 0 otherwise."""
    g = _gait(env, command_name)
    found = env.scene[sensor_name].data.found > 0
    want = g.ref.contact(torch.full_like(g.v_ref, g.ref.stand_ramp), g.phase)
    return g.turn_in_place * (found == want).float().mean(-1)


class holds_line:
    """Averaged (two `tau`-second averages in series): no sideways drift (`axis="side"`, m/s,
    in the direction of travel) or no unasked-for turning (`axis="yaw"`, the yaw-rate
    error vs the command, rad/s)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self.inner = torch.zeros(env.num_envs, device=env.device)
        self.avg = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.inner[ids] = 0.0
        self.avg[ids] = 0.0

    def __call__(self, env: ManagerBasedRlEnv, command_name: str, axis: str, std: float,
                 tau: float = 1.0) -> torch.Tensor:
        g = _gait(env, command_name)
        d = g.robot.data
        if axis == "side":
            h = g.travel_heading()
            v = d.root_link_lin_vel_w[:, :2]
            x = -torch.sin(h) * v[:, 0] + torch.cos(h) * v[:, 1]
        elif axis == "speed":  # step 7: forward speed error vs the reference speed (m/s)
            h = g.travel_heading()
            v = d.root_link_lin_vel_w[:, :2]
            x = torch.cos(h) * v[:, 0] + torch.sin(h) * v[:, 1] - g.v_ref
        else:
            twist = env.command_manager.get_command(g.cfg.twist_command)
            x = d.root_link_ang_vel_w[:, 2] - twist[:, 2]
        a = min(env.step_dt / tau, 1.0)
        self.inner += (x - self.inner) * a
        self.avg += (self.inner - self.avg) * a
        return torch.exp(-self.avg**2 / std**2)


# -- step 7 ------------------------------------------------------------------------------------

LIFT = 0.02  # m: the reference foot this far above the floor is clearly in the air


def _foot_sites(g: GaitCommand) -> list[int]:
    ids = getattr(g, "_trust_site_ids", None)
    if ids is None:
        ids = [list(g.robot.site_names).index(n) for n in FOOT_SITES]
        g._trust_site_ids = ids
    return ids


def no_drag(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, cap: float = 0.5
            ) -> torch.Tensor:
    """Sum over feet on the ground of their horizontal (sole site) speed, m/s, each clipped
    at `cap` (bounded: a penalty must never make falling pay). Use with a negative weight."""
    g = _gait(env, command_name)
    on = (env.scene[sensor_name].data.found > 0).float()
    v = g.robot.data.site_lin_vel_w[:, _foot_sites(g), :2].norm(dim=-1).clamp(max=cap)
    return (on * v).sum(-1)


def reference_clearance(path: str) -> np.ndarray:
    """(speeds, phases, 2) height of the lowest point of each reference foot above the
    table's floor (the collision capsules on the G1 model, by forward kinematics)."""
    import mujoco

    from gait_studio.robot import Robot

    rb = Robot.load()
    m = rb.model
    d = mujoco.MjData(m)
    caps = [[gid for gid in range(m.ngeom) if m.geom(gid).name.startswith(f"{s}_foot")
             and m.geom(gid).name.endswith("_collision")] for s in ("left", "right")]
    with np.load(path) as z:
        pelvis_pos, pelvis_quat, joints = z["pelvis_pos"], z["pelvis_quat"], z["joint_pos"]
    S, P = joints.shape[:2]
    low = np.empty((S, P, 2))
    for i in range(S):
        for j in range(P):
            d.qpos[:3] = pelvis_pos[i, j]
            d.qpos[3:7] = pelvis_quat[i, j]
            d.qpos[rb.qpos_adr] = joints[i, j]
            mujoco.mj_kinematics(m, d)
            for k, ids in enumerate(caps):
                lo = np.inf
                for gid in ids:
                    az = abs(d.geom_xmat[gid, 8]) * m.geom_size[gid, 1]
                    lo = min(lo, d.geom_xpos[gid, 2] - az - m.geom_size[gid, 0])
                low[i, j, k] = lo
    return low - low.min()


def _clearance(g: GaitCommand) -> torch.Tensor:
    """(N, 2) the reference feet's clearance at each robot's speed and phase (bilinear, as
    Reference.lookup)."""
    tab = getattr(g, "_trust_clearance", None)
    if tab is None:
        tab = torch.as_tensor(reference_clearance(g.cfg.reference), dtype=torch.float32,
                              device=g.device)
        g._trust_clearance = tab
    ref = g.ref
    S, P = tab.shape[:2]
    v = g.v_ref.clamp(0.0, ref.v0)
    i0 = (torch.searchsorted(ref.speeds, v.contiguous(), right=True) - 1).clamp(0, max(S - 2, 0))
    i1 = (i0 + 1).clamp(max=S - 1)
    gap = ref.speeds[i1] - ref.speeds[i0]
    a = torch.where(gap > 0, (v - ref.speeds[i0]) / gap.clamp(min=1e-9), torch.zeros_like(v))
    x = (g.phase % 1.0) * P
    j0 = x.floor().long() % P
    j1 = (j0 + 1) % P
    b = (x - x.floor())[:, None]
    a = a[:, None]
    return ((1 - a) * ((1 - b) * tab[i0, j0] + b * tab[i0, j1])
            + a * ((1 - b) * tab[i1, j0] + b * tab[i1, j1]))


def lifts_on_time(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                  lift: float = LIFT) -> torch.Tensor:
    """Number of feet on the ground while the reference has them >= `lift` m up. Use with a
    negative weight. Standing (reference at 0 m/s) never counts: both feet are down."""
    g = _gait(env, command_name)
    on = env.scene[sensor_name].data.found > 0
    return (on & (_clearance(g) >= lift)).float().sum(-1)


# -- step 7b -----------------------------------------------------------------------------------


def stands_planted(env: ManagerBasedRlEnv, command_name: str, sensor_name: str
                   ) -> torch.Tensor:
    """Told to stand: number of feet off the ground, 0 otherwise. Use with a negative
    weight."""
    off = (env.scene[sensor_name].data.found == 0).float().sum(-1)
    return off * standing(env, command_name).float()
