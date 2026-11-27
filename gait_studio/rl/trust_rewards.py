"""Trust rewards (step 6): the robot does exactly what it is told, and nothing else.

Not falling is not enough: a policy that slips, drifts sideways, veers or fidgets when told
to stand is not one to trust. These terms reward reliability directly, and are weighted to
win over the style terms where the two conflict (trust first, then style).

Each is an exponential kernel in [0, 1]:

  standing_still   speed 0 and no turn: every joint still              (always 1 otherwise)
  no_slip          feet on the ground don't slide                       (always on)
  holds_line       averaged over ~1 s, no sideways drift / no veering   (always on)
  follows_turn     yaw rate vs the commanded turn plus the reference's own hip twist

Step 8: turn_steps (turning in place: share of time each foot matched the slow walk's
timing, 0.5) is gone -- style_rewards.step_timing covers turning in place at full weight.
follows_turn replaces mjlab's turn tracking (task.py). mjlab's counted every roll /
pitch rate and the authored twist (up to ±0.45 rad/s) as error, burying the small steady
yaw a policy must notice to walk straight: with it, mirrored policies each curved one way or
the other at 6-11 °/s; with follows_turn they walked straight (~2 °/s, no bias).

(Steps 7 / 7b added a drag penalty, lift-on-time, slow-speed tracking, wide twins and a
stand-on-both-feet penalty. They cured step 6's sliding but made the gait hesitant to step,
jittery in contact at slow speed and the arms worse; step 8 goes back to step 6 and fixes
its slip at the cause instead -- see task.py.)

`holds_line` averages because a style may sway the pelvis from side to side within a
stride; the drift that matters is what is left after averaging over strides (two 1 s
averages in series: a ±10 cm/s sway at one stride per second leaves ~2.5 mm/s, while a
steady crab shows in full within a few seconds).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

    from gait_studio.rl.gait_command import GaitCommand

FOOT_SITES = ("left_foot", "right_foot")
STILL = 1e-3  # m/s, rad/s: a command (and reference speed) below this is "stand still"


def _gait(env: ManagerBasedRlEnv, command_name: str) -> GaitCommand:
    return env.command_manager.get_term(command_name)


def _foot_sites(g: GaitCommand) -> list[int]:
    ids = getattr(g, "_trust_site_ids", None)
    if ids is None:
        ids = [list(g.robot.site_names).index(n) for n in FOOT_SITES]
        g._trust_site_ids = ids
    return ids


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


def no_slip(env: ManagerBasedRlEnv, command_name: str, sensor_name: str, std: float,
            kind: str = "gauss") -> torch.Tensor:
    """Feet on the ground don't slide: horizontal speed of each foot (sole site) in contact
    (world frame: a planted foot's reference speed is 0, as MimicLite tracks it). `kind`
    "l1" (step 10): exp(-sum |v| / std), steepest at 0 -- the last cm/s still costs."""
    g = _gait(env, command_name)
    on = (env.scene[sensor_name].data.found > 0).float()
    v2 = (g.robot.data.site_lin_vel_w[:, _foot_sites(g), :2] ** 2).sum(-1)
    if kind == "l1":
        return torch.exp(-(on * v2.sqrt()).sum(-1) / std)
    return torch.exp(-(on * v2).sum(-1) / std**2)


def follows_turn(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    """Yaw rate vs the commanded turn plus the reference's own hip twist (roll / pitch are
    the style's: pelvis tilt vs the reference)."""
    g = _gait(env, command_name)
    twist = env.command_manager.get_command(g.cfg.twist_command)
    want = twist[:, 2] + g.target["pelvis_ang_vel"][:, 2]
    e = (g.robot.data.root_link_ang_vel_w[:, 2] - want) ** 2
    return torch.exp(-e / std**2)


class holds_line:
    """Averaged (two `tau`-second averages in series): no sideways drift (`axis="side"`, m/s,
    in the direction of travel) or no unasked-for turning (`axis="yaw"`, the yaw-rate error
    vs the command, rad/s)."""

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
            # step 12: drift is sideways motion beyond the export's own sway (a slow cycle,
            # 1.7 s, outlasts the averages: the authored sway cost up to 9 % here)
            from gait_studio.rl.style_rewards import side_velocity
            x = side_velocity(env, g) - g.target["pelvis_lin_vel"][:, 1]
        else:
            twist = env.command_manager.get_command(g.cfg.twist_command)
            x = d.root_link_ang_vel_w[:, 2] - twist[:, 2]
        a = min(env.step_dt / tau, 1.0)
        self.inner += (x - self.inner) * a
        self.avg += (self.inner - self.avg) * a
        return torch.exp(-self.avg**2 / std**2)
