"""Trust rewards: the robot does exactly what it is told, and nothing else.

Not falling is not enough: a policy that slips, drifts sideways, veers or fidgets when told to
stand is not one to trust. These terms reward reliability directly, and are weighted to win
over the style terms where the two conflict.

Kernels in [0, 1]:

  standing_still   speed 0 and no turn: every joint still              (always 1 otherwise)
  no_slip          feet on the ground do not slide (gaussian or l1)     (always on)
  holds_line       averaged over ~1 s, no sideways drift and no veering (always on)
  follows_turn     yaw rate against the commanded turn plus the reference's own hip twist
                   (replaces mjlab's, which also counts roll / pitch rates and the authored
                   twist as error)
  follows_speed    pelvis velocity against the command plus the reference's own bounce,
                   sway and surge (replaces mjlab's speed tracking)

Penalties, each counting only what exceeds the reference's own motion:
angular_momentum_vs_reference, action_rate_vs_reference, torso_ang_vel_vs_reference.

holds_line averages because a style may sway the pelvis from side to side within a stride;
the drift that matters is what is left after averaging over strides (two 1 s averages in
series: a ±10 cm/s sway at one stride per second leaves ~2.5 mm/s, while a steady crab shows
in full within a few seconds).

Connected to:
    uses     gait_command.py (the reference's own motion), style_rewards.py (kernels)
    used by  task.py (TRUST_REWARDS)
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


def follows_speed(env: ManagerBasedRlEnv, command_name: str, std: float,
                  relative_floor: float | None = None,
                  fwd_std: float | None = None) -> torch.Tensor:
    """Step 17: the pelvis velocity vs the command plus the reference's own bounce, sway and
    surge, in the direction of travel (used for speed tracking instead of mjlab's, which
    counts every vertical and sideways pelvis velocity as error -- 8 cm of Bounce or Sway
    cost a perfect copy of the export 40 % of it -- and turns the forward speed into
    'vertical' when the pelvis is pitched).

    Step 18 (test): with `relative_floor`, the error is scaled by the commanded speed (std
    becomes std * max(|command|, relative_floor)). At a fixed std of 0.5 m/s, standing still
    when told to walk 0.1 m/s kept 96 % of the reward, so the policies never walked slower
    than ~0.15 m/s; scaled (floor 0.2), it keeps 37 %.

    Step 18b: only the forward error is scaled; sideways and vertical keep `std`. Scaling
    all three made the reference's own sway / bounce velocity (~0.4 m/s for an 11 cm sway)
    dominate the term (a penguin teacher earned 0.54 of 2 vs 1.51 unscaled), burying the
    forward-speed signal it was meant to sharpen.

    Step 18c (a test, fine-tuning only): `fwd_std` replaces `std` for the forward error
    (still scaled by the command), e.g. 0.25 for twice as tight.

    Step 19: walking backwards, the target's surge is the reversed reference's (negative
    speed): the command is compared with the signed reference speed."""
    g = _gait(env, command_name)
    twist = env.command_manager.get_command(g.cfg.twist_command)
    h = g.travel_heading()
    v = g.robot.data.root_link_lin_vel_w
    c, s = torch.cos(h), torch.sin(h)
    along, side = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]
    ref = g.target["pelvis_lin_vel"]  # travel frame, includes the reference speed v_ref
    want = torch.stack((twist[:, 0] + ref[:, 0] - g.v_signed, twist[:, 1] + ref[:, 1],
                        ref[:, 2]), -1)
    err2 = (torch.stack((along, side, v[:, 2]), -1) - want) ** 2
    if relative_floor is None:
        return torch.exp(-err2.sum(-1) / std**2)
    f_std = (std if fwd_std is None else fwd_std) * \
        twist[:, :2].norm(dim=-1).clamp(min=relative_floor)
    return torch.exp(-err2[:, 0] / f_std**2 - err2[:, 1:].sum(-1) / std**2)


def angular_momentum_vs_reference(env: ManagerBasedRlEnv, command_name: str,
                                  sensor_name: str) -> torch.Tensor:
    """Step 17 (a penalty: negative weight): whole-body angular momentum minus the
    reference's own (GaitCommandCfg.angular_momentum), squared. mjlab's penalised all of
    it, so a high knee lift's swing was charged as if the robot were tumbling."""
    g = _gait(env, command_name)
    L = env.scene[sensor_name].data
    ref = g.target["angmom"]  # travel frame
    h = g.travel_heading()
    c, s = torch.cos(h), torch.sin(h)
    ref_w = torch.stack((c * ref[:, 0] - s * ref[:, 1], s * ref[:, 0] + c * ref[:, 1],
                         ref[:, 2]), -1)
    return ((L - ref_w) ** 2).sum(-1)


def torso_ang_vel_vs_reference(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Step 17c (a penalty: negative weight): the torso's roll / pitch rate minus the
    reference's own, squared. mjlab's body_ang_vel penalised all of it, so a style's torso
    rock and twist cost a perfect copy (titan_run_1.33: 0.12 per step at 1.33 m/s)."""
    g = _gait(env, command_name)
    b = list(g.robot.body_names).index("torso_link")
    w = g.robot.data.body_link_ang_vel_w[:, b]
    ref = g.target["torso_ang_vel"]  # travel frame
    h = g.travel_heading()
    c, s = torch.cos(h), torch.sin(h)
    ref_x, ref_y = c * ref[:, 0] - s * ref[:, 1], s * ref[:, 0] + c * ref[:, 1]
    return (w[:, 0] - ref_x) ** 2 + (w[:, 1] - ref_y) ** 2


class action_rate_vs_reference:
    """Step 17b (a penalty: negative weight): the change in the action from one step to the
    next minus the reference's own change (its joint targets in action units), squared and
    summed. mjlab's action_rate_l2 charged a perfect copy of the export for the export's own
    motion -- on a G1 the wrists' action scale is tiny (5 N m motors), so a flapping-wrist
    style at 1.33 m/s cost 0.55 per step, more than the whole arm style reward paid. Like
    mjlab's, the history is zero after a reset (the first step counts the action itself
    minus the reference's)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        g = _gait(env, cfg.params["command_name"])
        act = env.action_manager.get_term(cfg.params.get("action_name", "joint_pos"))
        self.cols = [g.ref.joint_names.index(n) for n in act.target_names]
        self.act = act
        self.prev = torch.zeros(env.num_envs, len(self.cols), device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.prev[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRlEnv, command_name: str,
                 action_name: str = "joint_pos") -> torch.Tensor:
        g = _gait(env, command_name)
        ref = (g.target["joint_pos"][:, self.cols] - self.act.offset) / self.act.scale
        am = env.action_manager
        e = ((am.action - am.prev_action) - (ref - self.prev)) ** 2
        self.prev = ref.clone()
        return e.sum(-1)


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
                 tau: float = 1.0, ref_twist: bool = False) -> torch.Tensor:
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
            if ref_twist:  # step 17: the style's own hip twist is not veering (as follows_turn;
                # a slow cycle's twist outlasts the 1 s averages: up to 22 % of this term)
                x = x - g.target["pelvis_ang_vel"][:, 2]
        a = min(env.step_dt / tau, 1.0)
        self.inner += (x - self.inner) * a
        self.avg += (self.inner - self.avg) * a
        return torch.exp(-self.avg**2 / std**2)
