"""Style rewards: how closely each robot matches its reference target (the "gait" command).

Each term is a kernel in [0, 1] -- gaussian exp(-e² / std²) or l1 exp(-|e| / std), the l1
one steepest at zero error -- on quantities that do not depend on where the robot is or which
way it faces:

  joint_pos, joint_vel      joint angles / speeds against the reference, by group (legs, the
                            step's shape, the balancing joints, waist, arms, upper body;
                            mean or worst joint)
  body_pos                  key-body positions relative to the pelvis, in the robot's
                            direction of travel
  pelvis_height / _tilt     pelvis height and tilt; pelvis_sway: its sideways velocity
  foot_contact              feet whose ground contact matches the reference
  step_timing               each touchdown / liftoff, by how close it is to the export's
                            moment for it (once per foot per cycle)
  step_symmetry             even left / right steps (each touchdown half a cycle after the
                            other foot's)
  foot_spacing              where each foot lands relative to the other, against the export

Turning: walking while turning keeps the full style, except that the hip-yaw joints (which
must rotate to steer) are left out of the joint reward in proportion to the turn rate.
Turning in place (the command's turn_in_place weight t) relaxes the legs (joints, leg bodies,
contacts) by (1 - t) -- they only need to step evenly (step_timing stays on) -- while the
upper body keeps its style; with no style at all there, nothing objects to jerky motion and
PPO's shared action noise does not settle.

Connected to:
    uses     gait_command.py (the reference target)
    used by  task.py (STYLE_REWARDS), trust_rewards.py, evaluate.py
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
GROUPS = {"upper": UPPER_JOINTS, "waist": slice(12, 15), "arms": slice(15, 29)}
# step 10: the legs split by what balancing needs. Shape -- hip pitch and knee: the step's
# look (knee lift, stride) -- strict; balance -- hip roll / yaw, ankle pitch / roll: where a
# real robot shifts its weight and pressure to stay up -- loose, room for the small changes
# that make the generated motion physically possible.
LEG_GROUPS = {"legs": list(range(12)), "legs_shape": [0, 3, 6, 9],
              "legs_balance": [1, 2, 4, 5, 7, 8, 10, 11]}


def kernel(e: torch.Tensor, std: float, kind: str = "gauss") -> torch.Tensor:
    """exp(-e^2 / std^2) ("gauss", e an error *squared* here) or exp(-e / std) ("l1", e an
    error magnitude). Step 10 (from MimicLite): the l1 kernel is steepest at 0, so the last
    centimetre / degree still costs; the gaussian is flat there (small errors nearly free)."""
    return torch.exp(-e / std) if kind == "l1" else torch.exp(-e / std**2)
HIP_YAW = (2, 8)  # left / right hip yaw, within LEG_JOINTS
LEG_BODIES = slice(0, 6)  # hip roll, knee, ankle roll links (export KEY_BODIES order)
UPPER_BODIES = slice(6, 13)  # torso, shoulders, elbows, wrists
FULL_TURN = 0.5  # rad/s: hip yaw is fully left out from this turn rate up


def _gait(env: ManagerBasedRlEnv, command_name: str) -> GaitCommand:
    return env.command_manager.get_term(command_name)


def _legs_weight(g: GaitCommand) -> torch.Tensor:
    """1, fading to 0 while turning in place -- unless the export steps in place for it
    (schema 4, step 9): then the legs follow that stepping (1)."""
    if g.ref.in_place is not None:
        return torch.ones_like(g.turn_in_place)
    return 1.0 - g.turn_in_place


def joint_pos(env: ManagerBasedRlEnv, command_name: str, group: str, std: float,
              kind: str = "gauss", reduce: str = "mean") -> torch.Tensor:
    """Joint angles vs the reference. `group`: legs, legs_shape, legs_balance (hip yaw fades
    out with the turn rate; relaxed while turning in place), waist, arms, or upper (waist and
    arms). `kind`: "gauss" -- mean squared error, exp(-e / std^2) -- or "l1" -- mean absolute
    error, exp(-e / std), as MimicLite (`kernel`). `reduce` (waist / arms / upper): "mean"
    over the group's joints, or "max" -- its worst joint (step 16: a mean over 14 arm joints
    let two wrists stay 10-23 deg off for a small share of it)."""
    g = _gait(env, command_name)
    d = g.robot.data.joint_pos - g.target["joint_pos"]
    err = d.abs() if kind == "l1" else d**2
    if group in LEG_GROUPS:
        idx = LEG_GROUPS[group]
        err = err[:, LEG_JOINTS][:, idx]
        twist = env.command_manager.get_command(g.cfg.twist_command)
        turning = (twist[:, 2].abs() / FULL_TURN).clamp(max=1.0)
        w = torch.ones_like(err)
        for j in HIP_YAW:
            if j in idx:
                w[:, idx.index(j)] = 1.0 - turning
        e = (w * err).sum(-1) / w.sum(-1).clamp(min=1e-6)
        return _legs_weight(g) * kernel(e, std, kind)
    e = err[:, GROUPS[group]]
    return kernel(e.amax(-1) if reduce == "max" else e.mean(-1), std, kind)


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


def torso_tilt(env: ManagerBasedRlEnv, command_name: str, std: float,
               body: str = "torso_link") -> torch.Tensor:
    """Step 17: torso roll / pitch vs the reference's (gravity as seen from the torso), in
    place of mjlab's `upright` (gravity vs straight up), which scored a style's lean as an
    error -- a 20° Lean slider cost 55 % of it at a perfect copy of the export."""
    g = _gait(env, command_name)
    k = g.ref.body_names.index(body)
    b = list(g.robot.body_names).index(body)
    down = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    ref = quat_apply_inverse(g.target["body_quat"][:, k], down)
    robot = quat_apply_inverse(g.robot.data.body_link_quat_w[:, b], down)
    e = ((robot - ref) ** 2).sum(-1)
    return torch.exp(-e / std**2)


def side_velocity(env: ManagerBasedRlEnv, g: GaitCommand) -> torch.Tensor:
    """(N,) the pelvis' sideways velocity across its direction of travel (m/s, left +)."""
    h = g.travel_heading()
    v = g.robot.data.root_link_lin_vel_w[:, :2]
    return -torch.sin(h) * v[:, 0] + torch.cos(h) * v[:, 1]


def pelvis_sway(env: ManagerBasedRlEnv, command_name: str, std: float, kind: str = "gauss"
                ) -> torch.Tensor:
    """Step 12: the side-to-side sway -- the pelvis' sideways velocity vs the export's (the
    travel frame's y). Nothing scored the sway before (hip / ankle roll, which make it, are
    loose since step 10), and robots swayed about twice the export at 0.1-0.3 m/s."""
    g = _gait(env, command_name)
    e = side_velocity(env, g) - g.target["pelvis_lin_vel"][:, 1]
    return kernel(e.abs() if kind == "l1" else e**2, std, kind)


def foot_contact(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                 full_from: float | None = None, standing: bool = False,
                 balanced: bool = False) -> torch.Tensor:
    """Share of feet whose ground contact matches the reference, counted only as much as
    the steps matter: 0 standing still, fully from `full_from` m/s (default: the export's
    stand_ramp, 0.3 m/s), and relaxed while turning in place.

    Step 8: full_from 0.05. Fading out below 0.3 m/s made lifting on time nearly free at
    slow speed: step 6's feet stayed down after the reference lifted them and were dragged
    (~2 cm a step at 0.2 m/s).

    `standing`: also count it fully when the reference stands (speed 0: both feet down).
    Step 8: with the contact reward off at speed 0 a policy marched in place when told to
    stand, on its own fast rhythm, and the same free-running rhythm at slow speed ignored
    the export's step timing (and limped to one side or the other).

    `balanced`: time on the ground and time in the air count equally (the average of the
    two shares, over time). Step 8: the plain share let a policy that never lifted a foot
    score 60% (each foot is down 60% of the export's cycle) -- it stood still at 0.05-0.1
    m/s -- and one stepping twice as often, with taps, still ~85%. Balanced, standing
    scores 50% and every extra lift or touchdown costs more."""
    g = _gait(env, command_name)
    found = env.scene[sensor_name].data.found > 0
    hit = (found == g.ref_contact).float()
    if balanced:
        hit = hit * contact_balance(g)
    match = hit.mean(-1)
    w = g.contact_weight if full_from is None else (g.v_ref / full_from).clamp(0.0, 1.0)
    if standing:
        w = torch.where(g.v_ref <= 1e-6, torch.ones_like(w), w)
    return w * _legs_weight(g) * match


class step_timing:
    """When each step lands: each foot's last touchdown and last liftoff hold a score, how
    close it came to the export's moment for it, in cycles (left down at phase 0, right at
    0.5, each lifting `liftoff` later, as `Reference.contact`): exp(-(miss / std)^2), so on
    time 1, 0.07 cycle late (a visible limp) ~0.6. Every step pays the mean of the four held
    scores -- dense, in [0, 1]. A tap overwrites a good score with its own (bad) one; a foot
    that makes no such event in a cycle drops to 0 (checked half a cycle from the moment), so
    standing still earns nothing. On whenever the clock runs (walking, turning in place).

    (Step 8, first tries: paying each event as it happened was farmed by tapping, then -- one
    credit per cycle -- so spiky (~20x a step's reward a few times a cycle) that PPO never
    settled: action noise stayed at 0.8 and every other term stalled.)
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        n, dev = env.num_envs, env.device
        self.prev = torch.ones(n, 2, dtype=torch.bool, device=dev)
        self.score = torch.zeros(n, 2, 2, device=dev)  # [foot, down / up]
        self.seen = torch.zeros(n, 2, 2, dtype=torch.bool, device=dev)
        self.u_prev = torch.zeros(n, 2, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = True  # (starts standing)
        self.score[ids] = 0.0
        self.seen[ids] = False
        self.fresh[ids] = True

    def __call__(self, env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                 std: float) -> torch.Tensor:
        g = _gait(env, command_name)
        on = env.scene[sensor_name].data.found > 0
        events = torch.stack((on & ~self.prev, ~on & self.prev), -1)  # (N, 2, 2)
        self.prev = on.clone()
        u = g.ref._local(g.phase).float()  # (N, 2) cycles since each foot's touchdown
        self.u_prev = torch.where(self.fresh[:, None], u, self.u_prev)
        self.fresh[:] = False
        lo = g.ref.liftoff_at(g.v_ref).float()  # (N,): slower steps stay down longer
        # step 19, backwards (the clock runs back): a foot lands at `lo` and lifts at 0
        back = g.direction < 0
        zero = torch.zeros_like(lo)
        moment = torch.stack((torch.where(back, lo, zero), torch.where(back, zero, lo)),
                             -1)[:, None, :]  # (N, 1, 2) down, up
        far = (moment + 0.5) % 1.0
        # half a cycle from the moment: no event since the last check -> 0 (crossed in the
        # direction the clock runs)
        d = g.direction[:, None, None]
        crossed = ((d * (u[..., None] - far)) % 1.0) < ((d * (self.u_prev[..., None] - far))
                                                         % 1.0)
        self.score = torch.where(crossed & ~self.seen, torch.zeros_like(self.score), self.score)
        self.seen &= ~crossed
        self.u_prev = u
        miss = (u[..., None] - moment + 0.5) % 1.0 - 0.5
        self.score = torch.where(events, torch.exp(-(miss / std) ** 2), self.score)
        self.seen |= events
        twist = env.command_manager.get_command(g.cfg.twist_command)
        running = ((g.v_ref > 0) | (twist[:, 2] != 0)).float()
        return running * self.score.mean((-1, -2))


_ANKLES = ("left_ankle_roll_link", "right_ankle_roll_link")


def foot_spacing(env: ManagerBasedRlEnv, command_name: str, std: float, kind: str = "gauss",
                 axis: str = "both") -> torch.Tensor:
    """Where the feet are relative to each other while the export has both down (double
    support, and standing): the left ankle minus the right, in the direction of travel --
    stance width and step length -- vs the export's. 0 when the export has a foot in the
    air (nothing to compare: the swing foot is free); relaxed while turning in place.

    Step 9: feet were placed unevenly. Nothing scored it: feet were scored only relative to
    the pelvis (10 cm tolerance), so a pelvis swaying more than the export's (it must, to
    balance) dragged the feet's places with it.

    `axis`: "both", or "forward" only (step length). Step 13: people balance sideways mainly
    by placing each step a little wider or narrower (Bruijn & van Dieen 2018); scored
    strictly sideways too, the robot could only correct with a quick extra tap."""
    g = _gait(env, command_name)
    ids = getattr(g, "_ankle_ids", None)
    if ids is None:
        names = list(g.robot.body_names)
        ids = ([names.index(n) for n in _ANKLES], [g.ref.body_names.index(n) for n in _ANKLES])
        g._ankle_ids = ids
    rob, ref = ids
    p = g.robot.data.body_link_pos_w[:, rob, :2]
    d = p[:, 0] - p[:, 1]  # (N, 2) world, left minus right
    h = g.travel_heading()
    c, s = torch.cos(h), torch.sin(h)
    d_travel = torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), -1)
    want = g.target["body_pos"][:, ref[0], :2] - g.target["body_pos"][:, ref[1], :2]
    diff = d_travel - want
    e = diff[:, 0] ** 2 if axis == "forward" else (diff**2).sum(-1)
    if kind == "l1":
        e = e.sqrt()
    both = g.ref_contact.all(-1).float()
    return both * _legs_weight(g) * kernel(e, std, kind)


class step_symmetry:
    """Even steps: each touchdown should come half a cycle (of the clock) after the other
    foot's last one -- left-to-right as long as right-to-left -- whatever the timing against
    the clock itself (`step_timing`). Each foot's last touchdown holds its score, exp(-|miss| /
    std) (l1); the reward is the mean of the two; a foot with no touchdown for 1.25 cycles
    drops to 0. On whenever the clock runs.

    Step 10: the user cares most about the timing's symmetry; with the absolute timing alone
    (0.1 cycle tolerance) some robots limped (one step 1.1 s, the next 0.4 s)."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        n, dev = env.num_envs, env.device
        self.prev = torch.ones(n, 2, dtype=torch.bool, device=dev)
        self.since = torch.zeros(n, 2, device=dev)  # clock cycles since each touchdown
        self.score = torch.zeros(n, 2, device=dev)
        self.phase_prev = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = True
        self.since[ids] = 0.0
        self.score[ids] = 0.0
        self.fresh[ids] = True

    def __call__(self, env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                 std: float) -> torch.Tensor:
        g = _gait(env, command_name)
        on = env.scene[sensor_name].data.found > 0
        down = on & ~self.prev
        self.prev = on.clone()
        self.phase_prev = torch.where(self.fresh, g.phase, self.phase_prev)
        self.fresh[:] = False
        adv = (g.direction * (g.phase - self.phase_prev)) % 1.0  # clock advance (< 0.5)
        self.phase_prev = g.phase.clone()
        self.since += adv[:, None]
        other = self.since.flip(-1)  # since the other foot's touchdown
        miss = other - 0.5
        self.score = torch.where(down, torch.exp(-miss.abs() / std), self.score)
        self.since = torch.where(down, torch.zeros_like(self.since), self.since)
        self.score = torch.where(self.since > 1.25, torch.zeros_like(self.score), self.score)
        twist = env.command_manager.get_command(g.cfg.twist_command)
        running = ((g.v_ref > 0) | (twist[:, 2] != 0)).float()
        return running * self.score.mean(-1)


def contact_balance(g: GaitCommand) -> torch.Tensor:
    """(N, 2) per-foot weights so that, averaged over a cycle, ground time and air time
    count equally: 1 / (2 duty) where the reference foot is down, 1 / (2 (1 - duty)) where
    it is up (1 at speed 0: nothing but standing)."""
    duty = g.ref.liftoff_at(g.v_ref).float()[:, None]  # (N, 1): per speed
    w = torch.where(g.ref_contact, 0.5 / duty, 0.5 / (1.0 - duty))
    return torch.where((g.v_ref <= 1e-6)[:, None], torch.ones_like(w), w)


def _body_ids(g: GaitCommand) -> list[int]:
    ids = getattr(g, "_style_body_ids", None)
    if ids is None:
        names = list(g.robot.body_names)
        ids = [names.index(n) for n in g.ref.body_names]
        g._style_body_ids = ids
    return ids
