"""The style locomotion task: mjlab's G1 flat-ground velocity task, driven by a Gait Studio export.

env_cfg(reference) builds the environment from the export (.npz):
- commands: forward speed in [-back_speed(v0), v0] (negative walks backwards;
  GAIT_BACKWARDS=0: forward only) and yaw rate in [-TURN_RATE, TURN_RATE] ("twist",
  velocity_command.py), with set shares of standing, straight walking and turning in place;
  and the "gait" reference (gait_command.py), whose phase the policy observes.
- rewards: mjlab's gait-shaping terms (default pose, air time, foot clearance / swing height)
  and its speed curriculum are removed. Added: the style rewards (STYLE_REWARDS,
  style_rewards.py), the trust rewards (TRUST_REWARDS, trust_rewards.py), turn tracking
  against the reference's own hip twist, and the short-step penalty (rhythm.py). Upright,
  speed tracking, angular momentum, action rate, torso angular velocity and no-veer count
  only what differs from the reference's own motion (REF_RELATIVE; GAIT_REF_RELATIVE=0 turns
  that off).
- sim-to-real: the sim2real.py changes (observations, command delay, randomised physics),
  or, when GAIT_ROA_STAGE is set, the teacher / student setup of roa.py. GAIT_SIM2REAL=0
  leaves them out; GAIT_SIM2REAL_SKIP=obs,delay,physics skips parts.
- metrics: step-rhythm rates per command group (rhythm.py), logged only.

rl_cfg(reference) is mjlab's G1 PPO config with this task's mini-batch count and wandb
project / tags (the export's name and fingerprint). register(reference) registers both with
mjlab under TASK_ID, with the runner that GAIT_ROA_STAGE asks for (mirror symmetry for PPO).

Device and environment count are not fixed here: training runs on whatever mjlab picks
(--gpu-ids, CPU when no GPU is visible) with --env.scene.num-envs environments.

Connected to:
    uses     velocity_command.py, gait_command.py, style_rewards.py, trust_rewards.py,
             rhythm.py, sim2real.py, roa.py, symmetry.py
    used by  cli.py, evaluate.py, teleop.py, export.py, sim2sim.py
"""

from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path

import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gait_studio.rl import rhythm, roa, sim2real, style_rewards, trust_rewards
from gait_studio.rl.gait_command import GaitCommandCfg
from gait_studio.rl.symmetry import GaitRunner
from gait_studio.rl.velocity_command import StyleVelocityCommandCfg

TASK_ID = "Gait-Style-G1"
NUM_ENVS = 8192  # default (MimicLite: 8192 a GPU; ~1.5x the experience a second on the 4090
# as 4096, which left it 72 % busy); override with --env.scene.num-envs
NUM_MINI_BATCHES = 8  # with NUM_ENVS: the mini-batch size of 4096 x 4 (rsl_rl default)
TURN_RATE = 0.5  # rad/s: yaw-rate commands in [-TURN_RATE, TURN_RATE]
# Step 20b: the command mix, each command exactly one kind (velocity_command.py); the random
# speed + turn draws are the rest (30 %). Before (overlapping mjlab flags): 15 % standing,
# 25 % turn in place, 12 % straight from 0.3 m/s, 48 % random; GAIT_COMMAND_MIX=old.
STANDING_SHARE = 0.15  # share of commands that are exactly 0 (stand still)
SLOW_SHARE = 0.15  # slow (|speed| 0.03 .. 0.3 m/s), straight, a third of them backwards
SLOW_SPEED = (0.03, 0.3)
SLOW_BACK_SHARE = 1.0 / 3.0
SPEED_FLOOR = 0.2  # m/s: step 18, speed error scaled by max(|command|, this)
# Step 19: backwards walking (the export with time reversed) up to this share of v0 ...
BACK_FRACTION = 0.5
BACK_MAX = 0.5  # m/s ... and at most this (backwards is slower and you can't see behind)


def back_speed(v0: float) -> float:
    """The fastest backwards speed for an export of top speed v0 (0: forward only)."""
    if os.environ.get("GAIT_BACKWARDS", "1") == "0":
        return 0.0
    return round(min(BACK_FRACTION * v0, BACK_MAX), 3)
FORWARD_SHARE = 0.15  # walk straight (no turning), any speed in the range, backwards too
# mjlab gait-shaping terms: the style reference replaces them (added later, not edited in)
GAIT_SHAPING = ("pose", "air_time", "foot_clearance", "foot_swing_height")
WANDB_PROJECT = "gait-style"
TURN_IN_PLACE_SHARE = 0.25  # share of commands that turn in place (speed 0, turning)
# (step 9: 0.1 -> 0.25, the usual amount -- mjlab's heading commands turn ~30 % of robots)
# Step 8: turn tracking (mjlab's name and weight, 2.0): yaw rate vs the command plus the
# reference's hip twist (trust_rewards.follows_turn), at a fixed tolerance.
TURN_TRACKING = ("follows_turn", {"std": 0.5})  # rad/s
# Step 9: a strict companion. At 0.5 rad/s tolerance, standing still when told to turn at
# 0.5 rad/s still earned 37 % of turn tracking, and a policy stopped turning in place.
TURN_TRACKING_STRICT = ("follows_turn", 1.0, {"std": 0.2})  # (function, weight, rad/s)
# Step 12: a short step's penalty (0..1 per foot, held until its next touchdown), as heavy
# as the contact timing term
SHORT_STEP_WEIGHT = 2.0

# Step 3: style rewards (style_rewards.py), name -> (function, weight, params). For scale:
# speed and turn tracking are 2.0 each, upright 1.0. Stds are each error's tolerance.
STYLE_REWARDS = {
    "style_joints_legs": ("joint_pos", 1.0, {"group": "legs", "std": 0.25}),  # rad
    # step 10: strict where the look is, loose where balancing happens, MimicLite's l1
    # kernel (steepest at 0): hip pitch + knee (the step's shape) strict; hip roll / yaw and
    # ankles (where a robot shifts weight and pressure) loose -- room for the small changes
    # that make the generated motion physically possible
    # (steps 13-15 changed five terms here to fix what step 11's observations caused; with
    # step 16's teacher those problems are gone at their source and the changes steered the
    # teacher off step 10's look -- wide legs, toes out, 10 cm sway, bent wrists -- so
    # step 16 is step 10's rewards again, plus step 12's short-step penalty)
    "style_joints_legs_shape": ("joint_pos", 1.0, {"group": "legs_shape", "std": 0.1,
                                                   "kind": "l1"}),  # rad, mean |error|
    "style_joints_legs_balance": ("joint_pos", 0.5, {"group": "legs_balance", "std": 0.3,
                                                     "kind": "l1"}),  # rad
    "style_joints_upper": ("joint_pos", 0.5, {"group": "upper", "std": 0.25}),  # rad
    # step 8: strict waist / arms companions (the 0.25 rad term over all 17 joints let the
    # waist twist the wrong way and the wrists bend for ~2 % of it; alone, strict terms pay 0
    # from scratch -- the wide one keeps the gradient)
    "style_joints_waist": ("joint_pos", 0.5, {"group": "waist", "std": 0.05,
                                              "kind": "l1"}),  # rad (step 10: l1)
    "style_joints_arms": ("joint_pos", 1.0, {"group": "arms", "std": 0.1,
                                             "kind": "l1"}),  # rad (step 10: l1, 0.5 -> 1)
    # step 16: the worst waist / arm joint (the ROA policies held the wrists 10-23 deg off at
    # slow walks and turning in place, for balance under delay and randomised physics -- the
    # mean terms above priced it at a few %); l1 at 0.2 rad: still steep at 0.4 rad
    "style_joints_upper_worst": ("joint_pos", 1.0, {"group": "upper", "std": 0.2,
                                                    "kind": "l1", "reduce": "max"}),  # rad
    "style_joint_vel": ("joint_vel", 0.2, {"std": 2.0}),  # rad/s
    "style_bodies_legs": ("body_pos", 1.0, {"group": "legs", "std": 0.1}),  # m
    "style_bodies_upper": ("body_pos", 0.5, {"group": "upper", "std": 0.1}),  # m
    "style_pelvis_height": ("pelvis_height", 0.5, {"std": 0.05}),  # m
    "style_pelvis_tilt": ("pelvis_tilt", 0.5, {"std": float(os.environ.get(
        "GAIT_PELVIS_TILT_STD", "0.2"))}),  # gravity-vector difference
    # (step 10: the strict tilt twin is gone -- pelvis tilt is part of balancing: loose)
    # step 21 (a test, fine-tuning): GAIT_PELVIS_TILT_STD=0.1. The waist joints are matched
    # but the pelvis rolls ~4.5 deg against them (penguin at 0.8 m/s), so the torso's real
    # lean is 40 % short; at 0.2 that pelvis roll cost ~8 % of this term
    # step 8: the export's step timing is a main term (0.5 -> 2.0, as speed / turn tracking),
    # counted fully from 0.05 m/s and when standing (both feet down); ground and air time
    # weigh equally (standing still scored 60% of a walk's timing, double-time stepping 85%)
    "style_contacts": ("foot_contact", 2.0,
                       {"sensor_name": "feet_ground_contact", "full_from": 0.05,
                        "standing": True, "balanced": True}),
    # step 8: when each step lands (touchdown / liftoff vs the export's moment, in cycles):
    # the share-of-time term above let it limp (120 ms late cost 7 %) and double-step.
    # Also the only leg term while turning in place (no style there: just even steps).
    "style_step_timing": ("step_timing", 1.0, {"sensor_name": "feet_ground_contact",
                                               "std": 0.1}),  # (step 10: 2 -> 1)
    # step 10: even steps -- each touchdown half a cycle after the other foot's -- matter
    # most; the absolute timing (above) supports
    "style_step_symmetry": ("step_symmetry", 2.0, {"sensor_name": "feet_ground_contact",
                                                   "std": 0.05}),  # cycles, l1
    # step 9: where the feet land relative to each other (width, step length) while the
    # export has both down; strict plus a wide twin (a strict term alone pays 0 from scratch)
    "style_foot_spacing": ("foot_spacing", 1.0, {"std": 0.03, "kind": "l1"}),  # m (step 10)
    "style_foot_spacing_wide": ("foot_spacing", 0.5, {"std": 0.1}),  # m
}

# Step 17: mjlab terms scored against the reference instead of a fixed target: name ->
# (function, params). Stds as mjlab's: upright sqrt(0.2) (now on the gravity-vector
# difference from the reference's torso, ~ the tilt angle), speed 0.5 m/s.
REF_RELATIVE = (
    ("upright", style_rewards.torso_tilt, {"std": 0.2 ** 0.5}),
    # step 18 (a test): the speed error scaled by the command, so slow walking pays
    # (GAIT_SPEED_RELATIVE=0: step 17's fixed 0.5 m/s)
    # step 18c (a test, for a fine-tune): GAIT_SPEED_FWD_STD tightens the forward error only
    ("track_linear_velocity", trust_rewards.follows_speed,
     {"std": 0.5, "relative_floor": SPEED_FLOOR,
      **({"fwd_std": float(os.environ["GAIT_SPEED_FWD_STD"])}
         if os.environ.get("GAIT_SPEED_FWD_STD") else {})}
     if os.environ.get("GAIT_SPEED_RELATIVE", "1") != "0" else {"std": 0.5}),
    ("angular_momentum", trust_rewards.angular_momentum_vs_reference,
     {"sensor_name": "robot/root_angmom"}),
    # step 17b: action smoothness beyond the reference's own change (mjlab's charged a
    # flapping-wrist style 0.55 per step for a perfect copy)
    ("action_rate_l2", trust_rewards.action_rate_vs_reference, {}),
    # step 17c: torso roll / pitch rate beyond the reference's own rock and twist
    ("body_ang_vel", trust_rewards.torso_ang_vel_vs_reference, {}),
)

# Step 6: trust rewards (trust_rewards.py). Trust comes first: each weighs as much as the
# heaviest style term, so where they conflict the style gives way.
TRUST_REWARDS = {
    "trust_standing_still": ("standing_still", 1.0, {"std": 0.05}),  # rad/s, every joint
    # step 8: a wide companion (only when told to stand): the strict one pays ~0 to a robot
    # marching in place, so nothing pulled it back to stillness
    "trust_standing_still_wide": ("standing_still", 0.5, {"std": 0.5}),  # rad/s
    "trust_no_slip": ("no_slip", 1.0, {"sensor_name": "feet_ground_contact", "std": 0.1}),  # m/s
    # step 8: a strict companion -- step 6's stance feet crept ~1 cm a step within the 0.1
    # tolerance; the 0.1 term keeps the gradient when a slide is large
    "trust_no_slip_strict": ("no_slip", 1.0,
                             {"sensor_name": "feet_ground_contact", "std": 0.1,
                              "kind": "l1"}),  # m/s, sum |v| (step 10: l1)
    # step 16: a tight one -- under sensor and action noise the stance feet slide 1-2 cm a
    # step at a few cm/s, where the 0.1 terms are nearly flat
    "trust_no_slip_tight": ("no_slip", 1.0,
                            {"sensor_name": "feet_ground_contact", "std": 0.03,
                             "kind": "l1"}),  # m/s, sum |v|
    "trust_no_drift": ("holds_line", 1.0, {"axis": "side", "std": 0.03}),  # m/s, ~1 s average
    "trust_no_veer": ("holds_line", 1.0, {"axis": "yaw", "std": 0.05}),  # rad/s, ~1 s average
}

def reference_speed(reference: str | Path) -> float:
    """v0: the top speed in an export (the command range is 0 .. v0)."""
    with np.load(reference) as d:
        return float(d["v0"])


def env_cfg(reference: str | Path, play: bool = False) -> ManagerBasedRlEnvCfg:
    v0 = reference_speed(reference)
    cfg = unitree_g1_flat_env_cfg(play=play)
    if not play:
        cfg.scene.num_envs = NUM_ENVS

    base = cfg.commands["twist"]
    assert isinstance(base, UniformVelocityCommandCfg)
    # mjlab's command, plus turning in place and speed / turn sliders for the browser viewer
    twist = StyleVelocityCommandCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
    cfg.commands["twist"] = twist
    v_back = back_speed(v0)
    twist.ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-v_back, v0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-TURN_RATE, TURN_RATE),
        heading=None)
    twist.heading_command = False
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = STANDING_SHARE
    twist.rel_forward_envs = FORWARD_SHARE
    # step 20b: exclusive shares with slow straight commands (velocity_command.py);
    # GAIT_COMMAND_MIX=old: mjlab's overlapping flags, its walk-straight share >= 0.3 m/s
    if os.environ.get("GAIT_COMMAND_MIX") == "old":
        twist.rel_standing_envs = 0.2
        twist.forward_min = None
        twist.rel_forward_envs = 0.2 if v0 >= 0.3 else 0.0
    else:
        twist.exclusive_shares = True
        twist.rel_slow_envs = SLOW_SHARE
        twist.slow_speed, twist.slow_back_share = SLOW_SPEED, SLOW_BACK_SHARE

    # Step 2: the reference -- each robot's phase clock and target (after "twist": reads it),
    # and the phase as an observation (sin, cos) for the policy and the critic.
    cfg.commands["gait"] = GaitCommandCfg(reference=str(Path(reference).resolve()),
                                          debug_vis=True, back_speed=v_back)
    for group in ("actor", "critic"):
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "gait"})

    cfg.curriculum.pop("command_vel", None)  # it widens the speeds past v0
    for name in GAIT_SHAPING:
        cfg.rewards.pop(name, None)

    # Step 3: match the style; turning in place gets its own share of commands.
    twist.rel_turn_in_place_envs = TURN_IN_PLACE_SHARE
    for name, (func, weight, params) in STYLE_REWARDS.items():
        cfg.rewards[name] = RewardTermCfg(func=getattr(style_rewards, func), weight=weight,
                                          params={"command_name": "gait", **params})

    # Step 6: trust -- do exactly what is commanded: no slip, drift, veering or fidgeting.
    for name, (func, weight, params) in TRUST_REWARDS.items():
        cfg.rewards[name] = RewardTermCfg(func=getattr(trust_rewards, func), weight=weight,
                                          params={"command_name": "gait", **params})

    # Step 8: turn tracking against the reference's own hip twist (mjlab's name and weight).
    func, params = TURN_TRACKING
    cfg.rewards["track_angular_velocity"] = RewardTermCfg(
        func=getattr(trust_rewards, func), weight=cfg.rewards["track_angular_velocity"].weight,
        params={"command_name": "gait", **params})
    func, weight, params = TURN_TRACKING_STRICT
    cfg.rewards["track_angular_velocity_strict"] = RewardTermCfg(
        func=getattr(trust_rewards, func), weight=weight,
        params={"command_name": "gait", **params})

    # Step 17: a style's own motion is not an error. Four terms compared the robot with a
    # fixed target, so a perfect copy of the export lost reward for its own lean, bounce,
    # sway, hip twist and swing; each now counts only what differs from the reference
    # (names and weights kept). GAIT_REF_RELATIVE=0: the terms as before.
    if os.environ.get("GAIT_REF_RELATIVE", "1") != "0":
        for name, func, params in REF_RELATIVE:
            cfg.rewards[name] = RewardTermCfg(func=func, weight=cfg.rewards[name].weight,
                                              params={"command_name": "gait", **params})
        cfg.rewards["trust_no_veer"].params["ref_twist"] = True
        cfg.commands["gait"].angular_momentum = True

    # Step 11: what a real G1 changes (sim2real.py): real-sensor observations with history,
    # command latency, randomised motors and contacts.
    if roa.stage():  # step 16: MimicLite's teacher-student stages (roa.py)
        roa.apply(cfg, roa.stage())
    elif os.environ.get("GAIT_SIM2REAL", "1") != "0":  # 0: step 10's setup (to measure its
        # checkpoints -- the golden baseline -- with today's scripts); GAIT_SIM2REAL_SKIP:
        # parts left out for ablations ("obs,delay,physics")
        skip = tuple(x for x in os.environ.get("GAIT_SIM2REAL_SKIP", "").split(",") if x)
        sim2real.apply(cfg, skip)

    # Step 12: no balancing by extra steps (rhythm.py)
    contacts = {"command_name": "gait", "sensor_name": "feet_ground_contact"}
    cfg.rewards["trust_no_short_steps"] = RewardTermCfg(
        func=rhythm.no_short_steps, weight=-SHORT_STEP_WEIGHT, params=dict(contacts))
    # step 15: rhythm per command group, logged during training (Episode_Metrics/rhythm_*): the
    # slow-speed limp never showed in the reward curves (averaged over every robot)
    for group in rhythm.GROUPS:
        for kind in ("taps", "limps", "asymmetry"):
            cfg.metrics[f"rhythm_{group}_{kind}"] = MetricsTermCfg(
                func=rhythm.rhythm_metric, reduce="last",
                params={"command_name": "gait", "group": group, "kind": kind})
    return cfg


def rl_cfg(reference: str | Path) -> RslRlOnPolicyRunnerCfg:
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = f"gait_style_{Path(reference).stem}"
    cfg.algorithm.num_mini_batches = NUM_MINI_BATCHES
    # wandb (mjlab's default logger; --agent.logger tensorboard for offline): one project,
    # each run tagged with the export it imitates and that export's fingerprint
    with np.load(reference) as d:
        sha = str(d["gait_sha256"])[:12]
    cfg.wandb_project = WANDB_PROJECT
    cfg.wandb_tags = (Path(reference).stem, f"gait-{sha}")
    return cfg


def register(reference: str | Path, teleop: bool = False) -> str:
    """Register the task for this export; returns its id. `teleop`: the viewer starts
    with the keyboard / sliders in control instead of random commands."""
    reference = Path(reference).resolve()
    play = env_cfg(reference, play=True)
    play.commands["twist"].teleop = teleop
    from mjlab.tasks import registry  # one export at a time: replace an earlier registration
    registry._REGISTRY.pop(TASK_ID, None)
    register_mjlab_task(task_id=TASK_ID, env_cfg=env_cfg(reference),
                        play_env_cfg=play,
                        rl_cfg=rl_cfg(reference),
                        runner_cls=roa.runner_cls())  # step 8: mirror symmetry in PPO;
                        # step 16: the ROA stage's runner
    return TASK_ID
