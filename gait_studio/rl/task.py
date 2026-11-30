"""The style locomotion task: mjlab's G1 flat velocity task, driven by an export.

Step 1 (baseline): forward speed commands in [0, v0] from the export (`.npz`), turning
(yaw rate), and standing still (exact 0 commands). mjlab's gait-shaping rewards (default
pose, air time, foot clearance / swing height) are left out: the exported style replaces
them in a later step, which only adds terms.

Step 2: the reference ("gait" command: phase clock, target pose, ghost), phase observed.
Step 3: style rewards (style_rewards.py) and a share of turn-in-place commands.
Step 6: trust rewards (trust_rewards.py): no slip, no drift / veering, still when standing,
stepped turns. Weighted to win over style where they conflict.
Step 8: step 6's rewards (the user's preferred gait) with its slip fixed at the cause -- foot
contacts count fully from 0.05 m/s (not 0.3: lifting on time was nearly free at slow speed,
so feet were dragged) and a strict no-slip companion -- and the export's step timing made a
main term (contacts weight 2.0, counted when standing too; a wide standing-still companion):
a policy that ignored the clock marched at speed 0 and limped at slow speed. Ground and air
time count equally in it ("balanced"): counted plainly, a policy stood still at 0.05-0.1 m/s
(60% for free) and stepped twice as often as the export at 0.15-0.3 m/s. Then (teleop: rhythm uneven at slow speed and turning in place, waist / arms off)
each touchdown and liftoff is rewarded for landing on the export's moment (style_step_timing:
the only leg term while turning in place, where the legs need no style -- turn_steps removed;
the upper body keeps its style there, or PPO's action noise never settles), the
strict waist, arm and pelvis-tilt companions sit beside the wide terms (strict alone paid 0
from scratch), and step timing scores once per foot per cycle (unlimited, it was farmed by
tapping). Plus left/right mirror symmetry
in PPO (symmetry.py; the runner registered below) and turn tracking against the reference's
hip twist (trust_rewards.follows_turn). Steps 7 / 7b's extra trust terms (drag penalty,
lift-on-time, slow-speed tracking, wide twins, stand-planted) cured the slide but made the
gait hesitant to step, jittery in contact at slow speed and the arms worse -- removed; so
was a reaped reward set with a tolerance curriculum (steps 8b-8e), worse on trust.

Step 9: a new export whose slower steps are human and balanced (engine.timing_at: a foot
stays down a little longer, the swing a little slower, more sway for a longer stand on one
foot; per-speed timing in the export, schema 3) and the feet's spacing scored directly
(style_foot_spacing), and a strict turn-tracking companion (0.2 rad/s: at 0.5 alone, standing
when told to turn paid 37 % and turning in place was given up).

Step 10 (from MimicLite's tracking setup, which needs no slip penalty): the strict terms use
the l1 kernel exp(-|e| / std), steepest at 0, so the last centimetre or degree still costs
(the gaussian is flat there: ~1 cm of slide a step was nearly free). Strict where the look
is -- upper body, the step's shape (hip pitch, knee), foot spacing, even steps
(style_step_symmetry) -- loose where a robot balances: hip roll / yaw, ankles, pelvis tilt.

Step 11 (MimicLite's sim-to-real setup, without its teacher-student ROA; sim2real.py): the
actor sees only what a G1 measures (no base linear velocity; 0.1 s of history instead),
joint targets arrive 5-15 ms late, and motors (gains, rotor inertia, friction) and foot
contacts (friction to 1.6, softness) vary per robot. Rewards unchanged.

Step 12 (rhythm.py): the export is not balanced sideways (its pelvis sways +-3 cm, the feet
are +-12 cm out; a robot needs about twice the sway), and robots found the balance by
limping and tapping at slow speed. Balance through the loose joints (the sway is not
scored), never through extra steps: a short step (less in the air than 0.6 x the export's
swing) costs (trust_no_short_steps, MimicLite's feet_air_time scaled to the export; limps
stay step_symmetry's). No-drift counts only sideways motion beyond the export's own sway.

Step 13: balance sideways by foot placement, as people do: the strict foot-spacing term
scores step length only; the width is held by the wide (0.1 m) term alone, so a step can land
a few cm wider or narrower instead of a quick extra tap correcting it.

Step 14: tolerances set by the standard rule (BeyondMimic, PBHC): a kernel's slope at a
typical error e is largest for std = e, so strict twins sit at the median error and wide twins
at the 90th percentile (measured from a policy under training conditions; scratchpad
tolerance_measure.py). Strict leg-shape / waist / arm twins tightened to their median; wide
twin added where the bad cases sat on a flat tail (step symmetry; no-drift's wide twin was
part of step 7's removed bundle and stays out). Weights kept.

Step 15: arms and waist get three levels -- wide (upper 0.25), middle (0.1 / 0.05, step 10's)
and strict (0.035 / 0.02): a strict-only twin at the trained error paid ~0 early (the arms
learned slowly); the middle one steers until they are close. Their total weight is unchanged.

Step 16 (roa.py): MimicLite's teacher -> student -> fine-tune. Ablations showed step 11's
observations alone (not delay, not randomised physics) broke turning in place; a teacher with
step 10's observations learns it, and the real-sensor student learns from the teacher. Steps
13-15's reward changes answered step 11's problems and, in the teacher, pulled the look off
step 10 (wide legs, toes out, 10 cm sway, bent wrists): the rewards are step 10's again, plus
step 12's short-step penalty (no balancing by extra steps).

Device and environment count are not fixed here: training runs on whatever mjlab picks
(`--gpu-ids`, CPU when no GPU is visible) with `--env.scene.num-envs` environments.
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
STANDING_SHARE = 0.2  # share of commands that are exactly 0 (stand still)
FORWARD_SHARE = 0.2  # share of commands that walk straight (no turning)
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
    "style_pelvis_tilt": ("pelvis_tilt", 0.5, {"std": 0.2}),  # gravity-vector difference
    # (step 10: the strict tilt twin is gone -- pelvis tilt is part of balancing: loose)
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
    twist.ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, v0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-TURN_RATE, TURN_RATE),
        heading=None)
    twist.heading_command = False
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = STANDING_SHARE
    # mjlab's forward envs walk at >= 0.3 m/s; only when that is within the range
    twist.rel_forward_envs = FORWARD_SHARE if v0 >= 0.3 else 0.0

    # Step 2: the reference -- each robot's phase clock and target (after "twist": reads it),
    # and the phase as an observation (sin, cos) for the policy and the critic.
    cfg.commands["gait"] = GaitCommandCfg(reference=str(Path(reference).resolve()),
                                          debug_vis=True)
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
