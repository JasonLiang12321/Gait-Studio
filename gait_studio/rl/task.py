"""The style locomotion task: mjlab's G1 flat velocity task, driven by an export.

Step 1 (baseline): forward speed commands in [0, v0] from the export (`.npz`), turning
(yaw rate), and standing still (exact 0 commands). mjlab's gait-shaping rewards (default
pose, air time, foot clearance / swing height) are left out: the exported style replaces
them in a later step, which only adds terms.

Step 2: the reference ("gait" command: phase clock, target pose, ghost), phase observed.
Step 3: style rewards (style_rewards.py) and a share of turn-in-place commands.
Step 6: trust rewards (trust_rewards.py): no slip, no drift / veering, still when standing,
stepped turns. Weighted to win over style where they conflict.
Step 7: no dragging feet at low speed: linear no-drag, lift on time, track slow speeds.
Step 7b: wide twins for drift, veer and standing still (their kernels had saturated).

Device and environment count are not fixed here: training runs on whatever mjlab picks
(`--gpu-ids`, CPU when no GPU is visible) with `--env.scene.num-envs` environments.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gait_studio.rl import style_rewards, trust_rewards
from gait_studio.rl.gait_command import GaitCommandCfg
from gait_studio.rl.velocity_command import StyleVelocityCommandCfg

TASK_ID = "Gait-Style-G1"
NUM_ENVS = 4096  # default; override with --env.scene.num-envs
TURN_RATE = 0.5  # rad/s: yaw-rate commands in [-TURN_RATE, TURN_RATE]
STANDING_SHARE = 0.2  # share of commands that are exactly 0 (stand still)
FORWARD_SHARE = 0.2  # share of commands that walk straight (no turning)
# mjlab gait-shaping terms: the style reference replaces them (added later, not edited in)
GAIT_SHAPING = ("pose", "air_time", "foot_clearance", "foot_swing_height")
WANDB_PROJECT = "gait-style"
TURN_IN_PLACE_SHARE = 0.1  # share of commands that turn in place (speed 0, turning)
# Step 3: style rewards (style_rewards.py), name -> (function, weight, params). For scale:
# speed and turn tracking are 2.0 each, upright 1.0. Stds are each error's tolerance.
STYLE_REWARDS = {
    "style_joints_legs": ("joint_pos", 1.0, {"group": "legs", "std": 0.25}),  # rad
    "style_joints_upper": ("joint_pos", 0.5, {"group": "upper", "std": 0.25}),  # rad
    "style_joint_vel": ("joint_vel", 0.2, {"std": 2.0}),  # rad/s
    "style_bodies_legs": ("body_pos", 1.0, {"group": "legs", "std": 0.1}),  # m
    "style_bodies_upper": ("body_pos", 0.5, {"group": "upper", "std": 0.1}),  # m
    "style_pelvis_height": ("pelvis_height", 0.5, {"std": 0.05}),  # m
    "style_pelvis_tilt": ("pelvis_tilt", 0.5, {"std": 0.2}),  # gravity-vector difference
    "style_contacts": ("foot_contact", 0.5, {"sensor_name": "feet_ground_contact"}),
}

# Step 6: trust rewards (trust_rewards.py). Trust comes first: each weighs as much as the
# heaviest style term, so where they conflict the style gives way.
TRUST_REWARDS = {
    "trust_standing_still": ("standing_still", 1.0, {"std": 0.05}),  # rad/s, every joint
    "trust_no_slip": ("no_slip", 1.0, {"sensor_name": "feet_ground_contact", "std": 0.1}),  # m/s
    "trust_no_drift": ("holds_line", 1.0, {"axis": "side", "std": 0.03}),  # m/s, ~1 s average
    "trust_no_veer": ("holds_line", 1.0, {"axis": "yaw", "std": 0.05}),  # rad/s, ~1 s average
    "trust_turn_steps": ("turn_steps", 0.5, {"sensor_name": "feet_ground_contact"}),
}

# Step 7: the step-6 policy dragged its feet at low speed (late liftoff, ~2 cm slide per
# step at 0.2 m/s, shuffling at 0.012 m/s when told 0.1). Penalties are linear so that a
# drag never saturates; the averaged speed term stops "stand instead of walk slowly".
TRUST_REWARDS_7 = {
    "trust_no_drag": ("no_drag", -5.0, {"sensor_name": "feet_ground_contact"}),  # per m/s
    "trust_lifts_on_time": ("lifts_on_time", -2.0, {"sensor_name": "feet_ground_contact"}),
    "trust_tracks_speed": ("holds_line", 1.0, {"axis": "speed", "std": 0.05}),  # m/s, ~1 s
}

# Step 7b: a step-7 fine-tune crabbed right (~5 cm/s at 0.4 m/s) and marched in place when
# told to stand -- the tight drift / veer / stillness kernels had saturated. Wide twins keep
# a gradient far from the target and stay positive (unbounded linear penalties made falling
# pay). Standing on both feet is a bounded count.
TRUST_REWARDS_7B = {
    "trust_no_drift_wide": ("holds_line", 1.0, {"axis": "side", "std": 0.15}),  # m/s
    "trust_no_veer_wide": ("holds_line", 1.0, {"axis": "yaw", "std": 0.25}),  # rad/s
    "trust_standing_still_wide": ("standing_still", 1.0, {"std": 0.5}),  # rad/s
    "trust_stands_planted": ("stands_planted", -1.0, {"sensor_name": "feet_ground_contact"}),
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

    # Step 7: no dragging feet -- lift on time, never slide, walk as slowly as told.
    for name, (func, weight, params) in TRUST_REWARDS_7.items():
        cfg.rewards[name] = RewardTermCfg(func=getattr(trust_rewards, func), weight=weight,
                                          params={"command_name": "gait", **params})

    # Step 7b: wide twins of the drift / veer / stillness kernels, both feet down standing.
    for name, (func, weight, params) in TRUST_REWARDS_7B.items():
        cfg.rewards[name] = RewardTermCfg(func=getattr(trust_rewards, func), weight=weight,
                                          params={"command_name": "gait", **params})
    return cfg


def rl_cfg(reference: str | Path) -> RslRlOnPolicyRunnerCfg:
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = f"gait_style_{Path(reference).stem}"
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
                        rl_cfg=rl_cfg(reference))
    return TASK_ID
