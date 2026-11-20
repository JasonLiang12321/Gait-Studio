"""The style locomotion task: mjlab's G1 flat velocity task, driven by an export.

Step 1 (baseline): forward speed commands in [0, v0] from the export (`.npz`), turning
(yaw rate), and standing still (exact 0 commands). mjlab's gait-shaping rewards (default
pose, air time, foot clearance / swing height) are left out: the exported style replaces
them in a later step, which only adds terms.

Step 2: the reference ("gait" command: phase clock, target pose, ghost), phase observed.
Step 3: style rewards (style_rewards.py) and a share of turn-in-place commands.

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
from mjlab.tasks.velocity import mdp
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from gait_studio.rl import style_rewards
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
