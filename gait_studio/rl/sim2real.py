"""Step 11: what a real G1 changes, trained for (MimicLite's sim-to-real setup, without ROA).

1. The actor sees only what the robot measures: no base linear velocity (a G1 has no
   sensor for it), and a short history (HISTORY steps) of the gyro, gravity, joints and its
   own actions instead -- from how the body has been moving it can infer its velocity, and
   things it cannot measure at all (a slippery floor, a weak motor). The critic keeps the
   true values (it is not deployed).
2. Command latency: each joint target reaches the motor 1-3 physics steps (5-15 ms) late,
   resampled now and then (about one draw an episode, as MimicLite's per-episode delay).
3. The physics varies per robot: PD stiffness / damping (legs and waist +-20 %, arms +-10 %),
   rotor inertia +-25 %, joint friction 0.05-0.25 N m, foot friction 0.3-1.6 (mjlab: 1.2)
   and the feet's contact softness (solref time constant 0.015-0.03 s, damping ratio
   0.5-2). MuJoCo averages the foot's and the floor's solref, so a contact gets about half
   that spread around the floor's (0.02, 1).

MimicLite also smooths each target (lerp by alpha 0.8-1.0 every 5 ms physics step); at
200 Hz that lags less than 2 ms, so it is left out.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

HISTORY = 5  # control steps (0.1 s) of the gyro, gravity, joints and actions
HISTORY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
DELAY = (1, 3)  # physics steps (5 ms each)
DELAY_RESAMPLE = 4000  # physics steps (20 s, an episode): a new delay this often
# PD gain scale per joint group (target-name pattern -> range), first match wins
GAIN_RANGES = ((("shoulder", "elbow", "wrist"), (0.9, 1.1)), ((), (0.8, 1.2)))
ARMATURE_SCALE = (0.75, 1.25)
JOINT_FRICTION = (0.05, 0.25)  # N m
FOOT_FRICTION = (0.3, 1.6)
FOOT_SOLREF = {0: (0.015, 0.03), 1: (0.5, 2.0)}  # time constant (s), damping ratio


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def pd_gains(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
             ranges=GAIN_RANGES, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Scale each joint's PD stiffness and damping (independent draws), by joint group.
    (mjlab's dr.pd_gains selects actuator groups by an index that its actuator_names
    resolves per joint, so a per-group range is done here.)"""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    env_ids = env_ids.to(env.device, dtype=torch.int)
    gain = env.sim.get_default_field("actuator_gainprm")
    bias = env.sim.get_default_field("actuator_biasprm")
    for act in asset.actuators:
        names = " ".join(act.target_names)
        lo, hi = next(r for keys, r in ranges if not keys or any(k in names for k in keys))
        ids = act.global_ctrl_ids
        kp = torch.empty(len(env_ids), len(ids), device=env.device).uniform_(lo, hi)
        kd = torch.empty(len(env_ids), len(ids), device=env.device).uniform_(lo, hi)
        m = env.sim.model
        m.actuator_gainprm[env_ids[:, None], ids, 0] = gain[ids, 0] * kp
        m.actuator_biasprm[env_ids[:, None], ids, 1] = bias[ids, 1] * kp
        m.actuator_biasprm[env_ids[:, None], ids, 2] = bias[ids, 2] * kd


@requires_model_fields("geom_solref")
def geom_solref(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, ranges,
                asset_cfg: SceneEntityCfg) -> None:
    """Contact softness of these geoms: solref (time constant, damping ratio), one draw
    per robot shared by all of them."""
    _randomize_model_field(env, env_ids, "geom_solref", entity_type="geom", ranges=ranges,
                           operation="abs", asset_cfg=asset_cfg, shared_random=True)


def apply(cfg: ManagerBasedRlEnvCfg, skip: tuple[str, ...] = (),
          history: int = HISTORY) -> None:
    """Add step 11 to an env config (in place; only adds and narrows, rewards untouched).
    `skip` (ablations): any of "obs", "delay", "physics" left out. `history`: control steps
    the actor sees of each sensor (step 16's student: roa.HISTORY)."""
    if "obs" not in skip:
        _observations(cfg, history)
    if "delay" not in skip:
        _delay(cfg)
    if "physics" not in skip:
        _physics(cfg)


def _observations(cfg: ManagerBasedRlEnvCfg, history: int = HISTORY) -> None:
    # 1. actor observations: real sensors, with history
    actor = cfg.observations["actor"].terms
    actor.pop("base_lin_vel", None)
    for name in HISTORY_TERMS:  # copies: the critic shares mjlab's term objects
        actor[name] = replace(actor[name], history_length=history)


def _delay(cfg: ManagerBasedRlEnvCfg) -> None:
    # 2. command latency on every actuator
    robot = cfg.scene.entities["robot"]
    robot.articulation = replace(robot.articulation, actuators=tuple(
        replace(a, delay_min_lag=DELAY[0], delay_max_lag=DELAY[1],
                delay_update_period=DELAY_RESAMPLE) for a in robot.articulation.actuators))


def _physics(cfg: ManagerBasedRlEnvCfg) -> None:
    # 3. physics randomisation (one draw per robot at startup, as mjlab's own terms)
    feet = cfg.events["foot_friction"].params["asset_cfg"].geom_names
    cfg.events["foot_friction"].params["ranges"] = FOOT_FRICTION
    cfg.events["foot_solref"] = EventTermCfg(
        mode="startup", func=geom_solref,
        params={"ranges": FOOT_SOLREF, "asset_cfg": SceneEntityCfg("robot", geom_names=feet)})
    cfg.events["pd_gains"] = EventTermCfg(mode="startup", func=pd_gains, params={})
    cfg.events["armature"] = EventTermCfg(
        mode="startup", func=dr.joint_armature,
        params={"ranges": ARMATURE_SCALE, "operation": "scale",
                "asset_cfg": SceneEntityCfg("robot")})
    cfg.events["joint_friction"] = EventTermCfg(
        mode="startup", func=dr.joint_friction,
        params={"ranges": JOINT_FRICTION, "operation": "abs",
                "asset_cfg": SceneEntityCfg("robot")})
