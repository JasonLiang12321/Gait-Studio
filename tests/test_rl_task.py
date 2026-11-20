"""Step 1: the style task's config, built from an export (no training here)."""

import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH

pytest.importorskip("mjlab")


@pytest.fixture(scope="module")
def reference(robot, tmp_path_factory):
    from gait_studio.export import export_reference
    g = G.load(DEFAULT_PATH)
    return export_reference(robot, g.motion, G.dumps(g),
                            tmp_path_factory.mktemp("rl") / "walk.npz", step=0.35)


def test_commands_come_from_the_export(reference):
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    from gait_studio.rl.task import STANDING_SHARE, TURN_RATE, env_cfg
    v0 = float(np.load(reference)["v0"])
    for play in (False, True):
        t = env_cfg(reference, play=play).commands["twist"]
        assert isinstance(t, UniformVelocityCommandCfg)
        assert t.ranges.lin_vel_x == pytest.approx((0.0, v0))
        assert t.ranges.lin_vel_y == (0.0, 0.0)
        assert t.ranges.ang_vel_z == (-TURN_RATE, TURN_RATE)
        assert not t.heading_command and t.rel_standing_envs == STANDING_SHARE


def test_style_replaces_mjlab_gait_shaping(reference):
    from gait_studio.rl.task import GAIT_SHAPING, env_cfg
    cfg = env_cfg(reference)
    assert not set(GAIT_SHAPING) & set(cfg.rewards)
    assert {"track_linear_velocity", "track_angular_velocity", "upright"} <= set(cfg.rewards)
    assert "command_vel" not in cfg.curriculum  # would widen speeds past v0


def test_register_and_names(reference):
    from mjlab.tasks.registry import list_tasks, load_rl_cfg

    from gait_studio.rl.task import register
    task = register(reference)
    assert task in list_tasks()
    assert load_rl_cfg(task).experiment_name == "gait_style_walk"


# -- step 2: the reference inside the environment ---------------------------------------------


def test_phase_is_observed(reference):
    from gait_studio.rl.task import env_cfg
    cfg = env_cfg(reference)
    assert list(cfg.commands)[-1] == "gait" and list(cfg.commands).index("twist") == 0
    for group in ("actor", "critic"):
        assert cfg.observations[group].terms["gait_phase"].params == {"command_name": "gait"}


@pytest.fixture(scope="module")
def env(reference):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (MuJoCo Warp)")
    from mjlab.envs import ManagerBasedRlEnv

    from gait_studio.rl.task import env_cfg
    cfg = env_cfg(reference)
    cfg.scene.num_envs = 6
    cfg.events.pop("push_robot", None)
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    e.reset()
    yield e
    e.close()


def _hold(env, vx, wz):
    tw = env.command_manager.get_term("twist")
    tw.is_standing_env[:] = False
    tw.is_forward_env[:] = False
    tw.vel_command_b[:, 0], tw.vel_command_b[:, 1], tw.vel_command_b[:, 2] = vx, 0.0, wz


def _step(env, n=1, vx=None, wz=0.0):
    import torch
    a = torch.zeros(env.action_space.shape, device=env.device)
    for _ in range(n):
        if vx is not None:
            _hold(env, vx, wz)
        env.step(a)


def test_reference_follows_the_command(env):
    """v_ref eases toward the command at 0.5 m/s², the phase advances by cadence · dt,
    and the target is the reference's lookup."""
    import torch
    g = env.command_manager.get_term("gait")
    g.v_ref[:] = 0.0
    _step(env, 25, vx=0.8)  # 0.5 s
    torch.testing.assert_close(g.v_ref, torch.full_like(g.v_ref, 0.25), atol=1e-5, rtol=0)
    p0 = g.phase.clone()
    _step(env, 1, vx=0.8)
    want = (p0 + g.ref.cadence(g.v_ref) * env.step_dt) % 1.0
    torch.testing.assert_close(g.phase, want, atol=1e-5, rtol=0)
    look = g.ref.lookup(g.v_ref, g.phase)
    for k in ("joint_pos", "pelvis_pos", "body_pos"):
        torch.testing.assert_close(g.target[k], look[k])
    s, c = g.command.unbind(-1)
    torch.testing.assert_close(torch.atan2(s, c) % (2 * torch.pi), 2 * torch.pi * g.phase,
                               atol=1e-4, rtol=0)


def test_standing_and_turning_in_place(env):
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)  # 3 s: v_ref back to 0
    assert float(g.v_ref.max()) == 0.0 and g.ref_contact.all()
    assert float(g.contact_weight.max()) == 0.0 and float(g.turn_in_place.max()) == 0.0
    _step(env, 1, vx=0.0, wz=0.5)
    assert float(g.turn_in_place.min()) == 1.0


def test_random_phase_at_reset(env):
    import torch
    g = env.command_manager.get_term("gait")
    env.reset(env_ids=torch.arange(env.num_envs, device=env.device))
    assert len(set(g.phase.cpu().numpy().round(4))) == env.num_envs
    assert float(g.v_ref.max()) == 0.0


def test_ghost_pose(env):
    import numpy as np
    g = env.command_manager.get_term("gait")
    q = g.ghost_qpos(0)
    assert np.isclose(np.linalg.norm(q[3:7]), 1.0, atol=1e-5)
    assert np.isclose(q[2], float(g.target["pelvis_pos"][0, 2]))


# -- step 3: style rewards ---------------------------------------------------------------------


def test_style_terms_registered(reference):
    from gait_studio.rl.task import STYLE_REWARDS, TURN_IN_PLACE_SHARE, env_cfg
    cfg = env_cfg(reference)
    assert set(STYLE_REWARDS) <= set(cfg.rewards)
    assert cfg.commands["twist"].rel_turn_in_place_envs == TURN_IN_PLACE_SHARE
    for name in STYLE_REWARDS:
        assert cfg.rewards[name].params["command_name"] == "gait"


def _pose_robot_as_reference(env, yaw):
    """Put every robot exactly in its reference pose, at its own spot, facing `yaw`."""
    import math

    import torch
    g = env.command_manager.get_term("gait")
    r = g.robot
    h = torch.full((env.num_envs,), yaw, device=env.device)
    qy = torch.stack((torch.cos(h / 2), 0 * h, 0 * h, torch.sin(h / 2)), -1)
    from gait_studio.rl.gait_command import _quat_mul
    pose = torch.cat((r.data.root_link_pos_w[:, :2], g.target["pelvis_pos"][:, 2:3],
                      _quat_mul(qy, g.target["pelvis_quat"])), -1)
    r.write_root_link_pose_to_sim(pose)
    r.write_joint_state_to_sim(g.target["joint_pos"].clone(), g.target["joint_vel"].clone())
    env.sim.forward()
    del math


def _style(env, name):
    from gait_studio.rl.task import STYLE_REWARDS
    from gait_studio.rl import style_rewards as S
    func, _, params = STYLE_REWARDS[name]
    return getattr(S, func)(env, command_name="gait", **params)


@pytest.mark.parametrize("yaw", [0.0, 1.3, -2.5])
def test_reference_pose_scores_full_style(env, yaw):
    """The frames line up: a robot exactly in the reference pose scores ~1 on every pose
    term, whichever way it faces; a different pose scores less."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 60, vx=0.6)  # walking reference
    _hold(env, 0.6, 0.0)
    _pose_robot_as_reference(env, yaw)
    for name in ("style_joints_legs", "style_joints_upper", "style_bodies_legs",
                 "style_bodies_upper", "style_pelvis_height", "style_pelvis_tilt",
                 "style_joint_vel"):
        assert float(_style(env, name).min()) > 0.99, name
    knees = g.target["joint_pos"].clone()
    knees[:, [3, 9]] += 0.4  # bend both knees 23° more
    g.robot.write_joint_state_to_sim(knees, g.target["joint_vel"].clone())
    env.sim.forward()
    assert float(_style(env, "style_joints_legs").max()) < 0.7
    assert float(_style(env, "style_bodies_legs").max()) < 0.99
    assert float(_style(env, "style_joints_upper").min()) > 0.99


def test_turning_in_place_relaxes_only_the_legs(env):
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    _step(env, 1, vx=0.0, wz=0.5)
    assert float(g.turn_in_place.min()) == 1.0
    for name in ("style_joints_legs", "style_bodies_legs", "style_contacts"):
        assert float(_style(env, name).max()) == 0.0, name
    _pose_robot_as_reference(env, 0.0)
    assert float(_style(env, "style_joints_upper").min()) > 0.99
    assert float(_style(env, "style_bodies_upper").min()) > 0.99


def test_turn_in_place_commands_are_sampled(reference):
    """About 10 % of commands: speed 0, turning at least half the max rate."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (MuJoCo Warp)")
    from mjlab.envs import ManagerBasedRlEnv

    from gait_studio.rl.task import TURN_IN_PLACE_SHARE, TURN_RATE, env_cfg
    cfg = env_cfg(reference)
    cfg.scene.num_envs = 1024
    e = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        e.reset()
        tw = e.command_manager.get_term("twist")
        tip = tw.is_turn_in_place_env
        assert abs(float(tip.float().mean()) - TURN_IN_PLACE_SHARE) < 0.04
        c = tw.vel_command_b[tip]
        assert float(c[:, 0].abs().max()) == 0.0 and float(c[:, 2].abs().min()) >= 0.5 * TURN_RATE
    finally:
        e.close()


def test_wandb_project_and_tags(reference):
    from gait_studio.rl.task import WANDB_PROJECT, rl_cfg
    cfg = rl_cfg(reference)
    sha = str(np.load(reference)["gait_sha256"])[:12]
    assert cfg.logger == "wandb" and cfg.wandb_project == WANDB_PROJECT
    assert cfg.wandb_tags == ("walk", f"gait-{sha}")


# -- step 4: evaluation ------------------------------------------------------------------------


def test_eval_commands_and_table():
    from gait_studio.rl.evaluate import commands, table
    c = commands(0.853)
    assert c[0] == ("stand", 0.0, 0.0) and ("walk", 0.853, 0.0) in c
    assert [v for k, v, _ in c if k == "walk"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.853]
    assert {(k, w) for k, _, w in c if k == "turn in place"} == {("turn in place", 0.5),
                                                               ("turn in place", -0.5)}
    assert [v for k, v, _ in commands(0.514) if k == "walk"][-2:] == [0.4, 0.514]
    row = {"command": "stand", "speed_cmd": 0.0, "turn_cmd": 0.0, "speed": 0.0, "turn": 0.0,
           "falls": 0, "legs_deg": 1.0, "upper_deg": 1.0, "bodies_cm": 1.0, "height_cm": 0.5,
           "contacts_pct": None, "feet_cm": 0.3}
    assert "stand" in table([row]) and "0.3" in table([row])


# -- step 5: keyboard teleop -------------------------------------------------------------------


class _Box:
    def __init__(self, value):
        self.value = value


def test_keyboard_drives_speed_and_turn():
    from gait_studio.rl.teleop import KeyboardDriver
    en, sp, tu = _Box(False), _Box(0.0), _Box(0.0)
    k = KeyboardDriver(en, sp, tu, max_speed=0.853, turn_rate=0.5)
    seq = iter(range(1, 1000))

    def key(name, state="down"):
        k.message(f"gs-key {next(seq)} {name}:{state}")

    key("up")
    assert en.value and sp.value == 0.05 and tu.value == 0.0  # a key takes over
    for _ in range(30):
        key("up")
    assert sp.value == 0.853  # capped at the export's top speed
    key("down")
    assert sp.value == pytest.approx(0.803)
    key("left")
    assert tu.value == 0.5
    key("right")
    assert tu.value == 0.0  # both held: straight
    key("left", "up")
    assert tu.value == -0.5
    key("right", "up")
    assert tu.value == 0.0
    key("left")
    key("stop")
    assert sp.value == 0.0 and tu.value == 0.0  # Space: stand still
    for _ in range(3):
        key("down")
    assert sp.value == 0.0  # never below 0
    k.message("gs-key 1 up:down")  # stale
    k.message("garbled")
    assert sp.value == 0.0
    # a batch: three quick taps (down / up each) arrive in one message
    k.message(f"gs-key {next(seq)} up:down up:up up:down up:up up:down up:up")
    assert sp.value == pytest.approx(0.15)


def test_teleop_play_config(reference):
    from mjlab.tasks.registry import load_env_cfg

    from gait_studio.rl.task import register
    assert load_env_cfg(register(reference), play=True).commands["twist"].teleop is False
    assert load_env_cfg(register(reference, teleop=True), play=True).commands["twist"].teleop
