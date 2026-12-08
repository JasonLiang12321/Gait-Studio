"""Step 1: the style task's config, built from an export (no training here)."""

import numpy as np
import pytest
from pathlib import Path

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

    from gait_studio.rl.task import BACK_FRACTION, STANDING_SHARE, TURN_RATE, env_cfg
    v0 = float(np.load(reference)["v0"])
    back = round(BACK_FRACTION * v0, 3)  # step 19: backwards down to half the top speed
    for play in (False, True):
        cfg = env_cfg(reference, play=play)
        t = cfg.commands["twist"]
        assert isinstance(t, UniformVelocityCommandCfg)
        assert t.ranges.lin_vel_x == pytest.approx((-back, v0))
        assert cfg.commands["gait"].back_speed == pytest.approx(back)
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
    g.v_signed[:] = 0.0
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


def _style(env, name, **kw):
    """A reward term as registered (its current std unless given)."""
    cfg = env.reward_manager.get_term_cfg(name)
    return cfg.func(env, **{**cfg.params, **kw})


@pytest.mark.parametrize("yaw", [0.0, 1.3, -2.5])
def test_reference_pose_scores_full_style(env, yaw):
    """The frames line up: a robot exactly in the reference pose scores ~1 on every pose
    term, whichever way it faces; a different pose scores less."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 60, vx=0.6)  # walking reference
    _hold(env, 0.6, 0.0)
    _pose_robot_as_reference(env, yaw)
    for name in ("style_joints_legs", "style_joints_upper", "style_joints_waist", "style_joints_arms",
                 "style_joints_legs_shape", "style_joints_legs_balance", "style_bodies_legs",
                 "style_bodies_upper", "style_pelvis_height", "style_pelvis_tilt",
                 "style_joint_vel"):
        assert float(_style(env, name).min()) > 0.99, name
    knees = g.target["joint_pos"].clone()
    knees[:, [3, 9]] += 0.4  # bend both knees 23° more
    g.robot.write_joint_state_to_sim(knees, g.target["joint_vel"].clone())
    env.sim.forward()
    assert float(_style(env, "style_joints_legs", std=0.25).max()) < 0.7
    assert float(_style(env, "style_bodies_legs", std=0.1).max()) < 0.99
    assert float(_style(env, "style_joints_waist").min()) > 0.99
    assert float(_style(env, "style_joints_arms").min()) > 0.99


def test_turning_in_place_steps_in_place(env):
    """Turning in place (step 9): the target is the export's stepping in place -- legs, upper
    body and alternating contacts -- and the leg style counts there."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    _step(env, 1, vx=0.0, wz=0.5)
    assert float(g.turn_in_place.min()) == 1.0
    ip = g.ref.lookup_in_place(g.phase)
    torch.testing.assert_close(g.target["joint_pos"], ip["joint_pos"])
    torch.testing.assert_close(g.ref_contact, g.ref.contact_in_place(g.phase))
    _pose_robot_as_reference(env, 0.0)
    for name in ("style_joints_legs", "style_bodies_legs", "style_joints_upper",
                 "style_bodies_upper", "style_pelvis_tilt"):
        assert float(_style(env, name).min()) > 0.95, name


def test_stepping_in_place_alternates():
    """The export's stepping in place: each foot down its share of the cycle, half a cycle
    apart, the same rhythm as the slowest walk's (the clock a turning robot runs)."""
    import torch

    from gait_studio.reference import Reference
    ref = Reference("exports/exaggerated_walk.npz")
    ph = torch.linspace(0, 1, 401)[:-1]
    c = ref.contact_in_place(ph).float()
    assert abs(float(c.mean()) - ref.in_place_liftoff) < 0.01
    assert abs(ref.in_place_liftoff - float(ref.liftoff_at(torch.tensor(0.0)))) < 1e-3
    assert float((c[:, 0] - c.roll(200, 0)[:, 1]).abs().max()) == 0.0  # mirror timing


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
    """E / Q (and the arrows) set a speed magnitude; W held walks forward at it."""
    from gait_studio.rl.teleop import KeyboardDriver
    en, sp, tu = _Box(False), _Box(0.0), _Box(0.0)
    k = KeyboardDriver(en, sp, tu, max_speed=0.853, turn_rate=0.5)
    seq = iter(range(1, 1000))

    def key(name, state="down"):
        k.message(f"gs-key {next(seq)} {name}:{state}")

    key("faster")
    assert en.value and sp.value == 0.0 and k.set_speed == 0.05  # set, not walking yet
    key("fwd")
    assert sp.value == 0.05 and tu.value == 0.0
    for _ in range(30):
        key("faster")
    assert sp.value == 0.853  # capped at the export's top speed
    key("slower")
    assert sp.value == pytest.approx(0.803)
    key("fwd", "up")
    assert sp.value == 0.0 and k.set_speed == pytest.approx(0.803)  # let go: stand, kept
    key("left")
    assert tu.value == 0.5
    key("right")
    assert tu.value == 0.0  # both held: straight
    key("left", "up")
    assert tu.value == -0.5
    key("right", "up")
    assert tu.value == 0.0
    key("left")
    key("fwd")
    key("stop")
    assert sp.value == 0.0 and tu.value == 0.0 and k.set_speed == 0.0  # Space
    for _ in range(3):
        key("slower")
    assert k.set_speed == 0.0  # never below 0
    k.message("gs-key 1 faster:down")  # stale
    k.message("garbled")
    assert k.set_speed == 0.0
    # a batch: three quick taps (down / up each) arrive in one message
    k.message(f"gs-key {next(seq)} faster:down faster:up faster:down faster:up "
              "faster:down faster:up")
    assert k.set_speed == pytest.approx(0.15)


def test_teleop_play_config(reference):
    from mjlab.tasks.registry import load_env_cfg

    from gait_studio.rl.task import register
    assert load_env_cfg(register(reference), play=True).commands["twist"].teleop is False
    assert load_env_cfg(register(reference, teleop=True), play=True).commands["twist"].teleop


# -- step 6: trust rewards ---------------------------------------------------------------------


def _kept(env, n, **kw):
    """Step n times; the robots not reset meanwhile (zero actions: some fall, and a reset
    robot gets a fresh random command and phase for that step)."""
    age = env.episode_length_buf.clone()
    _step(env, n, **kw)
    kept = env.episode_length_buf == age + n
    assert bool(kept.any())
    return kept


def _trust(env, name, **kw):
    """Evaluate a trust term through the reward manager's own instance (class terms keep
    state); its current std unless given."""
    cfg = env.reward_manager.get_term_cfg(name)
    return cfg.func(env, **{**cfg.params, **kw})


def test_clock_holds_while_standing(env):
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)  # v_ref back to 0
    p = g.phase.clone()
    kept = _kept(env, 20, vx=0.0)
    assert bool((g.phase == p)[kept].all())  # still robot, still clock
    kept = _kept(env, 1, vx=0.0, wz=0.5)
    assert bool((g.phase != p)[kept].all())  # turning in place keeps time
    _step(env, 150, vx=0.0)
    p = g.phase.clone()
    kept = _kept(env, 1, vx=0.4)
    assert bool((g.phase != p)[kept].all())  # starts the moment it is told to walk


def test_standing_still(env):
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    _hold(env, 0.0, 0.0)
    r = g.robot
    q = r.data.joint_pos.clone()
    r.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.sim.forward()
    assert float(_trust(env, "trust_standing_still").min()) > 0.99
    qd = torch.zeros_like(q)
    qd[:, 12:] = 0.2  # arms / waist moving at 0.2 rad/s (about what step 3 does)
    r.write_joint_state_to_sim(q, qd)
    env.sim.forward()
    assert float(_trust(env, "trust_standing_still", std=0.05).max()) < 0.2
    _hold(env, 0.3, 0.0)  # told to walk: not judged
    assert float(_trust(env, "trust_standing_still").min()) == 1.0


def test_no_slip(env):
    import torch
    from gait_studio.rl.trust_rewards import no_slip
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    down = (env.scene["feet_ground_contact"].data.found > 0).all(-1)  # (zero actions:
    assert bool(down.any())  # some robots may have fallen; judge those with both feet down)
    r = g.robot
    q = r.data.joint_pos.clone()
    r.write_joint_state_to_sim(q, torch.zeros_like(q))
    v = torch.zeros(env.num_envs, 6, device=env.device)
    r.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    assert float(no_slip(env, "gait", "feet_ground_contact", std=0.1)[down].min()) > 0.95
    v[:, 1] = 0.1  # the whole robot sliding sideways at 10 cm/s, feet on the ground
    r.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    assert float(no_slip(env, "gait", "feet_ground_contact", std=0.1)[down].max()) < 0.3


def test_holds_line_averages_drift(env):
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    # (step 12: no-drift subtracts the export's own sway; this test drives the robot's
    # sideways velocity itself, so the reference is held without any -- it could still be
    # stepping from an earlier test)
    g.target["pelvis_lin_vel"] = torch.zeros_like(g.target["pelvis_lin_vel"])
    term = env.reward_manager._term_cfgs[env.reward_manager._term_names.index("trust_no_drift")]
    term.func.reset()
    import math
    side = torch.zeros(env.num_envs, device=env.device)
    n = int(1.0 / env.step_dt)
    v = torch.zeros(env.num_envs, 6, device=env.device)
    vals = []
    for k in range(4 * n):  # a style's sway: ±10 cm/s, one stride per second
        h = g.travel_heading()
        s = 0.1 * math.sin(2 * math.pi * k * env.step_dt)
        v[:, 0], v[:, 1] = -torch.sin(h) * s, torch.cos(h) * s
        g.robot.write_root_link_velocity_to_sim(v)
        env.sim.forward()
        vals.append(_trust(env, "trust_no_drift", std=0.03))
    assert float(torch.stack(vals[2 * n:]).min()) > 0.9  # sway is not drift
    term.func.reset()
    for _ in range(4 * n):  # a steady 5 cm/s crab: drift
        h = g.travel_heading()
        v[:, 0], v[:, 1] = -torch.sin(h) * 0.05, torch.cos(h) * 0.05
        g.robot.write_root_link_velocity_to_sim(v)
        env.sim.forward()
        side = _trust(env, "trust_no_drift", std=0.03)
    assert float(side.max()) < 0.2
    term.func.reset()
    assert float(term.func.avg.abs().max()) == 0.0


def test_eval_table_trust_columns():
    from gait_studio.rl.evaluate import table
    row = {"command": "stand", "speed_cmd": 0.0, "turn_cmd": 0.0, "speed": 0.0, "turn": 0.0,
           "falls": 0, "legs_deg": 1.0, "upper_deg": 1.0, "bodies_cm": 1.0, "height_cm": 0.5,
           "contacts_pct": None, "feet_cm": 0.3, "slip_cms": 0.4, "drift_cms": 1.7,
           "veer_degs": 0.25, "still_degs": 3.44}
    t = table([row])
    assert "slip cm/s" in t and "1.7" in t and "0.25" in t and "3.44" in t


# -- step 7: per-step eval columns ------------------------------------------------------------


def test_eval_table_per_step_columns():
    from gait_studio.rl.evaluate import _per_step, table
    import torch
    one = lambda x: torch.tensor([float(x)])  # noqa: E731
    cols = _per_step("walk", one(4), one(0.06), one(1), one(0.2))
    assert cols == {"slide_cm_step": 1.5, "slide_over2_pct": 25.0, "late_s_step": 0.05}
    assert _per_step("stand", one(0), one(0), one(0), one(0))["slide_cm_step"] is None
    row = {"command": "walk", "speed_cmd": 0.2, "turn_cmd": 0.0, "speed": 0.2, "turn": 0.0,
           "falls": 0, "legs_deg": 1.0, "upper_deg": 1.0, "bodies_cm": 1.0, "height_cm": 0.5,
           "contacts_pct": 90, "feet_cm": None, "slip_cms": 0.4, "drift_cms": 1.7,
           "veer_degs": 0.25, "still_degs": None, **cols}
    t = table([row])
    assert "slide cm/step" in t and "1.50" in t and "late s/step" in t and "0.05" in t


# -- step 8: mirror symmetry -----------------------------------------------------------------


def test_mirror_is_an_involution(env):
    import torch
    from gait_studio.rl.symmetry import mirror, mirror_actions, mirror_obs
    _step(env, 60, vx=0.5, wz=0.3)
    obs = env.observation_manager.compute()
    for group in ("actor", "critic"):
        x = obs[group]
        m = mirror_obs(env, group, x)
        assert not torch.allclose(m, x)
        torch.testing.assert_close(mirror_obs(env, group, m), x)
    a = torch.randn(4, env.action_manager.total_action_dim, device=env.device)
    torch.testing.assert_close(mirror_actions(mirror_actions(a)), a)
    from tensordict import TensorDict
    td = TensorDict({g: obs[g] for g in ("actor", "critic")}, batch_size=[env.num_envs])
    o2, a2 = mirror(env, td, a[:env.num_envs] if env.num_envs <= 4 else
                    torch.randn(env.num_envs, a.shape[1], device=env.device))
    assert o2.batch_size[0] == 2 * env.num_envs and a2.shape[0] == 2 * env.num_envs


def test_mirror_terms(env):
    """Each term mirrors as it should: the command's turn and the phase, and the joints
    exactly as the Studio's own mirror (Robot.mirror_joints)."""
    import numpy as np
    import torch
    from gait_studio.robot import Robot
    from gait_studio.rl.symmetry import mirror_actions, mirror_obs
    om = env.observation_manager
    names, dims = om.active_terms["actor"], om.group_obs_term_dim["actor"]
    at = {}
    i = 0
    for n_, d in zip(names, dims):
        at[n_] = slice(i, i + d[0])
        i += d[0]
    x = torch.randn(3, i, device=env.device)
    m = mirror_obs(env, "actor", x)
    c = at["command"]
    torch.testing.assert_close(m[:, c], x[:, c] * torch.tensor([1.0, -1, -1], device=env.device))
    p = at["gait_phase"]
    torch.testing.assert_close(m[:, p], -x[:, p])
    q = np.random.default_rng(0).normal(size=29)
    want = Robot.load().mirror_joints(q)
    got = mirror_actions(torch.as_tensor(q, dtype=torch.float32)[None])[0].numpy()
    np.testing.assert_allclose(got, want, atol=1e-6)
    j = at["joint_pos"]  # step 11: a history of joint vectors, each mirrored alike
    xj, mj = x[0, j].cpu().numpy().reshape(-1, 29), m[0, j].cpu().numpy().reshape(-1, 29)
    for b in range(len(xj)):
        np.testing.assert_allclose(mj[b], Robot.load().mirror_joints(xj[b]), atol=1e-6)


def test_reference_is_mirror_symmetric(reference):
    """The mirrored sample is valid: the reference pose half a cycle later is the mirror
    of this one (so mirroring the phase as +0.5 is right)."""
    import numpy as np
    from gait_studio.robot import Robot
    rb = Robot.load()
    with np.load(reference) as z:
        jp = z["joint_pos"]
    P = jp.shape[1]
    for i in range(jp.shape[0]):
        for k in range(0, P, 10):
            np.testing.assert_allclose(rb.mirror_joints(jp[i, k]), jp[i, (k + P // 2) % P],
                                       atol=1e-4)


def test_runner_has_symmetry(reference):
    from mjlab.tasks.registry import load_runner_cls
    from rsl_rl.utils import resolve_callable

    from gait_studio.rl.symmetry import SYMMETRY_CFG, GaitRunner, mirror
    from gait_studio.rl.task import register
    assert load_runner_cls(register(reference)) is GaitRunner
    assert SYMMETRY_CFG["use_data_augmentation"]
    assert resolve_callable(SYMMETRY_CFG["data_augmentation_func"]) is mirror


# -- step 8: step 6 with its slip fixed --------------------------------------------------------


def test_step_timing():
    """Each foot's last touchdown / liftoff holds its score (on time 1, 0.07 cycle late ~0.6),
    the reward is the mean of the four; a tap overwrites a good score; no step in a cycle
    drops to 0; nothing while the clock is held."""
    import math
    import types

    import torch

    from gait_studio.reference import Reference
    from gait_studio.rl.style_rewards import step_timing
    ref = Reference("exports/exaggerated_walk.npz")
    n = 3
    found = torch.zeros(n, 2)
    g = types.SimpleNamespace(ref=ref, phase=torch.zeros(n), v_ref=torch.full((n,), 0.2),
                              direction=torch.ones(n),
                              cfg=types.SimpleNamespace(twist_command="twist"))
    twist = torch.zeros(n, 3)
    env = types.SimpleNamespace(
        num_envs=n, device="cpu", step_dt=0.02,
        scene={"feet": types.SimpleNamespace(data=types.SimpleNamespace(found=found))},
        command_manager=types.SimpleNamespace(get_term=lambda _: g,
                                              get_command=lambda _: twist))
    term = step_timing(None, env)
    call = lambda: term(env, "gait", "feet", std=0.1)  # noqa: E731
    term.prev[:] = False  # both feet in the air
    # left lands: on time, 0.07 late; robot 2 is told to stand
    g.phase = torch.tensor([0.0, 0.07, 0.0])
    g.v_ref = torch.tensor([0.2, 0.2, 0.0])
    found[:, 0] = 1
    r = call()
    assert abs(float(r[0]) - 0.25) < 1e-4  # one of four scores held, at 1
    assert abs(float(r[1]) - 0.25 * math.exp(-0.49)) < 1e-3
    assert float(r[2]) == 0.0
    assert abs(float(call()[0]) - 0.25) < 1e-4  # held while nothing happens
    # a tap: lift and land again mid-stance -- both scores bad
    g.phase[:] = 0.3
    found[:, 0] = 0
    call()
    found[:, 0] = 1
    assert float(call()[0]) < 0.01
    # no touchdown in a whole cycle: the clock passes 0.5 twice -> 0
    term.score[:] = 1.0
    term.seen[:] = False
    for p in (0.45, 0.55):
        g.phase[:] = p
        r = call()
    assert abs(float(r[0]) - 0.75) < 1e-4  # left touchdown score dropped (no event seen)


@pytest.mark.parametrize("yaw", [0.0, 2.0])
def test_follows_turn(env, yaw):
    """Turn tracking is the reference's: a robot turning exactly as told plus the style's hip
    twist scores 1, whichever way it faces and however it rolls / pitches; without the twist
    it scores less."""
    import torch
    from gait_studio.rl import trust_rewards as T
    from gait_studio.rl.task import TURN_TRACKING, env_cfg
    cfg = env.reward_manager.get_term_cfg("track_angular_velocity")
    assert cfg.func is T.follows_turn and cfg.weight == 2.0
    assert cfg.params["std"] == TURN_TRACKING[1]["std"]
    g = env.command_manager.get_term("gait")
    _step(env, 200, vx=0.6)
    _hold(env, 0.6, 0.3)
    _pose_robot_as_reference(env, yaw)
    v = torch.zeros(env.num_envs, 6, device=env.device)
    v[:, 3], v[:, 4] = 0.5, -0.4  # roll / pitch rates: not judged here
    v[:, 5] = 0.3 + g.target["pelvis_ang_vel"][:, 2]
    g.robot.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    assert float(_trust(env, "track_angular_velocity", std=0.15).min()) > 0.99
    v[:, 5] = 0.3  # the command, without the style's twist
    g.robot.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    big = g.target["pelvis_ang_vel"][:, 2].abs() > 0.15
    if bool(big.any()):
        assert float(_trust(env, "track_angular_velocity", std=0.15)[big].max()) < 0.5
    del env_cfg


def _move_robot_as_reference(env, yaw):
    """The reference pose (as _pose_robot_as_reference) plus the reference's own pelvis
    velocities -- forward at the commanded speed (the reference's eases toward it) --
    turned to face `yaw`."""
    import torch
    g = env.command_manager.get_term("gait")
    _pose_robot_as_reference(env, yaw)
    c, s = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))
    rot = lambda a: torch.stack((c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1],
                                 a[:, 2]), -1)
    lin = g.target["pelvis_lin_vel"].clone()
    lin[:, 0] += env.command_manager.get_command("twist")[:, 0] - g.v_signed
    v = torch.cat((rot(lin), rot(g.target["pelvis_ang_vel"])), -1)
    g.robot.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    return v


@pytest.mark.parametrize("yaw", [0.0, 2.0])
def test_step17_reference_motion_is_not_an_error(env, yaw):
    """Step 17: a robot moving exactly as the reference -- its lean, bounce, sway, hip twist
    and swing -- scores fully on upright, speed tracking and no-veer, and its angular
    momentum is the reference's; moving otherwise scores less."""
    import torch

    from gait_studio.rl import style_rewards as S
    from gait_studio.rl.task import REF_RELATIVE
    rm = env.reward_manager
    for name, func, _ in REF_RELATIVE:
        f = rm.get_term_cfg(name).func
        assert f is func or (isinstance(func, type) and isinstance(f, func)), name
    assert rm.get_term_cfg("trust_no_veer").params["ref_twist"] is True
    g = env.command_manager.get_term("gait")
    v0 = g.ref.v0  # the top speed: a table row, so only the phase is interpolated
    _step(env, 5, vx=v0)
    _hold(env, v0, 0.0)
    g.v_ref[:] = v0  # (zero actions fall before the reference eases up to speed)
    g.v_signed[:] = v0
    g._lookup()
    v = _move_robot_as_reference(env, yaw)
    assert float(_trust(env, "upright").min()) > 0.999
    tr = _trust(env, "track_linear_velocity")
    assert float(tr.min()) > 0.999, (tr, g.v_ref)
    veer = rm._term_cfgs[rm._term_names.index("trust_no_veer")]
    veer.func.reset()
    assert float(_trust(env, "trust_no_veer").min()) > 0.999
    # the reference's angular momentum is the training model's for this very state (CPU
    # MuJoCo on the sim's qpos / qvel; the sensor itself is refreshed by a physics step)
    import mujoco
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "robot/root_angmom")]
    qp, qv = env.sim.data.qpos.cpu().numpy(), env.sim.data.qvel.cpu().numpy()
    want = []
    for e in range(env.num_envs):
        d.qpos[:], d.qvel[:] = qp[e], qv[e]
        mujoco.mj_forward(m, d)
        want.append(d.sensordata[adr:adr + 3].copy())
    h = g.travel_heading()  # the reference is in the travel frame
    ref = g.target["angmom"]
    ref_w = torch.stack((torch.cos(h) * ref[:, 0] - torch.sin(h) * ref[:, 1],
                         torch.sin(h) * ref[:, 0] + torch.cos(h) * ref[:, 1], ref[:, 2]), -1)
    torch.testing.assert_close(ref_w.cpu().double(), torch.tensor(np.array(want)),
                               atol=2e-3, rtol=0)
    L = env.scene["robot/root_angmom"].data
    assert float(_trust(env, "angular_momentum").max()) < 0.05 * float((L ** 2).sum(-1).max())
    # step 17c: the torso's roll / pitch rate is the reference's own (mjlab's charged it)
    w = g.robot.data.body_link_ang_vel_w[:, list(g.robot.body_names).index("torso_link")]
    stock = (w[:, :2] ** 2).sum(-1)
    assert float(stock.max()) > 1e-4  # the reference's torso rocks: mjlab's would charge it
    assert float(_trust(env, "body_ang_vel").max()) < 0.02 * float(stock.max())
    # moving otherwise scores less: sideways beyond the sway, more lean than the reference
    v2 = v.clone()
    v2[:, 1] += 0.3 * torch.cos(torch.tensor(yaw))  # 30 cm/s sideways beyond the sway
    v2[:, 0] -= 0.3 * torch.sin(torch.tensor(yaw))
    g.robot.write_root_link_velocity_to_sim(v2)
    env.sim.forward()
    assert float(_trust(env, "track_linear_velocity").max()) < 0.75
    tilted = g.target["joint_pos"].clone()
    tilted[:, g.ref.joint_names.index("waist_pitch_joint")] += 0.3  # 17° more lean
    g.robot.write_joint_state_to_sim(tilted, g.target["joint_vel"].clone())
    env.sim.forward()
    assert float(S.torso_tilt(env, "gait", std=0.2 ** 0.5).max()) < 0.75


def test_step17b_action_rate_counts_only_change_beyond_the_reference(env):
    """Step 17b: actions that follow the reference's joint targets step by step pay ~0
    action rate (mjlab's charged them for the reference's own motion); holding the action
    still while the reference moves pays what the reference's change would have."""
    import torch

    from gait_studio.rl import trust_rewards as T
    rm = env.reward_manager
    term = rm.get_term_cfg("action_rate_l2")
    assert isinstance(term.func, T.action_rate_vs_reference) and term.weight < 0
    i = rm.active_terms.index("action_rate_l2")
    paid = lambda: rm._step_reward[:, i] / term.weight  # (the step's own value)
    g = env.command_manager.get_term("gait")
    act = env.action_manager.get_term("joint_pos")
    cols = [g.ref.joint_names.index(n) for n in act.target_names]
    follow = lambda: (g.target["joint_pos"][:, cols] - act.offset) / act.scale
    ours, stock = [], []
    for k in range(30):
        _hold(env, g.ref.v0, 0.0)
        a = follow()
        prev = env.action_manager.action.clone()
        env.step(a)
        if k < 2:  # the action before the loop was not the reference's
            continue
        ok = env.episode_length_buf > 1  # not just reset (the history restarts at zero)
        ours.append(paid()[ok])
        stock.append(((a - prev) ** 2).sum(-1)[ok])
    ours, stock = torch.cat(ours), torch.cat(stock)
    assert len(ours) > 0 and float(stock.mean()) > 1e-3  # mjlab's would charge the reference
    assert float(ours.abs().max()) < 1e-6 * max(1.0, float(stock.max()))
    held = follow()
    env.step(held)
    want = (follow() - held) ** 2  # the reference moved on, the action did not
    env.step(held)
    ok = env.episode_length_buf > 1
    assert float(paid()[ok].mean()) > 0.5 * float(want.sum(-1)[ok].mean()) > 0


def test_step17_off_restores_mjlab_terms(reference, monkeypatch):
    from mjlab.tasks.velocity import mdp

    from gait_studio.rl.task import env_cfg
    monkeypatch.setenv("GAIT_REF_RELATIVE", "0")
    cfg = env_cfg(reference)
    assert cfg.rewards["track_linear_velocity"].func is mdp.track_linear_velocity
    assert cfg.rewards["angular_momentum"].func is mdp.angular_momentum_penalty
    assert "ref_twist" not in cfg.rewards["trust_no_veer"].params
    assert cfg.commands["gait"].angular_momentum is False


def test_step6_rewards_with_the_slip_fix(reference):
    from gait_studio.rl.task import STYLE_REWARDS, TRUST_REWARDS, env_cfg
    cfg = env_cfg(reference)
    assert set(STYLE_REWARDS) | set(TRUST_REWARDS) <= set(cfg.rewards) and not cfg.curriculum
    for gone in ("trust_no_drag", "trust_lifts_on_time", "trust_tracks_speed",
                 "trust_stands_planted", "trust_no_drift_wide", "trust_no_veer_wide"):
        assert gone not in cfg.rewards, gone  # steps 7 / 7b: removed
    # trust first over the pose style (contact timing is a main term on purpose: following
    # the export's step timing is what keeps feet planted when standing and lifting on time)
    heaviest_pose = max(w for n, (_, w, _) in STYLE_REWARDS.items()
                        if n not in ("style_contacts", "style_step_timing",
                                     "style_step_symmetry"))
    for name in ("trust_standing_still", "trust_no_slip", "trust_no_drift", "trust_no_veer"):
        assert cfg.rewards[name].weight >= heaviest_pose, name
    strict = cfg.rewards["trust_no_slip_strict"]
    assert strict.params["kind"] == "l1"  # step 10: steepest at 0
    assert cfg.rewards["style_contacts"].params["full_from"] == 0.05
    assert cfg.rewards["style_contacts"].params["standing"] is True
    assert cfg.rewards["style_contacts"].params["balanced"] is True
    strict = cfg.rewards["track_angular_velocity_strict"]  # step 9
    assert strict.params["std"] < cfg.rewards["track_angular_velocity"].params["std"]
    assert strict.func is cfg.rewards["track_angular_velocity"].func
    assert cfg.rewards["style_contacts"].weight == 2.0  # the export's timing: a main term
    wide = cfg.rewards["trust_standing_still_wide"]
    assert wide.params["std"] > cfg.rewards["trust_standing_still"].params["std"]
    assert 0 < wide.weight < cfg.rewards["trust_standing_still"].weight


def test_contacts_count_fully_at_slow_speed(env):
    """Step 6's contact reward faded out below 0.3 m/s (feet were dragged at slow speed);
    now it counts fully from 0.05 m/s."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.1)
    kept = _kept(env, 1, vx=0.1)
    found = env.scene["feet_ground_contact"].data.found > 0
    match = (found == g.ref_contact).float().mean(-1)
    full = (g.v_ref >= 0.05) & kept & (g.turn_in_place == 0)
    assert bool(full.any())
    torch.testing.assert_close(_style(env, "style_contacts", balanced=False)[full], match[full])
    old = _style(env, "style_contacts", full_from=None, balanced=False)  # step 6: faded by contact_weight
    assert float((old[full] - g.contact_weight[full] * match[full]).abs().max()) < 1e-6
    assert float(g.contact_weight[full].max()) < 0.5  # (0.1 m/s: step 6 counted it < half)


def test_contacts_count_when_standing(env):
    """Standing (reference at speed 0, both feet down): the contact reward counts fully, so
    a robot marching in place scores less than one standing on both feet."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    kept = _kept(env, 1, vx=0.0)
    still = kept & (g.v_ref <= 1e-6) & (g.turn_in_place == 0)
    assert bool(still.any())
    found = env.scene["feet_ground_contact"].data.found > 0
    want = found.float().mean(-1)  # reference: both down
    torch.testing.assert_close(_style(env, "style_contacts")[still], want[still])
    assert float(_style(env, "style_contacts", standing=False)[still].max()) == 0.0


def test_contacts_balanced():
    """Ground and air time count equally: over a cycle, never lifting a foot scores half,
    the export's own timing scores 1 (the plain share gave standing 60%)."""
    import types

    import torch

    from gait_studio.reference import Reference
    from gait_studio.rl.style_rewards import contact_balance
    ref = Reference("exports/exaggerated_walk.npz")
    phase = torch.linspace(0, 1, 1001)[:-1]
    v = torch.full_like(phase, 0.1)
    want = ref.contact(v, phase)
    g = types.SimpleNamespace(ref=ref, ref_contact=want, v_ref=v)
    w = contact_balance(g)
    perfect = (w * (want == want).float()).mean()
    stand = (w * (want == torch.ones_like(want)).float()).mean()
    assert abs(float(perfect) - 1.0) < 0.01
    assert abs(float(stand) - 0.5) < 0.01
    duty = float(ref.liftoff_at(torch.tensor(0.1)))  # (0.67 at 0.1 m/s: slower stays down longer)
    assert abs(float((want == torch.ones_like(want)).float().mean()) - duty) < 0.01  # plain
    g.v_ref = torch.zeros_like(v)  # standing: plain share
    assert float((contact_balance(g) - 1).abs().max()) == 0.0


@pytest.mark.parametrize("yaw", [0.0, 1.3])
def test_foot_spacing(env, yaw):
    """Feet placed exactly as the export's score 1 while it has both down (whichever way the
    robot faces), and the term is 0 while it has a foot in the air."""
    g = env.command_manager.get_term("gait")
    _step(env, 60, vx=0.6)
    for _ in range(100):  # (few robots: step until some have both feet down, some not)
        both = g.ref_contact.all(-1) & (g.turn_in_place == 0)
        if bool(both.any()) and bool((~g.ref_contact.all(-1)).any()):
            break
        _step(env, 1, vx=0.6)
    _hold(env, 0.6, 0.0)
    _pose_robot_as_reference(env, yaw)
    r = _style(env, "style_foot_spacing")
    both = g.ref_contact.all(-1) & (g.turn_in_place == 0)
    assert bool(both.any()) and bool((~g.ref_contact.all(-1)).any())
    # (~6 mm: stored places are blended between table rows; with the l1 kernel that costs
    # ~16 %, a constant floor)
    assert float(r[both].min()) > 0.8
    assert float(r[~g.ref_contact.all(-1)].abs().max()) == 0.0


def test_step_symmetry():
    """A touchdown half a cycle after the other foot's scores 1 (whatever the clock's own
    timing), a limp (0.35 / 0.65) about exp(-3); a foot with no touchdown for 1.25 cycles
    drops to 0."""
    import math
    import types

    import torch

    from gait_studio.rl.style_rewards import step_symmetry
    n = 2
    found = torch.zeros(n, 2)
    g = types.SimpleNamespace(phase=torch.zeros(n), v_ref=torch.full((n,), 0.2),
                              direction=torch.ones(n),
                              cfg=types.SimpleNamespace(twist_command="twist"))
    twist = torch.zeros(n, 3)
    env = types.SimpleNamespace(
        num_envs=n, device="cpu",
        scene={"feet": types.SimpleNamespace(data=types.SimpleNamespace(found=found))},
        command_manager=types.SimpleNamespace(get_term=lambda _: g,
                                              get_command=lambda _: twist))
    term = step_symmetry(None, env)
    call = lambda: term(env, "gait", "feet", std=0.05)  # noqa: E731

    def go(phase, left, right):
        g.phase = torch.tensor(phase)
        found[:, 0], found[:, 1] = torch.tensor(left), torch.tensor(right)
        return call()
    term.prev[:] = False
    go([0.10, 0.10], [1.0, 1.0], [0.0, 0.0])  # both robots: left down
    go([0.30, 0.30], [1.0, 1.0], [0.0, 0.0])
    r = go([0.60, 0.45], [1.0, 1.0], [1.0, 1.0])  # right down 0.5 / 0.35 cycle later
    assert abs(float(r[0]) - 0.5) < 1e-4  # (left's score still 0: its own was the first)
    assert abs(float(r[1]) - 0.5 * math.exp(-0.15 / 0.05)) < 1e-4
    for p in (0.9, 1.2, 1.5, 1.8, 2.1):  # nothing lands for a while
        r = go([p % 1, p % 1], [1.0, 1.0], [1.0, 1.0])
    assert float(r.max()) == 0.0


def test_l1_kernel_is_steep_at_zero():
    """MimicLite's kernel: a small error still costs (the gaussian's is ~free)."""
    import torch

    from gait_studio.rl.style_rewards import kernel
    e = torch.tensor(0.01)  # e.g. 1 cm with a 0.1 tolerance
    assert 1 - float(kernel(e, 0.1, "l1")) > 0.09
    assert 1 - float(kernel(e**2, 0.1, "gauss")) < 0.011


# -- step 11: sim-to-real ---------------------------------------------------------------------


def test_actor_sees_only_real_sensors_with_history(reference):
    from gait_studio.rl import sim2real
    from gait_studio.rl.task import env_cfg
    cfg = env_cfg(reference)
    actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
    assert "base_lin_vel" not in actor and "base_lin_vel" in critic
    for name in sim2real.HISTORY_TERMS:
        assert actor[name].history_length == sim2real.HISTORY
        assert critic[name].history_length == 0  # the critic is not deployed: no history
    assert actor["command"].history_length == 0 and actor["gait_phase"].history_length == 0


def test_command_latency_and_randomisation(reference):
    from gait_studio.rl import sim2real
    from gait_studio.rl.task import env_cfg
    cfg = env_cfg(reference)
    for a in cfg.scene.entities["robot"].articulation.actuators:
        assert (a.delay_min_lag, a.delay_max_lag) == sim2real.DELAY
    assert cfg.events["foot_friction"].params["ranges"] == (0.3, 1.6)
    for k in ("foot_solref", "pd_gains", "armature", "joint_friction"):
        assert cfg.events[k].mode == "startup"
    # the shared mjlab constants are untouched (copies were changed)
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as c
    assert c.G1_ACTUATOR_ANKLE.delay_max_lag == 0


def test_randomisation_in_the_sim(env):
    """Each robot gets its own gains (arms within 10 %, legs within 20 %), rotor inertia,
    joint friction and foot contact softness; the history fills with real steps."""
    import torch
    m = env.sim.model
    rb = env.scene["robot"]
    default = env.sim.get_default_field("actuator_gainprm")[:, 0]
    for act in rb.actuators:
        ids = act.global_ctrl_ids
        ratio = m.actuator_gainprm[:, ids, 0] / default[ids]
        arm = any(k in " ".join(act.target_names) for k in ("shoulder", "elbow", "wrist"))
        lo, hi = (0.9, 1.1) if arm else (0.8, 1.2)
        assert float(ratio.min()) >= lo - 1e-5 and float(ratio.max()) <= hi + 1e-5
        assert float(ratio.std()) > 0.01  # robots differ
    v = rb.indexing.joint_v_adr
    fl = m.dof_frictionloss[:, v]
    assert float(fl.min()) >= 0.05 - 1e-6 and float(fl.max()) <= 0.25 + 1e-6
    feet = env.cfg.events["foot_solref"].params["asset_cfg"].geom_names
    gid = rb.indexing.geom_ids[rb.find_geoms(feet)[0]]
    sr = m.geom_solref[:, gid]
    assert float(sr[..., 0].min()) >= 0.015 - 1e-6 and float(sr[..., 0].max()) <= 0.03 + 1e-6
    assert float((sr[:, :, 0] - sr[:, :1, 0]).abs().max()) == 0.0  # shared per robot
    _step(env, 10, vx=0.4)
    om = env.observation_manager
    names, dims = om.active_terms["actor"], om.group_obs_term_dim["actor"]
    obs = om.compute()["actor"]
    at = 0
    for n_, d in zip(names, dims):
        if n_ == "joint_pos":
            h = obs[:, at:at + d[0]].reshape(env.num_envs, -1, 29)
            assert h.shape[1] == 5 and not torch.allclose(h[:, 0], h[:, -1])
        at += d[0]


# -- step 12: no balancing by extra steps -----------------------------------------------------


def _fake_clock_env(n=1, rate=0.5, dt=0.02):
    """A stand-in env / gait command for the step clock: the clock runs at `rate` cycles/s."""
    from types import SimpleNamespace as NS
    import torch
    g = NS(phase=torch.zeros(n), v_ref=torch.full((n,), 0.3), turn_in_place=torch.zeros(n),
           direction=torch.ones(n),
           cfg=NS(twist_command="twist"),
           robot=NS(data=NS(root_link_lin_vel_w=torch.zeros(n, 3))),
           ref=NS(liftoff_at=lambda v: torch.full_like(v, 0.6), in_place=None))
    env = NS(num_envs=n, device="cpu", step_dt=dt, common_step_counter=0,
             command_manager=NS(get_command=lambda name: torch.zeros(n, 3),
                                get_term=lambda name: g))
    return env, g, rate


def _run_feet(env, g, rate, pattern):
    """Drive the short-step penalty through a contact pattern [(left_on, right_on), ...];
    returns its value per step."""
    import torch
    from gait_studio.rl import rhythm
    sensor = type("S", (), {})()
    env.scene = {"feet": sensor}
    pen = rhythm.no_short_steps(None, env)
    pen.reset()
    out = []
    for on in pattern:
        env.common_step_counter += 1
        g.phase = (g.phase + rate * env.step_dt) % 1.0
        sensor.data = type("D", (), {"found": torch.tensor([on], dtype=torch.float32)})()
        out.append(float(pen(env, "gait", "feet")[0]))
    return out


def _walk_pattern(cycles, steps_per_cycle=100, lo=0.6, right_shift=0.5):
    """Contacts of an even walk: each foot down for `lo` of the cycle, right half a cycle on."""
    out = []
    for k in range(int(cycles * steps_per_cycle)):
        u = (k / steps_per_cycle) % 1.0
        out.append((u < lo, ((u - right_shift) % 1.0) < lo))
    return out


def test_even_walk_is_not_penalised():
    env, g, rate = _fake_clock_env()
    assert max(_run_feet(env, g, rate, _walk_pattern(4))) == 0.0


def test_tap_is_penalised_until_the_next_touchdown():
    env, g, rate = _fake_clock_env()
    walk = _walk_pattern(3)
    tap = [(False, True)] * 5 + [(True, True)] * 10  # left lifts for 0.1 s and lands again
    p = _run_feet(env, g, rate, walk[:-40] + tap + walk[-25:])
    assert max(p) > 0.5
    assert sum(x > 0.5 for x in p) >= 20  # held until that foot's next touchdown


def test_bounce_is_not_a_step():
    env, g, rate = _fake_clock_env()
    walk = _walk_pattern(3)
    k = 210  # left has just landed (cycle 2): its heel bounces up for 1 step
    pat = walk[:k] + [(False, walk[k][1])] + walk[k + 1:]
    assert max(_run_feet(env, g, rate, pat)) == 0.0


def test_rhythm_terms_registered(reference):
    from gait_studio.rl.task import env_cfg
    cfg = env_cfg(reference)
    assert cfg.rewards["trust_no_short_steps"].weight < 0
    assert "uneven_step" not in cfg.terminations  # tried, removed (the user's call)
    assert "style_pelvis_sway" not in cfg.rewards  # balance through the loose joints


# -- step 13: balance by foot placement --------------------------------------------------------


def test_foot_spacing_strict_scores_width_and_length(env):
    """Step 16 (step 10 again): the strict spacing term scores a foot landing 3 cm wider as
    much as 3 cm longer (step 13's length-only version is undone)."""
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 60, vx=0.6)
    for _ in range(100):
        if bool((g.ref_contact.all(-1) & (g.turn_in_place == 0)).any()):
            break
        _step(env, 1, vx=0.6)
    _hold(env, 0.6, 0.0)
    _pose_robot_as_reference(env, 0.0)
    both = g.ref_contact.all(-1) & (g.turn_in_place == 0)
    base = _style(env, "style_foot_spacing")[both]
    base_wide = _style(env, "style_foot_spacing_wide")[both]
    left = g.ref.body_names.index("left_ankle_roll_link")  # shift where the export puts it
    for dxy, strict_drops in (((0.0, 0.03), True), ((0.03, 0.0), True)):
        orig = g.target["body_pos"].clone()
        g.target["body_pos"][:, left, 0] += dxy[0]
        g.target["body_pos"][:, left, 1] += dxy[1]
        s, w = _style(env, "style_foot_spacing")[both], _style(env, "style_foot_spacing_wide")[both]
        g.target["body_pos"] = orig
        if strict_drops:
            assert float((base - s).min()) > 0.3
        else:
            torch.testing.assert_close(s, base, atol=1e-5, rtol=0)
            assert float((base_wide - w).min()) > 0.0


def test_rhythm_metrics_per_group(reference):
    from gait_studio.rl import rhythm
    from gait_studio.rl.task import env_cfg
    m = env_cfg(reference).metrics
    for group in rhythm.GROUPS:
        for kind in ("taps", "limps", "asymmetry"):
            t = m[f"rhythm_{group}_{kind}"]
            assert t.func is rhythm.rhythm_metric and t.reduce == "last"


def test_rhythm_metric_counts_taps_in_its_group():
    """Fed the step clock of a walk with a tap, the slow group's tap rate rises above 0 and
    the walking group's stays 0 (the robot walks slowly here)."""
    import torch
    from gait_studio.rl import rhythm
    env, g, rate = _fake_clock_env()
    g.v_ref = torch.full((1,), 0.1)
    walk = _walk_pattern(3)
    # left lands at sample 200, lifts again for 0.12 s and lands: a double tap
    pat = walk[:205] + [(False, walk[k][1]) for k in range(205, 211)] + walk[211:]
    sensor = type("S", (), {})()
    env.scene = {"feet": sensor}
    pen = rhythm.no_short_steps(None, env)
    pen.reset()
    slow, fast = rhythm.rhythm_metric(None, env), rhythm.rhythm_metric(None, env)
    for on in pat:
        env.common_step_counter += 1
        g.phase = (g.phase + rate * env.step_dt) % 1.0
        sensor.data = type("D", (), {"found": torch.tensor([on], dtype=torch.float32)})()
        pen(env, "gait", "feet")
        a = slow(env, "gait", "slow", "taps")
        b = fast(env, "gait", "walk", "taps")
    assert float(a[0]) > 0 and float(b[0]) == 0


# --- step 16: MimicLite's teacher-student stages (roa.py)

def test_roa_teacher_sees_step10_obs_with_real_physics(reference, monkeypatch):
    from gait_studio.rl import roa, sim2real
    from gait_studio.rl.task import env_cfg
    monkeypatch.setenv("GAIT_ROA_STAGE", "teacher")
    cfg = env_cfg(reference)
    actor = cfg.observations["actor"].terms
    assert "base_lin_vel" in actor and "teacher" not in cfg.observations
    assert all(actor[n].history_length == 0 for n in sim2real.HISTORY_TERMS)
    for a in cfg.scene.entities["robot"].articulation.actuators:
        assert (a.delay_min_lag, a.delay_max_lag) == sim2real.DELAY
    assert "pd_gains" in cfg.events
    assert roa.runner_cls() is roa.GaitRunner


def test_roa_student_and_teacher_groups(reference, monkeypatch):
    from gait_studio.rl import roa, sim2real
    from gait_studio.rl.task import env_cfg
    monkeypatch.setenv("GAIT_ROA_STAGE", "teacher")
    teacher_terms = env_cfg(reference).observations["actor"].terms
    monkeypatch.setenv("GAIT_ROA_STAGE", "distill")
    cfg = env_cfg(reference)
    student, teacher = cfg.observations["actor"].terms, cfg.observations["teacher"].terms
    assert "base_lin_vel" not in student
    assert all(student[n].history_length == roa.HISTORY for n in sim2real.HISTORY_TERMS)
    assert list(teacher) == list(teacher_terms)  # the teacher's own layout, as trained
    assert all(t.history_length == 0 for t in teacher.values())
    assert roa.runner_cls() is roa.DistillRunner
    monkeypatch.setenv("GAIT_ROA_STAGE", "finetune")
    cfg = env_cfg(reference)
    assert "teacher" not in cfg.observations and roa.runner_cls() is roa.FinetuneRunner
    ft = cfg.observations["actor"].terms
    monkeypatch.setenv("GAIT_ROA_STAGE", "student")  # playback: the student's view, plainly
    cfg = env_cfg(reference)
    assert list(cfg.observations["actor"].terms) == list(ft)
    assert all(cfg.observations["actor"].terms[n].history_length == roa.HISTORY
               for n in sim2real.HISTORY_TERMS)
    from gait_studio.rl.symmetry import GaitRunner
    assert roa.runner_cls() is GaitRunner


def test_roa_unknown_stage(monkeypatch):
    import pytest as _pt
    from gait_studio.rl import roa
    monkeypatch.setenv("GAIT_ROA_STAGE", "studnet")
    with _pt.raises(ValueError):
        roa.stage()


def test_upper_worst_joint_term(env):
    """Step 16: one wrist 0.4 rad off barely moves the mean arm term but drops the worst-
    joint term to 0.14; the reference pose scores ~1 on it."""
    g = env.command_manager.get_term("gait")
    _step(env, 60, vx=0.1)
    _hold(env, 0.1, 0.0)
    _pose_robot_as_reference(env, 0.0)
    assert float(_style(env, "style_joints_upper_worst").min()) > 0.99
    q = g.target["joint_pos"].clone()
    wy = g.robot.joint_names.index("left_wrist_yaw_joint")
    q[:, wy] += 0.4
    g.robot.write_joint_state_to_sim(q, g.target["joint_vel"].clone())
    env.sim.forward()
    assert float(_style(env, "style_joints_upper_worst").max()) < 0.2
    assert float(_style(env, "style_joints_arms").min()) > 0.7


def test_tight_slip_term(reference):
    """Step 16: a third, tight l1 slip term (0.03 m/s), bounded like the others."""
    from gait_studio.rl.task import TRUST_REWARDS, env_cfg
    cfg = env_cfg(reference)
    t = cfg.rewards["trust_no_slip_tight"]
    assert t.weight > 0 and t.params["kind"] == "l1"
    assert t.params["std"] < TRUST_REWARDS["trust_no_slip_strict"][2]["std"]


def test_gait_roa_chains_the_stages(reference, monkeypatch, tmp_path):
    """gait-roa runs teacher, distill, finetune in order, each handed the previous stage's
    checkpoint; --teacher / --student skip stages."""
    import subprocess
    import sys
    from gait_studio.rl import cli
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, env, check: calls.append(
        (env["GAIT_ROA_STAGE"], env.get("GAIT_ROA_TEACHER"), env.get("GAIT_ROA_STUDENT"),
         cmd[cmd.index("--agent.max-iterations") + 1], cmd[-1])))
    monkeypatch.setattr(cli, "_last_checkpoint", lambda ref, run: tmp_path / f"{run}.pt")
    monkeypatch.setattr(sys, "argv", ["gait-roa", "--reference", str(reference),
                                      "--distill-iters", "7", "--gpu-ids", "0"])
    cli.roa()
    t, d = str(tmp_path / "roa_teacher.pt"), str(tmp_path / "roa_distill.pt")
    assert calls == [("teacher", None, None, "10000", "0"), ("distill", t, None, "7", "0"),
                     ("finetune", t, d, "7000", "0")]
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["gait-roa", "--reference", str(reference),
                                      "--teacher", t, "--student", d])
    cli.roa()
    assert [c[0] for c in calls] == ["finetune"] and calls[0][2] == str(Path(d).resolve())


def test_export_history_order_and_yaml():
    import yaml

    from gait_studio.rl.export import _history_steps, to_yaml

    # mjlab stacks history oldest first; the deploy classes index 0 = now
    assert _history_steps(3) == [2, 1, 0]
    assert _history_steps(0) == [0]
    names = ["a", "b"]
    text = to_yaml({"h": _history_steps(3), "j": names, "k": names})
    assert "&" not in text and "h: [2, 1, 0]" in text
    assert yaml.load(text, Loader=yaml.FullLoader) == {"h": [2, 1, 0], "j": names, "k": names}


# -- step 19: walking backwards ----------------------------------------------------------------


@pytest.mark.parametrize("yaw", [0.0, 2.0])
def test_step19_backwards_is_the_reference_in_reverse(env, yaw):
    """Commanded backwards, the clock runs back at the cadence of that speed and the target is
    the export's pose at that phase with every velocity negated; a robot moving exactly so
    scores fully on upright, speed tracking and no-veer, and its angular momentum is the
    (reversed) reference's."""
    import torch
    g = env.command_manager.get_term("gait")
    back = g.cfg.back_speed
    assert back > 0
    g.v_signed[:], g.v_ref[:] = 0.0, 0.0  # (the env is shared: start from standing)
    _step(env, 3, vx=-back)
    assert float(g.v_signed.max()) < 0 and bool((g.direction == -1).all())
    g.v_signed[:], g.v_ref[:] = -back, back  # (zero actions fall before it is at speed)
    phase = g.phase.clone()
    _step(env, 1, vx=-back)
    torch.testing.assert_close(g.v_signed, torch.full_like(g.v_signed, -back))
    torch.testing.assert_close((phase - g.phase) % 1.0,
                               g.ref.cadence(g.v_ref) * env.step_dt, atol=1e-5, rtol=0)
    fwd = g.ref.lookup(g.v_ref, g.phase)
    torch.testing.assert_close(g.target["joint_pos"], fwd["joint_pos"])
    torch.testing.assert_close(g.target["pelvis_lin_vel"], -fwd["pelvis_lin_vel"])
    torch.testing.assert_close(g.target["joint_vel"], -fwd["joint_vel"])
    _hold(env, -back, 0.0)
    v = _move_robot_as_reference(env, yaw)
    assert float(v[:, :2].norm(dim=-1).min()) > 0.5 * back  # moving (backwards)
    assert float(_trust(env, "upright").min()) > 0.999
    tr = _trust(env, "track_linear_velocity")
    assert float(tr.min()) > 0.999, tr
    rm = env.reward_manager
    rm._term_cfgs[rm._term_names.index("trust_no_veer")].func.reset()
    assert float(_trust(env, "trust_no_veer").min()) > 0.999
    # walking forward at that speed instead scores ~0 on speed tracking
    _hold(env, back, 0.0)
    assert float(_trust(env, "track_linear_velocity").max()) < 0.05


def test_step19_step_timing_backwards():
    """With the clock running back, a foot lands at its liftoff phase and lifts at 0 (the
    forward events swapped), and a foot that makes no step while the clock runs back past
    its moment drops to 0."""
    import math
    import types

    import torch

    from gait_studio.reference import Reference
    from gait_studio.rl.style_rewards import step_timing
    ref = Reference("exports/exaggerated_walk.npz")
    n = 2
    found = torch.zeros(n, 2)
    v = torch.full((n,), 0.2)
    lo = float(ref.liftoff_at(v)[0])
    g = types.SimpleNamespace(ref=ref, phase=torch.zeros(n), v_ref=v,
                              direction=-torch.ones(n),
                              cfg=types.SimpleNamespace(twist_command="twist"))
    twist = torch.zeros(n, 3)
    env = types.SimpleNamespace(
        num_envs=n, device="cpu", step_dt=0.02,
        scene={"feet": types.SimpleNamespace(data=types.SimpleNamespace(found=found))},
        command_manager=types.SimpleNamespace(get_term=lambda _: g,
                                              get_command=lambda _: twist))
    term = step_timing(None, env)
    call = lambda: term(env, "gait", "feet", std=0.1)
    term.prev[:] = False  # both feet in the air
    g.phase = torch.tensor([lo, lo - 0.07])  # left lands on time / 0.07 cycle late (back)
    found[:, 0] = 1
    r = call()
    assert abs(float(r[0]) - 0.25) < 1e-4
    assert abs(float(r[1]) - 0.25 * math.exp(-0.49)) < 1e-3
    g.phase[:] = 0.001  # left lifts at 0
    found[:, 0] = 0
    r = call()
    assert abs(float(r[0]) - 0.5) < 2e-3
    # no touchdown while the clock runs back past half a cycle from it -> 0
    far = (lo + 0.5) % 1.0
    g.phase[:] = (far + 0.05) % 1.0
    call()  # (the clock is here now)
    term.score[:] = 1.0
    term.seen[:] = False
    g.phase[:] = (far - 0.05) % 1.0  # a small step back past the left touchdown's check
    r = call()
    assert abs(float(r[0]) - 0.75) < 1e-4


def test_step19_eval_and_keyboard_go_backwards():
    from gait_studio.rl.evaluate import commands
    from gait_studio.rl.teleop import KeyboardDriver
    c = commands(0.853, back=0.35)
    assert [v for k, v, _ in c if k == "walk back"] == [-0.1, -0.2, -0.3, -0.35]
    assert not [k for k, _, _ in commands(0.853) if k == "walk back"]
    en, sp, tu = _Box(False), _Box(0.0), _Box(0.0)
    note = _Box("")
    k = KeyboardDriver(en, sp, tu, max_speed=0.853, turn_rate=0.5, min_speed=-0.35,
                       note=note)
    note.content = ""
    for i in range(1, 7):
        k.message(f"gs-key {i} faster:down")
    k.message("gs-key 7 back:down")  # S held: backwards at the set speed
    assert sp.value == -0.3 and not k.back_capped and not note.content
    for i in range(8, 12):
        k.message(f"gs-key {i} faster:down")
    assert sp.value == -0.35 and k.back_capped and "BACK CAP 0.35" in note.content
    k.message("gs-key 12 back:up fwd:down")  # forward: the full set speed, no cap
    assert sp.value == pytest.approx(0.5) and not k.back_capped and not note.content
    k.message("gs-key 20 stop:down")
    assert sp.value == 0.0


def test_step18b_only_forward_error_scales_with_the_command(env):
    """Speed tracking: a forward error is measured against the command (std 0.5 x
    max(|command|, 0.2)), a sideways one against the fixed 0.5 m/s."""
    import math

    import torch

    from gait_studio.rl.task import SPEED_FLOOR
    g = env.command_manager.get_term("gait")
    v = 0.1
    _step(env, 2, vx=v)
    g.v_signed[:], g.v_ref[:] = v, v
    g._lookup()
    _hold(env, v, 0.0)
    base = _move_robot_as_reference(env, 0.0)
    assert float(_trust(env, "track_linear_velocity").min()) > 0.999
    for axis, dv, std in ((0, 0.05, 0.5 * max(v, SPEED_FLOOR)), (1, 0.1, 0.5)):
        off = base.clone()
        off[:, axis] += dv
        g.robot.write_root_link_velocity_to_sim(off)
        env.sim.forward()
        r = _trust(env, "track_linear_velocity")
        torch.testing.assert_close(r, torch.full_like(r, math.exp(-(dv / std) ** 2)),
                                   atol=2e-3, rtol=0)
    # step 18c: fwd_std tightens the forward error only (the sideways offset is still on)
    from gait_studio.rl.trust_rewards import follows_speed
    off = base.clone()
    off[:, 0] += 0.05
    g.robot.write_root_link_velocity_to_sim(off)
    env.sim.forward()
    r = follows_speed(env, "gait", std=0.5, relative_floor=SPEED_FLOOR, fwd_std=0.25)
    std = 0.25 * max(v, SPEED_FLOOR)
    torch.testing.assert_close(r, torch.full_like(r, math.exp(-(0.05 / std) ** 2)),
                               atol=2e-3, rtol=0)


def test_step20_command_mix(env):
    """Step 20 / 20b: each command is one kind with the configured shares; walking straight
    covers the whole range (not mjlab's >= 0.3 m/s), backwards too; the slow share is
    straight, 0.03-0.3 m/s, a third backwards."""
    import torch

    from gait_studio.rl.task import (
        FORWARD_SHARE,
        SLOW_BACK_SHARE,
        SLOW_SHARE,
        SLOW_SPEED,
        STANDING_SHARE,
        TURN_IN_PLACE_SHARE,
    )
    tw = env.command_manager.get_term("twist")
    keep = [x.clone() for x in (tw.vel_command_b, tw.vel_command_w, tw.is_forward_env,
                                tw.is_standing_env, tw.is_turn_in_place_env, tw.is_slow_env)]
    try:
        assert tw.cfg.exclusive_shares
        ids = torch.arange(env.num_envs, device=env.device)
        V, W, K = [], [], []
        for _ in range(3000):
            tw._resample_command(ids)
            flags = torch.stack((tw.is_standing_env, tw.is_turn_in_place_env,
                                 tw.is_forward_env, tw.is_slow_env), -1)
            assert int(flags.sum(-1).max()) <= 1  # one kind each
            k = torch.where(flags.any(-1), flags.float().argmax(-1), 4)
            V.append(tw.vel_command_b[:, 0].clone()); W.append(tw.vel_command_b[:, 2].clone())
            K.append(k)
        V, W, K = torch.cat(V), torch.cat(W), torch.cat(K)
        want = (STANDING_SHARE, TURN_IN_PLACE_SHARE, FORWARD_SHARE, SLOW_SHARE)
        for k, share in enumerate(want):
            assert float((K == k).float().mean()) == pytest.approx(share, abs=0.015), k
        lo, hi = tw.cfg.ranges.lin_vel_x
        st = K == 2
        assert float(W[st].abs().max()) == 0.0
        assert float(V[st].min()) < lo + 0.05 and float(V[st].max()) > hi - 0.05
        assert float((V[st].abs() < 0.1).float().mean()) == pytest.approx(
            0.2 / (hi - lo), abs=0.03)
        sl = K == 3
        assert float(W[sl].abs().max()) == 0.0
        a, b = SLOW_SPEED
        assert float(V[sl].abs().min()) >= a - 1e-6 and float(V[sl].abs().max()) <= b + 1e-6
        assert float((V[sl] < 0).float().mean()) == pytest.approx(SLOW_BACK_SHARE, abs=0.04)
        assert float(V[K == 0].abs().max()) == 0.0 and float(W[K == 0].abs().max()) == 0.0
    finally:
        (tw.vel_command_b[:], tw.vel_command_w[:], tw.is_forward_env[:], tw.is_standing_env[:],
         tw.is_turn_in_place_env[:], tw.is_slow_env[:]) = keep
