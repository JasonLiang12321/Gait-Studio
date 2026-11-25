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


# -- step 6: trust rewards ---------------------------------------------------------------------


def test_trust_terms_registered(reference):
    from gait_studio.rl.task import STYLE_REWARDS, TRUST_REWARDS, env_cfg
    cfg = env_cfg(reference)
    assert set(TRUST_REWARDS) <= set(cfg.rewards) and set(STYLE_REWARDS) <= set(cfg.rewards)
    heaviest_style = max(w for _, w, _ in STYLE_REWARDS.values())
    for name in ("trust_standing_still", "trust_no_slip", "trust_no_drift", "trust_no_veer"):
        assert cfg.rewards[name].weight >= heaviest_style, name  # trust first


def _kept(env, n, **kw):
    """Step n times; the robots not reset meanwhile (zero actions: some fall, and a reset
    robot gets a fresh random command and phase for that step)."""
    age = env.episode_length_buf.clone()
    _step(env, n, **kw)
    kept = env.episode_length_buf == age + n
    assert bool(kept.any())
    return kept


def _trust(env, name):
    """Evaluate a trust term through the reward manager's own instance (class terms keep
    state)."""
    rm = env.reward_manager
    cfg = rm._term_cfgs[rm._term_names.index(name)]
    return cfg.func(env, **cfg.params)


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
    assert float(_trust(env, "trust_standing_still").max()) < 0.2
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
        vals.append(_trust(env, "trust_no_drift"))
    assert float(torch.stack(vals[2 * n:]).min()) > 0.9  # sway is not drift
    term.func.reset()
    for _ in range(4 * n):  # a steady 5 cm/s crab: drift
        h = g.travel_heading()
        v[:, 0], v[:, 1] = -torch.sin(h) * 0.05, torch.cos(h) * 0.05
        g.robot.write_root_link_velocity_to_sim(v)
        env.sim.forward()
        side = _trust(env, "trust_no_drift")
    assert float(side.max()) < 0.2
    term.func.reset()
    assert float(term.func.avg.abs().max()) == 0.0


def test_turn_steps(env):
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    kept = _kept(env, 1, vx=0.0)
    assert float(_trust(env, "trust_turn_steps")[kept].max()) == 0.0  # standing: no turn
    kept = _kept(env, 1, vx=0.0, wz=0.5)
    found = env.scene["feet_ground_contact"].data.found > 0
    want = g.ref.contact(torch.full_like(g.v_ref, g.ref.stand_ramp), g.phase)
    assert not bool(want.all())  # some phases want a foot in the air
    torch.testing.assert_close(_trust(env, "trust_turn_steps")[kept],
                               (found == want).float().mean(-1)[kept])


def test_eval_table_trust_columns():
    from gait_studio.rl.evaluate import table
    row = {"command": "stand", "speed_cmd": 0.0, "turn_cmd": 0.0, "speed": 0.0, "turn": 0.0,
           "falls": 0, "legs_deg": 1.0, "upper_deg": 1.0, "bodies_cm": 1.0, "height_cm": 0.5,
           "contacts_pct": None, "feet_cm": 0.3, "slip_cms": 0.4, "drift_cms": 1.7,
           "veer_degs": 0.25, "still_degs": 3.44}
    t = table([row])
    assert "slip cm/s" in t and "1.7" in t and "0.25" in t and "3.44" in t


# -- step 7: no dragging feet ------------------------------------------------------------------


def test_step7_terms_registered(reference):
    from gait_studio.rl.task import STYLE_REWARDS, TRUST_REWARDS, TRUST_REWARDS_7, env_cfg
    cfg = env_cfg(reference)
    assert set(TRUST_REWARDS) | set(TRUST_REWARDS_7) <= set(cfg.rewards)  # step 6 kept
    assert cfg.rewards["trust_no_drag"].weight < 0
    assert cfg.rewards["trust_lifts_on_time"].weight < 0
    heaviest_style = max(w for _, w, _ in STYLE_REWARDS.values())
    assert cfg.rewards["trust_tracks_speed"].weight >= heaviest_style  # trust first
    assert cfg.rewards["trust_tracks_speed"].params["axis"] == "speed"


def test_reference_clearance(reference):
    import numpy as np

    from gait_studio.reference import Reference
    from gait_studio.rl.trust_rewards import LIFT, reference_clearance
    c = reference_clearance(str(reference))
    ref = Reference(reference)
    assert c.shape == (len(ref.speeds), len(ref.phases), 2) and c.min() == 0.0
    assert c[0].max() < 0.005  # standing: both feet on the floor
    top = len(ref.speeds) - 1
    flags = ref.contact(np.full(len(ref.phases), ref.v0, dtype=np.float32),
                        ref.phases).numpy()
    assert c[top][flags].max() < 0.01  # planted per the reference: on the floor
    assert c[top][~flags].max() > 0.05  # and the swing clears it
    assert (c[top] >= LIFT).any(axis=0).all()  # each foot is clearly up at some phase


def test_lifts_on_time(env):
    from gait_studio.rl.trust_rewards import LIFT, _clearance, lifts_on_time
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    kept = _kept(env, 1, vx=0.0)
    assert float(lifts_on_time(env, "gait", "feet_ground_contact")[kept].max()) == 0.0
    _step(env, 150, vx=g.ref.v0)
    on = env.scene["feet_ground_contact"].data.found > 0
    want = (on & (_clearance(g) >= LIFT)).float().sum(-1)
    assert bool((lifts_on_time(env, "gait", "feet_ground_contact") == want).all())
    assert float(_clearance(g).max()) > LIFT  # walking: some feet should be up


def test_no_drag_is_linear(env):
    import torch
    from gait_studio.rl.trust_rewards import no_drag
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    down = (env.scene["feet_ground_contact"].data.found > 0).all(-1)
    assert bool(down.any())
    r = g.robot
    q = r.data.joint_pos.clone()
    r.write_joint_state_to_sim(q, torch.zeros_like(q))
    v = torch.zeros(env.num_envs, 6, device=env.device)
    r.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    assert float(no_drag(env, "gait", "feet_ground_contact")[down].max()) < 0.005
    out = []
    for s in (0.05, 0.3):  # both feet sliding sideways
        v[:, 1] = s
        r.write_root_link_velocity_to_sim(v)
        env.sim.forward()
        out.append(no_drag(env, "gait", "feet_ground_contact")[down])
    torch.testing.assert_close(out[0], torch.full_like(out[0], 0.1), atol=0.01, rtol=0)
    torch.testing.assert_close(out[1], torch.full_like(out[1], 0.6), atol=0.03, rtol=0)


def test_tracks_speed(env):
    import torch
    g = env.command_manager.get_term("gait")
    _step(env, 30, vx=0.2)
    g.v_ref[:] = 0.2  # (zero actions: robots fall and reset, so set it; no env.step below)
    term = env.reward_manager._term_cfgs[env.reward_manager._term_names.index("trust_tracks_speed")]
    n = int(4.0 / env.step_dt)
    v = torch.zeros(env.num_envs, 6, device=env.device)
    for fwd, check in ((0.2, lambda r: r.min() > 0.95), (0.0, lambda r: r.max() < 0.05)):
        term.func.reset()
        for _ in range(n):
            _hold(env, 0.2, 0.0)
            h = g.travel_heading()
            v[:, 0], v[:, 1] = torch.cos(h) * fwd, torch.sin(h) * fwd
            g.robot.write_root_link_velocity_to_sim(v)
            env.sim.forward()
            r = _trust(env, "trust_tracks_speed")
        assert bool(check(r)), (fwd, r)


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


# -- step 7b: wide twins -----------------------------------------------------------------------


def test_step7b_terms_registered(reference):
    from gait_studio.rl.task import TRUST_REWARDS, TRUST_REWARDS_7B, env_cfg
    cfg = env_cfg(reference)
    assert set(TRUST_REWARDS_7B) <= set(cfg.rewards)
    for twin, tight in (("trust_no_drift_wide", "trust_no_drift"),
                        ("trust_no_veer_wide", "trust_no_veer"),
                        ("trust_standing_still_wide", "trust_standing_still")):
        a, b = cfg.rewards[twin], cfg.rewards[tight]
        assert a.func is b.func or a.func.__name__ == b.func.__name__
        assert a.weight > 0 and a.params["std"] >= 3 * b.params["std"]  # same term, wider
    assert cfg.rewards["trust_stands_planted"].weight < 0


def test_penalties_are_bounded(reference):
    """A penalty that can grow without bound makes falling pay (step 7b)."""
    from gait_studio.rl.task import TRUST_REWARDS_7, TRUST_REWARDS_7B
    worst = {"no_drag": 2 * 0.5, "lifts_on_time": 2.0, "stands_planted": 2.0}
    total = 0.0
    for func, w, _ in [*TRUST_REWARDS_7.values(), *TRUST_REWARDS_7B.values()]:
        if w < 0:
            total += -w * worst[func]
    assert total <= 12.0


def test_no_drag_is_capped(env):
    import torch
    from gait_studio.rl.trust_rewards import no_drag
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    down = (env.scene["feet_ground_contact"].data.found > 0).all(-1)
    assert bool(down.any())
    v = torch.zeros(env.num_envs, 6, device=env.device)
    v[:, 1] = 3.0
    g.robot.write_root_link_velocity_to_sim(v)
    env.sim.forward()
    assert float(no_drag(env, "gait", "feet_ground_contact")[down].max()) <= 1.0 + 1e-6


def test_planted_standing(env):
    g = env.command_manager.get_term("gait")
    _step(env, 150, vx=0.0)
    _hold(env, 0.0, 0.0)
    off = (env.scene["feet_ground_contact"].data.found == 0).float().sum(-1)
    assert bool((_trust(env, "trust_stands_planted") == off).all())
    _hold(env, 0.3, 0.0)  # told to walk: not judged
    assert float(_trust(env, "trust_stands_planted").max()) == 0.0
