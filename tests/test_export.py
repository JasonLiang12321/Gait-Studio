import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.export import KEY_BODIES, PHASES, export_reference, export_speeds

torch = pytest.importorskip("torch")

FIELDS = {"joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat", "pelvis_lin_vel",
          "pelvis_ang_vel", "body_pos", "body_quat", "speeds", "phase", "v0", "cadence0",
          "stand_ramp", "liftoff", "foot_flat", "heel_off", "liftoff_v", "foot_flat_v",
          "heel_off_v", "joint_names", "body_names",
          *(f"inplace_{k}" for k in ("joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat",
                                     "pelvis_lin_vel", "pelvis_ang_vel", "body_pos",
                                     "body_quat")),
          "inplace_liftoff", "inplace_cadence",
          "schema_version", "gait_yaml", "gait_sha256"}


@pytest.fixture(scope="module")
def exported(robot, tmp_path_factory):
    g = G.load(DEFAULT_PATH)
    path = export_reference(robot, g.motion, G.dumps(g), tmp_path_factory.mktemp("x") / "walk",
                            step=0.1)
    return path, g.motion


@pytest.fixture(scope="module")
def ref(exported):
    from gait_studio.reference import Reference
    return Reference(exported[0])


def test_one_file_with_only_the_reference(exported):
    path, a = exported
    assert path.name == "walk.npz" and [p.name for p in path.parent.iterdir()] == ["walk.npz"]
    with np.load(path) as d:
        assert set(d.files) == FIELDS
        S = len(d["speeds"])
        assert d["joint_pos"].shape == (S, PHASES, 29) and d["joint_pos"].dtype == np.float32
        assert d["body_pos"].shape == (S, PHASES, len(KEY_BODIES), 3)
        assert d["body_quat"].shape == (S, PHASES, len(KEY_BODIES), 4)
        assert d["speeds"][0] == 0 and d["speeds"][-1] == pytest.approx(a.speed)
        assert G.loads(str(d["gait_yaml"])).motion.speed == a.speed


def test_speed_grid():
    a = G.load(DEFAULT_PATH).motion  # 0.702 m/s
    v = export_speeds(a)
    # 0, 0.01, ..., 0.69, 0.702 (0.70 dropped: a 2 mm/s last row would be a sliver)
    assert len(v) == 71 and v[0] == 0 and v[-1] == a.speed and v[-2] == 0.69
    assert 0.3 in v and np.allclose(np.diff(v[:-1]), 0.01)


def test_lookup_on_and_between_the_grid(ref):
    t = ref.table["joint_pos"]
    f = ref.lookup(ref.speeds[2], 0.25)
    torch.testing.assert_close(f["joint_pos"], t[2, 50])
    v = 0.3 * ref.speeds[1] + 0.7 * ref.speeds[2]
    mid = ref.lookup(v, 0.2525)  # 30/70 in speed, half way between phases 50 and 51
    want = 0.3 * 0.5 * (t[1, 50] + t[1, 51]) + 0.7 * 0.5 * (t[2, 50] + t[2, 51])
    torch.testing.assert_close(mid["joint_pos"], want, atol=1e-5, rtol=0)
    assert torch.allclose(mid["pelvis_quat"].norm(), torch.tensor(1.0))
    # batched: N environments at once, phase wraps
    v = torch.tensor([0.0, 0.33, ref.v0, 5.0])
    ph = torch.tensor([0.0, 0.5, 0.999, 1.25])
    out = ref.lookup(v, ph)
    assert out["joint_pos"].shape == (4, 29) and out["body_quat"].shape == (4, len(KEY_BODIES), 4)
    torch.testing.assert_close(out["joint_pos"][3], ref.lookup(ref.v0, 0.25)["joint_pos"])


def test_rules_match_the_generator(robot, ref, exported):
    """Cadence and contacts are exact rules: the same as what the generator produces."""
    from gait_studio.engine import motion_at_speed
    a = exported[1]
    for v in (0.0, 0.1, 0.3, 0.5, a.speed):
        tr = motion_at_speed(robot, a, v, num_samples=PHASES, plant_feet=True)
        assert float(ref.cadence(v)) == pytest.approx(tr.cadence, rel=1e-5)
        ph = torch.as_tensor(tr.phase)  # float64, as the generator's (exact at boundaries)
        vv = torch.full_like(ph, v)
        for rule, want in ((ref.contact, tr.contact), (ref.heel_contact, tr.heel_contact),
                           (ref.toe_contact, tr.toe_contact)):
            np.testing.assert_array_equal(rule(vv, ph).numpy(), want)
    assert float(ref.contact_weight(0.0)) == 0 and float(ref.contact_weight(0.15)) == 0.5
    assert float(ref.contact_weight(0.6)) == 1


def test_standing_still_at_zero(ref):
    t = ref.table["joint_pos"][0]
    assert float((t.max(0).values - t.min(0).values).max()) < 1e-6
    assert ref.contact(0.0, torch.linspace(0, 0.99, 50)).all()


def test_open_an_export_in_the_editor(robot, ik, exported):
    from gait_studio.editor import GaitEditor
    ed = GaitEditor.open(robot, DEFAULT_PATH, ik)
    ed.load(exported[0])
    assert ed.path == exported[0].with_suffix(".yaml") and ed.dirty
    assert G.dumps(ed.gait) == G.dumps(G.load(DEFAULT_PATH))


def test_dialogs_need_a_desktop(monkeypatch):
    from gait_studio import dialogs
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(dialogs.DialogUnavailable):
        dialogs.open_file("Open", {"Gait": "*.yaml"})


def test_file_buttons_use_the_dialogs(robot, tmp_path, monkeypatch):
    import socket

    from gait_studio import dialogs
    from gait_studio import export as E
    from gait_studio.app import App
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    asked = []
    picks = {"save": None, "open": None}

    def fake(mode):
        def f(title, *args, **kw):
            asked.append((mode, title, args))
            return picks[mode]
        return f

    monkeypatch.setattr(dialogs, "save_file", fake("save"))
    monkeypatch.setattr(dialogs, "open_file", fake("open"))
    monkeypatch.setattr(E, "SPEED_STEP", 0.35)  # (quick)
    app = App(DEFAULT_PATH, port=port, robot=robot, host="127.0.0.1", start_thread=False)
    try:
        app.export_as()  # cancelled: nothing written
        assert asked[-1][0] == "save" and asked[-1][2][0] == "default.npz"
        picks["save"] = str(tmp_path / "walk.npz")
        app.export_as()
        assert (tmp_path / "walk.npz").exists() and "Exported to" in app.gui_msg.content
        assert not app.gui_busy.content
        picks["save"] = str(tmp_path / "mine")
        app.save_as()
        assert (tmp_path / "mine.yaml").exists() and app.editor.path == tmp_path / "mine.yaml"
        picks["open"] = str(tmp_path / "walk.npz")
        app.open_file()
        assert app.editor.path == tmp_path / "walk.yaml"
    finally:
        app.stop()


def test_slow_steps_stay_down_longer_in_the_reference(exported, ref):
    """The reference's contact rule follows the engine's per-speed timing: slower steps keep
    the swing's duration and stay down longer (engine.timing_at)."""
    import torch

    from gait_studio.engine import motion_at_speed
    from gait_studio.robot import Robot
    _, a = exported
    robot = Robot.load()
    v = float(ref.speeds[1])  # the slowest stepping row
    tr = motion_at_speed(robot, a, v, num_samples=200, plant_feet=True)
    assert tr.timing.liftoff > a.timing.liftoff
    assert abs(float(ref.liftoff_at(torch.tensor(v))) - tr.timing.liftoff) < 1e-6
    got = ref.contact(torch.full((200,), v), torch.as_tensor(tr.phase)).numpy()
    assert (got == tr.contact).all()
