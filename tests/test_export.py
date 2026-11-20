import json
import subprocess
import sys

import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.export import EXPORT_ROOT, export_motion


@pytest.fixture(scope="module")
def exported(robot, tmp_path_factory):
    g = G.load(DEFAULT_PATH)
    a = g.anchor("walk")
    out = export_motion(robot, a, G.dumps(g), "default", out_root=tmp_path_factory.mktemp("x"),
                        n_speeds=4, seconds=2.0, max_joint_speed=10.0)
    return out, a


def test_folder_contents(exported):
    out, a = exported
    names = {p.name for p in out.iterdir()}
    assert {"reference_table.npz", "metadata.json", "README.md", "gait.yaml",
            "reference.py"} <= names
    clips = sorted(n for n in names if n.startswith("motion_"))
    assert len(clips) == 4 and clips[0] == "motion_0.000.npz"
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["speeds"][-1]["speed_m_s"] == pytest.approx(a.speed)
    assert len(meta["robot"]["joint_names"]) == 29 and len(meta["robot"]["body_names"]) == 30
    assert G.loads((out / "gait.yaml").read_text()).anchor("walk").speed == a.speed


def test_clip_is_mjlab_tracking_format(exported, robot):
    out, a = exported
    torch = pytest.importorskip("torch")
    from mjlab.tasks.tracking.mdp.commands import MotionLoader
    f = out / f"motion_{a.speed:.3f}.npz"
    ml = MotionLoader(str(f), torch.arange(30))
    T = ml.time_step_total
    assert T == 100 and tuple(ml.body_pos_w.shape) == (T, 30, 3)
    assert tuple(ml.joint_pos.shape) == (T, 29)
    d = np.load(f)
    assert int(d["fps"][0]) == 50
    assert list(d["joint_names"]) == list(robot.joint_names)
    # walks forward at the speed; pelvis starts at x = 0
    x = d["body_pos_w"][:, 0, 0]
    assert abs(x[0]) < 1e-5
    assert np.mean(d["body_lin_vel_w"][:, 0, 0]) == pytest.approx(a.speed, rel=0.05)
    # planted feet don't move in the world
    feet = [robot.model.body(robot.foot[s].body).id - 1 for s in ("left", "right")]
    for k, b in enumerate(feet):
        planted = d["contact"][:, k]
        assert np.abs(d["body_lin_vel_w"][planted, b, 0]).max() < 0.15


def test_table_and_reader(exported):
    out, a = exported
    sys.path.insert(0, str(out))
    try:
        from reference import Reference
    finally:
        sys.path.pop(0)
    ref = Reference(out)
    t = ref.data
    assert t["joint_pos"].shape == (4, 200, 29) and t["body_pos"].shape == (4, 200, 30, 3)
    assert ref.speed_range == pytest.approx((0.0, a.speed), abs=1e-4)
    f = ref.lookup(float(ref.speeds[2]), 0.25)
    np.testing.assert_allclose(f["joint_pos"], t["joint_pos"][2, 50], atol=1e-5)
    mid = ref.lookup(0.5 * (ref.speeds[1] + ref.speeds[2]), 0.25)
    np.testing.assert_allclose(mid["joint_pos"],
                               0.5 * (t["joint_pos"][1, 50] + t["joint_pos"][2, 50]), atol=1e-5)
    assert np.allclose(np.linalg.norm(mid["pelvis_quat"]), 1.0)
    assert ref.cadence(a.speed) == pytest.approx(a.cadence, rel=1e-4)
    # standing still at 0 m/s, both feet down
    assert np.ptp(t["joint_pos"][0], axis=0).max() < 1e-6 and t["contact"][0].all()


def test_export_folder_is_git_ignored():
    r = subprocess.run(["git", "check-ignore", "-q", str(EXPORT_ROOT / "x" / "metadata.json")],
                       cwd=EXPORT_ROOT.parent)
    assert r.returncode == 0


def test_export_button(robot, tmp_path):
    import socket
    from gait_studio.app import App
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    app = App(DEFAULT_PATH, port=port, robot=robot, host="127.0.0.1", start_thread=False)
    try:
        import gait_studio.export as E
        E.NUM_SPEEDS, E.CLIP_SECONDS = 2, 1.0  # (quick)
        out = app.export(out_root=tmp_path)
        assert out is not None and (out / "reference_table.npz").exists()
        assert "Exported to" in app.gui_msg.content and not app.gui_busy.content
    finally:
        app.stop()
