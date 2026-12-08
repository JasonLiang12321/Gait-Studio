"""gait-robot-sim's reference ghost (robot/gait_robot/sim_overlay.py) against training's."""
from pathlib import Path

import numpy as np
import pytest

EXPORT = Path("exports/exaggerated_walk.npz")


def test_turn_constants_are_trainings():
    from gait_robot import sim_overlay as O

    from gait_studio.rl import gait_command as G
    assert (O.TURN_SPEED, O.TURN_RATE) == (G.TURN_SPEED, G.TURN_RATE)


def _model():
    import mujoco
    deploy = next(p for p in sorted(Path("deploy").glob("*/robot.mjb")))
    return mujoco, mujoco.MjModel.from_binary_path(str(deploy))


@pytest.mark.parametrize("v", [0.4, -0.25, 0.0])
def test_ghost_is_the_reference_at_the_clock(v):
    """The ghost's joints, height and tilt are the reference lookup at |v| and the phase (the
    same pose backwards: time reversed), at the robot's spot, facing its heading."""
    import torch
    from gait_robot.sim_overlay import ReferenceGhost, _yaw

    from gait_studio.reference import Reference
    mj, m = _model()
    ghost = ReferenceGhost(EXPORT, m, mj)
    ref = Reference(str(EXPORT))
    robot = np.zeros(m.nq)
    robot[:3] = (1.5, -2.0, 0.7)
    h = 0.8
    robot[3:7] = (np.cos(h / 2), 0, 0, np.sin(h / 2))
    q = ghost.qpos({"v_ref": v, "phase": 0.37, "twist": [v, 0.0, 0.0]}, robot)
    want = {k: x[0].numpy() for k, x in ref.lookup(torch.tensor([abs(v)]),
                                                   torch.tensor([0.37])).items()}
    names = [str(n) for n in np.load(EXPORT)["joint_names"]]
    for i, n in enumerate(names):
        adr = m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"robot/{n}")]
        assert q[adr] == pytest.approx(float(want["joint_pos"][i]), abs=1e-6), n
    assert q[:2] == pytest.approx(robot[:2]) and q[2] == pytest.approx(want["pelvis_pos"][2])
    assert _yaw(q[3:7]) == pytest.approx(h, abs=1e-5)  # its heading (hip yaw re-added)


def test_turning_in_place_blends_in_stepping_in_place():
    import torch
    from gait_robot.sim_overlay import ReferenceGhost

    from gait_studio.reference import Reference
    mj, m = _model()
    ghost = ReferenceGhost(EXPORT, m, mj)
    ref = Reference(str(EXPORT))
    if ref.in_place is None:
        pytest.skip("export without stepping in place")
    tg = ghost.target(0.0, 0.2, 0.5)  # standing speed, turning fast: all in place
    ip = ref.lookup_in_place(torch.tensor([0.2]))
    np.testing.assert_allclose(tg["joint_pos"], ip["joint_pos"][0].numpy(), atol=1e-6)


def test_find_reference_checks_the_fingerprint(tmp_path):
    import shutil

    from gait_robot.sim_overlay import find_reference
    deploy = tmp_path / "d"
    deploy.mkdir()
    sha = str(np.load(EXPORT)["gait_sha256"])
    (deploy / "policy.yaml").write_text(
        f"source:\n  reference: {EXPORT.name}\n  gait_sha256: {sha}\n")
    shutil.copy(EXPORT, deploy / EXPORT.name)
    assert find_reference(deploy)[0] == deploy / EXPORT.name
    (deploy / "policy.yaml").write_text(
        f"source:\n  reference: {EXPORT.name}\n  gait_sha256: 'other'\n")
    path, why = find_reference(deploy)
    assert path is None and "another version" in why
