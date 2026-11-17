import numpy as np

from gait_studio.g1 import JOINT_INDEX, JOINT_NAMES
from gait_studio.robot import REFLECT, mat_from_quat, quat_from_rpy, rpy_from_quat


def test_joint_table(robot):
    assert robot.joint_names == JOINT_NAMES
    assert robot.model.nq == 7 + 29 and robot.model.nu == 29
    eff = dict(zip(JOINT_NAMES, robot.effort_limit))
    assert eff["left_knee_joint"] == 139 and eff["left_hip_pitch_joint"] == 88
    assert eff["left_ankle_pitch_joint"] == 50 and eff["right_wrist_yaw_joint"] == 5
    lo, hi = robot.joint_range.T
    slo, shi = robot.soft_range.T
    assert np.all(slo > lo) and np.all(shi < hi)
    np.testing.assert_allclose(shi - slo, 0.9 * (hi - lo))


def test_foot_geometry(robot):
    for side in ("left", "right"):
        fg = robot.foot[side]
        assert fg.heel[0] < fg.sole[0] < fg.toe[0]
        assert 0.15 < fg.length < 0.22
        assert fg.sole[2] < fg.heel[2] and np.isclose(fg.heel[2] - fg.sole[2], fg.radius)
        for tag in ("heel", "toe", "sole"):
            robot.model.site(f"{side}_{tag}")  # exists


def test_rpy_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        rpy = rng.uniform(-0.5, 0.5, 3)
        np.testing.assert_allclose(rpy_from_quat(quat_from_rpy(*rpy)), rpy, atol=1e-12)


def test_pose_qpos_roundtrip(robot):
    pelvis = np.array([0.03, -0.02, 0.74, 0.05, 0.1, -0.2])
    joints = robot.neutral_joints()
    qpos = robot.qpos_from_pose(pelvis, joints, base_x=1.5)
    assert np.isclose(qpos[0], 1.53)
    p2, j2 = robot.pose_from_qpos(qpos, base_x=1.5)
    np.testing.assert_allclose(p2, pelvis, atol=1e-12)
    np.testing.assert_array_equal(j2, joints)


def _random_pose(robot, rng):
    lo, hi = robot.soft_range.T
    joints = rng.uniform(lo, hi)
    pelvis = np.concatenate([rng.uniform(-0.1, 0.1, 2), [0.75], rng.uniform(-0.3, 0.3, 3)])
    return pelvis, joints


def test_mirror_is_involution(robot):
    rng = np.random.default_rng(1)
    pelvis, joints = _random_pose(robot, rng)
    p2, j2 = robot.mirror_pose(*robot.mirror_pose(pelvis, joints))
    np.testing.assert_allclose(p2, pelvis)
    np.testing.assert_allclose(j2, joints)


def test_mirror_sign_table(robot):
    s = dict(zip(JOINT_NAMES, robot.mirror_sign))
    for n in JOINT_NAMES:
        expect = 1.0 if ("pitch" in n or "knee" in n or "elbow" in n) else -1.0
        assert s[n] == expect, n
    assert robot.mirror_perm[JOINT_INDEX["left_knee_joint"]] == JOINT_INDEX["right_knee_joint"]


def test_mirror_matches_reflected_fk(robot):
    """Mirrored pose's bodies are the y-reflection of the original's swapped bodies."""
    rng = np.random.default_rng(2)
    swap = robot.mirror_body_index()
    for _ in range(10):
        pelvis, joints = _random_pose(robot, rng)
        d = robot.fk(robot.qpos_from_pose(pelvis, joints))
        pos, rot = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()
        dm = robot.fk(robot.qpos_from_pose(*robot.mirror_pose(pelvis, joints)))
        for b in range(1, robot.model.nbody):
            mb = swap[b]
            np.testing.assert_allclose(dm.xpos[mb], REFLECT @ pos[b], atol=2e-4,
                                       err_msg=robot.model.body(b).name)
            np.testing.assert_allclose(dm.xmat[mb].reshape(3, 3), REFLECT @ rot[b] @ REFLECT,
                                       atol=2e-3, err_msg=robot.model.body(b).name)


def test_mat_from_quat_identity():
    np.testing.assert_allclose(mat_from_quat(np.array([1.0, 0, 0, 0])), np.eye(3))
