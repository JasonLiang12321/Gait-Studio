import numpy as np

from gait_studio.g1 import JOINT_INDEX, LEG_JOINTS
from gait_studio.robot import quat_from_rpy


def test_foot_ik_reaches_fk_target(robot, ik):
    rng = np.random.default_rng(0)
    for side in ("left", "right"):
        for _ in range(10):
            base = robot.qpos_from_pose(robot.neutral_pelvis(), robot.neutral_joints())
            goal = base.copy()
            ji = [JOINT_INDEX[n] for n in LEG_JOINTS[side]]
            goal[robot.qpos_adr[ji]] += rng.uniform(-0.25, 0.25, 6)
            goal[robot.qpos_adr[ji]] = np.clip(goal[robot.qpos_adr[ji]], *robot.soft_range[ji].T)
            d = robot.fk(goal)
            pos, quat = robot.site_pose(d, f"{side}_heel")
            body_quat = np.empty(4)
            import mujoco
            mujoco.mju_mat2Quat(body_quat, d.xmat[robot.model.body(f"{side}_ankle_roll_link").id])
            res = ik.solve_foot(base, side, "heel", pos, body_quat, iters=200)
            assert res.converged, (res.pos_err, res.rot_err)
            assert robot.within_soft_limits(robot.pose_from_qpos(res.qpos)[1]).all()
            other = [JOINT_INDEX[n] for n in LEG_JOINTS["right" if side == "left" else "left"]]
            np.testing.assert_array_equal(res.qpos[robot.qpos_adr[other]],
                                          base[robot.qpos_adr[other]])


def test_foot_ik_flat_on_floor(robot, ik):
    base = robot.qpos_from_pose(robot.neutral_pelvis(), robot.neutral_joints())
    target = np.array([0.12, 0.12, 0.0])
    res = ik.solve_foot(base, "left", "flat", target, quat_from_rpy(0, 0, 0))
    assert res.converged
    d = robot.fk(res.qpos)
    np.testing.assert_allclose(robot.foot_pivot_world(d, "left", "flat"), target, atol=1e-5)
    np.testing.assert_allclose(robot.foot_pivot_world(d, "left", "heel")[2], 0.01, atol=1e-5)
    np.testing.assert_allclose(robot.foot_pivot_world(d, "left", "toe")[2], 0.01, atol=1e-5)


def test_foot_ik_unreachable_reports_failure(robot, ik):
    base = robot.qpos_from_pose(robot.neutral_pelvis(), robot.neutral_joints())
    res = ik.solve_foot(base, "left", "flat", np.array([0.0, 0.1, -0.5]), quat_from_rpy(0, 0, 0))
    assert not res.converged and res.pos_err > 0.1


def test_hand_ik(robot, ik):
    base = robot.qpos_from_pose(robot.neutral_pelvis(), robot.neutral_joints())
    d = robot.fk(base)
    start = d.site_xpos[robot.model.site("left_palm").id].copy()
    target = start + np.array([0.08, 0.02, 0.06])
    res = ik.solve_hand(base, "left", target)
    assert res.converged, res.pos_err
    assert robot.within_soft_limits(robot.pose_from_qpos(res.qpos)[1]).all()
