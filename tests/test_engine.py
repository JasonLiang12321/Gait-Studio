import dataclasses
import time

import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.engine import NUM_SAMPLES, anchor_trajectory
from gait_studio.robot import mat_from_quat

GAIT = G.load(DEFAULT_PATH)
NAMES = [a.name for a in GAIT.anchors]


@pytest.fixture(scope="module")
def trajs(robot):
    return {a.name: anchor_trajectory(robot, a) for a in GAIT.anchors}


def _landmarks_world(robot, tr, i, k, side):
    """heel/toe/sole world positions of foot k at sample i (world = treadmill + stride*phase)."""
    fg = robot.foot[side]
    rot = mat_from_quat(tr.foot_quat[i, k])
    sole = tr.foot_pos[i, k] + np.array([tr.speed / tr.cadence * tr.phase[i], 0, 0])
    origin = fg.origin_from_point(fg.sole, sole, rot)
    return {n: fg.point_world(getattr(fg, n), origin, rot) for n in ("heel", "toe", "sole")}


@pytest.mark.parametrize("name", NAMES)
def test_shapes_follow_contract(trajs, name):
    tr = trajs[name]
    P = NUM_SAMPLES
    shapes = dict(joint_pos=(P, 29), joint_vel=(P, 29), pelvis_pos=(P, 3), pelvis_quat=(P, 4),
                  pelvis_lin_vel=(P, 3), pelvis_ang_vel=(P, 3), foot_pos=(P, 2, 3),
                  foot_quat=(P, 2, 4), contact=(P, 2), heel_contact=(P, 2), toe_contact=(P, 2))
    assert set(shapes) == set(tr.TABLE_FIELDS)
    for f, s in shapes.items():
        assert getattr(tr, f).shape == s, f
        assert np.all(np.isfinite(getattr(tr, f))), f
    np.testing.assert_allclose(tr.phase, np.arange(P) / P)


@pytest.mark.parametrize("name", NAMES)
def test_no_stance_slip(robot, trajs, name):
    """The active pivot point stays put in the world for its whole pivot window (< 2 mm)."""
    tr, a = trajs[name], GAIT.anchor(name)
    for k, side in enumerate(("left", "right")):
        windows: dict[tuple[int, str], list] = {}
        for i, ph in enumerate(tr.phase):
            c = G.contact_state(a.timing, ph, side)
            if not c.in_contact:
                continue
            u_cycle = int(np.floor(ph - G.foot_offset(side)))
            key = (u_cycle, "sole" if c.pivot == "flat" else c.pivot)
            windows.setdefault(key, []).append(_landmarks_world(robot, tr, i, k, side)[key[1]])
        assert windows
        for key, pts in windows.items():
            assert np.ptp(np.array(pts), axis=0).max() < 2e-3, (side, key)


@pytest.mark.parametrize("name", NAMES)
def test_feet_never_below_floor(robot, trajs, name):
    tr = trajs[name]
    for i in range(tr.num_samples):
        for k, side in enumerate(("left", "right")):
            lm = _landmarks_world(robot, tr, i, k, side)
            r = robot.foot[side].radius
            assert min(lm["heel"][2], lm["toe"][2]) >= r - 1e-4, (i, side)


@pytest.mark.parametrize("name", NAMES)
def test_soft_limits_and_ik(robot, trajs, name):
    tr = trajs[name]
    assert robot.within_soft_limits(tr.joint_pos).all()
    assert tr.diagnostics.ik_pos_err.max() < 1e-4
    assert tr.diagnostics.warnings() == []


@pytest.mark.parametrize("name", NAMES)
def test_trajectory_is_mirror_symmetric(robot, trajs, name):
    tr = trajs[name]
    h = tr.num_samples // 2
    np.testing.assert_allclose(np.roll(tr.joint_pos, -h, 0), robot.mirror_joints(tr.joint_pos),
                               atol=1e-5)
    np.testing.assert_array_equal(np.roll(tr.contact, -h, 0), tr.contact[:, ::-1])
    p = tr.pelvis_pos
    np.testing.assert_allclose(np.roll(p, -h, 0), p * [1, -1, 1], atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_contact_flags_match_contact_state(trajs, name):
    tr, a = trajs[name], GAIT.anchor(name)
    for i, ph in enumerate(tr.phase):
        for k, side in enumerate(("left", "right")):
            c = G.contact_state(a.timing, ph, side)
            assert tr.contact[i, k] == c.in_contact
            assert tr.heel_contact[i, k] == c.heel_contact
            assert tr.toe_contact[i, k] == c.toe_contact


@pytest.mark.parametrize("name", NAMES)
def test_loop_has_no_seam(trajs, name):
    """The wrap (sample P-1 -> 0) is no rougher than the same event half a cycle later."""
    tr = trajs[name]
    P, h = tr.num_samples, tr.num_samples // 2
    q = tr.joint_pos
    d1 = np.abs(np.roll(q, -1, 0) - q).max(1)  # d1[i] = |q[i+1] - q[i]|
    d2 = np.abs(np.roll(q, -1, 0) - 2 * q + np.roll(q, 1, 0)).max(1)
    d3 = np.abs(np.roll(d2, -1) - d2)
    assert d1.max() < 0.05  # C0: no jumps (rad per sample)
    for d in (d1, d2, d3):  # seam behaves exactly like its mirror event
        assert np.isclose(d[P - 1], d[h - 1], rtol=1e-3, atol=1e-6)
        assert np.isclose(d[0], d[h], rtol=1e-3, atol=1e-6)


def test_velocities_consistent(trajs):
    tr = trajs["walk"]
    assert np.isclose(tr.pelvis_lin_vel[:, 0].mean(), tr.speed, atol=1e-6)
    dt = tr.period / tr.num_samples
    np.testing.assert_allclose(tr.joint_vel[5], (tr.joint_pos[6] - tr.joint_pos[4]) / (2 * dt))
    assert np.abs(tr.pelvis_ang_vel).max() < 3.0


def test_stride_mismatch_warning(robot):
    a = GAIT.anchor("walk")
    fast = dataclasses.replace(a, speed=1.1)  # same poses, much longer stride
    tr = anchor_trajectory(robot, fast)
    assert tr.diagnostics.stride_mismatch.max() > 0.03
    assert any("Stride mismatch" in w for w in tr.diagnostics.warnings())


def test_playback_lookup_is_fast(trajs):
    tr = trajs["walk"]
    t = time.perf_counter()
    for i in range(1000):
        tr.qpos_at(i * 0.0137, base_x=0.3)
    assert (time.perf_counter() - t) / 1000 < 2e-3


def test_qpos_at_hits_samples(trajs):
    tr = trajs["slow"]
    np.testing.assert_allclose(tr.qpos_at(tr.phase[17]), tr.qpos(17), atol=1e-12)
