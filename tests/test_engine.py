import dataclasses
import time

import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.engine import (NUM_SAMPLES, anchor_trajectory, blend_signals, phase_warp,
                                speed_trajectory)
from gait_studio.robot import mat_from_quat

GAIT = G.load(DEFAULT_PATH)
NAMES = [a.name for a in GAIT.anchors]


@pytest.fixture(scope="module")
def trajs(robot):
    """The optional foot-locking solver (Goal 2), kept behind plant_feet=True."""
    return {a.name: anchor_trajectory(robot, a, plant_feet=True) for a in GAIT.anchors}


@pytest.fixture(scope="module")
def played(robot):
    """The default: poses as authored, pelvis carried at the speed."""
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
        assert np.isclose(d[P - 1], d[h - 1], rtol=5e-3, atol=1e-6)
        assert np.isclose(d[0], d[h], rtol=5e-3, atol=1e-6)


def test_velocities_consistent(trajs):
    tr = trajs["walk"]
    assert np.isclose(tr.pelvis_lin_vel[:, 0].mean(), tr.speed, atol=1e-6)
    dt = tr.period / tr.num_samples
    np.testing.assert_allclose(tr.joint_vel[5], (tr.joint_pos[6] - tr.joint_pos[4]) / (2 * dt))
    assert np.abs(tr.pelvis_ang_vel).max() < 3.0


def test_stride_mismatch_warning(robot):
    a = GAIT.anchor("walk")
    fast = dataclasses.replace(a, speed=1.1)  # same poses, much longer stride
    tr = anchor_trajectory(robot, fast, plant_feet=True)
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


# -- pose playback (default) -------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_played_poses_are_the_authored_poses(robot, played, name):
    """No foot lock, no IK: at each keyframe's phase the loop shows exactly that keyframe."""
    tr, a = played[name], GAIT.anchor(name)
    for k in G.full_cycle(a, robot.mirror_pose):
        i = int(round(k.phase * NUM_SAMPLES))
        if abs(i / NUM_SAMPLES - k.phase) > 1e-9:
            continue
        np.testing.assert_allclose(tr.joint_pos[i], np.clip(k.joints, *robot.soft_range.T),
                                   atol=1e-9)
        np.testing.assert_allclose(tr.pelvis_pos[i], [k.pelvis[0], k.pelvis[1], k.pelvis[2]],
                                   atol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_default_gait_plays_without_sliding(played, name):
    d = played[name].diagnostics
    assert d.slip.max() < 0.01 and d.warnings() == []
    assert np.isclose(d.step_speed, GAIT.anchor(name).speed, atol=0.02)


def test_standing_poses_glide_and_say_so(robot):
    """Standing poses at 0.35 m/s: the legs stay still (no forced steps), the pelvis is
    carried forward, and the warning says the feet slide and the poses step at ~0 m/s."""
    a = GAIT.anchor("slow")
    k0 = GAIT.anchor("in_place").keyframes[0]
    joints = 0.5 * (k0.joints + robot.mirror_joints(k0.joints))  # left-right symmetric
    pelvis = k0.pelvis * [1, 0, 1, 0, 1, 0]  # no sway, roll or yaw
    a = dataclasses.replace(a, keyframes=[dataclasses.replace(k, pelvis=pelvis.copy(),
                                                              joints=joints.copy())
                                          for k in a.keyframes])
    tr = anchor_trajectory(robot, a)
    assert np.ptp(tr.joint_pos, axis=0).max() < 1e-9  # nothing moves...
    assert np.ptp(tr.foot_pos[..., 0], axis=0).max() < 1e-9  # ...not even the feet
    assert np.isclose(tr.pelvis_lin_vel[:, 0].mean(), a.speed)  # but the body travels
    d = tr.diagnostics
    assert d.slip.max() > 0.1 and abs(d.step_speed) < 1e-6
    assert any("slide" in w and "0.00 m/s" in w for w in d.warnings())


# -- blending between speeds -------------------------------------------------------------------


def test_phase_warp_lines_up_foot_events():
    w = phase_warp(0.6, 0.65)
    for src, dst in ((0.0, 0.0), (0.1, 0.15), (0.5, 0.5), (0.6, 0.65), (1.0, 1.0), (1.6, 1.65)):
        assert np.isclose(w(src), dst)


@pytest.mark.parametrize("name", NAMES)
def test_blend_at_an_anchor_speed_is_that_anchor(robot, played, name):
    a = GAIT.anchor(name)
    tr = speed_trajectory(robot, GAIT.anchors, a.speed)
    np.testing.assert_allclose(tr.joint_pos, played[name].joint_pos, atol=1e-12)
    assert tr.cadence == a.cadence


def test_blend_between_anchors(robot):
    slow, walk = GAIT.anchor("slow"), GAIT.anchor("walk")
    v = 0.5 * (slow.speed + walk.speed)
    sig = blend_signals(robot, GAIT.anchors, v)
    assert np.isclose(sig.cadence, 0.5 * (slow.cadence + walk.cadence))
    assert np.isclose(sig.timing.liftoff, 0.5 * (slow.timing.liftoff + walk.timing.liftoff))
    # touchdown poses (phase 0 in every anchor) blend directly
    np.testing.assert_allclose(sig.joints(0.0), 0.5 * (blend_signals(robot, GAIT.anchors,
                               slow.speed).joints(0.0) + blend_signals(
                               robot, GAIT.anchors, walk.speed).joints(0.0)), atol=1e-12)
    d = speed_trajectory(robot, GAIT.anchors, v).diagnostics
    assert d.slip.max() < 0.01 and np.isclose(d.step_speed, v, atol=0.03)


def test_blend_is_continuous_in_speed(robot):
    a = speed_trajectory(robot, GAIT.anchors, 0.5)
    b = speed_trajectory(robot, GAIT.anchors, 0.501)
    assert np.abs(a.joint_pos - b.joint_pos).max() < 2e-3


def test_blend_outside_the_range_uses_the_nearest_anchor(robot, played):
    tr = speed_trajectory(robot, GAIT.anchors, 0.9)
    np.testing.assert_allclose(tr.joint_pos, played["walk"].joint_pos, atol=1e-12)
    assert tr.speed == 0.9


def test_matched_speed_and_ties(robot):
    from gait_studio.engine import blend_anchors, matched_speed
    walk = GAIT.anchor("walk")
    assert abs(matched_speed(robot, walk) - walk.speed) < 0.02
    twin = dataclasses.replace(walk, name="twin", created=99)
    used = blend_anchors([*GAIT.anchors, twin])
    assert [a.name for a in used] == ["in_place", "slow", "walk"]  # the newer twin is ignored


def test_keyframe_interpolation_is_local(robot):
    """Editing the swing leg at Passing doesn't move the planted foot (Akima is local; a C2
    spline spread this edit over the whole cycle and the stance foot slid 3.7 cm)."""
    from gait_studio.g1 import JOINT_INDEX
    a = GAIT.anchor("walk")
    hk = dataclasses.replace(a, keyframes=[dataclasses.replace(k, joints=k.joints.copy())
                                           for k in a.keyframes])
    p = next(k for k in hk.keyframes if k.label == "passing")
    p.joints[JOINT_INDEX["right_hip_pitch_joint"]] = np.radians(-90)
    p.joints[JOINT_INDEX["right_knee_joint"]] = np.radians(100)
    before, after = anchor_trajectory(robot, a), anchor_trajectory(robot, hk)
    assert abs(after.diagnostics.slip.max() - before.diagnostics.slip.max()) < 1e-3
    left = slice(0, 6)  # the planted left leg barely notices (< 0.3°: Akima reaches 2 keys)
    np.testing.assert_allclose(after.joint_pos[20:100, left], before.joint_pos[20:100, left],
                               atol=5e-3)


@pytest.mark.parametrize("v", [0.0, 0.3, 1.0])
def test_generated_speeds_walk_at_their_speed(robot, v):
    from gait_studio.engine import motion_at_speed
    a = GAIT.anchor("walk")
    tr = motion_at_speed(robot, a, v, stand_still=False)
    d = tr.diagnostics
    assert abs(d.step_speed - v) < 0.01 and d.warnings() == []
    assert tr.cadence < a.cadence if v < a.speed else tr.cadence > a.cadence
    arms = slice(15, 29)  # style kept: arms, waist and pelvis are the authored ones
    np.testing.assert_allclose(tr.joint_pos[:, arms],
                               anchor_trajectory(robot, a).joint_pos[:, arms], atol=1e-6)


def test_generated_at_own_speed_is_the_motion(robot):
    from gait_studio.engine import motion_at_speed
    a = GAIT.anchor("walk")
    np.testing.assert_allclose(motion_at_speed(robot, a, a.speed).joint_pos,
                               anchor_trajectory(robot, a).joint_pos)


@pytest.mark.parametrize("v", [0.0, 0.1, 0.25])
def test_slow_speeds_fade_into_standing(robot, v):
    from gait_studio.engine import motion_at_speed
    tr = motion_at_speed(robot, GAIT.anchor("walk"), v)
    d = tr.diagnostics
    assert abs(d.step_speed - v) < 0.005 and d.warnings() == []
    if v == 0.0:
        np.testing.assert_allclose(tr.joint_pos, np.tile(robot.neutral_joints(), (len(tr.joint_pos), 1)))


def test_top_speed(robot):
    from gait_studio.engine import SLIP_WARN, motion_at_speed, top_speed
    a = GAIT.anchor("walk")
    top, why = top_speed(robot, a)
    assert a.speed < top < 2.5 * a.speed and why == "reach"
    assert motion_at_speed(robot, a, top).diagnostics.slip.max() <= SLIP_WARN
    assert motion_at_speed(robot, a, top + 0.1).diagnostics.slip.max() > SLIP_WARN
    # a joint speed limit stops it earlier: faster speeds take faster steps
    top8, why8 = top_speed(robot, a, max_joint_speed=8.0)
    assert a.speed < top8 < top and why8 == "joints"
    assert np.abs(motion_at_speed(robot, a, top8).joint_vel).max() <= 8.0
    assert np.abs(motion_at_speed(robot, a, top8 + 0.05).joint_vel).max() > 8.0
