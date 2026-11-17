import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.editor import EditError, GaitEditor
from gait_studio.g1 import JOINT_INDEX
from gait_studio.robot import quat_from_rpy


@pytest.fixture
def ed(robot, ik):
    return GaitEditor.open(robot, DEFAULT_PATH, ik)


def phases(ed, name="walk"):
    return [k.phase for k in ed.keyframes(name)]


def test_key_poses_follow_timing_phases(ed):
    for a in ed.gait.anchors:
        target = G.key_pose_phases(a.timing)
        got = {k.label: k.phase for k in a.keyframes if G.is_key_pose(k)}
        assert got == target
    assert phases(ed) == [0.0, 0.1, 0.3, 0.4]
    assert not ed.dirty and ed.notes == []


def test_add_inbetween_from_loop(ed):
    traj = ed.trajectory("walk")
    i = ed.add_keyframe("walk", 0.18)
    assert phases(ed) == [0.0, 0.1, 0.18, 0.3, 0.4]
    assert ed.keyframe("walk", i).label == G.INBETWEEN_LABEL
    np.testing.assert_allclose(ed.keyframe_qpos("walk", i), traj.qpos_at(0.18), atol=1e-9)
    assert ed.dirty and ed.can_undo


@pytest.mark.parametrize("phase", [0.5, -0.1, 0.1004])
def test_add_keyframe_refused(ed, phase):
    before = G.dumps(ed.gait)
    with pytest.raises(EditError):
        ed.add_keyframe("walk", phase)
    assert G.dumps(ed.gait) == before and not ed.can_undo


def test_key_poses_cannot_be_deleted_moved_or_renamed(ed):
    for idx in range(4):
        with pytest.raises(EditError):
            ed.delete_keyframe("walk", idx)
        with pytest.raises(EditError):
            ed.move_keyframe("walk", idx, 0.22)
        with pytest.raises(EditError):
            ed.set_label("walk", idx, "mine")
    with pytest.raises(EditError):
        ed.add_keyframe("walk", 0.2, label="passing")


def test_inbetween_move_and_delete(ed):
    i = ed.add_keyframe("walk", 0.2)
    with pytest.raises(EditError):
        ed.move_keyframe("walk", i, 0.3)  # collides with passing
    i = ed.move_keyframe("walk", i, 0.35)
    assert phases(ed) == [0.0, 0.1, 0.3, 0.35, 0.4]
    ed.delete_keyframe("walk", i)
    assert phases(ed) == [0.0, 0.1, 0.3, 0.4]


def test_timing_moves_key_poses(ed):
    ed.set_timing("walk", liftoff=0.64, heel_off=0.5)
    got = {k.label: k.phase for k in ed.keyframes("walk")}
    assert got == G.key_pose_phases(ed.anchor("walk").timing)
    assert got["down"] == 0.14
    ed.undo()
    assert phases(ed) == [0.0, 0.1, 0.3, 0.4]


def test_timing_refused_when_key_pose_would_land_on_inbetween(ed):
    ed.add_keyframe("walk", 0.14)
    before = G.dumps(ed.gait)
    with pytest.raises(EditError, match="in-between"):
        ed.set_timing("walk", liftoff=0.64)  # down -> 0.14
    assert G.dumps(ed.gait) == before


def test_open_adds_missing_key_poses(robot, ik, tmp_path):
    g = G.load(DEFAULT_PATH)
    a = g.anchor("slow")
    a.keyframes = [k for k in a.keyframes if k.label in ("contact", "passing")]
    a.keyframes[1].phase = 0.29  # off its timing phase
    p = tmp_path / "partial.yaml"
    G.save(g, p)
    ed = GaitEditor.open(robot, p, ik)
    assert [k.label for k in ed.keyframes("slow")] == list(G.KEY_POSES)
    assert [k.phase for k in ed.keyframes("slow")] == list(
        G.key_pose_phases(ed.anchor("slow").timing).values())
    assert ed.dirty and any("added key pose" in n for n in ed.notes)
    assert any("moved passing" in n for n in ed.notes)


def test_undo_redo(ed):
    original = G.dumps(ed.gait)
    ed.add_keyframe("walk", 0.2)
    ed.set_joint("walk", 0, "left_elbow_joint", 1.0)
    edited = G.dumps(ed.gait)
    assert ed.undo() and ed.undo()
    assert G.dumps(ed.gait) == original and not ed.can_undo
    assert ed.redo() and ed.redo()
    assert G.dumps(ed.gait) == edited
    ed.undo()
    ed.set_joint("walk", 0, "right_elbow_joint", 1.0)
    assert not ed.can_redo  # a new edit clears redo


def test_drag_is_one_undo_step(ed):
    original = G.dumps(ed.gait)
    pos, quat = ed.handle_poses("walk", 2)["left_hand"]
    ed.begin_drag()
    for dz in np.linspace(0, 0.05, 6):
        ed.drag_hand("walk", 2, "left", pos + [0, 0, dz])
    ed.end_drag()
    assert G.dumps(ed.gait) != original
    ed.undo()
    assert G.dumps(ed.gait) == original and not ed.can_undo


def test_set_joint_clamps_to_soft_limits(robot, ed):
    v = ed.set_joint("walk", 2, "right_knee_joint", 99.0)  # right leg swings at passing
    assert v == robot.soft_range[JOINT_INDEX["right_knee_joint"], 1]


def test_planted_leg_joint_moves_pelvis_not_foot(ed, robot):
    q0 = ed.keyframe_qpos("walk", 2)  # left foot planted at passing
    foot0 = robot.foot_pivot_world(robot.fk(q0), "left", "flat")
    v = ed.set_joint("walk", 2, "left_knee_joint", 0.9)
    assert np.isclose(v, 0.9) and not ed.last_reach.limited
    q1 = ed.keyframe_qpos("walk", 2)
    np.testing.assert_allclose(robot.foot_pivot_world(robot.fk(q1), "left", "flat"), foot0,
                               atol=5e-4)
    assert not np.allclose(q1[0:3], q0[0:3])  # the pelvis moved instead
    np.testing.assert_allclose(q1[3:7], q0[3:7], atol=1e-9)  # but didn't turn


def test_foot_editability(ed):
    # walk: duty 0.6 -> right foot leaves the ground at phase 0.1 (the "down" pose)
    assert ed.foot_editability("walk", 0, "left").editable  # touchdown
    assert not ed.foot_editability("walk", 0, "right").editable  # right in toe-off at contact
    assert not ed.foot_editability("walk", 1, "left").editable  # stance
    assert ed.foot_editability("walk", 1, "right").editable  # lifts off exactly at "down"
    assert ed.foot_editability("walk", 2, "right").editable  # swing
    with pytest.raises(EditError):
        ed.drag_foot("walk", 2, "left", np.zeros(3), np.array([1.0, 0, 0, 0]))


def _stance_on_floor(ed, name, idx, tol=1e-3):
    a, k = ed.anchor(name), ed.keyframe(name, idx)
    d = ed.robot.fk(ed.keyframe_qpos(name, idx))
    for s in ed.stance_sides(name, idx):
        c = G.contact_state(a.timing, k.phase, s)
        z = ed.robot.foot_pivot_world(d, s, c.pivot)[2]
        assert abs(z - ed.robot.foot[s].pivot_height(c.pivot)) < tol, (s, z)
        assert abs(ed.robot.sole_pitch_world(d, s) - c.sole_pitch) < 1e-2, s


def test_drag_swing_foot_changes_loop(robot, ed):
    before = ed.trajectory("walk")
    pos, quat = ed.handle_poses("walk", 2)["right_foot"]  # passing: right foot in swing
    r = ed.drag_foot("walk", 2, "right", pos + np.array([0.0, 0.0, 0.02]), quat)
    assert not r.limited and r.error < 1e-3
    np.testing.assert_allclose(ed.handle_poses("walk", 2)["right_foot"][0], pos + [0, 0, 0.02],
                               atol=1e-3)
    after = ed.trajectory("walk")
    i = int(0.3 * after.num_samples)
    assert after.foot_pos[i, 1, 2] > before.foot_pos[i, 1, 2] + 0.01


def test_drag_stops_at_reach_limit(robot, ed):
    pos, quat = ed.handle_poses("walk", 2)["right_foot"]
    r = ed.drag_foot("walk", 2, "right", pos + np.array([0.0, 0.0, 0.25]), quat)  # way too high
    assert r.limited and 0 < r.fraction < 1 and r.error <= 1e-3
    reached = ed.handle_poses("walk", 2)["right_foot"][0]
    assert 0.0 < reached[2] - pos[2] < 0.25
    assert robot.within_soft_limits(ed.keyframe("walk", 2).joints).all()


def test_swing_foot_cannot_go_below_floor(robot, ed):
    pos, quat = ed.handle_poses("walk", 2)["right_foot"]
    ed.drag_foot("walk", 2, "right", pos - np.array([0.0, 0.0, 0.5]), quat)
    d = robot.fk(ed.keyframe_qpos("walk", 2))
    for p in ("heel", "toe"):
        assert robot.foot_pivot_world(d, "right", p)[2] >= robot.foot["right"].radius - 1e-3


def test_touchdown_foot_slides_on_floor(ed):
    pos, quat = ed.handle_poses("walk", 0)["left_foot"]
    r = ed.drag_foot("walk", 0, "left", pos + np.array([0.03, 0.01, 0.2]), quat)  # z ignored
    assert not r.limited
    new = ed.handle_poses("walk", 0)["left_foot"][0]
    np.testing.assert_allclose(new[:2] - pos[:2], [0.03, 0.01], atol=1e-3)
    _stance_on_floor(ed, "walk", 0)


def test_drag_touchdown_foot_moves_landing(ed):
    pos, quat = ed.handle_poses("walk", 0)["left_foot"]
    ed.drag_foot("walk", 0, "left", pos + np.array([0.03, 0.02, 0.0]), quat)
    tr = ed.trajectory("walk")
    before = G.load(DEFAULT_PATH)
    from gait_studio.engine import anchor_trajectory
    old = anchor_trajectory(ed.robot, before.anchor("walk"), ik=ed.ik)
    i = int(0.2 * tr.num_samples)  # mid-stance, flat foot
    np.testing.assert_allclose(tr.foot_pos[i, 0, :2] - old.foot_pos[i, 0, :2], [0.03, 0.02],
                               atol=2e-3)


def test_drag_pelvis_keeps_feet_planted(ed):
    poses = ed.handle_poses("walk", 1)
    p, q = poses["pelvis"]
    r = ed.drag_pelvis("walk", 1, p + [0.0, 0.01, -0.02], quat_from_rpy(0, 0.1, 0))
    assert not r.limited
    new = ed.handle_poses("walk", 1)
    for s in ("left", "right"):  # left planted, right (just lifting) held in place
        np.testing.assert_allclose(new[f"{s}_foot"][0], poses[f"{s}_foot"][0], atol=1e-3)
    k = ed.keyframe("walk", 1)
    assert np.isclose(k.pelvis[2], p[2] - 0.02) and np.isclose(k.pelvis[4], 0.1, atol=1e-9)
    _stance_on_floor(ed, "walk", 1)


def test_pelvis_cannot_leave_reach(ed):
    p, q = ed.handle_poses("walk", 0)["pelvis"]  # contact: both feet planted
    r = ed.drag_pelvis("walk", 0, p + [0.0, 0.0, 0.3], q)  # legs can't stretch 30 cm
    assert r.limited and 0 <= r.fraction < 1
    assert ed.keyframe("walk", 0).pelvis[2] < p[2] + 0.3
    _stance_on_floor(ed, "walk", 0)


def test_pelvis_fields(ed):
    z0 = ed.keyframe("walk", 2).pelvis[2]
    r = ed.set_pelvis_field("walk", 2, "z", z0 - 0.03)
    assert not r.limited and np.isclose(ed.keyframe("walk", 2).pelvis[2], z0 - 0.03)
    ed.set_pelvis_field("walk", 2, "roll", 0.05)
    assert np.isclose(ed.keyframe("walk", 2).pelvis[3], 0.05, atol=1e-6)
    _stance_on_floor(ed, "walk", 2)


def test_plant_feet_fixes_drift(ed):
    ed.auto_plant = False
    k = ed.keyframe("walk", 1)
    for j in ("left_knee_joint", "left_ankle_pitch_joint"):
        ed.set_joint("walk", 1, j, k.joints[JOINT_INDEX[j]] + 0.08)  # left foot now floats
    with pytest.raises(AssertionError):
        _stance_on_floor(ed, "walk", 1)
    err = ed.plant_feet("walk", 1)
    assert err < 1e-3
    _stance_on_floor(ed, "walk", 1)


def test_revert_pose_and_all(ed):
    default = G.load(DEFAULT_PATH).anchor("walk")
    ed.set_joint("walk", 2, "left_elbow_joint", 1.4)
    ed.set_pelvis_field("walk", 1, "z", 0.7)
    ed.revert_pose("walk", 2)
    np.testing.assert_allclose(ed.keyframe("walk", 2).joints, default.keyframes[2].joints,
                               atol=1e-4)  # re-planting absorbs the file's 6-decimal rounding
    assert not np.isclose(ed.keyframe("walk", 1).pelvis[2], default.keyframes[1].pelvis[2])
    ed.revert_all_poses("walk")
    for k, dk in zip(ed.keyframes("walk"), default.keyframes):
        np.testing.assert_allclose(k.joints, dk.joints, atol=1e-4)
        np.testing.assert_allclose(k.pelvis, dk.pelvis, atol=1e-6)
    ed.undo()
    assert np.isclose(ed.keyframe("walk", 1).pelvis[2], 0.7, atol=1e-3)


def test_revert_inbetween_uses_default_loop(ed):
    i = ed.add_keyframe("walk", 0.2)
    ed.set_joint("walk", i, "left_elbow_joint", 1.4)
    ed.revert_pose("walk", i)
    ref = ed._ref_traj[("ref", "walk")]
    _, joints = ed.robot.pose_from_qpos(ref.qpos_at(0.2))
    np.testing.assert_allclose(ed.keyframe("walk", i).joints, joints, atol=1e-3)


def test_revert_timing(ed):
    ed.set_timing("walk", liftoff=0.66, heel_off=0.5)
    ed.set_motion("walk", cadence=1.1)
    ed.revert_timing("walk")
    a, d = ed.anchor("walk"), G.load(DEFAULT_PATH).anchor("walk")
    assert a.timing == d.timing and a.cadence == d.cadence
    assert [k.phase for k in a.keyframes] == [0.0, 0.1, 0.3, 0.4]


def test_timing_edits_validated(ed):
    ed.set_timing("walk", liftoff=0.65, heel_off=0.5)
    assert ed.anchor("walk").timing.liftoff == 0.65
    before = G.dumps(ed.gait)
    with pytest.raises(EditError):
        ed.set_timing("walk", heel_off=0.7)  # past liftoff
    with pytest.raises(EditError):
        ed.set_motion("slow", speed=0.9)  # anchors must stay sorted by speed
    assert G.dumps(ed.gait) == before


def test_flat_foot_toggle(ed):
    ed.set_flat_foot("walk", True)
    assert ed.anchor("walk").timing.flat_foot
    tr = ed.trajectory("walk")
    assert tr.diagnostics.warnings() == []
    ed.set_flat_foot("walk", False)
    assert not ed.anchor("walk").timing.flat_foot


def test_trajectory_cache_tracks_versions(ed):
    t1 = ed.trajectory("walk")
    assert ed.trajectory("walk") is t1
    ed.set_joint("walk", 2, "left_elbow_joint", 0.9)
    assert ed.latest_trajectory("walk") == (t1, False)
    assert ed.trajectory("walk") is not t1
    assert ed.latest_trajectory("walk")[1]


def test_save_load(tmp_path, ed):
    ed.set_joint("walk", 2, "left_elbow_joint", 0.9)
    p = ed.save(tmp_path / "mine.yaml")
    assert not ed.dirty
    ed2 = GaitEditor.open(ed.robot, p, ed.ik)
    assert G.dumps(ed2.gait) == G.dumps(ed.gait)
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 1\n")
    with pytest.raises(G.GaitValidationError):
        ed.load(bad)
    assert ed.path == p  # unchanged


# -- new stride, follow-the-previous-pose, paste, joint rotation ------------------------------


def _feet_on_floor(ed, name, idx):
    a, k = ed.anchor(name), ed.keyframe(name, idx)
    d = ed.robot.fk(ed.keyframe_qpos(name, idx))
    for s in ed.stance_sides(name, idx):
        c = G.contact_state(a.timing, k.phase, s)
        z = ed.robot.foot_pivot_world(d, s, c.pivot)[2]
        assert abs(z - ed.robot.foot[s].pivot_height(c.pivot)) < 5e-4, (idx, s, z)


def test_new_stride_starts_standing_and_follows(ed, robot):
    ed.add_keyframe("walk", 0.2)
    ed.new_stride("walk")
    kfs = ed.keyframes("walk")
    assert [k.label for k in kfs] == list(G.KEY_POSES)  # in-betweens dropped
    assert [k.follows for k in kfs] == [False, True, True, True]
    np.testing.assert_allclose(kfs[0].pelvis, robot.neutral_pelvis())
    for i in range(4):
        _feet_on_floor(ed, "walk", i)
    G.validate(ed.gait)


def test_first_edit_keeps_previous_pose_then_detaches(ed):
    ed.new_stride("walk")
    ed.set_pelvis_field("walk", 1, "z", 0.70)  # Down: its first edit
    kfs = ed.keyframes("walk")
    assert [k.follows for k in kfs] == [False, False, True, True]
    for i in (2, 3):  # later poses start where Down ended
        assert np.isclose(kfs[i].pelvis[2], 0.70, atol=1e-3)
        _feet_on_floor(ed, "walk", i)
    ed.set_pelvis_field("walk", 0, "z", 0.74)  # Contact doesn't reach the detached Down
    assert np.isclose(ed.keyframe("walk", 1).pelvis[2], 0.70, atol=1e-3)
    ed.undo()
    ed.undo()
    assert [k.follows for k in ed.keyframes("walk")] == [False, True, True, True]


def test_follows_is_not_saved(ed, tmp_path):
    ed.new_stride("walk")
    ed.save(tmp_path / "g.yaml")
    assert "follows" not in (tmp_path / "g.yaml").read_text()
    g = G.load(tmp_path / "g.yaml")
    assert not any(k.follows for k in g.anchor("walk").keyframes)


def test_paste_whole_pose_and_part(ed, robot):
    src = ed.keyframe("walk", 2).copy()  # passing
    ed.paste_pose("walk", 3, src.pelvis, src.joints)
    up = ed.keyframe("walk", 3)
    sw = [JOINT_INDEX[n] for n in ("right_knee_joint", "left_elbow_joint")]
    np.testing.assert_allclose(up.joints[sw], src.joints[sw], atol=1e-6)
    _feet_on_floor(ed, "walk", 3)
    ed.undo()
    before = ed.keyframe("walk", 3).copy()
    arms = np.zeros(29, bool)
    arms[JOINT_INDEX["left_elbow_joint"]] = True
    ed.paste_pose("walk", 3, src.pelvis, src.joints, np.zeros(6, bool), arms)
    k = ed.keyframe("walk", 3)
    assert np.isclose(k.joints[arms][0], src.joints[arms][0])
    np.testing.assert_allclose(k.joints[~arms], before.joints[~arms], atol=1e-9)
    np.testing.assert_allclose(k.pelvis, before.pelvis, atol=1e-9)


def test_paste_too_high_pelvis_stops_at_reach(ed):
    k = ed.keyframe("walk", 0).copy()
    k.pelvis[2] = 1.0
    r = ed.paste_pose("walk", 2, k.pelvis, k.joints, np.eye(6, dtype=bool)[2],
                      np.zeros(29, bool))
    assert r.limited and ed.keyframe("walk", 2).pelvis[2] < 0.9
    _feet_on_floor(ed, "walk", 2)


def _turned(ed, idx, group, rpy):
    import mujoco
    q0 = ed.group_pose(ed.keyframe_qpos("walk", idx), group)[1]
    out = np.empty(4)
    mujoco.mju_mulQuat(out, q0, quat_from_rpy(*rpy))  # about the body's own axes
    return out


def test_rotate_hip_and_knee_of_swing_leg(ed):
    knee = JOINT_INDEX["right_knee_joint"]
    k0 = ed.keyframe("walk", 2).joints[knee]
    r = ed.rotate_joints("walk", 2, "right_knee", _turned(ed, 2, "right_knee", (0, 0.2, 0)))
    assert not r.limited
    assert np.isclose(ed.keyframe("walk", 2).joints[knee], k0 + 0.2, atol=1e-4)
    hp = JOINT_INDEX["right_hip_pitch_joint"]
    h0 = ed.keyframe("walk", 2).joints[hp]
    ed.rotate_joints("walk", 2, "right_hip", _turned(ed, 2, "right_hip", (0, -0.15, 0)))
    assert ed.keyframe("walk", 2).joints[hp] < h0 - 0.1


def test_rotate_stops_at_joint_limit(ed, robot):
    r = ed.rotate_joints("walk", 1, "left_elbow", _turned(ed, 1, "left_elbow", (0, 3.0, 0)))
    assert r.limited
    e = ed.keyframe("walk", 1).joints[JOINT_INDEX["left_elbow_joint"]]
    assert e <= robot.soft_range[JOINT_INDEX["left_elbow_joint"], 1] + 1e-9


def test_rotate_planted_hip_keeps_foot(ed, robot):
    q0 = ed.keyframe_qpos("walk", 2)
    foot0 = robot.foot_pivot_world(robot.fk(q0), "left", "flat")
    r = ed.rotate_joints("walk", 2, "left_hip", _turned(ed, 2, "left_hip", (0, -0.1, 0)),
                         start=q0)
    assert not r.limited
    q1 = ed.keyframe_qpos("walk", 2)
    np.testing.assert_allclose(robot.foot_pivot_world(robot.fk(q1), "left", "flat"), foot0,
                               atol=5e-4)
    hp = JOINT_INDEX["left_hip_pitch_joint"]
    assert ed.keyframe("walk", 2).joints[hp] < robot.pose_from_qpos(q0)[1][hp] - 0.05


def test_rotate_waist(ed):
    wy = JOINT_INDEX["waist_yaw_joint"]
    y0 = ed.keyframe("walk", 0).joints[wy]
    ed.rotate_joints("walk", 0, "waist", _turned(ed, 0, "waist", (0, 0, 0.2)))
    assert np.isclose(ed.keyframe("walk", 0).joints[wy], y0 + 0.2, atol=2e-3)
