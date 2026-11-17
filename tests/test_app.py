import socket

import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.g1 import JOINT_INDEX


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_full_cycle_mirrors(robot):
    g = G.load(DEFAULT_PATH)
    a = g.anchor("walk")
    cyc = G.full_cycle(a, robot.mirror_pose)
    n = len(a.keyframes)
    assert len(cyc) == 2 * n
    assert [k.phase for k in cyc] == sorted(k.phase for k in cyc)
    for k in cyc[n:]:
        assert k.mirrored and 0.5 <= k.phase < 1.0
        c = G.contact_state(a.timing, k.phase, "right")
        if c.in_contact:
            d = robot.fk(robot.qpos_from_pose(k.pelvis, k.joints))
            z = robot.foot_pivot_world(d, "right", c.pivot)[2]
            assert np.isclose(z, robot.foot["right"].pivot_height(c.pivot), atol=1e-4)


@pytest.fixture
def app(robot):
    from gait_studio.app import App

    a = App(DEFAULT_PATH, port=_free_port(), robot=robot, host="127.0.0.1", start_thread=False)
    yield a
    a.stop()


def _press(app, button_group, label):
    """Simulate exactly one click on a button-group button (as a browser click would)."""
    assert label in button_group.options, (label, button_group.options)
    button_group._impl.value = label  # set without firing callbacks, then fire them once
    for cb in button_group._impl.update_cb:
        cb(None)


# -- phase bar ------------------------------------------------------------------------------


# -- phase bar ------------------------------------------------------------------------------


def test_bar_lists_key_poses(app):
    app.set_anchor("walk")
    assert app.pose_buttons() == ["Contact", "Down", "Passing", "Up"]
    assert tuple(app.gui_poses.options) == ("Contact", "Down", "Passing", "Up")
    html = app.gui_timeline.content
    for title in ("Contact", "Down", "Passing", "Up", "Left step", "Right step"):
        assert title in html


def test_select_pose_from_bar(app):
    app.set_anchor("walk")
    _press(app, app.gui_poses, "Passing")
    assert app.view == "keyframe" and app.current.label == "passing" and not app.current.mirrored
    assert app.phase == 0.3
    np.testing.assert_allclose(app.data.qpos, app.qpos_of(app.current))
    assert "Passing" in app.gui_pose.content and "R foot in the air" in app.gui_pose.content


def test_transport_steps_through_full_cycle(app):
    app.set_anchor("slow")
    app.show(0)
    for _ in range(len(app.cycle)):
        _press(app, app.gui_transport, "Next ▶")
    assert app.index == 0
    _press(app, app.gui_transport, "◀ Prev")
    assert app.current.mirrored and app.current.label == "up"
    assert "read-only" in app.gui_pose.content








def test_playback_integrates_phase(app):
    app.set_anchor("slow")
    app.show(0)
    app.set_playing(True)
    for _ in range(30):
        app.tick(1 / 60)
    assert np.isclose(app.phase, app.anchor.cadence * 0.5, atol=1e-9)


def test_side_panel_is_minimal(app):
    """Only anchor / new stride / warnings, the pose, the selection's sliders, and a file
    folder: no timing, view or handle-mode settings, no ghosts."""
    for gone in ("gui_liftoff", "gui_mode", "gui_ghosts", "gui_handle_mode", "gui_pick",
                 "gui_joint", "gui_paste_what", "gui_plant", "ghosts"):
        assert not hasattr(app, gone), gone


# -- in-betweens ------------------------------------------------------------------------------


def test_add_inbetween_after_selected_pose(app):
    app.set_anchor("walk")
    _press(app, app.gui_poses, "Down")
    _press(app, app.gui_transport, "+ In-between")
    assert [k.phase for k in app.anchor.keyframes] == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert app.current.phase == 0.2 and app.current.label == G.INBETWEEN_LABEL
    assert app.pose_buttons() == ["Contact", "Down", "· 0.200", "Passing", "Up"]
    assert app.gui_ib_phase.visible
    app.gui_ib_phase.value = 0.25  # move it
    assert [k.phase for k in app.anchor.keyframes] == [0.0, 0.1, 0.25, 0.3, 0.4]
    _press(app, app.gui_transport, "✕ Delete")
    assert [k.phase for k in app.anchor.keyframes] == [0.0, 0.1, 0.3, 0.4]
    assert not app.gui_ib_phase.visible


def test_add_inbetween_at_scrubbed_playhead(app):
    app.set_anchor("walk")
    app.seek(0.68)  # right step -> mirrored into the left step at 0.18
    app.add_inbetween()
    assert any(abs(k.phase - 0.18) < 1e-9 for k in app.anchor.keyframes)
    assert "mirrored into the left step" in app.gui_msg.content


def test_key_poses_cannot_be_deleted(app):
    app.set_anchor("walk")
    _press(app, app.gui_poses, "Passing")
    _press(app, app.gui_transport, "✕ Delete")
    assert "key pose" in app.gui_msg.content and len(app.anchor.keyframes) == 4


# -- pose editing -----------------------------------------------------------------------------


def _gesture(app, key, deltas):
    """Simulate a gizmo drag: start, a few updates, end."""
    h = app.handles[key]
    start = np.array(h.position)
    app.handle_gizmo(key, "start")
    for d in deltas:
        h.position = start + d
        app.handle_gizmo(key, "update")
    app.handle_gizmo(key, "end")


def _ray_at(app, body, direction):
    """A click ray that hits `body` first, coming from `direction` (unit, from the body)."""
    p = app.data.xpos[app.robot.model.body(body).id]
    d = np.asarray(direction, float)
    return p + 2.0 * d, -d










def test_selection_sliders_edit_joints(app):
    app.set_anchor("slow")
    app.show(1)
    app.select("left_elbow")
    for deg in (40.0, 45.0, 50.0):  # one slider drag = one undo step
        app.gui_vals[0].value = deg
    k = app.anchor.keyframes[1]
    assert np.isclose(np.degrees(k.joints[JOINT_INDEX["left_elbow_joint"]]), 50.0)
    app.undo()
    assert not app.editor.can_undo


def test_planted_thigh_is_editable(app, robot):
    """A planted leg's hip moves the body over the foot (the foot stays put)."""
    app.set_anchor("walk")
    app.show(2)  # left foot planted
    app.select("left_hip")
    assert not app.gui_vals[0].disabled
    a = app.anchor
    foot0 = robot.foot_pivot_world(robot.fk(app.editor.keyframe_qpos("walk", 2)), "left", "flat")
    x0 = a.keyframes[2].pelvis[0]
    hp = JOINT_INDEX["left_hip_pitch_joint"]
    app.gui_vals[0].value = round(np.degrees(a.keyframes[2].joints[hp]) - 8.0, 1)
    assert np.isclose(np.degrees(a.keyframes[2].joints[hp]),
                      app.gui_vals[0].value, atol=0.05)
    foot1 = robot.foot_pivot_world(robot.fk(app.editor.keyframe_qpos("walk", 2)), "left", "flat")
    np.testing.assert_allclose(foot1, foot0, atol=5e-4)
    assert a.keyframes[2].pelvis[0] < x0 - 0.01  # body leans back over the planted foot




def test_mirrored_pose_is_read_only(app):
    app.set_anchor("slow")
    app.select("pelvis")
    app.show(5)
    before = G.dumps(app.gait)
    app.set_value(0, 70.0)
    app.delete_inbetween()
    assert G.dumps(app.gait) == before
    assert "read-only" in app.gui_msg.content
    assert all(s.disabled for s in app.gui_vals if s.visible)






def test_revert_button(app):
    app.set_anchor("walk")
    _press(app, app.gui_poses, "Passing")
    default = G.load(DEFAULT_PATH).anchor("walk").keyframes[2]
    app.select("left_elbow")
    app.gui_vals[0].value = 80.0
    assert not np.allclose(app.anchor.keyframes[2].joints, default.joints, atol=1e-3)
    _press(app, app.gui_ops, "↺ Revert")
    np.testing.assert_allclose(app.anchor.keyframes[2].joints, default.joints, atol=1e-4)
    assert "reverted" in app.gui_msg.content


# -- new stride, copy / paste -----------------------------------------------------------------


def test_new_stride_button_and_follow_marker(app):
    app.set_anchor("walk")
    app.show(2)
    for cb in app.gui_new._impl.update_cb:
        cb(None)
    assert app.index == 0 and [k.follows for k in app.anchor.keyframes] == [False, True, True,
                                                                            True]
    assert "dashed" in app.gui_timeline.content
    app.show(1)
    assert "Copy of Contact" in app.gui_pose.content
    _press(app, app.gui_ops, "↶ Undo")
    assert not any(k.follows for k in app.anchor.keyframes)




def test_paste_needs_a_copy(app):
    app.show(1)
    _press(app, app.gui_ops, "⎘ Paste")
    assert "Nothing copied" in app.gui_msg.content


# -- files / css --------------------------------------------------------------------------------


def test_save_and_load(app, tmp_path):
    app.set_anchor("walk")
    app.show(1)
    app.select("left_elbow")
    app.gui_vals[0].value = 55.0
    out = tmp_path / "mine.yaml"
    app.save(str(out))
    assert out.exists() and "Saved" in app.gui_msg.content and not app.editor.dirty
    app.load(str(DEFAULT_PATH))
    assert G.dumps(app.gait) == DEFAULT_PATH.read_text()
    app.load(str(tmp_path / "missing.yaml"))
    assert "Load failed" in app.gui_msg.content


def test_css_bar_full_width_and_keyboard_shortcuts():
    import base64
    import re

    from gait_studio.app import _ui_css

    css = _ui_css(1.3)
    assert ":has(.gs-main)" in css and ":has(.gs-bar)" in css and "top right" in css
    assert "left:0!important;right:0!important" in css  # bar spans the whole width
    assert "zoom" not in css  # zoom shifts viser's absolutely positioned panels off-screen
    js = base64.b64decode(re.search(r"atob\('([^']+)'\)", css).group(1)).decode()
    for word in ("Copy", "Paste", "Undo", "Redo"):
        assert word in js


# -- highlight, limits, timing stage -------------------------------------------------------------


def test_clicked_part_is_highlighted(app):
    app.set_anchor("walk")
    app.show(2)
    app.click_ray(*_ray_at(app, "right_knee_link", (0, -1, 0)))
    knee = app.robot.model.body("right_knee_link").id
    shown = {b for b, h in app.highlight._handles if h.visible}
    assert shown == {knee}
    app.select("right_hip")
    shown = {app.robot.model.body(b).name for b, h in app.highlight._handles if h.visible}
    assert shown == {"right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link"}
    app.seek(0.3)  # playing / scrubbing: no highlight
    assert not any(h.visible for _, h in app.highlight._handles)


def test_joint_at_limit_is_shaded_red(app):
    app.set_anchor("slow")
    app.show(1)
    assert not any(h.visible for _, h in app.limit_skin._handles)
    app.select("left_elbow")
    app.gui_vals[0].value = app.gui_vals[0].max  # push the elbow to its limit
    elbow = app.robot.model.body("left_elbow_link").id
    assert {b for b, h in app.limit_skin._handles if h.visible} == {elbow}
    assert "at its limit" in app.gui_sel.content and "left elbow" in app.gui_sel.content


def test_timing_stage_controls(app):
    app.set_anchor("walk")
    app.show(1)
    assert app.gui_steps.value == round(0.95 * 120)
    app.gui_steps.value = 120
    assert np.isclose(app.anchor.cadence, 1.0) and app.playing  # previews the walk
    app.gui_ground.value = 64.0
    t = app.anchor.timing
    assert t.liftoff == 0.64 and np.isclose(t.liftoff - t.heel_off, 0.18)
    assert [k.phase for k in app.anchor.keyframes][1] == 0.14  # Down follows the timing
    app.gui_roll.value = 0
    assert app.anchor.timing.flat_foot
    app.gui_roll.value = 50
    assert np.isclose(app.anchor.timing.toe_off_angle, 0.175)
    assert "Step length" in app.gui_timing_info.content
    for cb in app.gui_timing_reset._impl.update_cb:
        cb(None)
    assert app.anchor.timing == G.load(DEFAULT_PATH).anchor("walk").timing
    _press(app, app.gui_timing_play, "⏸ Pause")
    assert not app.playing and app.view == "keyframe"



# -- controls of the active part only: rings on joints, pelvis gizmo ---------------------------


def _visible_rings(app):
    return {j for j, h in app.rings.items() if h.visible}


def test_play_then_pause_snaps_to_nearest_pose_with_controls(app):
    """Regression: edit controls used to stay hidden after Play."""
    app.set_anchor("walk")
    _press(app, app.gui_poses, "Down")
    app.select("pelvis")
    assert app.pelvis_gizmo.visible
    _press(app, app.gui_transport, "▶ Play")
    for _ in range(12):
        app.tick(1 / 60)  # 0.1 + 0.95 * 0.2 = 0.29 -> nearest pose: passing (0.3)
    assert not app.pelvis_gizmo.visible  # hidden while playing
    _press(app, app.gui_transport, "⏸ Pause")
    assert not app.playing and app.current.label == "passing" and app.pelvis_gizmo.visible


def test_pause_in_right_step_snaps_to_editable_left_pose(app):
    app.set_anchor("walk")
    app.seek(0.79)
    app.set_playing(True)
    app.pause()  # 0.79 is the right step's passing (0.8) -> edit the left passing it mirrors
    assert app.current.label == "passing" and not app.current.mirrored


def test_scrub_shows_loop_without_controls(app):
    app.set_anchor("walk")
    app.show(1)
    app.select("right_hip")
    app.gui_phase.value = 0.33
    assert app.view == "trajectory"
    np.testing.assert_allclose(app.data.qpos, app.traj.qpos_at(0.33), atol=1e-12)
    assert not _visible_rings(app) and not app.pelvis_gizmo.visible


def test_only_the_active_parts_controls_show(app):
    app.set_anchor("walk")
    app.show(2)
    assert app.selected is None and not _visible_rings(app) and not app.pelvis_gizmo.visible
    assert not any(s.visible for s in app.gui_vals)
    app.select("right_hip")
    assert _visible_rings(app) == {"right_hip_pitch_joint", "right_hip_roll_joint",
                                   "right_hip_yaw_joint"}
    assert not app.pelvis_gizmo.visible
    m = app.robot.model
    for j in _visible_rings(app):  # locked onto the joint, lying across its axis
        jid = m.joint(j).id
        np.testing.assert_allclose(app.rings[j].position, app.data.xanchor[jid], atol=1e-9)
        rot = np.zeros(9)
        import mujoco
        mujoco.mju_quat2Mat(rot, np.asarray(app.rings[j].wxyz, float))
        np.testing.assert_allclose(rot.reshape(3, 3)[:, 2], app.data.xaxis[jid], atol=1e-6)
    app.select("pelvis")
    assert app.pelvis_gizmo.visible and not _visible_rings(app)
    app.show(5)  # mirrored: read-only
    assert not app.pelvis_gizmo.visible and not _visible_rings(app)


def _ring_gesture(app, joint, angles, eye=1.0):
    """Drag a ring as the browser would: camera on the joint axis, pointer swept on the ring."""
    jid = app.robot.model.joint(joint).id
    c, n = app.data.xanchor[jid].copy(), app.data.xaxis[jid].copy()
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(n, u)
    cam = c + eye * n
    pts = [c + 0.1 * (np.cos(a) * u + np.sin(a) * w) for a in angles]
    app.ring_drag(joint, "start", cam, pts[0])
    for p in pts[1:]:
        app.ring_drag(joint, "update", cam, p)
    app.ring_drag(joint, "end", cam, pts[-1])


def test_ring_drag_turns_one_joint(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    knee = JOINT_INDEX["right_knee_joint"]
    before = app.anchor.keyframes[2].joints.copy()
    _ring_gesture(app, "right_knee_joint", [0.3, 0.4, 0.5])  # sweep +0.2 rad about the axis
    after = app.anchor.keyframes[2].joints
    assert np.isclose(after[knee], before[knee] + 0.2, atol=1e-6)
    others = np.arange(len(after)) != knee
    np.testing.assert_allclose(after[others], before[others], atol=1e-9)  # joint by joint
    _press(app, app.gui_ops, "↶ Undo")  # one drag = one undo step
    np.testing.assert_allclose(app.anchor.keyframes[2].joints, before)


def test_ring_drag_past_a_full_turn_unwraps_and_stops_at_limit(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    knee = JOINT_INDEX["right_knee_joint"]
    _ring_gesture(app, "right_knee_joint", np.linspace(0.0, 4.0, 30))
    assert np.isclose(app.anchor.keyframes[2].joints[knee], app.robot.soft_range[knee, 1])


def test_pelvis_gizmo_drag_is_one_undo_step(app):
    app.set_anchor("walk")
    app.show(0)
    app.select("pelvis")
    before = G.dumps(app.gait)
    h = app.pelvis_gizmo
    start = np.array(h.position)
    app.handle_gizmo("pelvis", "start")
    for dz in (-0.01, -0.02):
        h.position = start + [0, 0, dz]
        app.handle_gizmo("pelvis", "update")
    app.handle_gizmo("pelvis", "end")
    assert np.isclose(app.anchor.keyframes[0].pelvis[2], start[2] - 0.02, atol=1e-6)
    _press(app, app.gui_ops, "↶ Undo")
    assert G.dumps(app.gait) == before


def test_unreachable_pelvis_drag_snaps_back(app):
    app.set_anchor("walk")
    app.show(0)
    app.select("pelvis")
    h = app.pelvis_gizmo
    start = np.array(h.position)
    app.handle_gizmo("pelvis", "start")
    h.position = start + [0, 0, 0.3]  # legs can't reach the floor from there
    app.handle_gizmo("pelvis", "update")
    app.handle_gizmo("pelvis", "end")
    z = app.anchor.keyframes[0].pelvis[2]
    assert start[2] < z < start[2] + 0.3
    assert np.isclose(np.array(h.position)[2], z, atol=1e-6)
    assert "Limit reached" in app.gui_msg.content


def test_pelvis_height_slider_stops_at_leg_reach(app):
    app.set_anchor("walk")
    app.show(0)
    app.select("pelvis")
    app.gui_vals[0].value = 85.0
    assert app.anchor.keyframes[0].pelvis[2] < 0.85
    assert "Limit reached" in app.gui_msg.content


# -- selecting parts ----------------------------------------------------------------------------


def test_click_shift_click_and_empty_click(app):
    app.set_anchor("walk")
    app.show(2)
    assert app.click_ray(*_ray_at(app, "right_knee_link", (0, -1, 0))) == "right_knee"
    assert app.selection == {"right_knee"} and app.gui_vals[0].label == "knee (°)"
    assert app.click_ray(*_ray_at(app, "left_hip_roll_link", (0, 1, 0)), add=True) == "left_hip"
    assert app.selection == {"right_knee", "left_hip"} and app.selected == "left_hip"
    assert [s.label for s in app.gui_vals if s.visible] == ["pitch (°)", "roll (°)", "yaw (°)"]
    app.click_ray(*_ray_at(app, "left_hip_roll_link", (0, 1, 0)), add=True)  # toggles off
    assert app.selection == {"right_knee"} and app.selected == "right_knee"
    assert app.click_ray(np.array([5.0, 5.0, 3.0]), np.array([0.0, 0.0, 1.0])) is None
    assert app.selection == set() and app.selected is None


def _front_camera(app):
    """A camera 3 m in front of the robot looking back at it (OpenCV axes: x right, y down)."""
    import mujoco
    x, y, z = [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]  # cam axes in world
    rot = np.array([x, y, z]).T  # camera-to-world, as viser's camera.wxyz
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, rot.flatten())
    return np.array([3.0, 0.0, 0.6]), q


def test_box_select(app):
    app.set_anchor("walk")
    app.show(0)
    pos, q = _front_camera(app)
    fov, aspect = np.radians(50), 1.5
    got = app.box_select(pos, q, fov, aspect, (0.0, 0.0), (1.0, 1.0))
    assert got == set(app._group_bodies)  # everything in view
    app.select(None)
    # The robot's right side is on the left of the image from the front: box the left half
    # below the pelvis -> right leg parts only.
    got = app.box_select(pos, q, fov, aspect, (0.0, 0.55), (0.5, 1.0))
    assert got and all(g.startswith("right_") for g in got)
    assert {"right_knee", "right_ankle"} <= got


def test_copy_paste_whole_pose_when_nothing_selected(app):
    app.set_anchor("walk")
    app.show(2)
    _press(app, app.gui_ops, "⧉ Copy")
    assert "Copied pose of Passing (left step)" in app.gui_msg.content
    app.show(3)
    _press(app, app.gui_ops, "⎘ Paste")
    src, up = app.anchor.keyframes[2], app.anchor.keyframes[3]
    sw = [JOINT_INDEX[n] for n in ("right_knee_joint", "left_elbow_joint", "waist_yaw_joint")]
    np.testing.assert_allclose(up.joints[sw], src.joints[sw], atol=1e-6)
    assert "into Up" in app.gui_msg.content


def test_copy_only_the_selected_parts(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    app.select("left_elbow", add=True)
    _press(app, app.gui_ops, "⧉ Copy")
    assert "left elbow, right knee" in app.gui_msg.content
    src = app.anchor.keyframes[2].joints.copy()
    app.show(3)
    before = app.anchor.keyframes[3].joints.copy()
    _press(app, app.gui_ops, "⎘ Paste")
    after = app.anchor.keyframes[3].joints
    picked = [JOINT_INDEX["right_knee_joint"], JOINT_INDEX["left_elbow_joint"]]
    np.testing.assert_allclose(after[picked], src[picked], atol=1e-9)
    rest = np.ones(len(after), bool)
    rest[picked] = False
    np.testing.assert_allclose(after[rest], before[rest], atol=1e-6)
