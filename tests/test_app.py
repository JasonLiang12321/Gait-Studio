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
    assert app.gui_ib_phase.visible  # key poses can be moved too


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
    _press(app, app.gui_start, "✚ Standing")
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
    assert "step length" in app.gui_timing_info.content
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
    center = app.ring_center("right_hip")
    for j in _visible_rings(app):  # one shared centre, each ring across its own joint axis
        jid = m.joint(j).id
        np.testing.assert_allclose(app.rings[j].position, center, atol=1e-9)
        a, p = app.data.xaxis[jid], app.data.xanchor[jid]  # ...which its axis passes near
        assert np.linalg.norm((center - p) - ((center - p) @ a) * a) < 0.025
        rot = np.zeros(9)
        import mujoco
        mujoco.mju_quat2Mat(rot, np.asarray(app.rings[j].wxyz, float))
        np.testing.assert_allclose(rot.reshape(3, 3)[:, 2], app.data.xaxis[jid], atol=1e-6)
    app.select("pelvis")
    assert app.pelvis_gizmo.visible and not _visible_rings(app)
    app.show(5)  # mirrored: read-only
    assert not app.pelvis_gizmo.visible and not _visible_rings(app)


def _camera(target, view, dist=1.5, aspect=1.6, fov=0.9):
    """A ViewCam `dist` from `target`, looking along `view` (OpenCV: +z forward, +y down)."""
    import mujoco
    from gait_studio.app import ViewCam
    z = np.asarray(view, float) / np.linalg.norm(view)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    y = -(up - (up @ z) * z)
    y /= np.linalg.norm(y)
    rot = np.stack([np.cross(y, z), y, z], axis=1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, rot.ravel())
    return ViewCam.make(np.asarray(target) - dist * z, q, fov, aspect)


def _ring_gesture(app, joint, angles, view=None, dist=1.5, end="up", grab=0.7):
    """Drag a ring as the page does: pointer down on the ring (at ring angle `grab`), then
    moves to where the ring points at grab + each of `angles` appear on screen -- i.e. the
    pointer circles the ring like a dial. `view`: camera look direction (default: looking
    down the joint axis at the ring's face)."""
    c, n, *_ = app.ring_frame(joint)
    cam = _camera(c, -n if view is None else view, dist)
    uv = lambda a: cam.project(app.ring_points(joint, [grab + a]))[0][0]  # noqa: E731
    pts = [uv(a) for a in angles]  # the ring as it was when grabbed
    app.ring_pointer("down", joint, uv(0.0), cam)
    for p in pts:
        app.ring_pointer("move", joint, p, cam)
    if end:
        app.ring_pointer(end, joint, pts[-1], cam)
    return cam


def test_ring_drag_turns_one_joint(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    knee = JOINT_INDEX["right_knee_joint"]
    before = app.anchor.keyframes[2].joints.copy()
    _ring_gesture(app, "right_knee_joint", [0.1, 0.15, 0.2])  # turn +0.2 rad about the axis
    after = app.anchor.keyframes[2].joints
    assert np.isclose(after[knee], before[knee] + 0.2, atol=1e-6)
    others = np.arange(len(after)) != knee
    np.testing.assert_allclose(after[others], before[others], atol=1e-9)  # joint by joint
    _press(app, app.gui_ops, "↶ Undo")  # one drag = one undo step
    np.testing.assert_allclose(app.anchor.keyframes[2].joints, before)


def test_ring_centre_stays_put_while_its_joints_turn(app):
    app.set_anchor("walk")
    app.show(2)  # Passing: right leg in the air
    app.select("right_hip")
    c0 = app.ring_center("right_hip").copy()
    _ring_gesture(app, "right_hip_pitch_joint", [0.2, 0.4])
    _ring_gesture(app, "right_hip_roll_joint", [-0.2])
    np.testing.assert_allclose(app.ring_center("right_hip"), c0, atol=1e-9)
    np.testing.assert_allclose(app.rings["right_hip_yaw_joint"].position, c0, atol=1e-9)


def test_ring_drag_stops_at_limit(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    knee = JOINT_INDEX["right_knee_joint"]
    _ring_gesture(app, "right_knee_joint", np.linspace(0.0, 6.0, 30))
    assert np.isclose(app.anchor.keyframes[2].joints[knee], app.robot.soft_range[knee, 1])


@pytest.mark.parametrize("view", [(0.0, -1.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.6, -0.5),
                                  (-0.7, -0.5, -0.3), (0.3, 1.0, 0.8)])
def test_ring_dial_follows_the_pointer_from_any_view(app, view):
    """Circling the pointer to where the ring point at +0.5 rad appears turns the joint by
    exactly +0.5 rad, from the front, from behind and from slanted views: what you see the
    ring do is what the joint does."""
    app.set_anchor("walk")
    app.show(2)
    app.select("right_hip")
    j = JOINT_INDEX["right_hip_pitch_joint"]
    before = app.anchor.keyframes[2].joints[j]
    _ring_gesture(app, "right_hip_pitch_joint", [0.1, 0.25, 0.4, 0.5], view=view)
    assert np.isclose(app.anchor.keyframes[2].joints[j], before + 0.5, atol=2e-3)


def test_ring_dial_unwraps_and_stops_at_limit(app):
    """Circling more than once keeps turning; the joint stops at its limit and the dial's
    marker stops there too."""
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    knee = JOINT_INDEX["right_knee_joint"]
    _ring_gesture(app, "right_knee_joint", np.linspace(0.0, 7.0, 60), end=None)
    hi = app.robot.soft_range[knee, 1]
    assert np.isclose(app.anchor.keyframes[2].joints[knee], hi)
    assert app.dial.visible and app.dial_dot.visible and app.dial_label.text.startswith("+")
    assert "limit reached" in app.gui_msg.content
    app.ring_pointer("up", "right_knee_joint", np.zeros(2), app._ring["cam"])
    assert not app.dial.visible and app._ring is None


def test_ring_edge_on_is_pulled_across(app):
    """Seen edge-on a ring is a line with no "around": pulling across it turns the joint, in
    the direction the grabbed edge rolls, one on-screen ring radius per radian."""
    app.set_anchor("walk")
    app.show(2)
    app.select("right_hip")
    joint = "right_hip_pitch_joint"
    j = JOINT_INDEX[joint]
    c, n, *_ = app.ring_frame(joint)
    view = np.cross(n, [0.0, 0.0, 1.0])  # perpendicular to the axis: edge-on
    cam = _camera(c, view)
    near = c - 0.1 * view / np.linalg.norm(view)
    g = app.ring_points(joint, np.linspace(0, 2 * np.pi, 720, endpoint=False))
    grab = g[np.argmin(np.linalg.norm(g - near, axis=1))]  # the edge facing the camera
    t = np.cross(n, grab - c)
    p0 = cam.project(grab)[0][0]
    roll = cam.project(grab + 0.01 * t / np.linalg.norm(t))[0][0] - p0
    roll /= np.linalg.norm(cam.iso(roll))
    before = app.anchor.keyframes[2].joints[j]
    app.ring_pointer("down", joint, p0, cam)
    assert app._ring["edge_on"]
    rad_scr = app._ring["rad_scr"]
    app.ring_pointer("move", joint, p0 + roll * 0.3 * rad_scr, cam)
    app.ring_pointer("up", joint, p0 + roll * 0.3 * rad_scr, cam)
    assert np.isclose(app.anchor.keyframes[2].joints[j], before + 0.3, atol=1e-3)


def test_ring_escape_cancels_the_drag(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    before = G.dumps(app.gait)
    cam = _ring_gesture(app, "right_knee_joint", [0.2, 0.4], end="cancel")
    assert G.dumps(app.gait) == before and app._ring is None


def test_only_the_selected_parts_rings_can_be_grabbed(app):
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    before = G.dumps(app.gait)
    _ring_gesture(app, "left_knee_joint", [0.2, 0.4])
    assert G.dumps(app.gait) == before


def test_ring_outlines_and_messages_from_the_page(app):
    """The page grabs rings by the outlines the server publishes for its camera, and sends
    pointer events as "gs-io <seq> <kind> <joint> <u> <v>"; stale or garbled ones are ignored."""
    app.set_anchor("walk")
    app.show(2)
    app.select("right_knee")
    joint = "right_knee_joint"
    c, n, *_ = app.ring_frame(joint)
    cam = _camera(c, -n)
    outlines = app.ring_outlines(cam)
    assert [o["j"] for o in outlines] == [joint] and len(outlines[0]["p"]) == 130
    app.push_ring_outlines(cam)
    assert 'id="gs-rings"' in app.gui_rings.content and joint in app.gui_rings.content
    k = JOINT_INDEX[joint]
    before = app.anchor.keyframes[2].joints[k]
    uv = lambda a: cam.project(app.ring_points(joint, [a]))[0][0]  # noqa: E731
    seq = app._ring_seq
    for i, (kind, a) in enumerate([("down", 0.0), ("move", 0.15), ("move", 0.3), ("up", 0.3)]):
        u, v = uv(a)
        app.ring_message(f"gs-io {seq + i + 1} {kind} {joint} {u:.5f} {v:.5f}", cam)
    assert np.isclose(app.anchor.keyframes[2].joints[k], before + 0.3, atol=2e-3)
    app.ring_message("gs-io 1 down nonsense 0.5 0.5", cam)
    app.ring_message("garbage", cam)
    assert app._ring is None


def test_ring_js_takes_the_gesture_from_viser():
    """The page script grabs pointer-down on a ring before viser sees it (no orbit, no drag
    arrow) and reports through the hidden box."""
    from gait_studio.app import _RINGS_JS
    assert "stopImmediatePropagation" in _RINGS_JS
    assert "addEventListener('pointerdown'" in _RINGS_JS and ", true)" in _RINGS_JS
    assert "gs-io" in _RINGS_JS and "gs-rings" in _RINGS_JS and "Escape" in _RINGS_JS


def test_planted_ring_drag_back_returns_exactly(app):
    """Every update is solved from the drag-start pose: wandering out and back on a planted
    leg (pelvis follows, the rest of the leg compensates) leaves the pose as it was."""
    app.set_anchor("walk")
    app.show(0)  # Contact: right foot planted
    app.select("right_hip")
    before = G.dumps(app.gait)
    q_before = app.editor.keyframe_qpos("walk", 0)
    _ring_gesture(app, "right_hip_pitch_joint", [0.1, 0.25, 0.4, 0.2, 0.05, 0.0])
    np.testing.assert_allclose(app.editor.keyframe_qpos("walk", 0), q_before, atol=1e-6)


def test_planted_ring_drag_stays_near_start_posture(app):
    """A large turn of a planted hip moves only what it must: no other leg joint swings to an
    extreme to keep the foot down."""
    app.set_anchor("walk")
    app.show(0)
    app.select("right_hip")
    q0 = app.editor.keyframe_qpos("walk", 0)
    _ring_gesture(app, "right_hip_pitch_joint", np.linspace(0.0, -0.4, 20))
    q1 = app.editor.keyframe_qpos("walk", 0)
    adr = app.robot.qpos_adr
    from gait_studio.g1 import LEG_JOINTS
    for side in ("left", "right"):
        for name in LEG_JOINTS[side]:
            k = adr[JOINT_INDEX[name]]
            assert abs(q1[k] - q0[k]) < 0.8, name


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


# -- one motion, every speed generated from it -------------------------------------------------


def test_opens_on_the_walking_motion(app):
    """A file may hold several motions; the walking one is edited, the rest are generated."""
    assert app.anchor_name == "walk" and app.editable
    assert "Your motion walks at **0.71 m/s**" in app.gui_motion.content or \
        "Your motion walks at **0.70 m/s**" in app.gui_motion.content
    top, why = app.editor.top_speed("walk", 10.0)
    assert app.gui_watch.max == top and 0.8 < top < 1.3 and why in ("joints", "reach")
    assert f"Speeds from 0 to **{top:.2f} m/s**" in app.gui_motion.content


def test_watch_a_generated_speed(app):
    app.show(1)
    app.watch(0.3)
    assert app.view_speed == 0.3 and app.playing and not app.editable
    tr = app.traj
    assert tr.speed == 0.3 and tr.cadence < app.anchor.cadence  # slower: fewer steps too
    assert abs(tr.diagnostics.step_speed - 0.3) < 0.01  # the feet move back at 0.3 m/s
    assert "Watching 0.30 m/s" in app.gui_pose.content
    assert app.gui_watch.value == 0.3
    phase = app.phase
    app.tick(0.1)
    assert np.isclose((app.phase - phase) % 1.0, tr.cadence * 0.1)
    app.show(0)  # back to editing
    assert app.view_speed is None and app.editable
    app.watch(round(app.anchor.speed, 2))  # its own speed: the motion itself
    assert app.view_speed is None


def test_standing_poses_stand_still(app):
    """Standing poses walk at 0 m/s: playing stands still and nothing slides; the panel says
    the motion steps in place and other speeds can't be generated yet."""
    app.edit_timing(lambda: app.editor.set_roll("walk", 0.0))  # flat feet: no heel-toe roll
    _press(app, app.gui_start, "✚ Standing")
    app.solve_now()  # (the background solver isn't running in tests)
    assert app.anchor.speed < 0.005 and "steps in place" in app.gui_motion.content
    assert app.gui_watch.disabled
    app.set_playing(True)
    joints = []
    for _ in range(30):
        app.tick(1 / 30)
        joints.append(app.data.qpos[7:].copy())
    assert np.ptp(np.array(joints)[:, :12], axis=0).max() < 1e-6
    assert app.travel < 0.005 and "slide" not in app.gui_warn.content


def test_start_over_from_the_default_walk(app):
    before = G.dumps(app.gait)
    _press(app, app.gui_start, "✚ Standing")
    _press(app, app.gui_start, "↺ Default walk")
    assert G.dumps(app.gait) == before
    _press(app, app.gui_ops, "↶ Undo")
    assert app.anchor.keyframes[0].follows is False and app.anchor.speed < 0.01


def test_faster_steps_walk_faster(app):
    v = app.anchor.speed
    app.edit_timing(lambda: app.editor.set_motion("walk", cadence=1.2), key="steps")
    assert np.isclose(app.anchor.speed, v * 1.2 / 0.95, atol=3e-3)
    assert f"Walks at **{app.anchor.speed:.2f} m/s**" in app.gui_timing_info.content


def test_slide_shows_when_too_fast(app):
    """Far above its speed the legs can't reach the longer steps: the feet slide, the floor
    stripes show it and the panel says so."""
    app.watch(1.13)
    stripes = []
    for _ in range(10):
        app.tick(1 / 30)
        stripes.append(app.stripes.position[0])
    assert len(set(np.round(stripes, 4))) > 5
    assert "slide" in app.gui_warn.content


def test_selecting_a_planted_leg_says_so(app):
    app.select_pose("Passing")  # left foot planted, right foot in the air
    app.select("left_hip")
    assert "This leg is planted" in app.gui_sel.content and "The right leg is the one in the air" \
        in app.gui_sel.content
    app.select("right_knee")
    assert "planted" not in app.gui_sel.content


def test_high_knees_in_two_edits(app):
    """The authoring check: Passing, thigh to -90°, knee to 100° -> high knees that keep
    their knee lift at every generated speed, and nothing slides."""
    app.select_pose("Passing")
    for group, deg in (("right_hip", -90.0), ("right_knee", 100.0)):
        app.select(group)
        app.set_value(0, deg)
        app._close_group()
    app.solve_now()
    import mujoco
    m = app.robot.model

    def knee_peak(tr):
        z = []
        for i in range(0, tr.num_samples, 2):
            app.data.qpos[:] = tr.qpos(i)
            mujoco.mj_kinematics(m, app.data)
            z.append(app.data.xpos[m.body("right_knee_link").id][2])
        return max(z)

    own = app.traj
    assert own.diagnostics.warnings() == [] and knee_peak(own) > 0.6
    for v in (0.0, 0.3, 1.0):
        tr = app.editor.motion_at_speed(app.anchor_name, v, stand_still=False)
        assert abs(knee_peak(tr) - knee_peak(own)) < 0.03, v  # the style is kept
        assert tr.diagnostics.warnings() == [] and abs(tr.diagnostics.step_speed - v) < 0.01


def test_stands_still_at_zero_by_default(app):
    app.watch(0.0)
    tr = app.traj
    assert np.ptp(tr.joint_pos, axis=0).max() < 1e-9 and tr.diagnostics.warnings() == []
    app.gui_stand.value = False  # step in place instead
    app.watch(0.0)
    assert np.ptp(app.traj.joint_pos[:, :12], axis=0).max() > 0.3


def test_drag_a_key_pose_in_the_phase_bar(app):
    """The page sends "kfmove <index> <phase>" when a marker is dropped, "kfpick" on click."""
    from gait_studio.app import _TIMELINE_JS
    assert "data-kf" in _TIMELINE_JS and "kfmove" in _TIMELINE_JS
    assert app.gui_timeline.content.count("data-kf='2'") >= 2  # Passing: marker + handle
    assert "data-kf='6'" not in app.gui_timeline.content  # mirrored poses aren't draggable
    cam = None
    app.ring_message("gs-io 1000001 kfpick 2 0 0", cam)
    assert app.view == "keyframe" and app.index == 2
    app.ring_message("gs-io 1000002 kfmove 2 0.2712 0", cam)
    k = app.anchor.keyframes[app.index]
    assert k.label == "passing" and k.phase == 0.271 and app.editable
    assert app.gui_ib_phase.value == 0.271
    app.ring_message("gs-io 1000003 kfmove 2 0.48 0", cam)  # past Up: refused, stays
    assert app.anchor.keyframes[2].phase == 0.271 and "in order" in app.gui_msg.content


def test_make_feasible_button(app):
    app.select_pose("Passing")
    app.select("right_knee")
    app.set_value(0, 130.0)
    app._close_group()
    app.gui_max_vel.value = 10.0
    for cb in app.gui_feasible._impl.update_cb:
        cb(None)
    assert "⚙ Moved" in app.gui_msg.content or "⚙ Poses kept" in app.gui_msg.content
    assert "limit 10" in app.gui_msg.content and app.anchor.cadence < 0.95
    app.solve_now()
    assert np.abs(app.traj.joint_vel).max() <= 10.0 + 1e-6


def test_swing_and_smooth_sliders(app):
    app.select("left_shoulder")
    app.select("right_shoulder", add=True)
    sh = JOINT_INDEX["left_shoulder_pitch_joint"]
    before = [k.joints[sh] for k in app.anchor.keyframes]
    app.gui_swing.value = 200  # (fires the slider callback, like a drag)
    app.gui_swing.value = 250
    after = [k.joints[sh] for k in app.anchor.keyframes]
    assert np.ptp(after) > 2.0 * np.ptp(before)
    assert "Swing size 250% on left shoulder, right shoulder" in app.gui_msg.content
    app._close_group()  # the drag ends: one undo step, slider back to neutral
    assert app.gui_swing.value == 100
    _press(app, app.gui_ops, "↶ Undo")
    np.testing.assert_allclose([k.joints[sh] for k in app.anchor.keyframes], before)


def test_harsh_strip_and_warning(app):
    """Jerky arms (big poses at Passing and Up only) light up red in the phase bar, with a
    warning naming the joint and the poses around it; Smooth clears it."""
    for label, l, r in (("Passing", -0.6, 0.9), ("Up", -1.6, 1.2)):
        app.select_pose(label)
        for side, v in (("left", l), ("right", r)):
            app.select(f"{side}_shoulder")
            app.set_value(0, np.degrees(v))
            app._close_group()
    app.solve_now()
    assert "#dc2828" in app.gui_timeline.content and "shoulder pitch" in app.gui_timeline.content
    assert "(red in the phase bar): left shoulder pitch" in app.gui_warn.content
    assert "between Up and Contact" in app.gui_warn.content
    worst = max(sp[2] for sp in app._harsh_spans)
    app.select(None)
    app.gui_smooth.value = 100
    app._close_group()
    app.solve_now()
    assert max((sp[2] for sp in app._harsh_spans), default=0.0) < 0.6 * worst
