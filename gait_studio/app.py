"""G1 Gait Studio viewer and editor.

    uv run gait-studio [--gait gaits/default.yaml] [--port 8080] [--ui-scale 1.2]

Phase bar (bottom, full width): the step's poses (Contact, Down, Passing, Up and your
in-betweens; drag a marker to move a pose in time, click it to pick it), play / step, undo /
redo, copy / paste (also Ctrl+Z / Ctrl+Y / Ctrl+C / Ctrl+V) and revert.

Second tab "② Timing & steps": once the poses are done, set steps per minute, how long each
foot stays down and the heel-toe roll; edits preview the loop walking. A motion's speed is not
set: it is the speed its steps walk at (how fast the planted feet move back x cadence).

Side panel: your motion (one walking motion; a file with several edits the one nearest
0.7 m/s) and the speed it walks at, which comes from its steps. "Watch at" plays it at any
speed from 0 (standing still, or stepping in place) up to its top speed (where a joint would
pass the max joint speed or the legs can't reach): other speeds are generated from it in the
same style (see engine.retarget_signals). "Start over" from the default walk or from
standing. "⚙ Make feasible" re-times the poses for a max joint speed (see feasible.py). Then the
selected pose and the selected part's joint angles. Playback shows the poses as authored with
the pelvis carried at the speed; floor stripes move with the ground, so a planted foot that
slides is visible (and reported).

Click a body part to select it: it lights up orange and a ring appears on each of its joints
(all sharing the part's centre, each across its joint's axis). Grab a ring and circle the
pointer around it like a dial to turn that one joint (Esc cancels). The pelvis gets a
move/rotate gizmo instead. Shift+click adds or removes parts, Shift+drag boxes several,
clicking empty space clears. Copy copies the selected parts (everything when nothing is
selected). Links whose joint is at a limit are shaded red. While editing a pose, its stance
feet stay planted; turning a planted leg's joint moves the pelvis instead.

The right step is the mirror of the left step and is read-only.
Later goals add tabs and folders to this GUI without restructuring it (contract A11).
"""

from __future__ import annotations

import argparse
import base64
import copy
import dataclasses
import json
import math
import threading
import time
from html import escape
from pathlib import Path

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.editor import EditError, GaitEditor
from gait_studio.engine import (HARSH_ACC, MIN_STRIDE_SPEED, Trajectory, anchor_trajectory,
                                harshness)
from gait_studio.g1 import (GROUP_OF_JOINT, JOINT_GROUPS, JOINT_INDEX, JOINT_NAMES,
                            PELVIS_FIELDS, SIDES)
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot
from gait_studio.viz import RobotSkin

CONTACT_COLOR = (60, 200, 90)
PATH_STANCE_COLOR = (60, 200, 90)
PATH_SWING_COLOR = {"left": (230, 90, 90), "right": (90, 120, 230)}
FPS = 60.0
BAR_FPS = 15.0  # phase-bar redraw rate while playing
GROUP_IDLE_S = 1.0  # slider edits closer than this form one undo step
# One ring per joint, lying across its axis. A part's rings share one centre, like the rotate
# gizmo of Blender / three.js: the point its joint axes pass closest to (the part's virtual
# ball joint; every G1 axis passes within 2.5 cm of it). Radius by part, m.
RING_RADIUS = {"waist": 0.2, "hip": 0.16, "knee": 0.14, "ankle": 0.11, "shoulder": 0.14,
               "elbow": 0.11, "wrist": 0.09}
RING_TUBE = 0.008
# Rings are dials (as in Blender): grab one and circle the pointer around its centre; the
# point of the ring under the pointer's direction follows it, so the joint turns exactly as
# far as the ring appears to spin. A ring seen within EDGE_ON_COS of edge-on (a flat line on
# screen, no "around") is pulled across instead: one ring radius on screen = 1 rad.
RING_SAMPLES = 720  # ring points used to find the pointer's angle on the ring
RING_PICK_PX = 10  # how close (px) the pointer must be to a ring to grab it
EDGE_ON_COS = 0.2
DIAL_COLOR = (255, 200, 40)  # the swept-angle marker while a ring is dragged
DIAL_START_COLOR = (150, 150, 150)
AXIS_COLORS = ((230, 60, 60), (60, 190, 80), (60, 110, 235))  # roll x, pitch y, yaw z
WALK_SPEED = 0.7  # m/s: with several motions in a file, the one nearest this is edited
HARSH_SHOW = 0.6  # harshness (1 = at the max joint speed or HARSH_ACC) shown in the bar
STRIPE_SPACING = 0.25  # m between the floor stripes that move with the ground
STRIPE_COLOR = (95, 110, 140)
POSE_TITLES = {"contact": "Contact", "down": "Down", "passing": "Passing", "up": "Up"}
TRANSPORT = ("◀ Prev", "▶ Play", "Next ▶", "+ In-between", "✕ Delete")
TRANSPORT_PLAYING = ("◀ Prev", "⏸ Pause", "Next ▶", "+ In-between", "✕ Delete")
EDIT_OPS = ("↶ Undo", "↷ Redo", "⧉ Copy", "⎘ Paste", "↺ Revert")
SIDE_HEX = {"left": "#e65a5a", "right": "#5a78e6"}
VISUAL_GROUP = 2
MAX_SLIDERS = 6
HIGHLIGHT_COLOR = (255, 140, 0)  # the selected part
LIMIT_COLOR = (230, 40, 40)  # links whose joint is at its limit (as in Disney's gait editor)
LIMIT_MARGIN = math.radians(3.0)
TIMING_PLAY = ("▶ Play loop", "⏸ Pause")

# Pelvis offsets shown when the pelvis is selected: field -> (title, unit scale, min, max, step).
PELVIS_EDIT = {
    "z": ("height (cm)", 100.0, 55.0, 85.0, 0.1),
    "y": ("sway (cm)", 100.0, -12.0, 12.0, 0.1),
    "dx": ("fore/aft (cm)", 100.0, -15.0, 15.0, 0.1),
    "roll": ("roll (°)", 180 / math.pi, -25.0, 25.0, 0.2),
    "pitch": ("pitch (°)", 180 / math.pi, -25.0, 25.0, 0.2),
    "yaw": ("yaw (°)", 180 / math.pi, -25.0, 25.0, 0.2),
}

# Ctrl/Cmd + C / V / Z / Y click the matching phase-bar button. viser renders GUI HTML with
# innerHTML (scripts don't run), so the listener is installed from an <img onerror>.
_KEYS_JS = """
if (!window.__gsKeys) {
  window.__gsKeys = true;
  document.addEventListener('keydown', function (e) {
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    var k = e.key.toLowerCase();
    var want = {c: 'Copy', v: 'Paste', z: e.shiftKey ? 'Redo' : 'Undo', y: 'Redo'}[k];
    if (!want) return;
    if (k === 'c' && String(window.getSelection()).length) return;  // copying page text
    var b = Array.prototype.find.call(document.querySelectorAll('button'), function (b) {
      return b.textContent.trim().endsWith(want);
    });
    if (b) { e.preventDefault(); b.click(); }
  });
}
"""


# Ring dragging runs in the page: viser's own mesh drag draws an orange arrow from the grab
# point to the pointer and can't be told not to. On pointer-down near a ring outline (the
# server keeps those, projected for this camera, in #gs-rings) the page takes the gesture
# (no camera orbit, no arrow) and streams it to the server through a hidden text box.
_RINGS_JS = """
if (!window.__gsRings) {
  window.__gsRings = true;
  var seq = 0, drag = null, pending = null, PICK = %(pick)d;
  function ioInput() {
    var all = document.querySelectorAll('input');
    for (var i = 0; i < all.length; i++) {
      if (String(all[i].value).indexOf('gs-io') !== 0) continue;
      var el = all[i];  // hide the box: climb while the parent holds only this input
      while (el.parentElement && el.parentElement.querySelectorAll('input').length === 1 &&
             !el.parentElement.hasAttribute('data-floating-window')) el = el.parentElement;
      if (el.style.display !== 'none') el.style.display = 'none';
      return all[i];
    }
    return null;
  }
  setInterval(ioInput, 500);
  function send(kind, j, u, v) {
    var inp = ioInput();
    if (!inp) return;
    seq += 1;
    var text = 'gs-io ' + seq + ' ' + kind + ' ' + j + ' ' + u.toFixed(5) + ' ' + v.toFixed(5);
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(inp, text);
    inp.dispatchEvent(new Event('input', {bubbles: true}));
  }
  function rings() {
    var d = document.getElementById('gs-rings');
    if (!d) return [];
    try { return JSON.parse(d.getAttribute('data-r') || '[]'); } catch (e) { return []; }
  }
  function at(e) {
    var c = e.target;
    if (!c || c.tagName !== 'CANVAS') return null;
    var r = c.getBoundingClientRect();
    return {c: c, w: r.width, h: r.height,
            u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height};
  }
  function hit(p) {
    var best = null, bd = PICK, rs = rings();
    for (var i = 0; i < rs.length; i++) {
      var q = rs[i].p;
      for (var k = 0; k + 3 < q.length; k += 2) {
        var ax = q[k] * p.w, ay = q[k + 1] * p.h, bx = q[k + 2] * p.w, by = q[k + 3] * p.h;
        var px = p.u * p.w, py = p.v * p.h, dx = bx - ax, dy = by - ay;
        var t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) /
                                        (dx * dx + dy * dy + 1e-9)));
        var d = Math.hypot(px - ax - t * dx, py - ay - t * dy);
        if (d < bd) { bd = d; best = rs[i].j; }
      }
    }
    return best;
  }
  function flush() {
    if (pending && drag) send('move', drag.j, pending.u, pending.v);
    pending = null;
  }
  window.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || e.shiftKey || e.ctrlKey || e.metaKey || e.altKey) return;
    var p = at(e);
    if (!p) return;
    var j = hit(p);
    if (!j) return;
    e.stopImmediatePropagation(); e.preventDefault();
    drag = {j: j, id: e.pointerId, c: p.c, r: p.c.getBoundingClientRect()};
    try { p.c.setPointerCapture(e.pointerId); } catch (err) {}
    p.c.style.cursor = 'grabbing';
    send('down', j, p.u, p.v);
  }, true);
  window.addEventListener('pointermove', function (e) {
    if (drag) {
      if (e.pointerId !== drag.id) return;
      e.stopImmediatePropagation(); e.preventDefault();
      var r = drag.r;
      if (!pending) requestAnimationFrame(flush);
      pending = {u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height};
      return;
    }
    var p = at(e);
    if (p && e.buttons === 0) p.c.style.cursor = hit(p) ? 'grab' : '';
  }, true);
  function finish(e, kind) {
    if (!drag || e.pointerId !== drag.id) return;
    e.stopImmediatePropagation(); e.preventDefault();
    var r = drag.r;
    pending = null;
    send(kind, drag.j, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
    drag.c.style.cursor = '';
    drag = null;
  }
  window.addEventListener('pointerup', function (e) { finish(e, 'up'); }, true);
  window.addEventListener('pointercancel', function (e) { finish(e, 'cancel'); }, true);
  window.addEventListener('keydown', function (e) {
    if (drag && e.key === 'Escape') {
      send('cancel', drag.j, 0, 0); drag.c.style.cursor = ''; drag = null; pending = null;
    }
  }, true);
}
""" % {"pick": RING_PICK_PX}

# Drag a left-step pose along the phase bar (or click it to pick it). The marker follows the
# pointer here; the server moves the keyframe on release ("kfmove") or shows it ("kfpick").
_TIMELINE_JS = """
if (!window.__gsTimeline) {
  window.__gsTimeline = true;
  var kd = null;
  function tsend(kind, i, ph) {
    var all = document.querySelectorAll('input'), inp = null;
    for (var n = 0; n < all.length; n++)
      if (String(all[n].value).indexOf('gs-io') === 0) { inp = all[n]; break; }
    if (!inp) return;
    window.__gsSeq = (window.__gsSeq || 1000000) + 1;
    var text = 'gs-io ' + window.__gsSeq + ' ' + kind + ' ' + i + ' ' + ph.toFixed(4) + ' 0';
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(inp, text);
    inp.dispatchEvent(new Event('input', {bubbles: true}));
  }
  function phaseAt(e) {
    var r = kd.track.getBoundingClientRect();
    return Math.max(0, Math.min(0.499, (e.clientX - r.left) / r.width));
  }
  window.addEventListener('pointerdown', function (e) {
    if (e.button !== 0 || !e.target.closest) return;
    var t = e.target.closest('[data-kf]');
    if (!t) return;
    var track = t.closest('.gs-track');
    if (!track) return;
    e.stopImmediatePropagation(); e.preventDefault();
    var i = t.getAttribute('data-kf');
    kd = {i: i, track: track, x0: e.clientX, moved: false, id: e.pointerId,
          els: track.querySelectorAll('[data-kf="' + i + '"]'), ph: 0};
  }, true);
  window.addEventListener('pointermove', function (e) {
    if (!kd || e.pointerId !== kd.id) return;
    e.stopImmediatePropagation(); e.preventDefault();
    if (Math.abs(e.clientX - kd.x0) > 3) kd.moved = true;
    if (!kd.moved) return;
    kd.ph = phaseAt(e);
    for (var n = 0; n < kd.els.length; n++) {
      var el = kd.els[n];
      el.style.left = 'calc(' + (kd.ph * 100).toFixed(2) + '% - ' + el.getAttribute('data-off') + 'px)';
    }
  }, true);
  window.addEventListener('pointerup', function (e) {
    if (!kd || e.pointerId !== kd.id) return;
    e.stopImmediatePropagation(); e.preventDefault();
    if (kd.moved) tsend('kfmove', kd.i, phaseAt(e)); else tsend('kfpick', kd.i, 0);
    kd = null;
  }, true);
}
"""


@dataclasses.dataclass(frozen=True)
class ViewCam:
    """A client camera as viser reports it (OpenCV: +z forward, +y down) for projecting
    points to the canvas, in 0..1 units of its width and height."""
    pos: np.ndarray
    rot: np.ndarray  # camera-to-world
    tan_half: float  # tan(vertical fov / 2)
    aspect: float  # width / height

    @classmethod
    def of(cls, cam) -> ViewCam:
        return cls.make(cam.position, cam.wxyz, cam.fov, cam.aspect)

    @classmethod
    def make(cls, pos, wxyz, fov: float, aspect: float) -> ViewCam:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(wxyz, float))
        return cls(np.asarray(pos, float), rot.reshape(3, 3), math.tan(fov / 2), float(aspect))

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(uv in 0..1, depth) of world points (N, 3)."""
        p = (np.atleast_2d(pts) - self.pos) @ self.rot
        z = np.maximum(p[:, 2], 1e-6)
        uv = np.stack([0.5 + 0.5 * p[:, 0] / z / (self.tan_half * self.aspect),
                       0.5 + 0.5 * p[:, 1] / z / self.tan_half], -1)
        return uv, p[:, 2]

    def iso(self, uv: np.ndarray) -> np.ndarray:
        """0..1 canvas units -> units of the canvas height (equal scale on both axes)."""
        return np.asarray(uv, float) * np.array([self.aspect, 1.0])


def _ui_css(scale: float) -> str:
    """Enlarge the side panel and stretch the phase bar along the whole bottom edge.

    viser positions floating panels with an absolute `left`/`top` computed for their unscaled
    size, so the side panel is scaled with a transform anchored at its corner (CSS `zoom`
    pushed it off-screen in Firefox). The bar is pinned with !important edges instead and
    gets bigger type and buttons. `:has()` finds each panel through a marker element.
    """
    keys = base64.b64encode((_KEYS_JS + _RINGS_JS + _TIMELINE_JS).encode()).decode()
    bar = "[data-floating-window]:has(.gs-bar)"
    return (
        "<style>"
        "[data-floating-window]:has(.gs-main){"
        f"transform:scale({scale});transform-origin:top right;}}"
        f"{bar}{{left:0!important;right:0!important;bottom:0!important;top:auto!important;"
        "width:auto!important;max-width:none!important;border-radius:0!important}"
        f"{bar} button{{min-height:40px;font-size:16px}}"
        f"{bar} label,{bar} p,{bar} input{{font-size:15px}}"
        ".gs-warn{color:#d9480f;font-weight:600;margin:2px 0}"
        ".gs-err{color:#c92a2a;margin:2px 0}.gs-ok{color:#2b8a3e;margin:2px 0}"
        ".gs-tl{position:relative;height:96px;margin:6px 4px 2px 4px;font-size:14px;"
        "font-family:sans-serif;user-select:none}"
        ".gs-tl div{position:absolute;box-sizing:border-box}"
        "</style><span class='gs-main'></span>"
        f"<img src='data:,' style='display:none' onerror=\"eval(atob('{keys}'))\">"
    )


def _torus(radius: float, tube: float, n: int = 72, m: int = 10
           ) -> tuple[np.ndarray, np.ndarray]:
    """A ring in the xy plane (axis +z), as vertices and triangle faces."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    b = np.linspace(0, 2 * np.pi, m, endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    r = radius + tube * np.cos(B)
    verts = np.stack([r * np.cos(A), r * np.sin(A), tube * np.sin(B)], -1).reshape(-1, 3)
    faces = []
    for i in range(n):
        for k in range(m):
            p, q = i * m + k, ((i + 1) % n) * m + k
            p2, q2 = i * m + (k + 1) % m, ((i + 1) % n) * m + (k + 1) % m
            faces += [(p, q, q2), (p, q2, p2)]
    return verts.astype(np.float32), np.asarray(faces, np.uint32)


def _quat_z_to(axis: np.ndarray) -> np.ndarray:
    """Rotation taking +z onto `axis` (wxyz)."""
    z = np.array([0.0, 0.0, 1.0])
    a = axis / np.linalg.norm(axis)
    c = float(z @ a)
    if c < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    v = np.cross(z, a)
    q = np.array([1.0 + c, *v])
    return q / np.linalg.norm(q)


def pose_title(k: G.Keyframe | G.CycleKeyframe) -> str:
    return POSE_TITLES.get(k.label, f"· {k.phase:.3f}")


def group_title(group: str) -> str:
    return "Pelvis" if group == "pelvis" else group.replace("_", " ").capitalize()


def joint_title(joint: str, group: str) -> str:
    """Slider label: the joint without its side and group, e.g. "pitch (°)" for a hip."""
    part = group.split("_")[-1]
    words = [w for w in joint.removesuffix("_joint").split("_")
             if w not in ("left", "right", part)]
    return (" ".join(words) or part) + " (°)"


def harsh_spans(level: np.ndarray, joint: np.ndarray, vel: np.ndarray, acc: np.ndarray,
                phases: np.ndarray, max_speed: float
                ) -> list[tuple[float, float, float, str, float, str]]:
    """Runs of samples where the motion is harsh (level >= HARSH_SHOW) as
    (start phase, end phase, worst level, what, worst phase, "fast" | "jerky")."""
    out = []
    P = len(level)
    i = 0
    while i < P:
        if level[i] < HARSH_SHOW:
            i += 1
            continue
        j = i
        while j + 1 < P and level[j + 1] >= HARSH_SHOW:
            j += 1
        w = i + int(np.argmax(level[i:j + 1]))
        jt = int(joint[w])
        name = JOINT_NAMES[jt].removesuffix("_joint").replace("_", " ")
        fast = abs(vel[w, jt]) / max_speed >= abs(acc[w, jt]) / HARSH_ACC
        tip = (f"{name} at {abs(vel[w, jt]):.1f} rad/s (max {max_speed:g})" if fast else
               f"{name} jerks at {abs(acc[w, jt]):.0f} rad/s²")
        out.append((float(phases[i]), float(phases[j]) + 1.0 / P, float(level[w]),
                    f"{tip} near φ {phases[w]:.2f}", float(phases[w]),
                    "fast" if fast else "jerky"))
        i = j + 1
    return out


def timeline_html(cycle: list[G.CycleKeyframe], timing: G.Timing, index: int | None,
                  phase: float, following: frozenset[int] = frozenset(),
                  harsh: list[tuple[float, float, float, str]] = ()) -> str:
    """The phase bar's picture: stance per foot, poses, playhead (pure HTML, no events), and
    a strip turning orange to red where the motion is harsh (fast or reversing hard)."""

    def x(ph: float) -> str:
        return f"{ph * 100:.2f}%"

    parts = ["<div class='gs-tl'><div class='gs-track' style='left:40px;right:40px;top:0;"
             "bottom:0'>",
             "<div style='left:0;width:50%;top:0;height:100%;background:#eef3ff;"
             "border-radius:6px'></div>",
             "<div style='left:0.5%;top:2px;color:#345'><b>Left step</b> (edit)</div>",
             "<div style='left:50.5%;top:2px;color:#889'>Right step (mirror)</div>",
             "<div style='left:-18px;top:22px;color:#a33;font-size:11px'>L</div>",
             "<div style='left:-18px;top:34px;color:#33a;font-size:11px'>R</div>"]
    for row, side in enumerate(SIDES):  # stance bars
        start = G.foot_offset(side)
        end = start + timing.liftoff
        spans = [(start, min(end, 1.0))] + ([(0.0, end - 1.0)] if end > 1.0 else [])
        for a, b in spans:
            parts.append(f"<div style='left:{x(a)};width:{x(b - a)};top:{24 + row * 12}px;"
                         f"height:8px;background:{SIDE_HEX[side]};opacity:.55;"
                         "border-radius:4px'></div>")
    for a, b, lvl, tip, *_ in harsh:
        color = "#dc2828" if lvl >= 1.0 else ("#f08c28" if lvl >= 0.8 else "#f5c842")
        parts.append(f"<div title='{escape(tip)}' style='left:{x(a)};width:{x(b - a)};"
                     f"top:16px;height:6px;background:{color};border-radius:3px'></div>")
    for i, k in enumerate(cycle):
        key = G.is_key_pose(k)
        sel = i == index
        color = "#ff8c00" if sel else ("#9aa3b0" if k.mirrored else "#2860d8")
        h, w, top = (28, 6, 46) if key else (16, 4, 52)
        fill = (f"border:2px dashed {color};background:transparent"  # still a copy
                if k.source_index in following else f"background:{color}")
        # Left-step poses can be dragged along the bar (page script, see _TIMELINE_JS).
        drag = (f" data-kf='{k.source_index}' data-off='{{off}}'" if not k.mirrored else "")
        grab = "cursor:ew-resize;" if not k.mirrored else ""
        parts.append(f"<div{drag.format(off=w // 2)} style='left:calc({x(k.phase)} - "
                     f"{w // 2}px);top:{top}px;width:{w}px;height:{h}px;{fill};"
                     f"border-radius:2px;{grab}'></div>")
        if not k.mirrored:  # a wider, invisible handle
            parts.append(f"<div{drag.format(off=9)} style='left:calc({x(k.phase)} - 9px);"
                         f"top:{top - 4}px;width:18px;height:{h + 8}px;{grab}'></div>")
        if key:
            weight = "700" if sel else "400"
            parts.append(f"<div{drag.format(off=40)} style='left:calc({x(k.phase)} - 40px);"
                         f"width:80px;top:76px;text-align:center;color:{color};"
                         f"font-weight:{weight};{grab}'>{POSE_TITLES[k.label]}</div>")
    parts.append(f"<div style='left:calc({x(phase)} - 1px);top:18px;width:2px;height:58px;"
                 "background:#dc2828'></div></div></div>")
    return "".join(parts)


class App:
    def __init__(self, gait_path: str | Path = DEFAULT_PATH, port: int = 8080,
                 robot: Robot | None = None, host: str = "0.0.0.0", ui_scale: float = 1.2,
                 start_thread: bool = True):
        self.robot = robot or Robot.load()
        self.ik = LimbIK(self.robot)
        self.editor = GaitEditor.open(self.robot, gait_path, self.ik)
        self.server = viser.ViserServer(host=host, port=port, verbose=False)
        self.server.gui.configure_theme(control_width="large")
        self.server.gui.add_html(_ui_css(ui_scale))
        # Ring drags arrive through this hidden box; ring outlines go out through gui_rings.
        self.gui_io = self.server.gui.add_text("gs-io", initial_value="gs-io 0")
        self.gui_rings = self.server.gui.add_html('<div id="gs-rings" data-r="[]"></div>')

        @self.gui_io.on_update
        async def _(event) -> None:  # async: messages are handled in arrival order
            self.ring_message(str(self.gui_io.value), ViewCam.of(event.client.camera))

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            @client.camera.on_update
            def _(cam) -> None:
                self.push_ring_outlines(ViewCam.of(cam))
        self.scene = ViserMujocoScene(self.server, self.robot.model, num_envs=1)
        self.scene.camera_tracking_enabled = False
        self.scene.set_refresh_handler(self._render)
        self.data = self.robot.new_data()
        self._lock = self.editor.lock  # one lock for model + view state

        self.contact_markers = {
            s: self.server.scene.add_icosphere(f"/contacts/{s}", radius=0.018,
                                               color=CONTACT_COLOR)
            for s in SIDES
        }
        self._paths: dict[str, viser.LineSegmentsHandle] = {}
        # Floor stripes that move back with the ground at the played speed: planted feet that
        # stay on their stripe don't slide.
        xs = np.arange(-6.0, 6.0 + 1e-9, STRIPE_SPACING)
        segs = np.array([[[x, -0.6, 0.002], [x, 0.6, 0.002]] for x in xs], np.float32)
        self.stripes = self.server.scene.add_line_segments(
            "/floor/stripes", points=segs, colors=np.full(segs.shape, STRIPE_COLOR, np.uint8),
            thickness=2.5, thickness_units="screen")
        self.highlight = RobotSkin(self.server, self.robot, "highlight", HIGHLIGHT_COLOR, 0.45,
                                   inflate=1.04)
        self.limit_skin = RobotSkin(self.server, self.robot, "limits", LIMIT_COLOR, 0.55,
                                    inflate=1.06)
        for skin in (self.highlight, self.limit_skin):
            skin.show_bodies(set())
        m = self.robot.model
        self._joint_body = np.array([m.jnt_bodyid[m.joint(n).id] for n in JOINT_NAMES])

        # View state.
        self.anchor_name = self.walking_motion()
        self._anchor_speed = self.anchor.speed  # to re-find the motion after undo
        self.view_speed: float | None = None  # watching the motion interpolated at this speed
        self.travel = 0.0  # m the ground has moved back under the robot (floor stripes)
        self.cycle: list[G.CycleKeyframe] = []
        self.index = 0
        self.view = "keyframe"  # "keyframe" (raw authored pose) | "trajectory" (engine output)
        self.playing = False
        self.phase = 0.0  # integrated playback phase in [0, 1)
        self.selection: set[str] = set()  # selected parts ("pelvis" / JOINT_GROUPS keys)
        self.selected: str | None = None  # the part whose rings and sliders show
        self._ring: dict | None = None  # state of a ring drag
        self._ring_pending: tuple[str, np.ndarray, ViewCam] | None = None
        self._ring_wanted = threading.Event()
        self._ring_worker = False  # True when drag updates are coalesced on a thread
        self._ring_cam: ViewCam | None = None  # camera the ring outlines were projected for
        self._ring_seq = 0
        self._group_start: np.ndarray | None = None  # pose when a slider undo group opened
        self._reshape: tuple[str, G.Anchor] | None = None  # (kind, motion) of a Swing/Smooth drag
        self._harsh_spans: list = []  # the phase bar's red strip
        self.clipboard: tuple[np.ndarray, np.ndarray, str] | None = None  # pelvis, joints, from
        self._dragging: str | None = None
        self._drag_limited = False
        self._group: tuple[str, float] | None = None  # (key, last time) of an open undo group
        self._syncing = False  # True while the app writes GUI values (ignore callbacks)
        self._bar_drawn = 0.0
        self.last_edit_ok = True

        self._build_gui()
        self._build_bar()
        self._build_handles()
        self._build_picking()
        self.editor.top_speed(self.anchor_name, self.gui_max_vel.value)  # slider end, ~0.5 s
        self.set_anchor(self.anchor_name)
        if self.editor.notes:
            self.message("Opened with fixes: " + "; ".join(self.editor.notes), "warn")
        self.server.initial_camera.position = (1.6, -2.2, 1.2)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.35)  # robot above the phase bar

        self._stop = threading.Event()
        self._solve_wanted = threading.Event()
        self._threads: list[threading.Thread] = []
        if start_thread:
            self._ring_worker = True
            for fn in (self._loop, self._solver_loop, self._ring_loop):
                t = threading.Thread(target=fn, daemon=True)
                t.start()
                self._threads.append(t)

    # -- model shortcuts -----------------------------------------------------------------------

    @property
    def gait(self) -> G.Gait:
        return self.editor.gait

    @property
    def anchor(self) -> G.Anchor:
        return self.editor.anchor(self.anchor_name)

    @property
    def traj(self) -> Trajectory:
        """Latest loop for playback (may lag an edit by one background solve); the
        interpolated motion while watching a speed between the authored ones."""
        if self.view_speed is not None:
            return self.editor.motion_at_speed(self.anchor_name, self.view_speed,
                                               stand_still=self.gui_stand.value)
        tr, _ = self.editor.latest_trajectory(self.anchor_name)
        return tr if tr is not None else self.editor.trajectory(self.anchor_name)

    def solve_now(self) -> Trajectory:
        tr = self.editor.trajectory(self.anchor_name)
        self.editor.top_speed(self.anchor_name, self.gui_max_vel.value)
        self._on_traj_ready()
        return tr

    @property
    def shown_timing(self) -> G.Timing:
        """The contact timing of what is on screen (interpolated while watching a speed)."""
        if self.view == "trajectory" and self.traj.timing is not None:
            return self.traj.timing
        return self.anchor.timing

    @property
    def current(self) -> G.CycleKeyframe:
        return self.cycle[self.index]

    @property
    def editable(self) -> bool:
        return self.view == "keyframe" and not self.current.mirrored

    @property
    def src_index(self) -> int:
        return self.current.source_index

    # -- side panel ----------------------------------------------------------------------------

    def _build_gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Gait", expand_by_default=True):
            self.gui_motion = gui.add_markdown("")
            self.gui_watch = gui.add_slider(
                "Watch at (m/s)", min=0.0, max=1.0, step=0.01, initial_value=self.anchor.speed,
                hint="Play your motion at any speed. Other speeds are generated from it: same "
                     "style, longer or shorter steps (read-only). The slider ends at the top "
                     "speed: beyond it the legs can't reach the longer steps.")
            self.gui_stand = gui.add_checkbox(
                "Stand still at 0 m/s", initial_value=True,
                hint="At 0 m/s the robot stands; slow speeds fade from standing into steps. "
                     "Off: it steps in place.")
            self.gui_start = gui.add_button_group("Start over", ("↺ Default walk",
                                                                  "✚ Standing"))
            self.gui_max_vel = gui.add_number(
                "Max joint speed (rad/s)", initial_value=10.0, min=0.5, max=50.0, step=0.5,
                hint="The G1's motors allow 20-37 rad/s; a margin under that is easier to "
                     "track.")
            self.gui_feasible = gui.add_button(
                "⚙ Make feasible", hint=(
                    "Keeps every pose and moves them in time (and the foot-down time) so the "
                    "joints move least and the feet don't slide more; then lowers the steps "
                    "per minute just enough that no joint exceeds the max speed. One undo "
                    "step."))
            self.gui_warn = gui.add_html("")

        with gui.add_folder("Pose", expand_by_default=True):
            self.gui_pose = gui.add_markdown("")
            self.gui_sel = gui.add_markdown("")
            self.gui_vals = [gui.add_slider(f"v{i}", min=-180.0, max=180.0, step=0.5,
                                            initial_value=0.0, visible=False)
                             for i in range(MAX_SLIDERS)]
            # Whole-cycle tools (animation tools' "scale keys" / "smooth keys"): they change the
            # selected parts (everything when nothing is selected) in every pose at once.
            self.gui_swing = gui.add_slider(
                "Swing size (%)", min=0, max=300, step=5, initial_value=100,
                hint="Scale the selected parts' motion in every pose at once (their swing keeps "
                     "its timing and shape, only bigger or smaller). Planted feet stay put. "
                     "Nothing selected: the whole body.")
            self.gui_smooth = gui.add_slider(
                "Smooth (%)", min=0, max=100, step=5, initial_value=0,
                hint="Pull the selected parts onto a smooth curve through the cycle: removes "
                     "jerks and spikes (red in the phase bar). Nothing selected: the whole "
                     "body.")
            self.gui_ib_phase = gui.add_number(
                "Pose at φ", initial_value=0.0, min=0.0, max=0.499, step=0.005, visible=False,
                hint="Where this pose sits in the step. You can also drag its marker in the "
                     "phase bar.")
            self.gui_msg = gui.add_html("")

        with gui.add_folder("File", expand_by_default=False):
            self.gui_file = gui.add_markdown("")
            self.gui_path = gui.add_text("Path", initial_value=str(self.editor.path or ""))
            self.gui_file_ops = gui.add_button_group("", ("Save", "Save as path", "Load path"))

    def _build_bar(self) -> None:
        """The phase bar: a panel stretched along the whole bottom edge (see `_ui_css`)."""
        gui = self.server.gui
        self.bar = gui.add_panel()
        # Two stages, as animators block a walk: pose the key poses first, then set how often
        # and how far the robot steps.
        with self.bar.add_tab("① Poses", viser.Icon.TIMELINE):
            gui.add_html("<span class='gs-bar'></span>")
            self.gui_timeline = gui.add_html("")
            self.gui_poses = gui.add_button_group("Pose", ("Contact",))
            self.gui_transport = gui.add_button_group("Play", TRANSPORT)
            self.gui_ops = gui.add_button_group("Edit", EDIT_OPS)
            self.gui_phase = gui.add_slider("Phase φ", min=0.0, max=1.0, step=0.005,
                                            initial_value=0.0)
        with self.bar.add_tab("② Timing & steps", viser.Icon.CLOCK):
            self.gui_timeline2 = gui.add_html("")
            self.gui_timing_play = gui.add_button_group("Preview", TIMING_PLAY)
            self.gui_steps = gui.add_slider("Steps per minute", min=50, max=180, step=1,
                                            initial_value=100)
            self.gui_ground = gui.add_slider("Foot down (% of cycle)", min=52, max=80,
                                             step=0.5, initial_value=60)
            self.gui_roll = gui.add_slider("Heel-toe roll (%)", min=0, max=100, step=1,
                                           initial_value=50)
            self.gui_timing_info = gui.add_markdown("")
            self.gui_timing_reset = gui.add_button("↺ Default timing")
        self.bar.float(x=0, y=-1, width=1600)
        self._wire_gui()

    def _wire_gui(self) -> None:
        def guarded(fn):
            def cb(_):
                if not self._syncing:
                    fn()
            return cb

        self.gui_watch.on_update(guarded(lambda: self.watch(self.gui_watch.value)))
        self.gui_stand.on_update(guarded(lambda: self.watch(self.gui_watch.value)
                                         if self.view_speed is not None else None))

        self.gui_feasible.on_click(lambda _: self.make_feasible(self.gui_max_vel.value))

        @self.gui_max_vel.on_update
        def _(_) -> None:  # a new limit moves the top speed
            if not self._syncing:
                self._solve_wanted.set()

        @self.gui_start.on_click
        def _(_) -> None:
            if "Standing" in self.gui_start.value:
                self.new_stride()
            else:
                self.start_from_default()
        self.gui_poses.on_click(lambda _: self.select_pose(self.gui_poses.value))

        @self.gui_transport.on_click
        def _(_) -> None:
            v = self.gui_transport.value
            if v.startswith("◀"):
                self.step(-1)
            elif v.startswith("Next"):
                self.step(1)
            elif "Play" in v:
                self.set_playing(True)
            elif "Pause" in v:
                self.pause()
            elif "In-between" in v:
                self.add_inbetween()
            else:
                self.delete_inbetween()

        @self.gui_ops.on_click
        def _(_) -> None:
            v = self.gui_ops.value
            if "Undo" in v:
                self.undo()
            elif "Redo" in v:
                self.redo()
            elif "Copy" in v:
                self.copy_pose()
            elif "Paste" in v:
                self.paste()
            else:
                self.revert_pose()

        @self.gui_timing_play.on_click
        def _(_) -> None:
            if "Play" in self.gui_timing_play.value:
                self.set_playing(True)
            else:
                self.pause()

        name = lambda: self.anchor_name  # noqa: E731
        timing_edits = (
            ("steps", self.gui_steps, lambda v: self.editor.set_motion(name(), cadence=v / 120)),
            ("ground", self.gui_ground,
             lambda v: self.editor.set_ground_time(name(), v / 100.0)),
            ("roll", self.gui_roll, lambda v: self.editor.set_roll(name(), v / 100.0)),
        )
        for key, h, fn in timing_edits:
            h.on_update(guarded(lambda h=h, fn=fn, key=key: self.edit_timing(
                lambda: fn(h.value), key=key)))
        self.gui_timing_reset.on_click(lambda _: self.edit_timing(
            lambda: self.editor.revert_timing(self.anchor_name)))
        self.gui_phase.on_update(guarded(lambda: None if self.playing
                                         else self.seek(self.gui_phase.value)))
        for i, sl in enumerate(self.gui_vals):
            sl.on_update(guarded(lambda i=i, sl=sl: self.set_value(i, sl.value)))
        self.gui_ib_phase.on_update(guarded(lambda: self.move_pose(self.gui_ib_phase.value)))
        self.gui_swing.on_update(guarded(lambda: self.reshape("scale", self.gui_swing.value)))
        self.gui_smooth.on_update(guarded(lambda: self.reshape("smooth", self.gui_smooth.value)))

        @self.gui_file_ops.on_click
        def _(_) -> None:
            op = self.gui_file_ops.value
            if op == "Save":
                self.save()
            elif op == "Save as path":
                self.save(self.gui_path.value)
            else:
                self.load(self.gui_path.value)

    def _set(self, handle, value) -> None:
        """Write a GUI value without triggering its edit callback."""
        self._syncing = True
        try:
            if handle.value != value:
                handle.value = value
        finally:
            self._syncing = False

    def message(self, text: str, kind: str = "ok") -> None:
        self.gui_msg.content = f'<p class="gs-{kind}">{text}</p>' if text else ""

    def notify(self, title: str, body: str = "") -> None:
        """A small toast in every browser (copy / paste feedback)."""
        for client in self.server.get_clients().values():
            client.add_notification(title, body, auto_close_seconds=1.5,
                                    with_close_button=False)

    def pose_buttons(self) -> list[str]:
        """Bar buttons: the left step's key poses and in-betweens, in phase order."""
        return [pose_title(k) for k in self.anchor.keyframes]

    # -- selection: what the rings, sliders and copy act on -----------------------------------

    def slider_fields(self) -> list[tuple[str, str]]:
        """(key, label) per slider for the active part: pelvis fields or its joints."""
        if self.selected is None:
            return []
        if self.selected == "pelvis":
            return [(f, PELVIS_EDIT[f][0]) for f in PELVIS_EDIT]
        return [(j, joint_title(j, self.selected)) for j in JOINT_GROUPS[self.selected][0]]

    def select(self, group: str | None, add: bool = False) -> None:
        """Select one part (its rings and sliders show). `add` toggles it in a multi-selection
        (Shift+click). None clears the selection."""
        with self._lock:
            self._close_group()
            if group is None:
                self.selection, self.selected = set(), None
            elif add and group in self.selection:
                self.selection.discard(group)
                if self.selected == group:
                    self.selected = next(iter(sorted(self.selection)), None)
            elif add:
                self.selection.add(group)
                self.selected = group
            else:
                self.selection, self.selected = {group}, group
            self._render()

    def select_many(self, groups: set[str], add: bool = False) -> None:
        with self._lock:
            self._close_group()
            self.selection = (self.selection | groups) if add else set(groups)
            if self.selected not in self.selection:
                self.selected = next(iter(sorted(self.selection)), None)
            self._render()

    def _build_picking(self) -> None:
        """Click a body part to select it, Shift+click to add or remove one, Shift+drag a box
        to select several (a server-side ray cast / projection: nothing clickable sits over
        the robot). Clicking empty space clears the selection."""
        m = self.robot.model
        self._body_group: dict[int, str] = {}
        for b in range(1, m.nbody):
            bb, group = b, "pelvis"
            while bb > 0 and bb != self.robot.pelvis_body_id:
                if m.body_jntnum[bb] > 0:
                    found = GROUP_OF_JOINT.get(m.joint(m.body_jntadr[bb]).name)
                    if found:
                        group = found
                        break
                bb = int(m.body_parentid[bb])
            self._body_group[b] = group
        self._group_bodies: dict[str, set[int]] = {}
        for b, g in self._body_group.items():
            self._group_bodies.setdefault(g, set()).add(b)

        @self.server.scene.on_click()
        def _(event: viser.SceneClickEvent) -> None:
            self.click_ray(np.asarray(event.ray_origin), np.asarray(event.ray_direction))

        @self.server.scene.on_click(modifier="shift")
        def _(event: viser.SceneClickEvent) -> None:
            self.click_ray(np.asarray(event.ray_origin), np.asarray(event.ray_direction),
                           add=True)

        @self.server.scene.on_rect_select(modifier="shift")
        def _(event: viser.SceneRectSelectEvent) -> None:
            cam = event.client.camera
            self.box_select(np.asarray(cam.position), np.asarray(cam.wxyz), cam.fov, cam.aspect,
                            event.screen_min, event.screen_max)

    def click_ray(self, origin: np.ndarray, direction: np.ndarray,
                  add: bool = False) -> str | None:
        """Select the part hit by this ray (None: missed, which clears unless `add`)."""
        with self._lock:
            groups = np.zeros(6, np.uint8)
            groups[VISUAL_GROUP] = 1
            geom = np.array([-1], np.int32)
            dist = mujoco.mj_ray(self.robot.model, self.data, np.asarray(origin, float),
                                 np.asarray(direction, float), groups, 0, -1, geom)
            if dist < 0 or geom[0] < 0:
                if not add:
                    self.select(None)
                return None
            group = self._body_group.get(int(self.robot.model.geom_bodyid[geom[0]]), "pelvis")
            self.select(group, add=add)
            return group

    def box_select(self, cam_pos: np.ndarray, cam_wxyz: np.ndarray, fov: float, aspect: float,
                   lo: tuple[float, float], hi: tuple[float, float]) -> set[str]:
        """Select every part whose body centre projects inside the screen box (OpenCV camera
        convention, as viser reports it: +z forward, +y down; coordinates in 0..1)."""
        with self._lock:
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, np.asarray(cam_wxyz, float))
            rot = rot.reshape(3, 3)
            t = math.tan(fov / 2)
            found = set()
            for b, g in self._body_group.items():
                p = rot.T @ (self.data.xpos[b] - cam_pos)
                if p[2] <= 1e-6:
                    continue
                u = 0.5 + 0.5 * p[0] / p[2] / (t * aspect)
                v = 0.5 + 0.5 * p[1] / p[2] / t
                if lo[0] <= u <= hi[0] and lo[1] <= v <= hi[1]:
                    found.add(g)
            self.select_many(found, add=True)
            return found

    # -- 3D widgets: one ring per joint of the active part, the pelvis gizmo -------------------

    def _build_handles(self) -> None:
        sc = self.server.scene
        m = self.robot.model
        self.pelvis_gizmo = sc.add_transform_controls(
            "/handles/pelvis", scale=0.25, disable_sliders=True, depth_test=False,
            opacity=0.9, line_width=2.5, visible=False)

        async def on_gizmo(event) -> None:  # async: start/update/end arrive in order
            self.handle_gizmo("pelvis", event.phase)

        self.pelvis_gizmo.on_update(on_gizmo)

        self._build_ring_centers()
        self.rings: dict[str, viser.MeshHandle] = {}
        for group, (joints, _) in JOINT_GROUPS.items():
            radius = RING_RADIUS[group.split("_")[-1]]
            for j in joints:
                axis = m.jnt_axis[m.joint(j).id]
                color = AXIS_COLORS[int(np.argmax(np.abs(axis)))]
                verts, faces = _torus(radius, RING_TUBE)
                self.rings[j] = sc.add_mesh_simple(
                    f"/rings/{j}", verts, faces, color=color, opacity=0.95, cast_shadow=False,
                    receive_shadow=False, visible=False)
        n_arc = 48
        colors = np.array([DIAL_START_COLOR] * 2 + [DIAL_COLOR] * (2 * n_arc), np.uint8)
        self.dial = sc.add_line_segments(
            "/rings/dial", points=np.zeros((n_arc + 1, 2, 3), np.float32),
            colors=colors.reshape(-1, 2, 3), thickness=6.0, thickness_units="screen",
            visible=False)
        self.dial_dot = sc.add_icosphere("/rings/dial_dot", radius=0.02, color=DIAL_COLOR,
                                         visible=False)
        # The turn so far in degrees, beside the dot; labels draw on top of the robot.
        self.dial_label = sc.add_label("/rings/dial_label", "", visible=False,
                                       font_screen_scale=1.3, anchor="bottom-left")

    def _build_ring_centers(self) -> None:
        """Each part's pivot: the least-squares closest point to its joint axes (pulled weakly
        toward their anchors' mean so parallel axes stay defined), found in the default pose
        and fixed in the part's parent body, so it doesn't move while the part's joints turn."""
        m, d = self.robot.model, self.robot.new_data()
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        self._ring_pivot: dict[str, tuple[int, np.ndarray]] = {}
        for group, (joints, _) in JOINT_GROUPS.items():
            ids = [m.joint(j).id for j in joints]
            anchors = [d.xanchor[i] for i in ids]
            A, b = 1e-3 * np.eye(3), 1e-3 * np.mean(anchors, axis=0)
            for i, p in zip(ids, anchors):
                k = np.eye(3) - np.outer(d.xaxis[i], d.xaxis[i])
                A, b = A + k, b + k @ p
            pivot = np.linalg.solve(A, b)
            parent = int(m.body_parentid[m.jnt_bodyid[ids[0]]])
            local = d.xmat[parent].reshape(3, 3).T @ (pivot - d.xpos[parent])
            self._ring_pivot[group] = (parent, local)

    def ring_center(self, group: str) -> np.ndarray:
        """Where a part's rings are drawn (one shared centre, see _build_ring_centers)."""
        parent, local = self._ring_pivot[group]
        return self.data.xpos[parent] + self.data.xmat[parent].reshape(3, 3) @ local

    def ring_frame(self, joint: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                              float]:
        """(centre, axis n, u, w, radius) of a joint's ring, with u x w = n."""
        group = GROUP_OF_JOINT[joint]
        jid = self.robot.model.joint(joint).id
        n = self.data.xaxis[jid] / np.linalg.norm(self.data.xaxis[jid])
        u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        return self.ring_center(group), n, u, np.cross(n, u), RING_RADIUS[group.split("_")[-1]]

    def ring_points(self, joint: str, angles: np.ndarray) -> np.ndarray:
        c, _, u, w, r = self.ring_frame(joint)
        a = np.asarray(angles, float)[:, None]
        return c + r * (np.cos(a) * u + np.sin(a) * w)

    def ring_outlines(self, cam: ViewCam) -> list[dict]:
        """The visible rings as screen polylines (0..1 canvas units), for grabbing in the page."""
        out = []
        for j, h in self.rings.items():
            if not h.visible:
                continue
            uv, z = cam.project(self.ring_points(j, np.linspace(0, 2 * np.pi, 65)))
            if (z > 0.05).all():
                out.append({"j": j, "p": np.round(uv, 4).ravel().tolist()})
        return out

    def push_ring_outlines(self, cam: ViewCam | None = None) -> None:
        with self._lock:
            cam = cam or self._ring_cam
            if cam is None:
                return
            self._ring_cam = cam
            data = escape(json.dumps(self.ring_outlines(cam), separators=(",", ":")))
            html = f'<div id="gs-rings" data-r="{data}"></div>'
            if self.gui_rings.content != html:
                self.gui_rings.content = html

    def ring_message(self, text: str, cam: ViewCam) -> None:
        """A pointer event from the page: "gs-io <seq> <down|move|up|cancel> <joint> <u> <v>"."""
        parts = text.split()
        if len(parts) != 6 or parts[0] != "gs-io":
            return
        seq, kind, joint = int(parts[1]), parts[2], parts[3]
        if kind in ("kfmove", "kfpick"):  # the phase bar (its own sequence numbers)
            self.timeline_message(kind, int(joint), float(parts[4]))
            return
        if seq <= self._ring_seq and kind != "down":
            return
        self._ring_seq = seq
        uv = np.array([float(parts[4]), float(parts[5])])
        if joint not in GROUP_OF_JOINT:
            return
        if kind == "move" and self._ring_worker:
            self._ring_pending = (joint, uv, cam)  # only the newest one counts
            self._ring_wanted.set()
            return
        self._ring_pending = None
        self.ring_pointer(kind, joint, uv, cam)

    def timeline_message(self, kind: str, idx: int, phase: float) -> None:
        """A left-step pose clicked ("kfpick") or dragged to `phase` ("kfmove") in the bar."""
        with self._lock:
            if not 0 <= idx < len(self.anchor.keyframes):
                return
            if kind == "kfpick":
                self.show(idx)  # left-step poses come first in the cycle
                return
            self.show(idx)
            self.move_pose(round(phase, 3))
            self._draw_bar(force=True)

    def _ring_loop(self) -> None:
        """Apply ring-drag moves off the websocket thread, newest first: when a solve is slow
        (e.g. at a limit) stale pointer positions are dropped instead of queueing."""
        while not self._stop.is_set():
            if not self._ring_wanted.wait(0.1):
                continue
            self._ring_wanted.clear()
            req, self._ring_pending = self._ring_pending, None
            if req is not None:
                try:
                    self.ring_pointer("move", *req)
                except Exception as e:  # noqa: BLE001  keep the loop alive
                    self.message(f"Ring drag failed: {e}", "err")

    def _dial_angle(self, r: dict, uv: np.ndarray) -> float | None:
        """The ring angle (about the joint axis, in the ring frame at drag start) whose point
        appears in the pointer's direction from the ring centre on screen."""
        d = r["cam"].iso(uv) - r["c_scr"]
        if np.linalg.norm(d) < 1e-4:
            return None  # on the centre: no direction
        phi = math.atan2(d[1], d[0])
        diff = (r["phis"] - phi + math.pi) % (2 * math.pi) - math.pi
        k = int(np.argmin(np.abs(diff)))
        step = 2 * math.pi / RING_SAMPLES
        for nb, sgn in (((k + 1) % RING_SAMPLES, 1.0), ((k - 1) % RING_SAMPLES, -1.0)):
            if diff[nb] * diff[k] <= 0 and abs(diff[nb] - diff[k]) < 1.0:  # bracketed
                frac = diff[k] / (diff[k] - diff[nb]) if diff[k] != diff[nb] else 0.0
                return float(r["thetas"][k] + sgn * frac * step)
        return float(r["thetas"][k])

    def ring_pointer(self, kind: str, joint: str, uv: np.ndarray, cam: ViewCam) -> None:
        """Drag a joint's ring with the pointer at canvas point `uv` (0..1) seen through `cam`.

        down: grab. move: the ring is a dial -- the ring point lying in the pointer's on-screen
        direction from the centre follows the pointer, and the joint turns by the angle that
        point travelled about the joint axis (unwrapped, so circling twice turns twice). So the
        sign and size of a turn are what you see, from any side. A ring seen near edge-on is
        pulled across its line instead. up: done (one undo step). cancel (Esc): back to the
        start. Every move is solved from the drag-start pose, so going back undoes exactly."""
        with self._lock:
            uv = np.asarray(uv, float)
            if kind == "down":
                if self._ring is not None or not self._require_editable():
                    return
                if joint not in JOINT_GROUPS.get(self.selected or "", ((),))[0]:
                    return
                self._close_group()
                self.editor.begin_drag(defer_speed=True)
                c, n, u, w, rad = self.ring_frame(joint)
                thetas = np.linspace(0, 2 * np.pi, RING_SAMPLES, endpoint=False)
                pts = self.ring_points(joint, thetas)
                scr = cam.iso(cam.project(pts)[0])
                c_scr = cam.iso(cam.project(c)[0])[0]
                rel = scr - c_scr
                view = (c - cam.pos) / np.linalg.norm(c - cam.pos)
                p = cam.iso(uv)
                # The grabbed point: of the ring points under the pointer, the one nearest the
                # camera (edge-on, the far side lies on the same screen spot and rolls the
                # other way).
                gap = np.linalg.norm(scr - p, axis=1)
                depth = cam.project(pts)[1]
                near = gap <= gap.min() + 0.01
                grab = int(np.flatnonzero(near)[np.argmin(depth[near])])
                r = {"joint": joint, "cam": cam, "c": c, "n": n, "u": u, "w": w, "rad": rad,
                     "c_scr": c_scr, "thetas": thetas, "phis": np.arctan2(rel[:, 1], rel[:, 0]),
                     "p0": p, "edge_on": abs(float(n @ view)) < EDGE_ON_COS,
                     "theta0": float(thetas[grab]), "swept": 0.0}
                if not r["edge_on"]:  # exact, not the nearest sample
                    exact = self._dial_angle(r, uv)
                    if exact is not None:
                        r["theta0"] = exact
                r["last"] = r["theta0"]
                if r["edge_on"]:  # pull across: the screen way the grab point rolls
                    g = pts[grab]
                    t = np.cross(n, g - c)
                    tip = cam.iso(cam.project(g + 0.01 * t / max(np.linalg.norm(t), 1e-9))[0])[0]
                    dirn = tip - scr[grab]
                    across = cam.iso(cam.project(c + 0.01 * np.cross(n, view))[0])[0] - c_scr
                    if np.linalg.norm(dirn) < 0.3 * np.linalg.norm(across):
                        dirn = across * (1.0 if across @ dirn >= 0 else -1.0)
                    r["dir"] = dirn / max(np.linalg.norm(dirn), 1e-12)
                    r["rad_scr"] = max(float(np.max(np.linalg.norm(rel, axis=1))), 1e-4)
                qpos = self.editor.keyframe_qpos(self.anchor_name, self.src_index)
                r["q0"] = qpos
                r["v0"] = r["applied"] = float(qpos[self.robot.qpos_adr[JOINT_INDEX[joint]]])
                r["blocked"] = None
                self._ring = r
                self._dragging = joint
                self._draw_dial()
                return
            r = self._ring
            if r is None or r["joint"] != joint:
                return
            if kind == "cancel":
                name, idx = self.anchor_name, self.src_index
                self._edit(lambda: self.editor.set_joint(name, idx, joint, r["v0"],
                                                         start=r["q0"]), record=False)
            if kind in ("move", "up"):
                self._ring_move(r, uv)
            if kind in ("up", "cancel"):
                self.editor.end_drag()  # (matches the motion's speed)
                self._ring, self._dragging = None, None
                self._draw_dial()
                self._after_edit()

    def _ring_move(self, r: dict, uv: np.ndarray) -> None:
        p = r["cam"].iso(uv)
        if r["edge_on"]:
            delta = float((p - r["p0"]) @ r["dir"]) / r["rad_scr"]
        else:
            theta = self._dial_angle(r, uv)
            if theta is None:
                return
            r["swept"] += (theta - r["last"] + math.pi) % (2 * math.pi) - math.pi  # unwrap
            r["last"] = theta
            delta = r["swept"]
        want = r["v0"] + delta
        b = r["blocked"]  # (reached, asked) of the last limited move
        if b is not None and (want - b[0]) * (b[1] - b[0]) > 0 and \
                abs(want - b[0]) >= abs(b[1] - b[0]):
            return  # further past a limit already hit: nothing new to solve
        name, idx, joint = self.anchor_name, self.src_index, r["joint"]
        got = self._edit(lambda: self.editor.set_joint(name, idx, joint, want, start=r["q0"]),
                         record=False)
        if got is None:
            return
        r["applied"] = got
        limited = self.editor.last_reach.limited or abs(got - want) > 1e-6
        r["blocked"] = (got, want) if limited else None
        self._draw_dial()
        group = GROUP_OF_JOINT[joint]
        label = f"{group_title(group)} {joint_title(joint, group).removesuffix(' (°)')}"
        text = (f"{label}: {math.degrees(got):+.1f}° "
                f"(turned {math.degrees(got - r['v0']):+.1f}°)")
        if limited:
            text += " — limit reached (joint limit, leg length or floor)"
        self.message(text, "warn" if limited else "ok")

    def _draw_dial(self) -> None:
        """While a ring is dragged: a grey tick where it was grabbed, a yellow arc just outside
        the ring from there to where that point is now (the turn so far, stopped at limits),
        a dot on the ring at the grabbed point, and the angle turned."""
        r = self._ring
        if r is None:
            self.dial.visible = self.dial_dot.visible = self.dial_label.visible = False
            return
        c, _, u, w, rad = self.ring_frame(r["joint"])  # follows the pelvis on planted legs
        n_arc = self.dial.points.shape[0] - 1
        t0, turn = r["theta0"], r["applied"] - r["v0"]
        out = rad * 1.18  # outside the ring, so the body doesn't hide it

        def at(a, radius):
            return c + radius * (math.cos(a) * u + math.sin(a) * w)

        arc = [at(a, out) for a in np.linspace(t0, t0 + turn, n_arc + 1)]
        segs = [(at(t0, rad * 0.9), at(t0, rad * 1.35))] + list(zip(arc[:-1], arc[1:]))
        self.dial.points = np.asarray(segs, np.float32)
        self.dial_dot.position = at(t0 + turn, rad)
        self.dial_label.position = at(t0 + turn, rad * 1.45)
        self.dial_label.text = f"{math.degrees(turn):+.1f}°"
        self.dial.visible = self.dial_dot.visible = self.dial_label.visible = True

    def handle_gizmo(self, key: str, phase: str) -> None:
        """The pelvis gizmo: one drag gesture = one undo step (start -> update* -> end)."""
        with self._lock:
            if phase == "start":
                self._close_group()
                self.editor.begin_drag(defer_speed=True)
                self._dragging = key
            elif self._dragging == key:
                if phase == "end":  # same pose as the last update (viser docs): just close
                    self.editor.end_drag()  # (matches the motion's speed)
                    self._dragging = None
                    if self._drag_limited:
                        self._resend_handle()
                    self._drag_limited = False
                    self._after_edit()
                else:
                    self._apply_handle()

    def _resend_handle(self) -> None:
        """Push the pelvis gizmo back onto the robot after a limited drag (viser ignores server
        poses for a client mid-drag and drops writes equal to its stored value, so nudge)."""
        if not self.editable:
            return
        q = self.editor.keyframe_qpos(self.anchor_name, self.src_index)
        h = self.pelvis_gizmo
        h.position = q[0:3] + [0.0, 0.0, 1e-3]
        h.position = q[0:3]
        h.wxyz = q[3:7]

    def _apply_handle(self) -> None:
        if not self._require_editable():
            return
        h = self.pelvis_gizmo
        pos = np.asarray(h.position, dtype=float)
        quat = np.asarray(h.wxyz, dtype=float)
        name, idx = self.anchor_name, self.src_index
        reach = self._edit(lambda: self.editor.drag_pelvis(name, idx, pos, quat), record=False,
                           rerender_handles=False)
        if reach is not None and reach.limited:
            q = self.editor.keyframe_qpos(name, idx)
            h.position, h.wxyz = q[0:3], q[3:7]
            self._drag_limited = True
            self.message("Limit reached (leg length or joint limit): stopped at the closest "
                         "reachable pose.", "warn")

    # -- editing -------------------------------------------------------------------------------

    def _close_group(self) -> None:
        ended = self._group[0] if self._group is not None else ""
        if self._group is not None:
            self.editor.end_drag()
            self._group = None
        if ended.startswith("reshape:"):  # a Swing / Smooth drag ended: back to neutral
            self._reshape = None
            self._syncing, was = True, self._syncing
            try:
                self.gui_swing.value, self.gui_smooth.value = 100, 0
            finally:
                self._syncing = was

    def _edit(self, fn, *, group: str | None = None, record: bool = True,
              rerender_handles: bool = True):
        """Run an editor call, then refresh the view. Refusals show in the Pose folder."""
        with self._lock:
            if group is not None:  # slider: coalesce rapid updates into one undo step
                now = time.monotonic()
                if self._group is None or self._group[0] != group or \
                        now - self._group[1] > GROUP_IDLE_S:
                    self._close_group()
                    self.editor.begin_drag()
                    self._group_start = self.editor.keyframe_qpos(self.anchor_name,
                                                                  self.src_index)
                self._group = (group, now)
            elif record:
                self._close_group()
            try:
                result = fn()
            except EditError as e:
                self.last_edit_ok = False
                self.message(str(e), "err")
                self._sync_gui()
                return None
            self.last_edit_ok = True
            self.message("")
            self._after_edit(rerender_handles)
            return result

    def _after_edit(self, rerender_handles: bool = True) -> None:
        self._ensure_anchor()
        self.cycle = G.full_cycle(self.anchor, self.robot.mirror_pose)
        self.index = min(self.index, len(self.cycle) - 1)
        if self.view == "keyframe":
            self.phase = self.current.phase
        self._solve_wanted.set()
        self._render(update_handles=rerender_handles)

    def set_value(self, i: int, shown: float) -> None:
        """Slider i of the selection: a joint angle (°) or a pelvis offset (cm / °)."""
        if not self._require_editable():
            return
        key = self.slider_fields()[i][0]
        name, idx = self.anchor_name, self.src_index
        group = f"value:{key}:{idx}"
        if key in PELVIS_EDIT:
            value = shown / PELVIS_EDIT[key][1]
            reach = self._edit(lambda: self.editor.set_pelvis_field(name, idx, key, value),
                               group=group)
        else:
            self._edit(lambda: self.editor.set_joint(name, idx, key, math.radians(shown),
                                                     start=self._group_start),
                       group=group)
            reach = self.editor.last_reach if self.last_edit_ok else None
        if reach is not None and reach.limited:
            self.message("Limit reached: stopped at the closest reachable pose (joint limit, "
                         "leg length or floor).", "warn")

    def edit_timing(self, fn, key: str | None = None) -> None:
        """A stage-2 edit: apply it and preview the loop walking (like a test mode)."""
        self._edit(fn, group=key)
        if self.last_edit_ok and not self.playing:
            self.set_playing(True)

    def new_stride(self) -> None:
        self._edit(lambda: self.editor.new_stride(self.anchor_name))
        if self.last_edit_ok:
            self.show(0)
            self.message("New stride from standing. Pose Contact → Down → Passing → Up in "
                         "order: each starts as a copy of the one before (dashed in the bar). "
                         "Slide warnings are expected until the feet step.")

    def reshape(self, kind: str, percent: float) -> None:
        """Swing size / Smooth slider: change the selected parts in every pose, measured from
        the motion when the drag began (one undo step; the slider resets when it ends)."""
        name = self.anchor_name
        pm, jm, what = self.selection_masks()

        def fn():
            if self._reshape is None or self._reshape[0] != kind:
                self._reshape = (kind, copy.deepcopy(self.anchor))
            self.editor.reshape(name, kind, percent / 100.0, jm, pm, start=self._reshape[1])

        self._edit(fn, group=f"reshape:{kind}")
        if self.last_edit_ok:
            what = "the whole body" if what == "pose" else what
            self.message(f"{'Swing size' if kind == 'scale' else 'Smooth'} {percent:.0f}% on "
                         f"{what}, in every pose (both sides: the right step mirrors). Planted "
                         "feet stay put.")

    def selection_masks(self) -> tuple[np.ndarray, np.ndarray, str]:
        """(pelvis field mask, joint mask, description) of the selected parts; everything when
        nothing is selected."""
        if not self.selection:
            return np.ones(6, bool), np.ones(len(JOINT_NAMES), bool), "pose"
        pm = np.full(6, "pelvis" in self.selection)
        jm = np.zeros(len(JOINT_NAMES), bool)
        for g in self.selection - {"pelvis"}:
            jm[[JOINT_INDEX[j] for j in JOINT_GROUPS[g][0]]] = True
        return pm, jm, ", ".join(group_title(g).lower() for g in sorted(self.selection))

    def copy_pose(self) -> None:
        """Copy the selected parts (the whole pose when nothing is selected) of what's shown:
        a pose of either step, or the loop at the playhead."""
        with self._lock:
            if self.view == "keyframe":
                k = self.current
                pelvis, joints = k.pelvis.copy(), k.joints.copy()
                side = "right" if k.mirrored else "left"
                src = f"{POSE_TITLES.get(k.label, 'In-between')} ({side} step)"
            else:
                pelvis, joints = self.robot.pose_from_qpos(self.traj.qpos_at(self.phase))
                src = f"loop at φ {self.phase:.3f}"
            pm, jm, parts = self.selection_masks()
            self.clipboard = (pelvis, joints, pm, jm, f"{parts} of {src}")
            self.message(f"Copied {parts} of {src}.")
            self.notify(f"Copied {parts}", src)

    def paste(self) -> None:
        if self.clipboard is None:
            self.message("Nothing copied yet: show a pose and press ⧉ Copy (Ctrl+C).", "err")
            return
        if not self._require_editable():
            return
        pelvis, joints, pm, jm, what = self.clipboard
        name, idx = self.anchor_name, self.src_index
        reach = self._edit(lambda: self.editor.paste_pose(name, idx, pelvis, joints, pm, jm))
        if reach is None:
            return
        target = POSE_TITLES.get(self.anchor.keyframes[idx].label, "In-between")
        if reach.limited:
            self.message(f"Pasted {what} into {target} as far as the planted legs reach "
                         f"({reach.fraction:.0%}).", "warn")
        else:
            self.message(f"Pasted {what} into {target}.")
        self.notify("Pasted", f"{what} → {target}")

    def revert_pose(self) -> None:
        if not self._require_editable():
            return
        self._edit(lambda: self.editor.revert_pose(self.anchor_name, self.src_index))
        if self.last_edit_ok:
            self.message("Pose reverted to the default.")

    def select_pose(self, title: str) -> None:
        """Bar button: select a left-step pose by its button title."""
        titles = self.pose_buttons()
        if title in titles:
            self.show(titles.index(title))  # left-step keyframes come first in the cycle

    def add_inbetween(self) -> None:
        """In keyframe view: halfway to the next pose. Scrubbed: at the playhead."""
        n = len(self.anchor.keyframes)
        if self.view == "keyframe":
            src = self.src_index
            here = self.anchor.keyframes[src].phase
            nxt = self.anchor.keyframes[src + 1].phase if src + 1 < n else G.STEP_SPAN
            phase = round((here + nxt) / 2, 3)
            note = ""
        else:
            phase = round(self.phase % G.STEP_SPAN, 3)
            note = " (mirrored into the left step)" if self.phase >= G.STEP_SPAN else ""
        idx = self._edit(lambda: self.editor.add_keyframe(self.anchor_name, phase))
        if self.last_edit_ok:
            self.show(idx)
            self.message(f"Added in-between at φ = {phase:.3f}{note}.")

    def delete_inbetween(self) -> None:
        if not self._require_editable():
            return
        k = self.anchor.keyframes[self.src_index]
        if G.is_key_pose(k):
            self.message(f"{POSE_TITLES[k.label]} is a key pose; only in-betweens can be "
                         "deleted.", "err")
            return
        src = self.src_index
        self._edit(lambda: self.editor.delete_keyframe(self.anchor_name, src))
        if self.last_edit_ok:
            self.show(max(src - 1, 0))
            self.message("In-between deleted.")

    def move_pose(self, phase: float) -> None:
        """Move the shown left-step pose (key pose or in-between) along the step."""
        if not self._require_editable():
            return
        idx = self._edit(lambda: self.editor.move_keyframe(self.anchor_name, self.src_index,
                                                           phase))
        if self.last_edit_ok:
            self.show(idx)

    def _require_editable(self) -> bool:
        if self.editable:
            return True
        self.message("Pick a pose in the phase bar to edit it (the right step mirrors the "
                     "left one and is read-only).", "err")
        self._sync_gui()
        return False

    def undo(self) -> None:
        with self._lock:
            self._close_group()
            if self.editor.undo():
                self._after_edit()
                self.message("Undone.")

    def redo(self) -> None:
        with self._lock:
            self._close_group()
            if self.editor.redo():
                self._after_edit()
                self.message("Redone.")

    def save(self, path: str | None = None) -> None:
        with self._lock:
            self._close_group()
            try:
                p = self.editor.save(path or None)
            except (EditError, OSError) as e:
                self.message(f"Save failed: {e}", "err")
                return
            self.message(f"Saved {p}.")
            self._sync_gui()

    def load(self, path: str) -> None:
        with self._lock:
            self._close_group()
            try:
                self.editor.load(path)
            except (G.GaitValidationError, OSError, ValueError) as e:
                self.message(f"Load failed: {e}", "err")
                return
            self.index = 0
            self.set_anchor(self.walking_motion())
            note = f" Fixed: {'; '.join(self.editor.notes)}" if self.editor.notes else ""
            self.message(f"Loaded {path}.{note}", "warn" if note else "ok")

    # -- view state ----------------------------------------------------------------------------

    def walking_motion(self) -> str:
        """The motion you edit: a file may hold several (e.g. the default's 0 / 0.35 / 0.7
        m/s); Gait Studio edits the walking one (closest to WALK_SPEED) and generates the
        other speeds from it."""
        return min(self.gait.anchors, key=lambda a: abs(a.speed - WALK_SPEED)).name

    def set_anchor(self, name: str) -> None:
        with self._lock:
            self._close_group()
            self.anchor_name = name
            self._anchor_speed = self.anchor.speed
            self.view_speed = None
            self.cycle = G.full_cycle(self.anchor, self.robot.mirror_pose)
            self.index = min(self.index, len(self.cycle) - 1)
            if self.view == "keyframe":
                self.phase = self.current.phase
            self._on_traj_ready()

    def _ensure_anchor(self) -> None:
        """After undo / remove / load the edited motion may be gone: take the nearest speed."""
        names = [a.name for a in self.gait.anchors]
        if self.anchor_name not in names:
            near = min(self.gait.anchors, key=lambda a: abs(a.speed - self._anchor_speed))
            self.anchor_name = near.name
        self._anchor_speed = self.anchor.speed

    def make_feasible(self, max_joint_speed: float) -> None:
        self.message("Re-timing… (about a second)")
        summary = self._edit(lambda: self.editor.make_feasible(self.anchor_name,
                                                               max_joint_speed))
        if self.last_edit_ok and summary:
            self.show(self.index if self.view == "keyframe" and self.editable else 0)
            self.message(f"⚙ {summary} Walks at {self.anchor.speed:.2f} m/s now (↶ Undo to "
                         "go back).")

    def start_from_default(self) -> None:
        """Replace your motion's poses and timing with the default walk (one undo step)."""
        self._edit(lambda: self.editor.reset_motion(self.anchor_name))
        if self.last_edit_ok:
            self.show(0)
            self.message("Back to the default walk (↶ Undo to get yours back).")

    def watch(self, speed: float) -> None:
        """Play your motion at `speed`: itself at its own speed, else generated from it."""
        with self._lock:
            self._close_group()
            v = round(float(speed), 2)
            self.view_speed = None if abs(v - self.anchor.speed) <= 0.005 + 1e-9 else v
            self.set_playing(True)
            self._on_traj_ready()
            self.gui_pose.content = self._pose_header()  # the panel isn't redrawn while playing
            self._sync_gui()

    def step(self, delta: int) -> None:
        self.show((self.index + delta) % len(self.cycle))

    def show(self, index: int) -> None:
        """Show cycle keyframe `index` (pauses playback, moves the playhead to it)."""
        with self._lock:
            self._close_group()
            self.set_playing(False)
            self.view_speed = None  # poses are the edited motion's
            self.index = index
            self.view = "keyframe"
            self.phase = self.cycle[index].phase
            self._render()

    def seek(self, phase: float) -> None:
        """Show the processed loop at `phase` (playhead scrub)."""
        with self._lock:
            self.phase = phase % 1.0
            self.view = "trajectory"
            tr = self.traj
            self.travel = tr.speed / tr.cadence * self.phase
            self._render()

    def pause(self) -> None:
        """Stop playing and snap to the nearest *editable* pose (the playhead is mapped into the
        left step, which the right step mirrors), so its handles are there right away."""
        with self._lock:
            self.set_playing(False)
            q = self.phase % G.STEP_SPAN
            dist = [min(abs(k.phase - q), G.STEP_SPAN - abs(k.phase - q))
                    for k in self.anchor.keyframes]
            self.show(int(np.argmin(dist)))  # left-step keyframes come first in the cycle

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            self.playing = playing
            if playing:
                self._close_group()
                self.view = "trajectory"
            opts = TRANSPORT_PLAYING if playing else TRANSPORT
            if tuple(self.gui_transport.options) != opts:
                self.gui_transport.options = opts
            if playing:
                self._render()

    def tick(self, dt: float) -> None:
        """Advance playback by wall-clock dt (phase is integrated, contract A3)."""
        with self._lock:
            if self._group is not None and time.monotonic() - self._group[1] > GROUP_IDLE_S:
                self._close_group()
            if not self.playing:
                return
            tr = self.traj
            self.phase = (self.phase + tr.cadence * dt) % 1.0
            self.travel += tr.speed * dt
            self._render()

    def qpos_of(self, k: G.CycleKeyframe) -> np.ndarray:
        return self.robot.qpos_from_pose(k.pelvis, k.joints, base_x=0.0)  # treadmill frame

    def _sync_gui(self) -> None:
        """Push model + view state into the widgets (without firing their edit callbacks)."""
        k = self.current if self.cycle else None
        self._syncing = True
        try:
            name = self.editor.path.name if self.editor.path else "(unsaved)"
            self.gui_file.content = f"**{name}**" + (" • *modified*" if self.editor.dirty else "")
            buttons = tuple(self.pose_buttons())
            if tuple(self.gui_poses.options) != buttons:
                self.gui_poses.options = buttons
            if self.gui_phase.value != round(self.phase, 3):
                self.gui_phase.value = round(self.phase, 3)
            inbetween = self.editable  # any editable pose can be moved along the step
            if self.gui_ib_phase.visible != inbetween:
                self.gui_ib_phase.visible = inbetween
            if inbetween and self.gui_ib_phase.value != round(k.phase, 3):
                self.gui_ib_phase.value = round(k.phase, 3)

            v0 = self.anchor.speed
            top = self.editor.latest_top_speed(self.anchor_name)
            hi = round(max(top[0] if top is not None else v0, 0.01), 2)  # 0.01 grid
            why = {"joints": f"faster, a joint would pass {self.gui_max_vel.value:g} rad/s",
                   "reach": "faster, the legs can't reach the longer steps",
                   "range": "the generated range"}.get(top[1] if top else "", "")
            if (self.gui_watch.min, self.gui_watch.max) != (0.0, hi):
                self.gui_watch.min, self.gui_watch.max = 0.0, hi
            self.gui_watch.disabled = v0 < MIN_STRIDE_SPEED
            motion = (f"Your motion walks at **{v0:.2f} m/s**, "
                      f"{round(self.anchor.cadence * 120)} steps/min. Speeds from 0 to "
                      f"**{hi:.2f} m/s** are generated from it" + (f" ({why})" if why else "")
                      + "." if v0 >= MIN_STRIDE_SPEED else
                      "Your motion steps in place (0 m/s). Give the steps some length (move "
                      "the feet fore-aft) to generate walking speeds.")
            if self.gui_motion.content != motion:
                self.gui_motion.content = motion
            watch = round(self.view_speed if self.view_speed is not None else self.anchor.speed,
                          2)
            if self.gui_watch.value != watch:
                self.gui_watch.value = watch
            a, t = self.anchor, self.anchor.timing
            for h, v in ((self.gui_steps, round(a.cadence * 120)),
                         (self.gui_ground, round(t.liftoff * 100, 1)),
                         (self.gui_roll, round(self.editor.roll_amount(t) * 100))):
                if h.value != v:
                    h.value = v
            info = (f"Walks at **{a.speed:.2f} m/s** (from its steps) · "
                    f"step length **{a.stride / 2 * 100:.0f} cm** · "
                    f"{1 / (2 * a.cadence):.2f} s per step · both feet down "
                    f"{t.double_support * 200:.0f}% of the time")
            if self.gui_timing_info.content != info:
                self.gui_timing_info.content = info
            if self.selected is None:
                sel = ("*Click a body part to edit its joints. Shift+click or Shift+drag a box "
                       "to select several (⧉ Copy copies only those; nothing selected copies "
                       "the whole pose).*")
            else:
                others = sorted(self.selection - {self.selected})
                sel = f"**{group_title(self.selected)}**" + (
                    f" (+ {', '.join(group_title(g).lower() for g in others)})" if others else
                    "") + " · circle a ring like a dial to turn one joint"
                side = next((x for x in SIDES if self.selected.startswith(x)), None)
                part = self.selected.split("_")[-1]
                if self.editable and side and part in ("hip", "knee", "ankle") and \
                        side in self.editor.stance_sides(self.anchor_name, self.src_index):
                    other = "right" if side == "left" else "left"
                    in_air = other not in self.editor.stance_sides(self.anchor_name,
                                                                   self.src_index)
                    sel += (f"  \n*This leg is planted: its foot stays put and the body moves "
                            "instead." + (f" The {other} leg is the one in the air.*" if in_air
                                          else "*"))
            near = self.joints_at_limit()
            if near:
                sel += "  \n⚠ *at its limit (red): " + ", ".join(
                    n.removesuffix("_joint").replace("_", " ") for n in near) + "*"
            if self.gui_sel.content != sel:
                self.gui_sel.content = sel
            fields = self.slider_fields()
            for i, sl in enumerate(self.gui_vals):
                if i >= len(fields):
                    if sl.visible:
                        sl.visible = False
                    continue
                key, label = fields[i]
                if key in PELVIS_EDIT:
                    _, scale, lo, hi, step = PELVIS_EDIT[key]
                    v = None if k is None else round(k.pelvis[PELVIS_FIELDS.index(key)] * scale, 1)
                else:
                    j = JOINT_INDEX[key]
                    lo, hi = (round(float(x), 1) for x in np.degrees(self.robot.soft_range[j]))
                    step = 0.5
                    v = None if k is None else round(math.degrees(k.joints[j]), 1)
                if sl.label != label:
                    sl.label = label
                if (sl.min, sl.max, sl.step) != (lo, hi, step):
                    sl.min, sl.max, sl.step = lo, hi, step
                if v is not None and sl.value != min(max(v, lo), hi):
                    sl.value = min(max(v, lo), hi)
                if sl.disabled != (not self.editable):
                    sl.disabled = not self.editable
                if not sl.visible:
                    sl.visible = True
        finally:
            self._syncing = False

    def _draw_bar(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and self.playing and now - self._bar_drawn < 1.0 / BAR_FPS:
            return
        self._bar_drawn = now
        sel = self.index if self.view == "keyframe" else None
        following = frozenset(i for i, k in enumerate(self.anchor.keyframes) if k.follows)
        html = timeline_html(self.cycle, self.shown_timing, sel, self.phase, following,
                             self._harsh_spans)
        for h in (self.gui_timeline, self.gui_timeline2):
            if h.content != html:
                h.content = html
        self._set(self.gui_phase, round(self.phase, 3))

    def _pose_header(self) -> str:
        if self.view == "trajectory" and self.view_speed is not None:
            v = self.view_speed
            return (f"**Watching {v:.2f} m/s** · generated from your {self.anchor.speed:.2f} "
                    "m/s motion (read-only). Pick a pose in the bar to go back to editing.")
        if self.view == "trajectory":
            what = "Playing" if self.playing else "Scrubbing"
            return f"**{what}** φ {self.phase:.3f} · pick a pose in the phase bar to edit"
        k = self.current
        name = POSE_TITLES.get(k.label, "In-between")
        if k.mirrored:
            return (f"**Right {name}** φ {k.phase:.3f}: mirror of the left step "
                    "(read-only; ⧉ Copy works)")
        feet = []
        for s in SIDES:
            c = G.contact_state(self.anchor.timing, k.phase, s)
            feet.append(f"{s[0].upper()} foot {'planted' if c.in_contact else 'in the air'}")
        out = f"**{name}** φ {k.phase:.3f} · {' · '.join(feet)}"
        if self.editor.follows(self.anchor_name, self.src_index):
            prev = self.anchor.keyframes[self.src_index - 1]
            out += (f"  \n↪ *Copy of {POSE_TITLES.get(prev.label, 'the in-between')} until you "
                    "edit it.*")
        return out

    # -- background solve ----------------------------------------------------------------------

    def _solver_loop(self) -> None:
        while not self._stop.is_set():
            if not self._solve_wanted.wait(timeout=0.2):
                continue
            self._solve_wanted.clear()
            name = self.anchor_name
            version, anchor = self.editor.snapshot(name)
            try:
                tr = anchor_trajectory(self.robot, anchor, ik=LimbIK(self.robot))
            except Exception as e:  # noqa: BLE001  keep editing alive, report
                print(f"[gait-studio] solve error: {e!r}")
                continue
            self.editor.store_trajectory(name, version, tr)
            with self._lock:
                if name == self.anchor_name:
                    self._on_traj_ready()
            if not self._solve_wanted.is_set():  # (not while edits keep coming)
                try:
                    self.editor.top_speed(name, self.gui_max_vel.value)
                except Exception as e:  # noqa: BLE001
                    print(f"[gait-studio] top speed error: {e!r}")
                with self._lock:
                    if name == self.anchor_name and not self.playing:
                        self._sync_gui()

    def _on_traj_ready(self) -> None:
        with self._lock:
            tr = self.traj
            warns = tr.diagnostics.warnings()
            h = harshness(tr, self.gui_max_vel.value)
            vmax = self.gui_max_vel.value
            self._harsh_spans = harsh_spans(h.level, h.joint, h.vel, h.acc, tr.phase, vmax)
            worst = max(self._harsh_spans, key=lambda s: s[2], default=None)
            if worst is not None and worst[2] >= 1.0:
                at = worst[4]
                before = max((k for k in self.cycle if k.phase <= at), key=lambda k: k.phase,
                             default=self.cycle[-1])
                after = min((k for k in self.cycle if k.phase > at), key=lambda k: k.phase,
                            default=self.cycle[0])
                name = lambda k: POSE_TITLES.get(k.label, "the in-between")  # noqa: E731
                fix = ("⚙ Make feasible slows the steps to fit, or make that swing smaller "
                       "(Swing size)" if worst[5] == "fast" else
                       "select that part and use Smooth, or give it more time (move the poses "
                       "apart)")
                warns.append(f"{'Too fast' if worst[5] == 'fast' else 'Jerky'} (red in the "
                             f"phase bar): {worst[3]}, between {name(before)} and "
                             f"{name(after)}: {fix}.")
            self._draw_bar(force=True)
            self.gui_warn.content = "".join(f'<p class="gs-warn">⚠ {w}</p>' for w in warns)
            self._rebuild_paths()
            self._render()

    # -- rendering -----------------------------------------------------------------------------

    def _rebuild_paths(self) -> None:
        for h in self._paths.values():
            h.remove()
        self._paths.clear()
        tr = self.traj
        for k, side in enumerate(SIDES):
            pts = tr.foot_pos[:, k].copy()
            segs = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)
            colors = np.where(tr.contact[:, k][:, None, None], PATH_STANCE_COLOR,
                              PATH_SWING_COLOR[side]).astype(np.uint8)
            colors = np.broadcast_to(colors, segs.shape).copy()
            self._paths[side] = self.server.scene.add_line_segments(
                f"/paths/{side}", points=segs.astype(np.float32), colors=colors, thickness=3.0,
                thickness_units="screen")

    def _render(self, update_handles: bool = True) -> None:
        with self._lock:
            if not self.cycle:
                return
            if self.view == "keyframe":
                phase, qpos = self.current.phase, self.qpos_of(self.current)
            else:
                phase = self.phase
                qpos = self.traj.qpos_at(phase)
            self.data.qpos[:] = qpos
            self.data.qvel[:] = 0
            mujoco.mj_forward(self.robot.model, self.data)
            self.scene.update_from_mjdata(self.data)
            self.stripes.position = (-(self.travel % STRIPE_SPACING), 0.0, 0.0)

            for s in SIDES:
                c = G.contact_state(self.shown_timing, phase, s)
                m = self.contact_markers[s]
                m.visible = c.in_contact
                if c.in_contact:
                    m.position = self.robot.foot_pivot_world(self.data, s, c.pivot)

            self._draw_bar()
            self._render_edit_widgets(update_handles)
            if self.playing:
                return  # the side panel doesn't change while playing
            self.gui_pose.content = self._pose_header()
            self._sync_gui()

    def joints_at_limit(self) -> list[str]:
        """Joints of the shown pose within LIMIT_MARGIN of a soft limit (keyframe view)."""
        if self.view != "keyframe":
            return []
        q = self.data.qpos[self.robot.qpos_adr]
        lo, hi = self.robot.soft_range.T
        near = (q - lo < LIMIT_MARGIN) | (hi - q < LIMIT_MARGIN)
        return [JOINT_NAMES[i] for i in np.flatnonzero(near)]

    def _render_highlights(self) -> None:
        """Orange: the selected parts. Red: links whose joint sits at a limit."""
        sel = set()
        if self.view == "keyframe":
            for g in self.selection:
                sel |= self._group_bodies.get(g, set())
        limits = {int(self._joint_body[JOINT_INDEX[n]]) for n in self.joints_at_limit()}
        for skin, bodies in ((self.highlight, sel), (self.limit_skin, limits)):
            if skin._shown != bodies:
                skin.show_bodies(bodies)
            if bodies:
                skin.set_qpos(self.data.qpos)

    def _render_edit_widgets(self, update_handles: bool) -> None:
        """Only the active part's controls: its joint rings (locked onto the joints, so they
        follow every edit), or the pelvis gizmo."""
        self._render_highlights()
        editing = self.editable
        show_pelvis = editing and self.selected == "pelvis"
        if self.pelvis_gizmo.visible != show_pelvis:
            self.pelvis_gizmo.visible = show_pelvis
        if show_pelvis and update_handles and self._dragging != "pelvis":
            self.pelvis_gizmo.position = self.data.qpos[0:3]
            self.pelvis_gizmo.wxyz = self.data.qpos[3:7]
        active = (set(JOINT_GROUPS[self.selected][0])
                  if editing and self.selected in JOINT_GROUPS else set())
        m = self.robot.model
        center = self.ring_center(self.selected) if active else None
        for j, h in self.rings.items():
            on = j in active
            if h.visible != on:
                h.visible = on
            if on:
                h.position = center
                h.wxyz = _quat_z_to(self.data.xaxis[m.joint(j).id])
        if self._ring is not None:
            self._draw_dial()
        self.push_ring_outlines()  # the page grabs rings by these outlines

    # -- lifecycle -----------------------------------------------------------------------------

    def _loop(self) -> None:
        last = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            dt, last = now - last, now
            try:
                self.tick(dt)
            except Exception as e:  # noqa: BLE001  keep the server alive
                print(f"[gait-studio] playback error: {e!r}")
                self.set_playing(False)
            time.sleep(max(0.0, 1.0 / FPS - (time.perf_counter() - now)))

    def run(self) -> None:
        print(f"G1 Gait Studio running at http://localhost:{self.server.get_port()}  "
              "(Ctrl+C to quit)", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self.server.stop()


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-studio", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gait", default=str(DEFAULT_PATH), help="gait.yaml to open")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ui-scale", type=float, default=1.2,
                    help="side panel scale (1 = viser default)")
    args = ap.parse_args()
    App(args.gait, port=args.port, ui_scale=args.ui_scale).run()


if __name__ == "__main__":
    main()
