"""Gait editing model (Goal 3). Headless and testable; the viewer only calls into this.

Rules (follow from contracts A5, A6 and A8):
- Only authored left-step keyframes (phase in [0, 0.5)) are edited. Mirrored keyframes are
  read-only views of their source.
- A foot is editable in a keyframe if it is in swing there, or if the keyframe sits exactly at
  that foot's touchdown (that pose defines where the foot lands). In every other stance
  keyframe the engine's pivot lock decides the foot, so its handle is locked.
- Each step has the four key poses (contact, down, passing, up). Their phases come from the
  contact timing (`gait.key_pose_phases`) and follow every timing edit; they can't be deleted
  or moved. Extra keyframes ("in-betweens") can be added, moved and deleted freely.
- A keyframe marked `follows` (every pose of a new stride but Contact) copies the previous
  keyframe, re-planted, after every edit, until it's edited itself: each pose starts where the
  one before it ended.
- Every edit is validated; a failed edit leaves the gait untouched. Each call is one undo step,
  except a drag (begin_drag ... end_drag), which is one step in total.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import threading
from pathlib import Path

import mujoco
import numpy as np

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.engine import (FootPose, Trajectory, anchor_signals, anchor_trajectory,
                                blend_anchors,
                                blend_signals, lift_above_floor, matched_speed,
                                motion_at_speed, speed_trajectory, top_speed)
from gait_studio.g1 import (FOOT_BODY, HAND_SITE, JOINT_GROUPS, JOINT_INDEX, LEG_JOINTS,
                            PELVIS_FIELDS, SIDES)
from gait_studio.gait import (INBETWEEN_LABEL, KEY_POSES, Anchor, Gait, GaitValidationError,
                              Keyframe, Timing, is_key_pose, key_pose_phases)
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot, quat_from_rpy, rpy_from_quat

UNDO_LIMIT = 200
PHASE_RES = 1e-3
ROLL_MAX = (0.2, 0.35)  # rad: heel strike / toe off at full heel-toe roll
# The Style panel's values (see GaitEditor.style_values / set_style).
STYLE_KEYS = {"height": "Height", "lean": "Lean", "knee_lift": "Knee lift",
              "heel_kick": "Heel kick", "arms": "Arm swing", "elbows": "Elbows",
              "bounce": "Bounce", "sway": "Sway", "step_length": "Step length",
              "step_time": "Step time"}
FRAME_SNAP = 0.006  # a frame this close (phase) to a key pose is that pose (no in-between)
REACH_TOL = 2e-4  # m (orientation counted as 0.1 m/rad): edits stop where IK can't follow


@dataclasses.dataclass
class Reach:
    """How far a drag got: fraction of the requested move (1 = all of it) and IK error."""

    fraction: float
    error: float

    @property
    def limited(self) -> bool:
        return self.fraction < 0.999


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q1 = q1 if np.dot(q0, q1) >= 0 else -q1
    dot = min(1.0, float(np.dot(q0, q1)))
    th = np.arccos(dot)
    if th < 1e-6:
        q = (1 - t) * q0 + t * q1
    else:
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class EditError(ValueError):
    """An edit was refused (the gait is unchanged)."""


@dataclasses.dataclass
class FootEditability:
    editable: bool
    reason: str


class GaitEditor:
    def __init__(self, robot: Robot, gait: Gait, path: str | Path | None = None,
                 ik: LimbIK | None = None):
        self.robot = robot
        self.ik = ik or LimbIK(robot)
        self.gait = gait
        self.path = Path(path) if path else None
        self._undo: list[Gait] = []
        self._redo: list[Gait] = []
        self._in_drag = False
        self.dirty = False  # unsaved changes
        self._speed_stale: set[str] = set()  # motions edited during a drag (speed not matched)
        self._defer_speed = False
        self.version: dict[str, int] = {a.name: 0 for a in gait.anchors}
        self._traj: dict[str, tuple[int, Trajectory]] = {}
        self.gait_version = 0  # bumped by every change to any motion
        self._speed_traj: dict = {}
        self._speed_ik = LimbIK(robot)  # for generating speeds (own scratch data)
        self._top: dict = {}
        self._data = robot.new_data()
        self.lock = threading.RLock()
        self.notes: list[str] = []  # what normalising a loaded file changed
        self.auto_plant = True  # keep stance feet on the floor through every pose edit
        # Playback locks planted feet to the ground (legs IK-solved), so they never slide.
        # Off: the poses play exactly as authored and slides are reported.
        self._lock_feet = False
        self.last_reach = Reach(1.0, 0.0)
        self._reference: Gait | None = None  # the default gait, for "revert"
        self._ref_traj: dict = {}
        self._normalise()

    @classmethod
    def open(cls, robot: Robot, path: str | Path, ik: LimbIK | None = None) -> GaitEditor:
        return cls(robot, G.load(path), path, ik)

    # -- key poses -----------------------------------------------------------------------------

    def _snap_key_poses(self, a: Anchor, old: Timing | None = None) -> None:
        """Put key poses at their timing-derived phases (refuse if a keyframe is there).

        With `old` (a timing edit), only key poses still where the old timing put them move:
        one you moved yourself on the timeline stays where you put it."""
        target = key_pose_phases(a.timing)
        before = key_pose_phases(old) if old is not None else None
        moved = []
        for k in a.keyframes:
            if is_key_pose(k) and (before is None or
                                   abs(k.phase - before[k.label]) < PHASE_RES / 2):
                k.phase = target[k.label]
                moved.append(k)
        # An in-between (e.g. a filmstrip frame) a key pose lands on gives way to it.
        a.keyframes = [k for k in a.keyframes if is_key_pose(k) or not any(
            abs(k.phase - m.phase) < PHASE_RES / 2 for m in moved)]
        for k in a.keyframes:
            if any(k is m for m in moved):
                continue
            for m in moved:
                if abs(k.phase - m.phase) < PHASE_RES / 2:
                    raise EditError(f"this timing puts the {m.label} pose on the "
                                    f"{'in-between' if not is_key_pose(k) else k.label} at "
                                    f"φ = {k.phase:.3f}; move that one first")
        self._check_key_order(a)

    @staticmethod
    def _check_key_order(a: Anchor) -> None:
        order = [k.label for k in sorted(a.keyframes, key=lambda k: k.phase) if is_key_pose(k)]
        if order != [lbl for lbl in KEY_POSES if lbl in order]:
            raise EditError("key poses stay in order: Contact, Down, Passing, Up")

    def _normalise(self) -> None:
        """Make every anchor carry the four key poses (on open/load). Missing ones are added
        at their timing phases; ones present stay where they are (you may have moved them)."""
        self.notes = []
        for a in self.gait.anchors:
            have = {k.label for k in a.keyframes if is_key_pose(k)}
            missing = [lbl for lbl in KEY_POSES if lbl not in have]
            if missing:
                traj = anchor_trajectory(self.robot, a, ik=self.ik)
                phases = key_pose_phases(a.timing)
                for lbl in missing:
                    a.keyframes = [k for k in a.keyframes
                                   if abs(k.phase - phases[lbl]) >= PHASE_RES / 2]
                    pelvis, joints = self.robot.pose_from_qpos(traj.qpos_at(phases[lbl]))
                    a.keyframes.append(Keyframe(phases[lbl], pelvis, joints, lbl))
                self.notes.append(f"{a.title}: added key pose(s) {', '.join(missing)} from the "
                                  "loop")
            a.keyframes.sort(key=lambda k: k.phase)
            try:
                self._check_key_order(a)
            except EditError:
                self._snap_key_poses(a)
                self.notes.append(f"{a.title}: key poses were out of order; put back at their "
                                  "timing phases")
        if len({a.created for a in self.gait.anchors}) < len(self.gait.anchors):
            for i, a in enumerate(self.gait.anchors):
                a.created = i
        for a in self.gait.anchors:
            before = a.speed
            self._match_speed(a)
            if abs(a.speed - before) > 0.01:
                self.notes.append(f"the motion saved at {G.speed_title(before)} walks at "
                                  f"{a.title}: speed matched to its poses")
        self._sort_anchors()
        G.validate(self.gait)
        if self.notes:
            self.dirty = True

    @property
    def lock_feet(self) -> bool:
        return self._lock_feet

    @lock_feet.setter
    def lock_feet(self, on: bool) -> None:
        with self.lock:
            if bool(on) != self._lock_feet:
                self._lock_feet = bool(on)
                self._traj.clear()  # every loop is solved again
                for n in self.version:
                    self.version[n] += 1

    def key_pose_index(self, name: str, label: str) -> int:
        return next(i for i, k in enumerate(self.keyframes(name)) if k.label == label)

    # -- queries -------------------------------------------------------------------------------

    def anchor(self, name: str) -> Anchor:
        return self.gait.anchor(name)

    def keyframes(self, name: str) -> list[Keyframe]:
        return self.anchor(name).keyframes  # kept sorted by phase

    def keyframe(self, name: str, idx: int) -> Keyframe:
        return self.keyframes(name)[idx]

    def keyframe_qpos(self, name: str, idx: int) -> np.ndarray:
        k = self.keyframe(name, idx)
        return self.robot.qpos_from_pose(k.pelvis, k.joints, base_x=0.0)  # treadmill frame

    def foot_editability(self, name: str, idx: int, side: str) -> FootEditability:
        a, k = self.anchor(name), self.keyframe(name, idx)
        c = G.contact_state(a.timing, k.phase, side)
        if not c.in_contact:
            return FootEditability(True, "swing")
        if c.local_phase < PHASE_RES / 2:
            return FootEditability(True, "touchdown: sets where this foot lands")
        return FootEditability(False, f"stance ({c.pivot}): placed by the foot lock")

    def trajectory(self, name: str) -> Trajectory:
        """Up-to-date trajectory (computed synchronously if stale)."""
        with self.lock:
            v = self.version[name]
            cached = self._traj.get(name)
            if cached and cached[0] == v:
                return cached[1]
            anchor = copy.deepcopy(self.anchor(name))
        traj = anchor_trajectory(self.robot, anchor, ik=LimbIK(self.robot),
                                 plant_feet=self.lock_feet)
        self.store_trajectory(name, v, traj)
        return traj

    def speed_trajectory(self, speed: float) -> Trajectory:
        """The motion at any speed, interpolated between the anchors (cached per speed)."""
        speed = round(float(speed), 3)
        with self.lock:
            cached = self._speed_traj.get(speed)
            if cached and cached[0] == self.gait_version:
                return cached[1]
            version, anchors = self.gait_version, copy.deepcopy(self.gait.anchors)
        traj = speed_trajectory(self.robot, anchors, speed)
        with self.lock:
            if len(self._speed_traj) > 64:
                self._speed_traj.clear()
            self._speed_traj[speed] = (version, traj)
        return traj

    def motion_at_speed(self, name: str, speed: float, stand_still: bool = True) -> Trajectory:
        """Motion `name` generated at any speed (same style, stride scaled, legs re-solved;
        standing still at 0 m/s unless `stand_still` is off); cached per (version, speed).
        At the motion's own speed it is the motion itself."""
        speed = round(float(speed), 3)
        with self.lock:
            key = (name, speed, stand_still, self.lock_feet)
            cached = self._speed_traj.get(key)
            if cached and cached[0] == self.version[name]:
                return cached[1]
            version, anchor = self.version[name], copy.deepcopy(self.anchor(name))
        if abs(speed - anchor.speed) < 1e-9:
            traj = self.trajectory(name)
        else:
            traj = motion_at_speed(self.robot, anchor, speed, ik=self._speed_ik,
                                   stand_still=stand_still, plant_feet=self.lock_feet)
        with self.lock:
            if len(self._speed_traj) > 64:
                self._speed_traj.clear()
            self._speed_traj[key] = (version, traj)
        return traj

    def top_speed(self, name: str, max_joint_speed: float | None = None) -> tuple[float, str]:
        """(fastest speed generated from motion `name`, "reach" | "joints" | "range"): before
        its feet slide or a joint passes `max_joint_speed`. Cached per version and limit;
        ~0.5 s to find."""
        with self.lock:
            cached = self._top.get((name, max_joint_speed))
            if cached and cached[0] == self.version[name]:
                return cached[1]
            version, anchor = self.version[name], copy.deepcopy(self.anchor(name))
        top = top_speed(self.robot, anchor, ik=LimbIK(self.robot),
                        max_joint_speed=max_joint_speed)
        with self.lock:
            self._top[(name, max_joint_speed)] = (version, top)
            self._top[(name, "latest")] = (version, top)
        return top

    def latest_top_speed(self, name: str) -> tuple[float, str] | None:
        """The last top speed found (maybe for an older version), without computing."""
        cached = self._top.get((name, "latest"))
        return cached[1] if cached else None

    @property
    def speed_range(self) -> tuple[float, float]:
        active = blend_anchors(self.gait.anchors)
        return active[0].speed, active[-1].speed

    def anchor_at(self, speed: float) -> str | None:
        """The motion used at this speed (within 5 mm/s), if any."""
        return next((a.name for a in blend_anchors(self.gait.anchors)
                     if abs(a.speed - speed) <= 0.005 + 1e-9), None)  # 0.01 slider grid

    def latest_trajectory(self, name: str) -> tuple[Trajectory | None, bool]:
        """(most recent trajectory, is_current) without computing."""
        with self.lock:
            cached = self._traj.get(name)
            if cached is None:
                return None, False
            return cached[1], cached[0] == self.version[name]

    def snapshot(self, name: str) -> tuple[int, Anchor]:
        with self.lock:
            return self.version[name], copy.deepcopy(self.anchor(name))

    def store_trajectory(self, name: str, version: int, traj: Trajectory) -> None:
        with self.lock:
            cached = self._traj.get(name)
            if cached is None or version >= cached[0]:
                self._traj[name] = (version, traj)

    # -- transactions / undo -------------------------------------------------------------------

    @contextlib.contextmanager
    def _edit(self, name: str | None):
        """Apply an edit atomically: validate, or roll back and raise EditError."""
        with self.lock:
            before = copy.deepcopy(self.gait)
            try:
                yield
                for a in self.gait.anchors:
                    a.keyframes.sort(key=lambda k: k.phase)
                    if name is None or a.name == name:
                        self._propagate(a)
                        if self._in_drag and self._defer_speed:  # once, at the drag end
                            self._speed_stale.add(a.name)
                        else:
                            self._match_speed(a)
                self._sort_anchors()
                G.validate(self.gait)
            except (GaitValidationError, EditError) as e:
                self.gait = before
                raise EditError(str(e)) from None
            if not self._in_drag:
                self._push_undo(before)
            self.dirty = True
            for a in self.gait.anchors if name is None else [self.anchor(name)]:
                self.version[a.name] = self.version.get(a.name, 0) + 1
            self.gait_version += 1

    def _match_speed(self, a: Anchor) -> None:
        """A motion walks at the speed its poses step at (how fast the planted feet move back
        under the body); edits to poses, timing or cadence change it."""
        a.speed = round(matched_speed(self.robot, a), 3)

    def _sort_anchors(self) -> None:
        self.gait.anchors.sort(key=lambda a: (a.speed, a.created))

    def ignored(self, name: str) -> bool:
        """True if another (older) motion walks at the same speed, so this one isn't used for
        the speeds in between (until its steps give it a speed of its own)."""
        return all(a.name != name for a in blend_anchors(self.gait.anchors))

    def _propagate(self, a: Anchor) -> None:
        """Following keyframes take the previous keyframe's pose (stance feet re-planted)."""
        kfs = a.keyframes
        for i in range(1, len(kfs)):
            k = kfs[i]
            if not k.follows:
                continue
            k.pelvis, k.joints = kfs[i - 1].pelvis.copy(), kfs[i - 1].joints.copy()
            if self.auto_plant:
                q0 = self.robot.qpos_from_pose(k.pelvis, k.joints)
                q, _ = self._plant(a.timing, k.phase, q0.copy(), q0,
                                   self._contact_sides(a.timing, k.phase))
                k.pelvis, k.joints = self.robot.pose_from_qpos(q)

    def _push_undo(self, state: Gait) -> None:
        self._undo.append(state)
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

    def begin_drag(self, defer_speed: bool = False) -> None:
        """Start one undo step for many edits. `defer_speed`: match the motion's speed when
        the drag ends instead of on every edit (~13 ms each; for pointer drags)."""
        with self.lock:
            if not self._in_drag:
                self._push_undo(copy.deepcopy(self.gait))
                self._drag_base = self._undo[-1]  # the motion when the step began
                self._in_drag = True
                self._defer_speed = defer_speed

    def end_drag(self) -> None:
        with self.lock:
            self._in_drag = False
            stale, self._speed_stale = self._speed_stale, set()
            changed = False
            for a in self.gait.anchors:
                if a.name in stale:
                    before = a.speed
                    self._match_speed(a)
                    if a.speed != before:
                        self.version[a.name] = self.version.get(a.name, 0) + 1
                        changed = True
            if changed:
                self._sort_anchors()
                self.gait_version += 1

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        return self._swap(self._undo, self._redo)

    def redo(self) -> bool:
        return self._swap(self._redo, self._undo)

    def _swap(self, src: list[Gait], dst: list[Gait]) -> bool:
        with self.lock:
            if not src:
                return False
            dst.append(copy.deepcopy(self.gait))
            self.gait = src.pop()
            self.dirty = True
            for a in self.gait.anchors:
                self.version[a.name] = self.version.get(a.name, 0) + 1
            self.gait_version += 1
            return True

    # -- keyframe edits ------------------------------------------------------------------------

    def _check_new_phase(self, name: str, phase: float, ignore: int | None = None) -> float:
        phase = round(float(phase), 3)  # PHASE_RES grid
        if not (0.0 <= phase < G.STEP_SPAN):
            raise EditError(f"phase must be in [0, 0.5) (the left step), got {phase:.3f}")
        for i, k in enumerate(self.keyframes(name)):
            if i != ignore and abs(k.phase - phase) < PHASE_RES / 2:
                raise EditError(f"a keyframe already exists at φ = {phase:.3f}")
        return phase

    def add_keyframe(self, name: str, phase: float, label: str = INBETWEEN_LABEL) -> int:
        """New keyframe at `phase`, posed from the current (foot-locked) loop. Returns index."""
        traj = self.trajectory(name)
        if label in KEY_POSES:
            raise EditError(f"'{label}' is a key pose name; key poses are placed by the timing")
        with self._edit(name):
            phase = self._check_new_phase(name, phase)
            qpos = traj.qpos_at(phase)
            pelvis, joints = self.robot.pose_from_qpos(qpos, base_x=0.0)
            k = Keyframe(phase=phase, pelvis=pelvis, joints=joints, label=label)
            self.keyframes(name).append(k)
        return self._index_of(name, k)

    @staticmethod
    def frame_phases(n: int) -> list[float]:
        """The phases of a filmstrip of n frames: the left step (the one you edit; the right
        step mirrors it) split into n even time steps."""
        return [round(i * G.STEP_SPAN / n, 3) for i in range(n)]

    def add_frames(self, name: str, phases: list[float]) -> list[int]:
        """Add a pose (an in-between, fixed at its time) at each of these phases, posed as the
        motion passes through them; phases that already hold a pose (or are within
        FRAME_SNAP of a key pose) are skipped. One undo step. Returns the new poses' indices."""
        a = self.anchor(name)
        todo = []
        for ph in sorted({round(float(p), 3) for p in phases}):
            if not (0.0 <= ph < G.STEP_SPAN):
                raise EditError(f"phase must be in [0, 0.5) (the left step), got {ph:.3f}")
            near = [min(abs(k.phase - ph), G.STEP_SPAN - abs(k.phase - ph))
                    for k in a.keyframes]
            if any(d < PHASE_RES / 2 or (d <= FRAME_SNAP and is_key_pose(k))
                   for d, k in zip(near, a.keyframes)):
                continue
            todo.append(ph)
        if not todo:
            return []
        traj = self.trajectory(name)
        new = []
        with self._edit(name):
            for ph in todo:
                pelvis, joints = self.robot.pose_from_qpos(traj.qpos_at(ph), base_x=0.0)
                k = Keyframe(phase=ph, pelvis=pelvis, joints=joints, label=INBETWEEN_LABEL)
                self.keyframes(name).append(k)
                new.append(k)
        return [self._index_of(name, k) for k in new]

    def delete_keyframe(self, name: str, idx: int) -> None:
        with self._edit(name):
            kfs = self.keyframes(name)
            if is_key_pose(kfs[idx]):
                raise EditError(f"the {kfs[idx].label} key pose can't be deleted "
                                "(only in-betweens can)")
            kfs.pop(idx)

    def move_keyframe(self, name: str, idx: int, phase: float) -> int:
        """Move a keyframe along the step. Key poses keep their order (Contact, Down, Passing,
        Up); its pose is unchanged (stance feet re-planted for the new phase)."""
        k = self.keyframe(name, idx)
        with self._edit(name):
            k.phase = self._check_new_phase(name, phase, ignore=idx)
            self._check_key_order(self.anchor(name))
            k.follows = False
            q0 = self.keyframe_qpos(name, self._index_of(name, k))
            if self.auto_plant:  # the feet planted there may differ
                a = self.anchor(name)
                q, _ = self._plant(a.timing, k.phase, q0.copy(), q0,
                                   self._contact_sides(a.timing, k.phase))
                k.pelvis, k.joints = self.robot.pose_from_qpos(q)
        return self._index_of(name, k)

    def set_label(self, name: str, idx: int, label: str) -> None:
        label = label.strip()
        with self._edit(name):
            k = self.keyframe(name, idx)
            if is_key_pose(k) or label in KEY_POSES:
                raise EditError("key poses keep their names")
            k.label = label

    def _index_of(self, name: str, k: Keyframe) -> int:
        return next(i for i, kk in enumerate(self.keyframes(name)) if kk is k)

    # -- pose edits ----------------------------------------------------------------------------

    def stance_sides(self, name: str, idx: int) -> list[str]:
        """Feet in contact at this keyframe (their legs are set by pelvis + planted foot)."""
        return self._contact_sides(self.anchor(name).timing, self.keyframe(name, idx).phase)

    @staticmethod
    def _contact_sides(timing: Timing, phase: float) -> list[str]:
        return [s for s in SIDES if G.contact_state(timing, phase, s).in_contact]

    @staticmethod
    def _pinned_sides(timing: Timing, phase: float, eps: float = 0.005
                      ) -> list[tuple[str, float]]:
        """(foot, phase it is on the ground) for feet down at `phase` or a moment either side:
        a pose on a touchdown or a liftoff (Contact, Down) still has that foot on its spot."""
        out = []
        for s in SIDES:
            ph = next(((phase + d) % 1.0 for d in (0.0, -eps, eps)
                       if G.contact_state(timing, (phase + d) % 1.0, s).in_contact), None)
            if ph is not None:
                out.append((s, ph))
        return out

    def follows(self, name: str, idx: int) -> bool:
        """True while this pose still copies the previous one (see the module docstring)."""
        return self.keyframe(name, idx).follows

    def _leg_side(self, joints) -> str | None:
        return next((s for s in SIDES if joints[0] in LEG_JOINTS[s]), None)

    def _hold_feet(self, timing: Timing, phase: float, q: np.ndarray, q_ref: np.ndarray,
                   moved: str | None = None, fixed: tuple[str, ...] = ()
                   ) -> tuple[np.ndarray, float]:
        """Re-plant the stance feet where they were in q_ref. If `moved` is a planted leg whose
        `fixed` joints were just set, that leg keeps them and the pelvis shifts instead."""
        stance = self._contact_sides(timing, phase) if self.auto_plant else []
        err = 0.0
        for s in sorted(stance, key=lambda s: s != moved):  # the edited leg first
            pivot, pos, quat = self._plant_target(timing, phase, s, q_ref)
            if s == moved:
                res = self.ik.solve_foot(q, s, pivot, pos, quat, iters=150, fixed=fixed,
                                         move_pelvis=True, posture=q_ref)
            else:
                res = self.ik.solve_foot(q, s, pivot, pos, quat, iters=100, posture=q_ref)
            q, err = res.qpos, max(err, res.pos_err, res.rot_err * 0.1)
        return q, err

    def _set_joints(self, name: str, idx: int, joints: tuple[str, ...], solve_q,
                    q0: np.ndarray | None = None) -> np.ndarray:
        """Shared by joint sliders and rings: `solve_q(t) -> (qpos, err)` sets the joints a
        fraction t of the way; planted feet stay put (a planted leg moves the pelvis instead),
        a swing foot can't be pushed into the floor. Reach-limited. Returns the new qpos."""
        a, k = self.anchor(name), self.keyframe(name, idx)
        q0 = self.keyframe_qpos(name, idx) if q0 is None else q0
        side = self._leg_side(joints)
        contact = self.stance_sides(name, idx)
        moved = side if side in contact and self.auto_plant else None
        swing = side if side and side not in contact else None  # in the air: mind the floor
        lift0 = self._floor_lift(q0, swing) if swing else 0.0

        def solve(t):
            q, err = solve_q(t)
            if moved is not None:  # else the pelvis doesn't move: planted feet are untouched
                q, e2 = self._hold_feet(a.timing, k.phase, q, q0, moved, joints)
                err = max(err, e2)
            if swing:
                err = max(err, self._floor_lift(q, swing) - lift0)
            return q, err

        q, t, err = self._reach(solve)
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        self.last_reach = Reach(t, err)
        return q

    def set_joint(self, name: str, idx: int, joint: str, value: float,
                  start: np.ndarray | None = None) -> float:
        """Set one joint (clamped to the soft limits, reach-limited). Returns the applied value.
        On a planted leg the foot stays put and the pelvis follows. `start` is the pose a drag
        began from: every update is solved from it (not from the previous update), so a drag
        never accumulates drift and dragging back returns exactly to where it started."""
        j = JOINT_INDEX[joint]
        adr = self.robot.qpos_adr[j]
        lo, hi = self.robot.soft_range[j]
        v = float(np.clip(value, lo, hi))
        q0 = self.keyframe_qpos(name, idx) if start is None else start

        def solve_q(t):
            q = q0.copy()
            q[adr] = (1 - t) * q0[adr] + t * v
            return q, 0.0

        return float(self._set_joints(name, idx, (joint,), solve_q, q0)[adr])

    def _apply_qpos(self, name: str, idx: int, qpos: np.ndarray) -> None:
        k = self.keyframe(name, idx)
        k.pelvis, k.joints = self.robot.pose_from_qpos(qpos, base_x=0.0)
        k.follows = False

    def _foot_world(self, qpos: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
        d = self.robot.fk(qpos, self._data)
        pos, _ = self.robot.site_pose(d, f"{side}_sole")
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, d.xmat[self.robot.model.body(FOOT_BODY[side]).id])
        return pos, quat

    # -- planting and reachability -------------------------------------------------------------

    def _plant_target(self, timing: Timing, phase: float, side: str, q_ref: np.ndarray,
                      xy: np.ndarray | None = None, yaw: float | None = None):
        """(pivot, pos, quat) putting `side` on the floor as contact_state says, keeping its
        current floor position and heading (or the given ones)."""
        c = G.contact_state(timing, phase, side)
        d = self.robot.fk(q_ref, self._data)
        p = self.robot.foot_pivot_world(d, side, c.pivot)
        if xy is not None:
            p[:2] = xy
        if yaw is None:
            yaw = rpy_from_quat(self._foot_world(q_ref, side)[1])[2]
        p[2] = self.robot.foot[side].pivot_height(c.pivot)
        return c.pivot, p, quat_from_rpy(0.0, c.sole_pitch, yaw)

    def _plant(self, timing: Timing, phase: float, q: np.ndarray, q_ref: np.ndarray,
               sides: list[str]) -> tuple[np.ndarray, float]:
        """Re-solve the legs of `sides` so those feet sit on the floor where they were in q_ref."""
        err = 0.0
        for s in sides:
            pivot, pos, quat = self._plant_target(timing, phase, s, q_ref)
            res = self.ik.solve_foot(q, s, pivot, pos, quat, iters=100)
            q, err = res.qpos, max(err, res.pos_err, res.rot_err * 0.1)
        return q, err

    @staticmethod
    def _reach(solve, tol: float = REACH_TOL) -> tuple[np.ndarray, float, float]:
        """Go as far toward a target as stays reachable.

        `solve(t)` returns (qpos, error) for the edit taken a fraction t of the way from the
        current pose (t = 0) to the requested one (t = 1). Returns (qpos, t_reached, error).
        """
        q1, e1 = solve(1.0)
        if e1 <= tol:
            return q1, 1.0, e1
        best_q, best_e = solve(0.0)
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            q, e = solve(mid)
            if e <= tol:
                lo, best_q, best_e = mid, q, e
            else:
                hi = mid
        return best_q, lo, best_e

    def plant_feet(self, name: str, idx: int) -> float:
        """Put every stance foot of this keyframe exactly on the floor (heel/flat/toe as timed)."""
        a, k = self.anchor(name), self.keyframe(name, idx)
        q0 = self.keyframe_qpos(name, idx)
        q, err = self._plant(a.timing, k.phase, q0.copy(), q0, self.stance_sides(name, idx))
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        return err

    # -- drags (all reach-limited) -------------------------------------------------------------

    def drag_pelvis(self, name: str, idx: int, pos: np.ndarray, quat: np.ndarray) -> Reach:
        """Move the pelvis. Stance feet stay planted, swing feet stay where they were. Stops at
        the furthest reachable pose."""
        a, k = self.anchor(name), self.keyframe(name, idx)
        q0 = self.keyframe_qpos(name, idx)
        stance = self.stance_sides(name, idx) if self.auto_plant else []
        swing = {s: self._foot_world(q0, s) for s in SIDES if s not in stance}
        quat = quat / np.linalg.norm(quat)

        def solve(t):
            q = q0.copy()
            q[0:3] = (1 - t) * q0[0:3] + t * pos
            q[3:7] = _slerp(q0[3:7], quat, t)
            q, err = self._plant(a.timing, k.phase, q, q0, stance)
            for s, (fp, fq) in swing.items():
                res = self.ik.solve_foot(q, s, "sole", fp, fq, iters=100)
                q, err = res.qpos, max(err, res.pos_err, res.rot_err * 0.1)
            return q, err

        q, t, err = self._reach(solve)
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        return Reach(t, err)

    def set_pelvis_field(self, name: str, idx: int, field: str, value: float) -> Reach:
        """Set one pelvis offset (dx, y, z in m; roll, pitch, yaw in rad), feet planted."""
        pelvis = self.keyframe(name, idx).pelvis.copy()
        pelvis[PELVIS_FIELDS.index(field)] = value
        q = self.robot.qpos_from_pose(pelvis, self.keyframe(name, idx).joints)
        return self.drag_pelvis(name, idx, q[0:3], q[3:7])

    def drag_foot(self, name: str, idx: int, side: str, pos: np.ndarray,
                  quat: np.ndarray) -> Reach:
        """Move a foot by leg IK, only as far as is reachable. A touchdown foot slides on the
        floor (height and pitch come from the timing); a swing foot can't go below the floor."""
        ed = self.foot_editability(name, idx, side)
        if not ed.editable:
            raise EditError(f"{side} foot is locked here: {ed.reason}")
        a, k = self.anchor(name), self.keyframe(name, idx)
        q0 = self.keyframe_qpos(name, idx)
        p0, quat0 = self._foot_world(q0, side)
        touchdown = G.contact_state(a.timing, k.phase, side).in_contact

        def solve(t):
            tp = (1 - t) * p0 + t * pos
            tq = _slerp(quat0, quat, t)
            if touchdown:  # slide the contact pivot along the floor by the drag offset
                base = self._plant_target(a.timing, k.phase, side, q0)[1]
                pivot, tpos, tquat = self._plant_target(
                    a.timing, k.phase, side, q0, xy=base[:2] + (tp - p0)[:2],
                    yaw=rpy_from_quat(tq)[2])
            else:
                fp, _ = lift_above_floor(self.robot, side, FootPose(tp, rpy_from_quat(tq)))
                pivot, tpos, tquat = "sole", fp.pos, tq
            res = self.ik.solve_foot(q0, side, pivot, tpos, tquat, iters=100)
            return res.qpos, max(res.pos_err, res.rot_err * 0.1)

        q, t, err = self._reach(solve)
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        return Reach(t, err)

    def drag_hand(self, name: str, idx: int, side: str, pos: np.ndarray) -> Reach:
        q0 = self.keyframe_qpos(name, idx)
        p0 = self.robot.site_pose(self.robot.fk(q0, self._data), HAND_SITE[side])[0]

        def solve(t):
            res = self.ik.solve_hand(q0, side, (1 - t) * p0 + t * pos, posture=q0, iters=100)
            return res.qpos, res.pos_err

        q, t, err = self._reach(solve)
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        return Reach(t, err)

    def rotate_joints(self, name: str, idx: int, group: str, quat: np.ndarray,
                      start: np.ndarray | None = None) -> Reach:
        """Turn a joint group (hip, knee, ankle, waist, shoulder, elbow, wrist) so its body
        takes `quat`, measured from the `start` pose (the pose when a ring drag began, so the
        compensating pelvis shift of a planted leg doesn't feed back). Reach-limited."""
        joints, body = JOINT_GROUPS[group]
        q0 = self.keyframe_qpos(name, idx) if start is None else start
        quat0 = self.group_pose(q0, group)[1]
        quat = quat / np.linalg.norm(quat)

        def solve_q(t):
            res = self.ik.solve_orientation(q0, joints, body, _slerp(quat0, quat, t))
            return res.qpos, res.rot_err * 0.1

        self._set_joints(name, idx, joints, solve_q, q0)
        return self.last_reach

    def _floor_lift(self, q: np.ndarray, side: str) -> float:
        pos, quat = self._foot_world(q, side)
        return lift_above_floor(self.robot, side, FootPose(pos, rpy_from_quat(quat)))[1]

    def group_pose(self, q: np.ndarray, group: str) -> tuple[np.ndarray, np.ndarray]:
        """Gizmo pose for a joint group: (first joint's anchor, the group body's orientation)."""
        joints, body = JOINT_GROUPS[group]
        d = self.robot.fk(q, self._data)
        m = self.robot.model
        return d.xanchor[m.joint(joints[0]).id].copy(), d.xquat[m.body(body).id].copy()

    # -- new stride, copy / paste --------------------------------------------------------------

    def new_stride(self, name: str) -> None:
        """Start this anchor over from standing: the four key poses only, Contact standing with
        its feet planted, every later pose following the one before it until edited."""
        with self._edit(name):
            a = self.anchor(name)
            pelvis, joints = self.robot.neutral_pelvis(), self.robot.neutral_joints()
            a.keyframes = [Keyframe(ph, pelvis.copy(), joints.copy(), lbl, follows=i > 0)
                           for i, (lbl, ph) in enumerate(key_pose_phases(a.timing).items())]
            q0 = self.robot.qpos_from_pose(pelvis, joints)
            q, _ = self._plant(a.timing, 0.0, q0.copy(), q0, self._contact_sides(a.timing, 0.0))
            a.keyframes[0].pelvis, a.keyframes[0].joints = self.robot.pose_from_qpos(q)

    def paste_pose(self, name: str, idx: int, pelvis: np.ndarray, joints: np.ndarray,
                   pelvis_mask: np.ndarray | None = None,
                   joint_mask: np.ndarray | None = None) -> Reach:
        """Copy the masked pelvis fields / joints into this pose (all when no mask), with stance
        feet re-planted. Goes as far toward the pasted pose as the legs can follow."""
        k = self.keyframe(name, idx)
        a = self.anchor(name)
        pm = np.ones(6, bool) if pelvis_mask is None else np.asarray(pelvis_mask, bool)
        jm = np.ones(len(k.joints), bool) if joint_mask is None else np.asarray(joint_mask, bool)
        target = self.robot.qpos_from_pose(np.where(pm, pelvis, k.pelvis),
                                           np.where(jm, joints, k.joints))
        q0 = self.keyframe_qpos(name, idx)
        lo, hi = self.robot.soft_range.T
        adr = self.robot.qpos_adr
        target[adr] = np.clip(target[adr], lo, hi)
        stance = self.stance_sides(name, idx) if self.auto_plant else []

        def solve(t):
            q = (1 - t) * q0 + t * target
            q[3:7] = _slerp(q0[3:7], target[3:7], t)
            return self._plant(a.timing, k.phase, q, q0, stance)

        q, t, err = self._reach(solve)
        with self._edit(name):
            self._apply_qpos(name, idx, q)
        return Reach(t, err)

    # -- revert to the default gait ------------------------------------------------------------

    def _reference_anchor(self, name: str) -> Anchor:
        """The default gait's anchor with this name, else the one closest in speed."""
        if self._reference is None:
            self._reference = G.load(DEFAULT_PATH)
        ref = self._reference
        try:
            return ref.anchor(name)
        except KeyError:
            speed = self.anchor(name).speed
            return min(ref.anchors, key=lambda a: abs(a.speed - speed))

    def _reference_pose(self, name: str, k: Keyframe) -> tuple[np.ndarray, np.ndarray]:
        ref = self._reference_anchor(name)
        if is_key_pose(k):
            rk = next(r for r in ref.keyframes if r.label == k.label)
            return rk.pelvis.copy(), rk.joints.copy()
        key = ("ref", ref.name)
        if key not in self._ref_traj:
            self._ref_traj[key] = anchor_trajectory(self.robot, ref, ik=self.ik)
        return self.robot.pose_from_qpos(self._ref_traj[key].qpos_at(k.phase))

    def _revert(self, name: str, idx: int) -> None:
        a, k = self.anchor(name), self.keyframe(name, idx)
        k.pelvis, k.joints = self._reference_pose(name, k)
        k.follows = False
        if self.auto_plant:  # the timing may differ from the default's: re-plant
            q0 = self.keyframe_qpos(name, idx)
            q, _ = self._plant(a.timing, k.phase, q0.copy(), q0, self.stance_sides(name, idx))
            self._apply_qpos(name, idx, q)

    def revert_pose(self, name: str, idx: int) -> None:
        """Reset this pose to the default gait's (key pose by name, in-between from its loop)."""
        with self._edit(name):
            self._revert(name, idx)

    def revert_all_poses(self, name: str) -> None:
        with self._edit(name):
            for i in range(len(self.keyframes(name))):
                self._revert(name, i)

    def revert_timing(self, name: str) -> None:
        """Default timing, speed and cadence (poses kept; key poses move with the timing)."""
        ref = self._reference_anchor(name)
        with self._edit(name):
            a = self.anchor(name)
            old = a.timing
            a.timing = copy.deepcopy(ref.timing)
            a.speed, a.cadence = ref.speed, ref.cadence
            self._snap_key_poses(a, old)

    # -- anchor parameters ---------------------------------------------------------------------

    def set_timing(self, name: str, **fields: float) -> None:
        with self._edit(name):
            a = self.anchor(name)
            old = a.timing
            a.timing = dataclasses.replace(a.timing, **fields)
            G.validate_timing(a.timing, name)
            self._snap_key_poses(a, old)

    # Simple timing controls (stage 2 of the workflow: poses first, then timing).

    def _replace_timing(self, name: str, t: Timing) -> None:
        with self._edit(name):
            a = self.anchor(name)
            G.validate_timing(t, name)
            old, a.timing = a.timing, t
            self._snap_key_poses(a, old)

    def set_ground_time(self, name: str, liftoff: float) -> None:
        """How long each foot stays down (fraction of the cycle); heel-off keeps its lead."""
        t = self.anchor(name).timing
        lo = round(float(liftoff), 3)
        if t.flat_foot:
            new = Timing.flat(lo)
        else:
            gap = t.liftoff - t.heel_off
            new = dataclasses.replace(t, liftoff=lo, heel_off=round(max(t.foot_flat, lo - gap), 3))
        self._replace_timing(name, new)

    @staticmethod
    def roll_amount(t: Timing) -> float:
        """0 = flat-footed, 1 = strong heel strike and toe push-off."""
        return float(min(1.0, max(t.heel_strike_angle / ROLL_MAX[0],
                                  t.toe_off_angle / ROLL_MAX[1])))

    def set_roll(self, name: str, amount: float) -> None:
        t = self.anchor(name).timing
        amount = float(np.clip(amount, 0.0, 1.0))
        if amount < 0.01:
            new = Timing.flat(t.liftoff)
        else:
            foot_flat = t.foot_flat if t.foot_flat > 0 else 0.06
            heel_off = (t.heel_off if not t.flat_foot and t.heel_off < t.liftoff
                        else round(max(foot_flat, t.liftoff - 0.18), 3))
            new = Timing(t.liftoff, foot_flat, heel_off, round(ROLL_MAX[0] * amount, 4),
                         round(ROLL_MAX[1] * amount, 4))
        self._replace_timing(name, new)

    def set_flat_foot(self, name: str, flat: bool, roll: Timing | None = None) -> None:
        """Toggle flat-foot mode; `roll` gives the heel/toe settings to restore when turning off."""
        with self._edit(name):
            a = self.anchor(name)
            t = a.timing
            if flat:
                a.timing = Timing.flat(t.liftoff)
            else:
                r = roll or Timing(liftoff=t.liftoff, foot_flat=0.06,
                                   heel_off=min(t.liftoff - 0.15, 0.45),
                                   heel_strike_angle=0.1, toe_off_angle=0.2)
                a.timing = dataclasses.replace(r, liftoff=t.liftoff)
            self._snap_key_poses(a, t)

    def set_motion(self, name: str, cadence: float) -> None:
        """Change a motion's cadence. Its speed follows (same steps, taken faster): a motion's
        speed is always the one its poses walk at."""
        with self._edit(name):
            self.anchor(name).cadence = float(cadence)

    # -- motions at different speeds -----------------------------------------------------------

    def add_anchor(self, speed: float) -> str:
        """Author a new motion near `speed`. It starts as the motion interpolated at that
        speed, so it walks at about that speed. Outside the current range it starts as a copy
        of the nearest motion, which walks at that motion's speed (and is ignored as a tie)
        until its steps are lengthened or shortened. Returns its id."""
        speed = round(float(speed), 2)
        if not (0.0 <= speed <= 3.0):
            raise EditError("speed must be between 0 and 3 m/s")
        if self.anchor_at(speed) is not None:
            raise EditError(f"there is already a motion at {G.speed_title(speed)}")
        with self.lock:
            anchors = self.gait.anchors
            lo, hi = self.speed_range
            if speed < lo or speed > hi:  # no interpolation there: copy the nearest motion
                new = copy.deepcopy(blend_anchors(anchors)[0 if speed < lo else -1])
                for k in new.keyframes:
                    k.follows = False
            else:
                sig = blend_signals(self.robot, anchors, speed)
                timing = Timing(*[round(x, 4) for x in dataclasses.astuple(sig.timing)])
                kfs = []
                for label, ph in key_pose_phases(timing).items():
                    pelvis = sig.pelvis(ph)
                    joints = np.clip(sig.joints(ph), *self.robot.soft_range.T)
                    kfs.append(Keyframe(ph, pelvis, joints, label))
                new = Anchor("", speed, round(sig.cadence, 4), timing, kfs)
            new.name = G.new_anchor_name({a.name for a in anchors}, speed)
            new.speed = speed
            new.created = max(a.created for a in anchors) + 1
            with self._edit(new.name):
                self.gait.anchors.append(new)
                self._snap_key_poses(new)
            return new.name

    def reshape(self, name: str, kind: str, amount: float, joint_mask: np.ndarray,
                pelvis_mask: np.ndarray, start: Anchor | None = None) -> None:
        """Change the masked joints / pelvis fields in every pose at once, like an animation
        tool's "scale keys" over the whole cycle (kind "scale", the only kind): each value moves
        away from (amount > 1) or toward (< 1) its average over the cycle; the swing keeps its
        timing and shape, only bigger or smaller.

        Computed from `start` (the motion when a slider drag began), so a drag never
        accumulates. Joints are clamped to their limits. Planted feet stay pinned where they
        were (the planted leg follows the body), so the stride doesn't change and nothing
        slides more: exaggerating a leg exaggerates its swing."""
        a0 = copy.deepcopy(start if start is not None else self.anchor(name))
        sig = anchor_signals(self.robot, a0)
        n = 200
        phases = np.arange(n) / n
        J = np.array([sig.joints(p) for p in phases])
        Pv = np.array([sig.pelvis(p) for p in phases])
        if kind == "scale":
            mj, mp = J.mean(axis=0), Pv.mean(axis=0)

            def target(k):
                return (mj + amount * (k.joints - mj), mp + amount * (k.pelvis - mp))
        else:
            raise ValueError(kind)
        jm, pm = np.asarray(joint_mask, bool), np.asarray(pelvis_mask, bool)
        with self._edit(name):
            a = self.anchor(name)
            if len(a.keyframes) != len(a0.keyframes):
                raise EditError("the poses changed during the drag")
            for k, k0 in zip(a.keyframes, sorted(a0.keyframes, key=lambda k: k.phase)):
                tj, tp = target(k0)
                joints, pelvis = k0.joints.copy(), k0.pelvis.copy()
                joints[jm] = np.clip(tj[jm], *self.robot.soft_range[jm].T)
                pelvis[pm] = tp[pm]
                k.joints, k.pelvis, k.follows = joints, pelvis, False
                if self.auto_plant:  # planted feet stay exactly where they were (pinned)
                    q = self.robot.qpos_from_pose(k.pelvis, k.joints)
                    q_ref = self.robot.qpos_from_pose(k0.pelvis, k0.joints)
                    for side, ph in self._pinned_sides(a.timing, k.phase):
                        q, _ = self._plant(a.timing, ph, q, q_ref, [side])
                    k.pelvis, k.joints = self.robot.pose_from_qpos(q)

    # -- style: whole-motion controls (the Style panel) ----------------------------------------

    def _swing_weight(self, timing: Timing, phase: float, side: str) -> float:
        """0 while `side` is planted, rising to 1 mid-swing (sin over the swing)."""
        u = (phase - G.foot_offset(side)) % 1.0
        lo = timing.liftoff
        if u < lo or G.contact_state(timing, phase % 1.0, side).in_contact:
            return 0.0
        return float(np.sin(np.pi * (u - lo) / (1.0 - lo)))

    def _pin_feet(self, timing: Timing, phase: float, q: np.ndarray, q_ref: np.ndarray
                  ) -> np.ndarray:
        """Every foot back where it was in q_ref: planted feet on their spots, swinging feet
        at their place in the air (the legs follow the body)."""
        pinned = dict(self._pinned_sides(timing, phase))
        d = self.robot.fk(q_ref, self._data)
        ref = {s: (d.site_xpos[self.robot.model.site(f"{s}_sole").id].copy(),
                   self._foot_world(q_ref, s)[1].copy()) for s in SIDES if s not in pinned}
        for s in SIDES:
            if s in pinned:
                q, _ = self._plant(timing, pinned[s], q, q_ref, [s])
            else:
                q = self.ik.solve_foot(q, s, "sole", ref[s][0], ref[s][1], iters=100).qpos
        return q

    # Each Style value is a measure of the poses that its control changes exactly, so a
    # slider shows the motion's real value and dragging it from v0 to v moves it by v - v0.

    def _swing_weights(self, a: Anchor) -> list[dict[str, float]]:
        return [{s: self._swing_weight(a.timing, k.phase, s) for s in SIDES}
                for k in a.keyframes]

    def style_values(self, name: str) -> dict[str, float]:
        """The Style panel's values (display units: cm, °, s)."""
        return self._style_values(self.anchor(name))

    def _style_values(self, a: Anchor) -> dict[str, float]:
        J = JOINT_INDEX
        P = np.array([k.pelvis for k in a.keyframes])
        Q = np.array([k.joints for k in a.keyframes])
        W = self._swing_weights(a)
        deg = np.degrees

        def swing_avg(fn) -> float:  # least-squares amount of a swing-weighted offset
            num = sum(w[s] * fn(q, s) for q, w in zip(Q, W) for s in SIDES)
            den = sum(w[s] ** 2 for w in W for s in SIDES)
            return float(num / den) if den > 1e-9 else 0.0

        return {
            "height": float(P[:, 2].mean() * 100),
            "lean": float(deg(Q[:, J["waist_pitch_joint"]].mean())),
            "knee_lift": float(deg(swing_avg(lambda q, s: -q[J[f"{s}_hip_pitch_joint"]]))),
            "heel_kick": float(deg(swing_avg(lambda q, s: q[J[f"{s}_knee_joint"]]
                                             + q[J[f"{s}_hip_pitch_joint"]]))),
            "arms": float(deg(max(np.ptp(Q[:, J[f"{s}_shoulder_pitch_joint"]]) for s in SIDES))),
            "elbows": float(deg(Q[:, [J["left_elbow_joint"], J["right_elbow_joint"]]].mean())),
            "bounce": float(np.ptp(P[:, 2]) * 100),
            "sway": float(np.ptp(P[:, 1]) * 100),
            "step_length": float(a.speed / a.cadence / 2 * 100),
            "step_time": float(1.0 / (2.0 * a.cadence)),
        }

    def set_style(self, name: str, key: str, value: float, start: Anchor | None = None) -> None:
        """Set Style value `key` (display units) for motion `name`, changing every pose (the
        right step mirrors), computed from `start` (the motion when a slider drag began) so a
        drag never accumulates. Feet are held where they were (crouch, step length move the
        legs under the body). Step time sets the cadence."""
        if key not in STYLE_KEYS:
            raise ValueError(key)
        a0 = copy.deepcopy(start if start is not None else self.anchor(name))
        a0.keyframes.sort(key=lambda k: k.phase)
        v0 = self._style_values(a0)[key]
        J = JOINT_INDEX
        if key == "step_time":
            return self._restore_then(name, a0, lambda a: setattr(
                a, "cadence", round(float(np.clip(1.0 / (2.0 * value), 0.2, 2.5)), 4)))
        if key in ("arms", "bounce", "sway"):
            if v0 < 1e-3:
                raise EditError(f"there is no {STYLE_KEYS[key].lower()} to scale yet")
            jm, pm = np.zeros(len(J), bool), np.zeros(6, bool)
            if key == "arms":
                jm[[J["left_shoulder_pitch_joint"], J["right_shoulder_pitch_joint"]]] = True
            elif key == "bounce":
                pm[2] = True
            else:
                pm[[1, 3]] = True  # sideways shift and roll
            return self.reshape(name, "scale", max(value, 0.0) / v0, jm, pm, start=a0)
        if key == "step_length":
            if v0 < 0.5:
                raise EditError("these steps have no length to scale (they step in place)")
            return self._restore_then(name, a0, lambda a: self._scale_steps(a, value / v0))
        d = value - v0
        step = d / 100 if key == "height" else np.radians(d)

        def offsets(a: Anchor) -> None:
            W = self._swing_weights(a)
            for k, w in zip(a.keyframes, W):
                q_ref = self.robot.qpos_from_pose(k.pelvis, k.joints)
                joints, pelvis = k.joints.copy(), k.pelvis.copy()
                if key == "height":
                    pelvis[2] += step
                elif key == "lean":
                    joints[J["waist_pitch_joint"]] += step
                elif key == "elbows":
                    for s in SIDES:
                        joints[J[f"{s}_elbow_joint"]] += step
                else:  # knee_lift / heel_kick: the swinging leg, most at mid-swing
                    for s in SIDES:
                        if key == "knee_lift":
                            joints[J[f"{s}_hip_pitch_joint"]] -= step * w[s]
                        joints[J[f"{s}_knee_joint"]] += step * w[s]
                joints = np.clip(joints, *self.robot.soft_range.T)
                k.joints, k.pelvis, k.follows = joints, pelvis, False
                if key == "height" and self.auto_plant:
                    q = self._pin_feet(a.timing, k.phase,
                                       self.robot.qpos_from_pose(pelvis, joints), q_ref)
                    k.pelvis, k.joints = self.robot.pose_from_qpos(q)
        self._restore_then(name, a0, offsets)

    def _restore_then(self, name: str, start: Anchor, fn) -> None:
        """One edit: the motion's poses and cadence back to `start`, then fn(anchor)."""
        with self._edit(name):
            a = self.anchor(name)
            if len(a.keyframes) != len(start.keyframes):
                raise EditError("the poses changed during the drag")
            a.keyframes = [k.copy() for k in start.keyframes]
            a.cadence = start.cadence
            fn(a)

    def _scale_steps(self, a: Anchor, f: float) -> None:
        """Longer (f > 1) or shorter steps: every foot moves fore-aft relative to the pelvis
        by f (height, heading and tilt kept), the legs re-solved to reach it."""
        worst = 0.0
        for k in a.keyframes:
            q = self.robot.qpos_from_pose(k.pelvis, k.joints)
            d = self.robot.fk(q, self._data)
            px = q[0]
            targets = {}
            for s in SIDES:
                pos = d.site_xpos[self.robot.model.site(f"{s}_sole").id].copy()
                pos[0] = px + f * (pos[0] - px)
                targets[s] = (pos, self._foot_world(q, s)[1].copy())
            for s in SIDES:
                res = self.ik.solve_foot(q, s, "sole", *targets[s], iters=150)
                q, worst = res.qpos, max(worst, res.pos_err)
            k.pelvis, k.joints = self.robot.pose_from_qpos(q)
            k.follows = False
        if worst > 0.01:
            raise EditError("the legs can't reach steps that long (lower the body first: "
                            "Height)")

    def set_cadence_auto(self, name: str, cadence: float) -> None:
        """Auto step time: change the cadence without an undo step (it follows the poses and
        the joint speed limit, like the speed does)."""
        with self.lock:
            a = self.anchor(name)
            a.cadence = round(float(np.clip(cadence, 0.2, 2.5)), 4)
            self._match_speed(a)
            self._sort_anchors()
            self.dirty = True
            self.version[name] = self.version.get(name, 0) + 1
            self.gait_version += 1

    def reset_motion(self, name: str) -> None:
        """Replace this motion's poses, timing and cadence with the default walk's (one undo
        step)."""
        ref = self._reference_anchor(name)
        with self._edit(name):
            a = self.anchor(name)
            a.timing, a.cadence = ref.timing, ref.cadence
            a.keyframes = copy.deepcopy(ref.keyframes)
            for k in a.keyframes:
                k.follows = False

    def delete_anchor(self, name: str) -> None:
        if len(self.gait.anchors) == 1:
            raise EditError("the gait needs at least one motion")
        with self._edit(None):
            self.gait.anchors = [a for a in self.gait.anchors if a.name != name]

    # -- hands / feet world poses for handles --------------------------------------------------

    def handle_poses(self, name: str, idx: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Treadmill-frame poses for pelvis / feet (sole site) / hands (palm site)."""
        q = self.keyframe_qpos(name, idx)
        d = self.robot.fk(q, self._data)
        out = {"pelvis": (q[0:3].copy(), q[3:7].copy())}
        for s in SIDES:
            out[f"{s}_foot"] = self._foot_world(q, s)
            pos, quat = self.robot.site_pose(d, HAND_SITE[s])
            out[f"{s}_hand"] = (pos, quat)
        for g in JOINT_GROUPS:
            out[f"joint:{g}"] = self.group_pose(q, g)
        return out

    # -- files ---------------------------------------------------------------------------------

    def save(self, path: str | Path | None = None) -> Path:
        with self.lock:
            p = Path(path) if path else self.path
            if p is None:
                raise EditError("no file path to save to")
            G.save(self.gait, p)
            self.path, self.dirty = p, False
            return p

    def load(self, path: str | Path) -> None:
        g = G.load(path)  # raises GaitValidationError on a bad file, gait untouched
        with self.lock:
            self.gait, self.path, self.dirty = g, Path(path), False
            self._normalise()
            self._undo.clear()
            self._redo.clear()
            self._traj.clear()
            self.version = {a.name: self.version.get(a.name, 0) + 1 for a in g.anchors}
