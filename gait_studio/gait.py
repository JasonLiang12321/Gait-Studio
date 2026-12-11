"""The gait file format: data model, gait.yaml read / write, validation and contact timing.

A Gait holds a motion (Anchor): the left step's poses (Keyframe) and its foot timing
(Timing). The contact rules give, for any point of the cycle, which part of each foot is on
the floor and where the key poses fall. validate() checks a gait before it is used or saved.

Connected to:
    uses     g1.py (joint names)
    used by  every editor module: app.py, editor.py, engine.py, defaults.py, export.py


Depends only on numpy and yaml, so it imports quickly anywhere.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from gait_studio.g1 import JOINT_NAMES, NUM_JOINTS, PELVIS_FIELDS, ROBOT_ID

SCHEMA_VERSION = 2  # 2: one motion (`motion:`); 1 (`anchors:`, several speeds) still loads
MOTION = "walk"  # the motion's id inside the editor
WALK_SPEED = 0.7  # m/s: loading a version 1 file keeps its motion nearest this
STEP_SPAN = 0.5  # symmetric gaits author phases in [0, 0.5)
PHASE_EPS = 1e-6

Pivot = Literal["heel", "flat", "toe", "swing"]


class GaitValidationError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass
class Keyframe:
    phase: float
    pelvis: np.ndarray  # (6,) dx, y, z, roll, pitch, yaw
    joints: np.ndarray  # (29,) qpos joint order
    label: str = ""
    # Editor-only, never saved: the pose copies the previous keyframe until it's first edited
    # (a "new stride" starts this way). A saved file always holds the copied values.
    follows: bool = dataclasses.field(default=False, compare=False)

    def copy(self) -> Keyframe:
        return Keyframe(self.phase, self.pelvis.copy(), self.joints.copy(), self.label,
                        self.follows)


@dataclasses.dataclass
class Timing:
    """Left-foot timing in phase units relative to its own touchdown (right = +0.5)."""

    liftoff: float = 0.6
    foot_flat: float = 0.06
    heel_off: float = 0.45
    heel_strike_angle: float = 0.15  # rad, toe-up sole pitch at touchdown
    toe_off_angle: float = 0.3  # rad, toe-down sole pitch at liftoff

    @property
    def duty(self) -> float:
        return self.liftoff

    @property
    def double_support(self) -> float:
        """Length of each double-support window (phase units)."""
        return self.liftoff - STEP_SPAN

    @property
    def flat_foot(self) -> bool:
        return self.heel_strike_angle == 0 and self.toe_off_angle == 0

    @staticmethod
    def flat(liftoff: float = 0.6) -> Timing:
        return Timing(liftoff=liftoff, foot_flat=0.0, heel_off=liftoff, heel_strike_angle=0.0,
                      toe_off_angle=0.0)


@dataclasses.dataclass
class Anchor:
    """The authored motion. `speed` is the speed its poses walk at (the editor matches it to
    how fast the planted feet move back); every other speed is generated from it
    (engine.motion_at_speed). `name` is only an id inside the editor."""

    name: str
    speed: float  # m/s
    cadence: float  # cycles/s (one cycle = two steps)
    timing: Timing
    keyframes: list[Keyframe]
    created: int = dataclasses.field(default=0, compare=False)  # age, for speed ties


    @property
    def period(self) -> float:
        return 1.0 / self.cadence

    @property
    def stride(self) -> float:
        return self.speed / self.cadence

    @property
    def title(self) -> str:
        return speed_title(self.speed)

    def sorted_keyframes(self) -> list[Keyframe]:
        return sorted(self.keyframes, key=lambda k: k.phase)


def speed_title(speed: float) -> str:
    return f"{speed:.2f} m/s"


def new_anchor_name(taken: set[str], speed: float) -> str:
    """A fresh anchor id for a motion at `speed` (e.g. "v0.45", "v0.45b")."""
    base = f"v{speed:.2f}"
    name, n = base, 0
    while name in taken:
        n += 1
        name = f"{base}{chr(ord('a') + n)}"
    return name


@dataclasses.dataclass
class Gait:
    anchors: list[Anchor]
    symmetric: bool = True
    robot: str = ROBOT_ID
    schema_version: int = SCHEMA_VERSION

    @property
    def motion(self) -> Anchor:
        return self.anchors[0]

    def anchor(self, name: str) -> Anchor:
        for a in self.anchors:
            if a.name == name:
                return a
        raise KeyError(name)

    def validate(self) -> None:
        validate(self)

    def sha256(self) -> str:
        return hashlib.sha256(dumps(self).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Contact timing (A6)
# ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FootContact:
    in_contact: bool
    pivot: Pivot
    sole_pitch: float | None  # rad; positive = toe down. None during swing (engine decides).
    local_phase: float  # phase since this foot's touchdown, in [0, 1)

    @property
    def heel_contact(self) -> bool:
        return self.pivot in ("heel", "flat")

    @property
    def toe_contact(self) -> bool:
        return self.pivot in ("flat", "toe")


def smoothstep(x: float) -> float:
    """C2 "smootherstep": zero velocity and acceleration at both ends (no jerk spikes)."""
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def foot_offset(side: str) -> float:
    return 0.0 if side == "left" else STEP_SPAN


def local_phase(phase: float, side: str) -> float:
    return (phase - foot_offset(side)) % 1.0


def contact_state(timing: Timing, phase: float, side: str) -> FootContact:
    """Contact, pivot and sole pitch of one foot at gait phase `phase`.

    The single source of truth for contact timing: engine, viewer markers, reference
    table flags and the training contact reward all call this.
    """
    u = local_phase(phase, side)
    t = timing
    if u >= t.liftoff:
        return FootContact(False, "swing", None, u)
    if u < t.foot_flat:
        pitch = -t.heel_strike_angle * (1.0 - smoothstep(u / t.foot_flat))
        return FootContact(True, "heel", pitch, u)
    if u < t.heel_off:
        return FootContact(True, "flat", 0.0, u)
    span = t.liftoff - t.heel_off
    pitch = t.toe_off_angle * smoothstep((u - t.heel_off) / span) if span > 0 else 0.0
    return FootContact(True, "toe", pitch, u)


# ---------------------------------------------------------------------------------------------
# Key poses: the classic poses of a step, placed by the contact timing
# ---------------------------------------------------------------------------------------------

KEY_POSES = ("contact", "down", "passing", "up")
KEY_POSE_INFO = {
    "contact": "front heel strikes the ground",
    "down": "body lowest, back foot lifts off",
    "passing": "swing foot passes, at its peak",
    "up": "body rises before the next contact",
}
INBETWEEN_LABEL = "in-between"
POSE_LABELS = {"contact": "Contact", "down": "Down", "passing": "Passing", "up": "Up"}


def key_pose_phases(t: Timing) -> dict[str, float]:
    """Phases of the left step's key poses. They move with the timing:
    contact at touchdown, down when the other foot lifts off, passing at that foot's
    mid-swing, up three quarters into its swing."""
    d = t.double_support
    swing = STEP_SPAN - d
    return {"contact": 0.0, "down": round(d, 3), "passing": round(d + 0.5 * swing, 3),
            "up": round(d + 0.75 * swing, 3)}


def is_key_pose(k: Keyframe) -> bool:
    return k.label in KEY_POSES


@dataclasses.dataclass(frozen=True)
class CycleKeyframe:
    """A keyframe placed on the full cycle; mirrored ones are derived, never stored."""

    phase: float
    label: str
    pelvis: np.ndarray
    joints: np.ndarray
    mirrored: bool
    source_index: int  # index into anchor.sorted_keyframes()


def full_cycle(anchor: Anchor, mirror_pose) -> list[CycleKeyframe]:
    """Authored left-step keyframes followed by their mirrors at phase + 0.5 (contract A5).

    `mirror_pose(pelvis, joints) -> (pelvis, joints)` is `Robot.mirror_pose`, passed in to keep
    this module free of mujoco.
    """
    src = anchor.sorted_keyframes()
    out = [CycleKeyframe(k.phase, k.label, k.pelvis, k.joints, False, i) for i, k in enumerate(src)]
    for i, k in enumerate(src):
        p, j = mirror_pose(k.pelvis, k.joints)
        out.append(CycleKeyframe(k.phase + STEP_SPAN, k.label, p, j, True, i))
    return out


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------


def _fail(msg: str) -> None:
    raise GaitValidationError(msg)


def validate_timing(t: Timing, where: str) -> None:
    if not (STEP_SPAN < t.liftoff < 1.0):
        _fail(f"{where}: liftoff must be in (0.5, 1) for walking, got {t.liftoff}")
    if not (0.0 <= t.foot_flat <= t.heel_off <= t.liftoff):
        _fail(f"{where}: need 0 <= foot_flat <= heel_off <= liftoff, got "
              f"{t.foot_flat}, {t.heel_off}, {t.liftoff}")
    for name in ("heel_strike_angle", "toe_off_angle"):
        v = getattr(t, name)
        if not (0.0 <= v <= 0.8):
            _fail(f"{where}: {name} must be in [0, 0.8] rad, got {v}")
    if t.heel_strike_angle > 0 and t.foot_flat <= 0:
        _fail(f"{where}: heel_strike_angle > 0 needs foot_flat > 0")
    if t.toe_off_angle > 0 and t.heel_off >= t.liftoff:
        _fail(f"{where}: toe_off_angle > 0 needs heel_off < liftoff")


def validate(g: Gait) -> None:
    if g.schema_version != SCHEMA_VERSION:
        _fail(f"unsupported schema_version {g.schema_version} (expected {SCHEMA_VERSION})")
    if g.robot != ROBOT_ID:
        _fail(f"unsupported robot {g.robot!r} (expected {ROBOT_ID!r})")
    if not g.symmetric:
        _fail("asymmetric gaits are not supported (symmetric must be true)")
    if len(g.anchors) != 1:
        _fail(f"a gait holds exactly one motion, got {len(g.anchors)}")
    for a in g.anchors:
        w = f"motion at {a.title}"
        if a.speed < 0:
            _fail(f"{w}: speed must be >= 0")
        if not (0.2 <= a.cadence <= 2.5):
            _fail(f"{w}: cadence must be in [0.2, 2.5] cycles/s, got {a.cadence}")
        validate_timing(a.timing, w)
        if not a.keyframes:
            _fail(f"{w}: needs at least one keyframe")
        phases = sorted(k.phase for k in a.keyframes)
        if any(not (0.0 <= p < STEP_SPAN) for p in phases):
            _fail(f"{w}: keyframe phases must be in [0, 0.5), got {phases}")
        if any(b - a_ < 1e-3 for a_, b in zip(phases, phases[1:])):
            _fail(f"{w}: keyframe phases must be distinct (>= 0.001 apart): {phases}")
        for k in a.keyframes:
            if k.pelvis.shape != (6,) or k.joints.shape != (NUM_JOINTS,):
                _fail(f"{w}: keyframe at {k.phase} has wrong array shapes")
            if not (np.all(np.isfinite(k.pelvis)) and np.all(np.isfinite(k.joints))):
                _fail(f"{w}: keyframe at {k.phase} has non-finite values")


# ---------------------------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------------------------

_TIMING_FIELDS = tuple(f.name for f in dataclasses.fields(Timing))


def _r(x: float) -> float:
    return round(float(x), 6) + 0.0  # + 0.0 normalises -0.0


def to_dict(g: Gait) -> dict:
    a = g.motion
    return {
        "schema_version": g.schema_version,
        "robot": g.robot,
        "symmetric": g.symmetric,
        "motion": {
            "speed": _r(a.speed),
            "cadence": _r(a.cadence),
            "timing": {f: _r(getattr(a.timing, f)) for f in _TIMING_FIELDS},
            "keyframes": [
                {
                    "phase": _r(k.phase),
                    "label": k.label,
                    "pelvis": {f: _r(v) for f, v in zip(PELVIS_FIELDS, k.pelvis)},
                    "joints": {n: _r(v) for n, v in zip(JOINT_NAMES, k.joints)},
                }
                for k in a.sorted_keyframes()
            ],
        },
    }


def _check_keys(d: dict, allowed: set[str], required: set[str], where: str) -> None:
    if not isinstance(d, dict):
        _fail(f"{where}: expected a mapping")
    unknown = set(d) - allowed
    if unknown:
        _fail(f"{where}: unknown field(s) {sorted(unknown)}")
    missing = required - set(d)
    if missing:
        _fail(f"{where}: missing field(s) {sorted(missing)}")


def _motion_from_dict(ad: dict, w: str) -> Anchor:
    akeys = {"speed", "cadence", "timing", "keyframes"}
    _check_keys(ad, akeys | {"name"}, akeys, w)
    _check_keys(ad["timing"], set(_TIMING_FIELDS), set(_TIMING_FIELDS), f"{w}.timing")
    kfs = []
    for j, kd in enumerate(ad["keyframes"]):
        kw = f"{w}.keyframes[{j}]"
        _check_keys(kd, {"phase", "label", "pelvis", "joints"}, {"phase", "pelvis", "joints"}, kw)
        _check_keys(kd["pelvis"], set(PELVIS_FIELDS), set(PELVIS_FIELDS), f"{kw}.pelvis")
        _check_keys(kd["joints"], set(JOINT_NAMES), set(JOINT_NAMES), f"{kw}.joints")
        kfs.append(Keyframe(
            phase=float(kd["phase"]),
            label=str(kd.get("label", "")),
            pelvis=np.array([float(kd["pelvis"][f]) for f in PELVIS_FIELDS]),
            joints=np.array([float(kd["joints"][n]) for n in JOINT_NAMES]),
        ))
    return Anchor(name=MOTION, speed=float(ad["speed"]), cadence=float(ad["cadence"]),
                  timing=Timing(**{f: float(ad["timing"][f]) for f in _TIMING_FIELDS}),
                  keyframes=kfs)


def from_dict(d: dict) -> Gait:
    """Version 2 (`motion:`), or version 1 (`anchors:`, motions at several speeds): its
    motion nearest WALK_SPEED is kept (the one Gait Studio edits; the others were unused)."""
    if not isinstance(d, dict):
        _fail("gait: expected a mapping")
    if d.get("schema_version") == 1:
        top = {"schema_version", "robot", "symmetric", "anchors"}
        _check_keys(d, top, top, "gait")
        if not d["anchors"]:
            _fail("gait needs at least one motion")
        motions = [_motion_from_dict(ad, f"anchors[{i}]") for i, ad in enumerate(d["anchors"])]
        motion = min(motions, key=lambda a: abs(a.speed - WALK_SPEED))
    else:
        top = {"schema_version", "robot", "symmetric", "motion"}
        _check_keys(d, top, top, "gait")
        if d["schema_version"] != SCHEMA_VERSION:
            _fail(f"unsupported schema_version {d['schema_version']} (expected {SCHEMA_VERSION})")
        motion = _motion_from_dict(d["motion"], "motion")
    g = Gait(anchors=[motion], symmetric=bool(d["symmetric"]), robot=str(d["robot"]))
    validate(g)
    return g


def dumps(g: Gait) -> str:
    return yaml.safe_dump(to_dict(g), sort_keys=False, width=100)


def loads(s: str) -> Gait:
    return from_dict(yaml.safe_load(s))


def save(g: Gait, path: str | Path) -> None:
    validate(g)
    Path(path).write_text(dumps(g))


def load(path: str | Path) -> Gait:
    return loads(Path(path).read_text())
