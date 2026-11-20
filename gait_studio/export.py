"""Export a motion for RL training (style imitation).

One folder holds everything a training setup needs, so it can be copied to a training
machine on its own:

- `motion_<speed>.npz`: one clip per speed in **mjlab's motion-tracking format** (`fps`,
  `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`;
  every body of the mjlab G1 in its entity order, world frame, walking forward along +x), plus
  extra keys (`phase`, `contact`, `joint_names`, `body_names`, ...). Usable as the task's
  `motion_file` directly.
- `reference_table.npz`: the cycle at every speed × 200 phases (contract A9, treadmill frame)
  for phase- and speed-conditioned policies; read it with `reference.py` (copied in).
- `metadata.json`: robot, joint and body names, limits, timing, style values, per-speed
  cadence / step length / step time / checks, conventions.
- `gait.yaml`: the source motion (open it in Gait Studio to edit or re-export).
- `README.md`: what every field is and how to use it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from gait_studio import gait as G
from gait_studio.engine import (CADENCE_MIN, HARSH_ACC, SLIP_WARN, STAND_RAMP, Trajectory,
                                motion_at_speed)
from gait_studio.gait import Anchor
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot

SCHEMA_VERSION = 1
EXPORT_ROOT = Path(__file__).resolve().parent.parent / "exports"  # git-ignored
FPS = 50  # mjlab's tracking task runs its policy at 50 Hz
CLIP_SECONDS = 10.0
NUM_SPEEDS = 15
TABLE_FIELDS = ("joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat", "pelvis_lin_vel",
                "pelvis_ang_vel", "foot_pos", "foot_quat", "contact", "heel_contact",
                "toe_contact")


def export_speeds(anchor: Anchor, n: int = NUM_SPEEDS) -> np.ndarray:
    """0 .. the motion's own speed (Gait Studio generates nothing faster)."""
    if anchor.speed < 1e-3:
        return np.array([0.0])
    return np.round(np.linspace(0.0, anchor.speed, n), 4)


def _body_states(robot: Robot, qpos: np.ndarray, data: mujoco.MjData
                 ) -> tuple[np.ndarray, np.ndarray]:
    """(pos (B,3), quat (B,4) wxyz) of the robot's bodies (world body excluded)."""
    robot.fk(qpos, data)
    return data.xpos[1:].copy(), data.xquat[1:].copy()


def _angular_velocity(q0: np.ndarray, q1: np.ndarray, h: float) -> np.ndarray:
    """World angular velocity (B,3) taking orientation q0 to q1 in time h."""
    out = np.zeros((len(q0), 3))
    v = np.zeros(3)
    for b in range(len(q0)):
        mujoco.mju_subQuat(v, q1[b], q0[b])  # in q0's frame
        w = np.zeros(3)
        mujoco.mju_rotVecQuat(w, v / h, q0[b])
        out[b] = w
    return out


def mjlab_clip(robot: Robot, tr: Trajectory, fps: int = FPS,
               seconds: float = CLIP_SECONDS) -> dict[str, np.ndarray]:
    """The trajectory played for `seconds` at `fps`, walking forward along +x from x = 0
    (pelvis at the start), in mjlab's tracking-motion layout."""
    T = max(int(round(seconds * fps)), 2)
    h = 1.0 / fps
    data = robot.new_data()
    t = (np.arange(-1, T + 1)) * h  # one extra frame each side for the velocities
    phase = (tr.cadence * t) % 1.0
    x0 = tr.qpos_at(0.0)[0]
    pos, quat, qj = [], [], []
    for ti, ph in zip(t, phase):
        q = tr.qpos_at(ph, base_x=tr.speed * ti - x0)
        p, r = _body_states(robot, q, data)
        pos.append(p)
        quat.append(r)
        qj.append(q[robot.qpos_adr])
    pos, quat, qj = np.array(pos), np.array(quat), np.array(qj)
    lin = (pos[2:] - pos[:-2]) / (2 * h)
    ang = np.array([_angular_velocity(quat[k - 1], quat[k + 1], 2 * h)
                    for k in range(1, T + 1)])
    jv = (qj[2:] - qj[:-2]) / (2 * h)
    idx = np.rint(phase[1:-1] * len(tr.phase)).astype(int) % len(tr.phase)
    return {
        "fps": np.array([fps]),
        "joint_pos": qj[1:-1].astype(np.float32),
        "joint_vel": jv.astype(np.float32),
        "body_pos_w": pos[1:-1].astype(np.float32),
        "body_quat_w": quat[1:-1].astype(np.float32),
        "body_lin_vel_w": lin.astype(np.float32),
        "body_ang_vel_w": ang.astype(np.float32),
        "phase": phase[1:-1].astype(np.float32),
        "time": t[1:-1].astype(np.float32),
        "contact": tr.contact[idx],
        "heel_contact": tr.heel_contact[idx],
        "toe_contact": tr.toe_contact[idx],
    }


def _table_bodies(robot: Robot, tr: Trajectory) -> tuple[np.ndarray, np.ndarray]:
    data = robot.new_data()
    pos, quat = [], []
    for i in range(len(tr.phase)):
        p, r = _body_states(robot, tr.qpos(i), data)
        pos.append(p)
        quat.append(r)
    return np.array(pos, np.float32), np.array(quat, np.float32)


def _checks(tr: Trajectory, robot: Robot, max_joint_speed: float | None) -> dict:
    d = tr.diagnostics
    dt_ = 1.0 / (tr.cadence * len(tr.phase)) if tr.cadence > 0 else 1.0
    acc = (np.roll(tr.joint_vel, -1, 0) - np.roll(tr.joint_vel, 1, 0)) / (2 * dt_)
    lo, hi = robot.soft_range.T
    out = {
        "peak_joint_speed_rad_s": round(float(np.abs(tr.joint_vel).max()), 3),
        "peak_joint_speed_joint": robot.joint_names[int(np.abs(tr.joint_vel).max(0).argmax())],
        "peak_joint_acc_rad_s2": round(float(np.abs(acc).max()), 1),
        "within_soft_limits": bool(np.all((tr.joint_pos >= lo - 1e-6)
                                          & (tr.joint_pos <= hi + 1e-6))),
        "foot_lock_miss_m": round(float(d.ik_pos_err.max()), 4),
        "planted_slide_m": round(float(d.slip.max()), 4) if d.played else 0.0,
        "warnings": d.warnings(),
    }
    if max_joint_speed is not None:
        out["under_max_joint_speed"] = out["peak_joint_speed_rad_s"] <= max_joint_speed + 1e-6
    return out


def export_motion(robot: Robot, anchor: Anchor, gait_yaml: str, name: str, *,
                  out_root: Path = EXPORT_ROOT, lock_feet: bool = True,
                  max_joint_speed: float | None = None, style: dict | None = None,
                  n_speeds: int | None = None, fps: int = FPS, seconds: float | None = None,
                  progress: Callable[[int, int], None] | None = None) -> Path:
    """Write the export folder (see the module docstring); returns its path."""
    n_speeds = NUM_SPEEDS if n_speeds is None else n_speeds
    seconds = CLIP_SECONDS if seconds is None else seconds
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(out_root) / f"{name}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    ik = LimbIK(robot)
    speeds = export_speeds(anchor, n_speeds)
    m = robot.model
    body_names = [m.body(b).name for b in range(1, m.nbody)]
    table: dict[str, list] = {k: [] for k in (*TABLE_FIELDS, "body_pos", "body_quat")}
    per_speed = []
    for n, v in enumerate(speeds):
        if progress:
            progress(n, len(speeds))
        tr = motion_at_speed(robot, anchor, float(v), ik=ik, plant_feet=lock_feet)
        for k in TABLE_FIELDS:
            table[k].append(getattr(tr, k))
        bp, bq = _table_bodies(robot, tr)
        table["body_pos"].append(bp)
        table["body_quat"].append(bq)
        clip = mjlab_clip(robot, tr, fps, seconds)
        fname = f"motion_{v:.3f}.npz"
        np.savez(out / fname, **clip, joint_names=np.array(robot.joint_names),
                 body_names=np.array(body_names), speed=np.array(tr.speed),
                 cadence=np.array(tr.cadence))
        per_speed.append({
            "speed_m_s": round(float(v), 4), "file": fname,
            "cadence_cycles_s": round(float(tr.cadence), 4),
            "steps_per_min": round(float(tr.cadence * 120), 2),
            "step_length_m": round(float(v / tr.cadence / 2), 4) if tr.cadence > 0 else 0.0,
            "step_time_s": round(float(1 / (2 * tr.cadence)), 4) if tr.cadence > 0 else None,
            "frames": int(clip["joint_pos"].shape[0]),
            "checks": _checks(tr, robot, max_joint_speed),
        })
    if progress:
        progress(len(speeds), len(speeds))
    arrays = {k: np.stack(v) for k, v in table.items()}
    gait_sha = hashlib.sha256(gait_yaml.encode()).hexdigest()
    np.savez(out / "reference_table.npz", **arrays, speeds=speeds.astype(np.float32),
             cadence=np.array([p["cadence_cycles_s"] for p in per_speed], np.float32),
             phase=np.arange(arrays["joint_pos"].shape[1], dtype=np.float32)
             / arrays["joint_pos"].shape[1],
             joint_names=np.array(robot.joint_names), body_names=np.array(body_names),
             schema_version=np.array(SCHEMA_VERSION), gait_sha256=np.array(gait_sha))
    (out / "gait.yaml").write_text(gait_yaml)
    shutil.copy(Path(__file__).with_name("reference.py"), out / "reference.py")
    t = anchor.timing
    meta = {
        "schema_version": SCHEMA_VERSION,
        "created": stamp,
        "name": name,
        "gait_sha256": gait_sha,
        "robot": {
            "model": "mjlab.asset_zoo.robots.unitree_g1.g1_constants.get_g1_robot_cfg()",
            "joint_names": list(robot.joint_names),
            "body_names": body_names,
            "joint_order": "MuJoCo qpos order = mjlab Entity joint order (map by name)",
            "body_order": "mjlab Entity body order (world body excluded; map by name)",
            "soft_joint_limits_rad": np.round(robot.soft_range, 5).tolist(),
            "effort_limits_nm": np.round(robot.effort_limit, 3).tolist(),
            "standing_joint_pos_rad": np.round(robot.neutral_joints(), 5).tolist(),
        },
        "motion": {
            "authored_speed_m_s": anchor.speed,
            "authored_cadence_cycles_s": anchor.cadence,
            "step_length_m": round(anchor.speed / anchor.cadence / 2, 4),
            "step_time_s": round(1 / (2 * anchor.cadence), 4),
            "timing": dataclasses.asdict(t) | {"double_support": round(t.double_support, 4)},
            "style": style or {},
            "lock_feet": lock_feet,
            "max_joint_speed_rad_s": max_joint_speed,
        },
        "speeds": per_speed,
        "generation": {
            "speed_range": "0 to the authored speed (nothing faster is generated)",
            "cadence_rule": f"cadence(v) = cadence0 * max(sqrt(v / v0), {CADENCE_MIN}): step "
                            "length and step rate both scale with sqrt(v / v0) (walk ratio kept)",
            "stride_rule": "planted feet's fore-aft travel scaled by v / cadence(v) / stride0; "
                           "swing shape kept and shifted; legs re-solved by IK",
            "standing_fade": f"below {STAND_RAMP} m/s the motion at {STAND_RAMP} m/s fades "
                             "linearly into the standing pose (heel-toe roll too); 0 m/s is still",
            "slide_warn_m": SLIP_WARN,
            "harsh_acc_rad_s2": HARSH_ACC,
        },
        "conventions": {
            "frames": "world z up, x forward (walking direction), y left; floor z = 0",
            "quaternions": "wxyz",
            "phase": "cycle fraction in [0, 1); 0 = left heel strike, 0.5 = right heel strike;"
                     " integrate phase += cadence(v) * dt",
            "contact": "[left, right] foot on the ground (heel / toe: which end touches)",
            "clips": f"{fps} Hz, {seconds:g} s, start at phase 0 with the pelvis at x = 0, "
                     "walk along +x at the speed",
            "table": "S speeds x P phases, treadmill frame (x relative to the ground moving "
                     "back at the speed)",
        },
        "files": {
            "motion_<speed>.npz": "mjlab tracking clip per speed",
            "reference_table.npz": "speed x phase table (read with reference.py)",
            "gait.yaml": "source motion (Gait Studio)",
            "metadata.json": "this file",
            "README.md": "field reference and usage",
        },
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    (out / "README.md").write_text(_readme(name, anchor, per_speed, body_names, fps, seconds))
    return out


def _readme(name: str, anchor: Anchor, per_speed: list[dict], body_names: list[str],
            fps: int, seconds: float) -> str:
    rows = "\n".join(
        f"| {p['speed_m_s']:.3f} | `{p['file']}` | {p['steps_per_min']:.0f} | "
        f"{p['step_length_m'] * 100:.1f} | "
        f"{'' if p['step_time_s'] is None else format(p['step_time_s'], '.2f')} | "
        f"{p['checks']['peak_joint_speed_rad_s']:.1f} | "
        f"{'; '.join(p['checks']['warnings']) or 'ok'} |" for p in per_speed)
    return f"""# {name}: reference motion for style imitation

Exported by Gait Studio from `gait.yaml` (authored at {anchor.speed:.3f} m/s,
{anchor.cadence * 120:.0f} steps/min). Robot: mjlab's Unitree G1 (29 joints).

## Files

| File | What |
|---|---|
| `motion_<speed>.npz` | one clip per speed, **mjlab motion-tracking format** ({fps} Hz, {seconds:g} s) |
| `reference_table.npz` | the gait cycle at every speed x 200 phases (treadmill frame) |
| `reference.py` | torch-free reader: `Reference(folder).lookup(v, phase)`, `.cadence(v)` |
| `metadata.json` | names, limits, timing, style, per-speed numbers and checks, conventions |
| `gait.yaml` | the source motion (open in Gait Studio to edit and re-export) |

## Speeds

| m/s | clip | steps/min | step cm | step s | peak joint rad/s | checks |
|---|---|---|---|---|---|---|
{rows}

## `motion_<speed>.npz` (mjlab tracking)

Keys read by `mjlab.tasks.tracking.mdp.commands.MotionLoader`, T frames:

- `fps` (1,)
- `joint_pos`, `joint_vel` (T, 29): rad, rad/s, in `joint_names` order (= mjlab Entity order)
- `body_pos_w` (T, 30, 3), `body_quat_w` (T, 30, 4 wxyz): world frame, `body_names` order
  (= mjlab Entity order, pelvis first)
- `body_lin_vel_w`, `body_ang_vel_w` (T, 30, 3): world frame (central differences)

Extra keys (ignored by mjlab): `phase`, `time` (T,), `contact`, `heel_contact`,
`toe_contact` (T, 2 = [left, right]), `joint_names`, `body_names`, `speed`, `cadence`.

The clip starts at phase 0 (left heel strike) with the pelvis at x = 0 and walks along +x.
It is {seconds:g} s of a periodic cycle, so it can also be looped (shift x by speed * duration).

Use one clip with mjlab's tracking task by pointing its motion file at it, e.g. the
authored speed's clip. To train one policy for all speeds, sample a clip per episode (or
use the table below).

## `reference_table.npz` (speed- and phase-conditioned)

S = {len(per_speed)} speeds (`speeds`, 0 to {anchor.speed:.3f} m/s), P = 200 phases (`phase`), and
`cadence` (S,) in cycles/s. Per (speed, phase):

- `joint_pos`, `joint_vel` (S, P, 29)
- `pelvis_pos` (S, P, 3): x relative to the ground moving back at the speed (treadmill);
  `pelvis_quat` (S, P, 4); `pelvis_lin_vel`, `pelvis_ang_vel` (S, P, 3) world
  (lin vel includes the forward speed)
- `body_pos`, `body_quat` (S, P, 30, ...): every body, treadmill frame
- `foot_pos`, `foot_quat` (S, P, 2, ...): sole sites [left, right]
- `contact`, `heel_contact`, `toe_contact` (S, P, 2): booleans

```python
from reference import Reference
ref = Reference(".")
phase = 0.0
for step in range(1000):
    v = 0.5                                  # commanded speed (m/s), within ref.speed_range
    phase = (phase + ref.cadence(v) * 0.02) % 1.0
    target = ref.lookup(v, phase)            # joint_pos, body_pos, contact, ...
```

Suggested policy inputs for style imitation: commanded speed, sin/cos(2*pi*phase).
Suggested rewards: joint_pos / joint_vel tracking, body positions relative to the pelvis
(`body_pos - pelvis_pos`), pelvis height and orientation, forward velocity vs the command,
and foot contacts matching `contact`.

## Conventions

World z up, x forward, y left, floor z = 0. Quaternions wxyz. Phase 0 = left heel strike,
0.5 = right heel strike, one cycle = two steps. Joint and body arrays are in MuJoCo order of
mjlab's G1; map by the names stored with them.

## How the speeds were generated

Speed = step length / step time. Below the authored speed, step length and step rate both
scale with sqrt(v / v0) (the walk ratio is kept); only the planted feet's fore-aft travel
shrinks (swing shape kept); the legs are re-solved by IK. Below {STAND_RAMP} m/s the motion
fades linearly into the standing pose; 0 m/s stands still. Planted feet are locked to the
ground (IK) when `lock_feet` is true in `metadata.json`.
"""
