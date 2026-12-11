"""Export a motion for RL training: one .npz with everything training needs from it.

Contents: the reference pose at every speed from 0 to the motion's speed v0 (every
SPEED_STEP m/s, plus v0) at PHASES points of the cycle; the numbers the cadence and contact
rules need (cadence, contact timing, the standing fade); joint and body names; and the source
gait.yaml text. Training reads it with reference.Reference.

Frames: x along the walking direction, y left, z up, floor at z = 0. The pelvis position is
relative to ground moving back at the speed (pelvis_pos x is the pelvis' surge about v * t);
body positions are relative to the pelvis, axes not turned with it. Quaternions are w x y z.

Connected to:
    uses     engine.py (the motion at each speed), gait.py, robot.py, ik.py
    used by  app.py (Export button), editor.py; read by reference.py in training
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from gait_studio.engine import STAND_RAMP, Trajectory, motion_at_speed, stepping_in_place
from gait_studio.gait import Anchor
from gait_studio.ik import LimbIK
from gait_studio.robot import Robot

SCHEMA_VERSION = 4  # 3: contact timing per speed (liftoff_v, foot_flat_v, heel_off_v)
# 4: stepping in place, for turning in place (inplace_* fields, engine.stepping_in_place)
SPEED_STEP = 0.01  # m/s between table rows
PHASES = 200  # samples per gait cycle
# mjlab's G1 tracking bodies (tasks/tracking/config/g1); the pelvis has its own fields
KEY_BODIES = ("left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
              "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
              "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
              "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link")
_POSE_FIELDS = ("joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat", "pelvis_lin_vel",
                "pelvis_ang_vel")


def export_speeds(anchor: Anchor, step: float | None = None) -> np.ndarray:
    """0, step, 2 step, ... up to the motion's own speed (included; nothing faster)."""
    step = SPEED_STEP if step is None else step
    v0 = round(float(anchor.speed), 4)
    grid = np.round(np.arange(0.0, v0, step), 4)
    grid = grid[grid < v0 - 0.25 * step]
    return np.append(grid, v0)


def _key_bodies(robot: Robot, tr: Trajectory, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(pos relative to the pelvis (P, K, 3), quat (P, K, 4)) in the travel frame."""
    data = robot.new_data()
    pos, quat = [], []
    for i in range(len(tr.phase)):
        robot.fk(tr.qpos(i), data)
        pos.append(data.xpos[ids] - data.xpos[1])
        quat.append(data.xquat[ids].copy())
    return np.array(pos), np.array(quat)


def build_reference(robot: Robot, anchor: Anchor, *, lock_feet: bool = True,
                    step: float | None = None,
                    progress: Callable[[int, int], None] | None = None) -> dict[str, np.ndarray]:
    """The reference table (see the module docstring) as arrays."""
    ik = LimbIK(robot)
    speeds = export_speeds(anchor, step)
    ids = [robot.model.body(n).id for n in KEY_BODIES]
    cols: dict[str, list] = {k: [] for k in (*_POSE_FIELDS, "body_pos", "body_quat")}
    timing_rows = []  # (liftoff, foot_flat, heel_off) per speed: slower steps stay down longer
    for n, v in enumerate(speeds):
        if progress:
            progress(n, len(speeds))
        tr = motion_at_speed(robot, anchor, float(v), num_samples=PHASES, ik=ik,
                             plant_feet=lock_feet)
        for k in _POSE_FIELDS:
            cols[k].append(getattr(tr, k))
        bp, bq = _key_bodies(robot, tr, ids)
        cols["body_pos"].append(bp)
        cols["body_quat"].append(bq)
        tt = tr.timing or anchor.timing
        timing_rows.append((tt.liftoff, tt.foot_flat, tt.heel_off))
    if progress:
        progress(len(speeds), len(speeds))
    t = anchor.timing
    out = {k: np.stack(v).astype(np.float32) for k, v in cols.items()}
    ip = stepping_in_place(robot, anchor, num_samples=PHASES, ik=ik, plant_feet=lock_feet)
    for k in _POSE_FIELDS:
        out[f"inplace_{k}"] = getattr(ip, k).astype(np.float32)
    bp, bq = _key_bodies(robot, ip, ids)
    out["inplace_body_pos"], out["inplace_body_quat"] = bp.astype(np.float32), bq.astype(np.float32)
    out["inplace_liftoff"] = np.float64(ip.timing.liftoff)
    out["inplace_cadence"] = np.float64(ip.cadence)
    out.update(
        speeds=speeds.astype(np.float32),
        phase=(np.arange(PHASES) / PHASES).astype(np.float32),
        v0=np.float32(anchor.speed), cadence0=np.float32(anchor.cadence),
        stand_ramp=np.float32(min(STAND_RAMP, anchor.speed)),
        liftoff=np.float32(t.liftoff), foot_flat=np.float32(t.foot_flat),
        heel_off=np.float32(t.heel_off),
        # per speed (float64: a phase on a timing boundary must land where the generator put it)
        liftoff_v=np.array([r[0] for r in timing_rows]),
        foot_flat_v=np.array([r[1] for r in timing_rows]),
        heel_off_v=np.array([r[2] for r in timing_rows]),
        joint_names=np.array(robot.joint_names), body_names=np.array(KEY_BODIES),
    )
    return out


def export_reference(robot: Robot, anchor: Anchor, gait_yaml: str, path: str | Path, *,
                     lock_feet: bool = True, step: float | None = None,
                     progress: Callable[[int, int], None] | None = None) -> Path:
    """Write the reference to `path` (.npz added if missing); returns the path."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    table = build_reference(robot, anchor, lock_feet=lock_feet, step=step, progress=progress)
    np.savez(path, **table, schema_version=np.int32(SCHEMA_VERSION),
             gait_yaml=np.array(gait_yaml),
             gait_sha256=np.array(hashlib.sha256(gait_yaml.encode()).hexdigest()))
    return path


def gait_yaml_of(path: str | Path) -> str:
    """The gait.yaml text stored in an export (to open it in Gait Studio again)."""
    with np.load(path) as d:
        return str(d["gait_yaml"])
