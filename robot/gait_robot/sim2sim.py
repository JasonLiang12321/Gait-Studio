"""gait-robot-sim2sim: a scripted gantry start and drive of an exported policy, with metrics per
segment -- the simulator (gait-robot-sim) and the policy loop as in a manual session, over the
same ZMQ link.

    uv run gait-robot-sim2sim deploy/<export> [--noslip N] [--viewer PORT]

  gantry   the band holds the robot (joints at 0, "damp"); "init" moves it to the default
           pose; the band is lowered until the feet carry most of the weight; "policy"; the
           band is released
  drive    TIMELINE: stand, walk 0.3 / 0.6 m/s, turn left while walking, 0.85 m/s, stop,
           turn right in place, stand, walk backwards 0.20 m/s (an export without a
           backwards range stands), stand -- sent as keyboard keys (runtime.TwistCommand)

Per segment (after SETTLE s): speed and yaw rate against the command, sideways drift,
stance-foot slip, steps per second, the lowest pelvis height and falls. A foot counts as down
within DOWN_HEIGHT of its standing height, the same rule in any simulator. (gait-sim2sim, in
the training environment, runs this and the same drive in the training simulator.)

Connected to:
    uses     sim.py (the simulator), link.py + runtime.py (the policy loop)
    used by  the gait-robot-sim2sim command, gait_studio/rl/sim2sim.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gait_robot.runtime import Controller, DeployPolicy, Input, run

GANTRY = {"init": 0.5, "lower": 8.0, "policy": 11.0, "release": 13.0}  # s (init: 2 s)
BAND_LOWERED = 1.3  # band length (m) once lowered: the feet carry most of the weight
TIMELINE = (  # (time s, key presses, held keys, segment)
    (16.0, (), (), "stand"),
    (21.0, ("e",) * 6, ("w",), "walk 0.30"),
    (31.0, ("e",) * 6, ("w",), "walk 0.60"),
    (41.0, (), ("w", "a"), "walk 0.60 + turn left"),
    (47.0, ("e",) * 5, ("w",), "walk 0.85"),
    (57.0, (), (), "stop"),
    (62.0, (), ("d",), "turn in place right"),
    (70.0, (), (), "stand"),
    (76.0, ("space",) + ("e",) * 4, ("s",), "walk back 0.20"),
    (86.0, (), (), "stand"),
)
END = 92.0
SETTLE = 3.0  # s after each change before a segment is measured
FELL_Z = 0.5  # pelvis height (m) below which the robot has fallen
DOWN_HEIGHT = 0.01  # m above its standing height: a foot still counts as down


@dataclass
class Run:
    """Ground truth at the control rate (t: s since the drive start)."""
    t: np.ndarray  # (T,)
    pos: np.ndarray  # (T, 3) pelvis
    quat: np.ndarray  # (T, 4) pelvis, w x y z
    feet: np.ndarray  # (T, 2, 3)
    cmd: np.ndarray  # (T, 3) commanded (v, 0, w)


def _yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def segment_metrics(run: Run, timeline=TIMELINE, end: float = END) -> list[dict]:
    rows = []
    bounds = [s[0] for s in timeline] + [end]
    yaw = np.unwrap(_yaw(run.quat))
    dt = np.diff(run.t)
    vel = np.diff(run.pos[:, :2], axis=0) / dt[:, None]
    h = 0.5 * (yaw[1:] + yaw[:-1])
    fwd = vel[:, 0] * np.cos(h) + vel[:, 1] * np.sin(h)
    lat = -vel[:, 0] * np.sin(h) + vel[:, 1] * np.cos(h)
    wz = np.diff(yaw) / dt
    foot_v = np.linalg.norm(np.diff(run.feet[:, :, :2], axis=0), axis=-1) / dt[:, None]
    rest = np.percentile(run.feet[run.t >= timeline[0][0], :, 2], 5, axis=0)
    down = run.feet[:, :, 2] < rest + DOWN_HEIGHT
    stance, touchdown = down[1:] & down[:-1], down[1:] & ~down[:-1]
    for (start, _, _, label), stop in zip(timeline, bounds[1:]):
        m = (run.t[1:] >= start + SETTLE) & (run.t[1:] < stop)
        if not m.any():
            continue
        dur = float(run.t[1:][m][-1] - run.t[1:][m][0])
        st = stance[m]
        z = run.pos[1:][m][:, 2]
        rows.append({
            "segment": label,
            "cmd v": float(run.cmd[1:][m][:, 0].mean()), "v": float(fwd[m].mean()),
            "cmd w": float(run.cmd[1:][m][:, 2].mean()), "w": float(wz[m].mean()),
            "drift cm/s": 100 * float(lat[m].mean()),
            "slip cm/s": 100 * float(foot_v[m][st].mean()) if st.any() else 0.0,
            "steps/s": float(touchdown[m].sum()) / max(dur, 1e-6),
            "min z": float(z.min()), "fell": bool((z < FELL_Z).any()),
        })
    return rows


def mean_rows(runs: list[list[dict]]) -> list[dict]:
    out = []
    for j, first in enumerate(runs[0]):
        r = {k: float(np.mean([x[j][k] for x in runs])) for k in first
             if k not in ("segment", "fell")}
        r["segment"], r["fell"] = first["segment"], any(x[j]["fell"] for x in runs)
        out.append(r)
    return out


def table(rows: list[dict]) -> str:
    cols = ("cmd v", "v", "cmd w", "w", "drift cm/s", "slip cm/s", "steps/s", "min z")
    out = [f"{'segment':24s}" + "".join(f"{c:>11s}" for c in cols) + "   fell"]
    for r in rows:
        out.append(f"{r['segment']:24s}" + "".join(f"{r[c]:11.2f}" for c in cols)
                   + f"   {'FELL' if r['fell'] else '-'}")
    return "\n".join(out)


class Script:
    """The gantry steps and TIMELINE as runtime.run events (the gantry through sim_ctl)."""

    def __init__(self, backend):
        self.backend = backend
        self.gantry = dict(GANTRY)
        self.events = list(TIMELINE)
        self.held: set[str] = set()

    def __call__(self, t: float):
        mode = None
        for what in [k for k, at in self.gantry.items() if t >= at]:
            del self.gantry[what]
            if what in ("init", "policy"):
                mode = what
            elif what == "lower":
                self.backend.sim_control(band=True, length=BAND_LOWERED)
            elif what == "release":
                self.backend.sim_control(band=False)
        presses = []
        while self.events and t >= self.events[0][0]:
            _, keys, held, _ = self.events.pop(0)
            presses += keys
            self.held = set(held)
        return mode, Input(presses=presses, held=set(self.held))


def drive_deploy(export_dir: Path, noslip: int | None = None,
                 viewer_port: int | None = None) -> Run:
    """gait-robot-sim in its own process, the policy loop here over the ZMQ link, the
    scripted gantry and drive; the simulator's ground truth with the commands."""
    import multiprocessing as mp
    import time

    from gait_robot.link import SimBackend
    from gait_robot.sim import serve

    pol = DeployPolicy(export_dir)
    ctl = Controller(pol)
    gt = export_dir / "sim2sim_truth.npz"
    ctx = mp.get_context("spawn")
    stop, ready = ctx.Event(), ctx.Event()
    sim = ctx.Process(target=serve, args=(export_dir, viewer_port, noslip, gt, stop, ready))
    sim.start()
    if not ready.wait(60):
        raise RuntimeError("the simulator did not start")
    log = []
    try:
        backend = SimBackend(pol.joint_names)
        t_start = time.time()
        run(backend, ctl, Script(backend), END,
            on_step=lambda t, s, c: log.append((t_start + t, pol.twist.copy())))
        backend.close()
    finally:
        stop.set()
        sim.join(timeout=30)
    print(f"policy loop: {len(log)} steps, {ctl.overruns} late, {ctl.stale} stale")
    g = np.load(gt)
    t_cmd = np.array([x[0] for x in log])
    cmd = np.array([x[1] for x in log])
    t = g["t"] - t_cmd[0]
    idx = np.clip(np.searchsorted(t_cmd, g["t"], side="right") - 1, 0, len(cmd) - 1)
    return Run(t=t, pos=g["qpos"][:, :3], quat=g["qpos"][:, 3:7], feet=g["feet"], cmd=cmd[idx])


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-robot-sim2sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--noslip", type=int, default=None,
                    help="MuJoCo no-slip iterations (default: as trained, 0)")
    ap.add_argument("--viewer", type=int, metavar="PORT", help="show the robot in a browser")
    a = ap.parse_args()
    rows = segment_metrics(drive_deploy(a.export_dir, a.noslip, a.viewer))
    print(f"\ndeploy runtime + MuJoCo backend ({a.export_dir})\n" + table(rows))
    if any(r["fell"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
