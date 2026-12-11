"""gait-robot-sim's view of the policy: gait-robot's speed bar, and the reference gait drawn as
a ghost over the simulated robot, both from gait-robot's policy_status (link.py).

The ghost is the export's pose at the policy's own gait clock (phase, signed reference
speed): what the style rewards asked of the robot in training, placed at the robot -- its
position and heading -- with the reference's height, tilt and joint angles. Turning in place
blends in the export's stepping in place, as in training.

The reference is the export named in the deploy's policy.yaml (source.reference), found
beside the deploy folder, in exports/ or given with --reference; it must have the same gait
fingerprint (gait_sha256). When gait-robot switches policy, the ghost's reference follows.
Needs gait_studio (the training environment, where gait-robot-sim runs for its viewer anyway).

Connected to:
    uses     gait_studio/reference.py (the ghost's poses), switch.py (export list),
             viewer.py (mesh helpers), link.py's policy_status
    used by  sim.py
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

# gait_studio.rl.gait_command's: below TURN_SPEED a turn counts as turning in place, fully
# from TURN_RATE (kept equal by a test)
TURN_SPEED, TURN_RATE = 0.3, 0.2
STATUS_TIMEOUT = 1.0  # s without a policy_status: gait-robot isn't running, hide the ghost
DRAW_HZ = 30
LIST_EVERY_S = 3.0  # s: the deploy folder is listed again
PRELOAD_GAP_S = 0.2  # s between preloaded references (a startup trickle, not a burst)  # the panel's own thread (off the simulator's real-time loop)
GHOST_RGB, GHOST_OPACITY = (60, 140, 255), 0.35  # as gait-robot's viewer


def find_reference(export_dir: Path, override: Path | None = None) -> tuple[Path | None, str]:
    """The deploy's reference export (path, or None and why not)."""
    import yaml

    src = yaml.safe_load((export_dir / "policy.yaml").read_text()).get("source", {})
    name, sha = src.get("reference"), src.get("gait_sha256")
    if override is None and not name:
        return None, "policy.yaml names no reference"
    root = Path(__file__).resolve().parents[2]  # custom_walk
    cands = [override] if override else [export_dir / name, root / "exports" / name,
                                         Path.cwd() / "exports" / name]
    for p in cands:
        if p is not None and p.is_file():
            got = str(np.load(p)["gait_sha256"])
            if sha and got != sha:
                return None, f"{p} is another version of the gait (gait_sha256 differs)"
            return p, ""
    return None, f"{name} not found (looked in {', '.join(str(c.parent) for c in cands)})"


def _yaw(q) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _qmul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


class ReferenceGhost:
    """The export's pose at a gait clock, as a full qpos of the sim's model."""

    def __init__(self, path: Path, m, mj):
        import torch

        from gait_studio.reference import Reference

        self.torch = torch
        self.path = path
        self.ref = Reference(str(path), device="cpu")
        names = [str(n) for n in np.load(path)["joint_names"]]
        jid = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in names]
        self.qadr = m.jnt_qposadr[jid]
        self.nq = m.nq

    def target(self, v: float, phase: float, turn: float) -> dict[str, np.ndarray]:
        """GaitCommand's target fields at speed |v|, `phase` and yaw-rate command `turn`."""
        t = self.torch
        vv, ph = t.tensor([abs(v)]), t.tensor([phase])
        out = {k: x[0].numpy().astype(float) for k, x in self.ref.lookup(vv, ph).items()}
        if self.ref.in_place is not None:
            slow = 1.0 - min(abs(v) / TURN_SPEED, 1.0)
            w = slow * min(abs(turn) / TURN_RATE, 1.0)
            if w > 0:
                ip = {k: x[0].numpy().astype(float)
                      for k, x in self.ref.lookup_in_place(ph).items()}
                for k in ("joint_pos", "pelvis_pos"):
                    out[k] = (1 - w) * out[k] + w * ip[k]
                a, b = out["pelvis_quat"], ip["pelvis_quat"]
                b = -b if float(np.dot(a, b)) < 0 else b
                q = (1 - w) * a + w * b
                out["pelvis_quat"] = q / np.linalg.norm(q)
        return out

    def qpos(self, status: dict, robot_qpos: np.ndarray) -> np.ndarray:
        """At the robot's spot and heading (its heading minus the reference's own hip yaw,
        as GaitCommand.travel_heading), the reference's height, tilt and joints."""
        tg = self.target(status.get("v_ref", 0.0), status.get("phase", 0.0),
                         status["twist"][2] if status.get("twist") else 0.0)
        heading = _yaw(robot_qpos[3:7]) - _yaw(tg["pelvis_quat"])
        q = np.zeros(self.nq)
        q[:2] = robot_qpos[:2]
        q[2] = tg["pelvis_pos"][2]
        q[3:7] = _qmul(np.array([np.cos(heading / 2), 0, 0, np.sin(heading / 2)]),
                       tg["pelvis_quat"])
        q[self.qadr] = tg["joint_pos"]
        return q


class PolicyPanel:
    """The sim viewer's "Policy (gait-robot)" folder: the speed bar and the ghost."""

    def __init__(self, server, m, mj, export_dir: Path, reference: Path | None = None):
        from gait_robot.viewer import add_meshes

        self.server, self.m, self.mj = server, m, mj
        self.d = mj.MjData(m)
        self.export = str(Path(export_dir).resolve())
        self._ghosts: dict[str, tuple] = {}  # export -> (ghost, why): loaded once
        self.ghost, why = self._load(Path(export_dir), reference)
        self._ghosts[self.export] = (self.ghost, why)
        gui = server.gui
        with gui.add_folder("Policy (gait-robot)"):
            self.bar = gui.add_html("")
            self.show_ghost = gui.add_checkbox(
                "Show reference gait", initial_value=self.ghost is not None,
                disabled=self.ghost is None,
                hint="The export's pose at the policy's gait clock (what training asked "
                     "for), drawn over the robot" + ("" if self.ghost else f": {why}"))
            self.note = gui.add_markdown("" if self.ghost else f"*No reference gait: {why}*")
            from gait_robot.switch import list_exports

            self.root = Path(export_dir).resolve().parent
            names = tuple(list_exports(self.root)) or (Path(export_dir).name,)
            cur = Path(export_dir).resolve().name
            self.pick = gui.add_dropdown("Deploy", names,
                                         initial_value=cur if cur in names else names[0])
            go = gui.add_button("Switch", hint="gait-robot: commands 0, stand, then ramp in "
                                                "the new policy (2 s)")
            go.on_click(lambda _: self._ask(self.pick.value))
            self.switch_note = gui.add_html("")
        self._requests: list[str] = []
        self._listed = 0.0
        self.nodes = add_meshes(server, m, mj, "/reference_ghost", GHOST_RGB, GHOST_OPACITY)
        self._bar = None
        self._lock = threading.Lock()
        self._latest: tuple | None = None
        self._stop = threading.Event()
        threading.Thread(target=self._draw_loop, daemon=True).start()
        threading.Thread(target=self._preload, daemon=True).start()
        print(f"reference gait: {self.ghost.path}" if self.ghost
              else f"reference gait: off ({why})")

    def _load(self, export_dir: Path, reference: Path | None = None):
        """The export's reference ghost (or None and why not)."""
        path, why = find_reference(export_dir, reference)
        if path is None:
            return None, why
        try:
            return ReferenceGhost(path, self.m, self.mj), ""
        except ImportError as e:
            return None, f"needs gait_studio (run from the training environment): {e}"

    def _preload(self) -> None:
        """Every deploy folder's reference, loaded now (spaced out), so a switch has nothing to
        load: a ~25 ms load on the panel's thread at the switch held up the simulator's
        real-time loop (same process) with browsers connected -- past gait-robot's 50 ms
        stale-state limit it damps."""
        from gait_robot.switch import list_exports

        for name in list_exports(self.root):
            if self._stop.is_set():
                return
            key = str((self.root / name).resolve())
            if key not in self._ghosts:
                try:
                    self._ghosts[key] = self._load(self.root / name)
                except Exception as e:  # noqa: BLE001 -- a bad folder: no ghost for it
                    self._ghosts[key] = (None, repr(e))
                time.sleep(PRELOAD_GAP_S)

    def _follow(self, export: str) -> None:
        """gait-robot switched policy: that export's reference for the ghost (preloaded)."""
        self.export = export
        if export not in self._ghosts:  # (a folder added after the start)
            self._ghosts[export] = self._load(Path(export))
        self.ghost, why = self._ghosts[export]
        self.show_ghost.disabled = self.ghost is None
        self.note.content = "" if self.ghost else f"*No reference gait: {why}*"
        print(f"policy switched to {Path(export).name}; reference gait: "
              f"{self.ghost.path if self.ghost else f'off ({why})'}")

    def update(self, status: dict | None, age: float, robot_qpos: np.ndarray,
               offset=None) -> None:
        """Hand over the latest state (cheap: the simulator's loop calls this); the panel's
        thread draws it. `offset`: the scene's shift (mjviser's camera tracking moves the
        world by minus the tracked body's position; the ghost must move with it)."""
        with self._lock:
            self._latest = (status, time.monotonic() - age, np.array(robot_qpos, float),
                            None if offset is None else np.array(offset, float))

    def _ask(self, name: str) -> None:
        with self._lock:
            self._requests.append(name)

    def take_requests(self) -> list[str]:
        """Switch requests from the button, for the simulator's loop to send."""
        with self._lock:
            out, self._requests = self._requests, []
        return out

    def _list(self) -> None:
        from gait_robot.switch import list_exports

        names = tuple(list_exports(self.root))
        if names and tuple(self.pick.options) != names:
            keep = self.pick.value
            self.pick.options = names
            if keep in names:
                self.pick.value = keep

    def close(self) -> None:
        self._stop.set()

    def _draw_loop(self) -> None:
        while not self._stop.wait(1.0 / DRAW_HZ):
            with self._lock:
                latest = self._latest
            if latest is None:
                continue
            status, seen, qpos, offset = latest
            try:
                self._draw(status, time.monotonic() - seen, qpos, offset)
            except Exception as e:  # noqa: BLE001 -- drawing must never stop the simulator
                print(f"viewer: policy panel: {e!r}")

    def _draw(self, status: dict | None, age: float, robot_qpos: np.ndarray, offset) -> None:
        from gait_robot.viewer import Viewer, place

        live = status is not None and age < STATUS_TIMEOUT
        if live and status.get("export") and status["export"] != self.export:
            self._follow(status["export"])
        if time.monotonic() - self._listed > LIST_EVERY_S:  # new exports show up
            self._listed = time.monotonic()
            self._list()
        note = ""
        if not live:
            note = "gait-robot not running: nothing to switch"
        elif status.get("switching"):
            note = (f"<b style='color:#d9822b'>switching to {status['switching']}</b> · "
                    f"{status.get('switch_state', '')}")
        elif status.get("switch_note"):
            note = status["switch_note"]
        note = f"<div style='font-size:0.85em'>{note}</div>"
        if note != self.switch_note.content:
            self.switch_note.content = note
        bar = Viewer.speed_html(status if live else None)
        if live and status.get("policy"):
            busy = status.get("switching")
            bar = (f"<div style='font-size:0.85em'>policy <b>{status['policy']}</b>"
                   + (f" · <b style='color:#d9822b'>switching to {busy}</b>" if busy else "")
                   + "</div>" + bar)
        if not live:
            bar += "<div style='font-size:0.8em;opacity:0.7'>waiting for gait-robot</div>"
        if bar != self._bar:
            self.bar.content = self._bar = bar
        show = live and self.ghost is not None and bool(self.show_ghost.value)
        if show:
            self.d.qpos[:] = self.ghost.qpos(status, robot_qpos)
            self.mj.mj_kinematics(self.m, self.d)
        with self.server.atomic():
            place(self.mj, self.nodes, self.d, show, offset)
