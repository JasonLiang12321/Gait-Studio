"""gait-robot's viewer: the robot as the policy measures it, what the policy would do with
it, and whether the inputs look sane -- in the browser (http://localhost:8091).

- Solid robot: drawn only from what the policy receives, the joint encoders and the IMU
  orientation. If it does not look like the real robot (an arm the wrong way, a tilt the
  robot does not have), the policy is being fed wrong data.
- Orange arrow, from a point ARROW_AHEAD in front of the pelvis (it moves and tilts with
  the pelvis): gravity as the policy observes it (its projected_gravity
  input, pelvis frame), turned by the drawn pelvis. It should point straight down; tilted
  means the policy's gravity input and the IMU orientation disagree (a frame, sign or
  history-order bug).
- Blue ghost (off by default, "Show the policy's target"): the pose the policy commands. In damp and init the policy runs on the same
  measurements without being sent anything (the preview), so you see what it would do
  before "policy"; in policy mode it is its actual target.
- Checks: tilt, gyro, joints in range, the size of the policy's action, how far its target
  is from the measured pose, late / stale steps, whether "policy" would start now and the
  guard's last trip (runtime.Controller) -- green, orange, red.
- Policy: which export is running; pick another under the same deploy folder and Switch
  (switch.py: commands 0, brought to a stand, the new one ramped in). Orange while switching.
- Decoupled arms (WBC): a checkbox and one slider per arm joint; the arms follow the
  sliders, the legs and waist the policy (runtime.ArmOverride, arm_panel.py).
- Go to distance: walk a set distance straight ahead on leg odometry (odometry.py,
  goto_panel.py), Execute / Stop, and how far it has come.
- Controls: the same as the keys (Init / Policy / Damp, walk / walk back, set speed, turn),
  and a green speed bar: the commanded speed, a tick at the set speed, full width the top
  speed; orange, with "BACK CAP", when walking backwards is held at max_back_speed.

The robot does not know where it is: the pelvis is drawn over the origin, its height set so
the lowest foot touches the floor (on the gantry it is drawn standing). Plain viser (not
mjviser, which needs Python >= 3.11) and MuJoCo kinematics on gait-export's robot.mjb.
Drawing runs in its own thread at VIEW_HZ, off the control loop.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np

from gait_robot.browser_keys import KeyServer, add_teleop
from gait_robot.robot import KEY_MODES
from gait_robot.runtime import (GUARD_SPEED, PERF_KEYS, PERF_WINDOW, Input, TwistCommand,
                                projected_gravity)

VIEW_HZ = 20
LIST_EVERY_S = 3.0  # s: the deploy folder is listed again (new exports appear)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
TURNS = {"left": {"left"}, "straight": set(), "right": {"right"}}
WALK = {"stop": set(), "walk": {"w"}, "back": {"s"}}  # the Walk buttons: as holding w / s
BAR_CAP = "#d9822b"  # the backwards cap reached
BAR_GREEN, BAR_TRACK = "#2e9e44", "rgba(128,128,128,0.25)"
GHOST_RGB, GHOST_OPACITY = (60, 140, 255), 0.35
ARROW_RGB, ARROW_LENGTH = (255, 110, 0), 0.5  # m
ARROW_AHEAD = 0.3  # m in front of the pelvis (its x axis): a point under it hides between the legs
# (ok below, warn below) -- else red
TILT_DEG = (15.0, 30.0)
GYRO = (0.5, 1.5)  # rad/s
ACTION = (3.0, 4.0)  # |raw action|: in training 99 % under 2.1, the largest 3.0
SPEED = (8.0, GUARD_SPEED)  # rad/s, any joint: normal walking up to 7.9; the guard's limit
ACTION_BAR = 8.0  # |action| for a full bar
LIMIT_MARGIN = 0.02  # rad outside the joint range before it counts
COLORS = ("#2e9e44", "#e08a00", "#d32f2f")
# the panel's own font (viser's), larger; digits of equal width so numbers do not jiggle
FONT = "font-size:14px;line-height:1.55;font-variant-numeric:tabular-nums"
CELL = "white-space:nowrap;overflow:hidden;text-overflow:ellipsis"
TABLE = "width:100%;table-layout:fixed;border-collapse:collapse"


def _level(x: float, bounds: tuple[float, float]) -> int:
    return 0 if x < bounds[0] else 1 if x < bounds[1] else 2


class _Pose:
    """MuJoCo forward kinematics for one drawn robot."""

    def __init__(self, m, mj, qadr, soles):
        self.m, self.mj, self.qadr, self.soles = m, mj, qadr, soles
        self.d = mj.MjData(m)

    def set(self, joint_pos: np.ndarray, quat: np.ndarray) -> None:
        """The pose, the lowest foot (its contact capsules' lowest point) on the floor."""
        m, mj, d = self.m, self.mj, self.d
        d.qpos[:3] = 0.0
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = joint_pos
        mj.mj_kinematics(m, d)
        low = min(d.geom_xpos[g, 2] - abs(d.geom_xmat[g, 8]) * m.geom_size[g, 1]
                  - m.geom_size[g, 0] for g in self.soles)
        d.qpos[2] = -low
        mj.mj_kinematics(m, d)


def add_meshes(server, m, mj, root: str, rgb, opacity) -> list[tuple[int, object]]:
    """The robot's visual meshes, one scene node each (posed every frame by `place`); `rgb`
    None: the model's colours."""
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        k = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[k], m.mesh_vertnum[k]
        f0, nf = m.mesh_faceadr[k], m.mesh_facenum[k]
        mat = m.geom_matid[g]
        color = rgb or tuple(int(255 * c) for c in
                             (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g])[:3])
        node = server.scene.add_mesh_simple(
            f"{root}/geom_{g}", vertices=np.array(m.mesh_vert[v0:v0 + nv]),
            faces=np.array(m.mesh_face[f0:f0 + nf]), color=color, opacity=opacity,
            cast_shadow=opacity is None, visible=False)
        out.append((g, node))
    return out


def place(mj, nodes, d, visible: bool, offset=None) -> None:
    """Pose `add_meshes`' nodes from MjData `d` (after kinematics), shifted by `offset` (a
    scene that moves the world, as mjviser's camera tracking), or hide them."""
    q = np.zeros(4)
    shift = np.zeros(3) if offset is None else np.asarray(offset, float)
    for g, node in nodes:
        if visible:
            mj.mju_mat2Quat(q, d.geom_xmat[g])
            node.position = tuple(d.geom_xpos[g] + shift)
            node.wxyz = tuple(q)
        if node.visible != visible:
            node.visible = visible


class Viewer:
    """The viewer. `show(snapshot)` from the control loop (cheap: no drawing there);
    `__call__(t)` is an events source like the keyboard's: (mode, Input, source)."""

    def __init__(self, export_dir: Path, policy, port: int, remote: bool = False,
                 hosts: list[str] | None = None, switcher=None, arms=None, goto=None):
        import mujoco
        import viser

        self.mj = mujoco
        self.pol = policy
        self.switcher = switcher
        self.arms = arms  # runtime.ArmOverride: the "Decoupled arms" sliders
        self.goto = goto  # odometry.GoTo: the "Go to distance" folder
        if switcher is not None:
            switcher.on_switch.append(lambda p: setattr(self, "pol", p))
        m = self.m = mujoco.MjModel.from_binary_path(str(Path(export_dir) / "robot.mjb"))
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}")
               for n in policy.joint_names]
        qadr = m.jnt_qposadr[jid]
        feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{n}") for n in FEET}
        soles = [g for g in range(m.ngeom) if m.geom_bodyid[g] in feet
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
        self.robot, self.ghost = _Pose(m, mujoco, qadr, soles), _Pose(m, mujoco, qadr, soles)

        self._lock = threading.Lock()
        self._snap: dict | None = None
        self._mode: str | None = None
        self._presses: list[str] = []
        self._turn = "straight"
        self._walk = "stop"
        self._stop = threading.Event()

        self.server = viser.ViserServer(port=port, label="gait-robot")
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid("/floor", width=6.0, height=6.0, cell_size=0.5)
        self._robot_nodes = self._add_meshes("/robot", None, None)
        self._ghost_nodes = self._add_meshes("/ghost", GHOST_RGB, GHOST_OPACITY)
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
        # drawn along -z in its own frame, turned each frame to the observed gravity
        self._arrow = self.server.scene.add_arrows(
            "/gravity", points=np.array([[[0, 0, 0], [0, 0, -ARROW_LENGTH]]]),
            colors=ARROW_RGB, shaft_radius=0.02, head_radius=0.05, head_length=0.12,
            visible=False)
        self.keys = None  # browser_keys.KeyServer: this page's keys, while ticked
        try:
            self.keys = KeyServer(port + 1)
        except OSError as e:
            print(f"viewer: no browser keys (port {port + 1}: {e})\r")
        self._gui(remote)
        threading.Thread(target=self._draw_loop, daemon=True).start()
        for host in hosts or ["localhost"]:
            print(f"viewer: http://{host}:{port}\r")

    # -- scene -------------------------------------------------------------------------------
    def _add_meshes(self, root: str, rgb, opacity) -> list[tuple[int, object]]:
        return add_meshes(self.server, self.m, self.mj, root, rgb, opacity)

    def _place(self, nodes, pose: _Pose, visible: bool) -> None:
        place(self.mj, nodes, pose.d, visible)

    def _draw_loop(self) -> None:
        shown = shown_bar = None
        listed = 0.0
        while not self._stop.is_set():
            if self.switcher is not None:
                try:
                    html = self.policy_html(self.switcher.status())
                    if html != self.policy_panel.content:
                        self.policy_panel.content = html
                    if time.monotonic() - listed > LIST_EVERY_S:  # new exports show up
                        listed = time.monotonic()
                        self._list_exports()
                except Exception as e:  # noqa: BLE001
                    print(f"viewer: {e!r}\r")
            with self._lock:
                snap = self._snap
            if snap is not None:
                try:
                    self.robot.set(snap["joint_pos"], snap["quat"])
                    ghost = snap["policy_q"] is not None and self.show_ghost.value
                    if ghost:
                        self.ghost.set(snap["policy_q"], snap["quat"])
                    pos, wxyz = self._gravity_pose(snap)
                    with self.server.atomic():
                        self._place(self._robot_nodes, self.robot, True)
                        self._place(self._ghost_nodes, self.ghost, ghost)
                        self._arrow.position, self._arrow.wxyz = pos, wxyz
                        if not self._arrow.visible:
                            self._arrow.visible = True
                    bar = self.speed_html(snap)
                    if bar != shown_bar:
                        self.speed_bar.content = shown_bar = bar
                    text = self.report(snap)
                    if text != shown:
                        self.panel.content = shown = text
                    self.joint_panel.content = self.joints(snap)
                    if self.goto is not None:
                        self.goto_panel.show(snap.get("goto"))
                    self.timing_panel.content = self.timing(snap)
                except Exception as e:  # noqa: BLE001 -- drawing must never stop the robot
                    print(f"viewer: {e!r}\r")
            time.sleep(1.0 / VIEW_HZ)

    def _gravity_pose(self, snap: dict):
        """The arrow at the pelvis, along the observed gravity turned into the world by the
        drawn pelvis orientation (the measured one: straight down when they agree)."""
        d = self.robot.d
        g_body = snap["gravity_obs"]
        if g_body is None:  # no observation yet: from the IMU, as the policy would
            g_body = projected_gravity(np.asarray(snap["quat"], float))
        g = d.xmat[self.pelvis].reshape(3, 3) @ np.asarray(g_body, float)
        g /= max(np.linalg.norm(g), 1e-9)
        down = np.array([0.0, 0.0, -1.0])
        axis, c = np.cross(down, g), float(down @ g)
        if np.linalg.norm(axis) < 1e-9:
            q = (1.0, 0.0, 0.0, 0.0) if c > 0 else (0.0, 1.0, 0.0, 0.0)
        else:
            q = np.array([1.0 + c, *axis])
            q = tuple(q / np.linalg.norm(q))
        R = d.xmat[self.pelvis].reshape(3, 3)
        return tuple(d.xpos[self.pelvis] + ARROW_AHEAD * R[:, 0]), q

    # -- checks ------------------------------------------------------------------------------
    def checks(self, snap: dict) -> list[tuple[int, str, str]]:
        """The sanity checks: (level 0 ok / 1 warn / 2 bad, name, value). Always the same
        rows, so the panel keeps its size."""
        pol = self.pol
        names = [n.replace("_joint", "") for n in pol.joint_names]
        q = snap["joint_pos"]
        g = projected_gravity(np.asarray(snap["quat"], float))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
        gyro = float(np.linalg.norm(snap["gyro"]))
        out = (q < pol.q_min - LIMIT_MARGIN) | (q > pol.q_max + LIMIT_MARGIN)
        dq = np.abs(snap["joint_vel"])
        k = int(np.argmax(dq))
        rows = [
            (_level(tilt, TILT_DEG), "tilt (IMU)", f"{tilt:.1f}°"),
            (_level(gyro, GYRO), "gyro", f"{gyro:.2f} rad/s"),
            (2 if out.any() else 0, "joints in range",
             "all" if not out.any() else ", ".join(np.array(names)[out])),
            (_level(float(dq[k]), SPEED), "max joint speed", f"{dq[k]:.1f} rad/s  {names[k]}"),
        ]
        if snap["policy_q"] is not None:
            a = np.abs(snap["action"])
            i = int(np.argmax(a))
            rows.append((_level(float(a[i]), ACTION), "max |action|", f"{a[i]:.2f}  {names[i]}"))
        else:
            rows.append((1, "max |action|", "— (no preview)"))
        rows.append((2 if snap["stale"] else 1 if snap["late"] else 0, "late / stale",
                     f"{snap['late']} / {snap['stale']}"))
        if snap["mode"] == "policy":
            rows.append((0, "guard", "armed"))
        elif snap["refuse"]:
            rows.append((2, "policy (m) now", f"refused: {snap['refuse']}"))
        else:
            rows.append((0, "policy (m) now", "allowed"))
        rows.append((2, "guard tripped", snap["tripped"]) if snap["tripped"] else
                    (0, "guard tripped", "—"))
        return rows

    @staticmethod
    def speed_html(snap: dict | None) -> str:
        """The speed bar: green to the commanded speed, a dark tick at the set speed (q / e),
        full width the top speed (walking backwards: the top backwards speed); orange with a
        BACK CAP note while walking backwards is held at that cap (the set speed or the
        stick asks for more)."""
        capped = False
        if snap is None or snap.get("max_speed") is None:
            v = setp = 0.0
            top, back = 1.0, 0.0
        else:
            v, setp, top = float(snap["twist"][0]), snap["set_speed"], snap["max_speed"]
            back = snap.get("max_back_speed") or 0.0
            capped = bool(snap.get("back_capped"))
            if v < 0:
                setp = -setp  # the tick on the backwards side

        def frac(x):
            full = back if x < 0 else top
            return f"{100.0 * min(abs(x) / full, 1.0) if full > 0 else 0.0:.1f}%"
        bar = (f"<div style='position:relative;height:16px;border-radius:4px;"
               f"background:{BAR_TRACK};overflow:hidden'>"
               f"<div style='height:100%;width:{frac(v)};"
               f"background:{BAR_CAP if capped else BAR_GREEN}'></div>"
               f"<div style='position:absolute;top:0;bottom:0;left:{frac(setp)};width:2px;"
               f"margin-left:-1px;background:currentColor;opacity:0.7'></div></div>")
        cap = (f" · <b style='color:{BAR_CAP}'>BACK CAP {back:.2f}</b>" if capped and back > 0
               else f" · <b style='color:{BAR_CAP}'>NO BACKWARDS</b>" if capped else "")
        text = (f"<div style='{CELL}'><b style='color:{BAR_CAP if capped else BAR_GREEN}'>"
                f"{v:.2f} m/s{' back' if v < 0 else ''}</b> · set {abs(setp):.2f} · max "
                f"{top:.2f}{f' / back {back:.2f}' if back > 0 else ''}{cap}</div>")
        return f"<div style='{FONT}'>{text}{bar}</div>"

    def report(self, snap: dict) -> str:
        """The status panel (HTML): fixed layout, fixed rows, no wrapping."""
        mode = snap["mode"] + (" (ramping)" if snap["ramp"] else "")
        sub = "" if snap["mode"] == "policy" else " · policy previewing, not sent"
        head = (f"<div style='{CELL}'><b>{mode}</b>{sub}</div>"
                f"<div style='{CELL}'>speed {snap['twist'][0]:.2f} m/s · turn "
                f"{snap['twist'][2]:+.2f} rad/s</div>")
        rows = "".join(
            f"<tr style='height:1.45em'><td style='color:{COLORS[lv]}'>●</td>"
            f"<td style='{CELL}'>{name}</td><td style='{CELL}' title='{val}'>{val}</td></tr>"
            for lv, name, val in self.checks(snap))
        return (f"<div style='{FONT}'>{head}<table style='{TABLE}'><colgroup>"
                "<col style='width:1.2em'><col style='width:42%'><col></colgroup>"
                f"{rows}</table></div>")

    def joints(self, snap: dict) -> str:
        """Every joint: the policy's raw action (bar: |action| / ACTION_BAR) and the
        measured speed."""
        names = [n.replace("_joint", "") for n in self.pol.joint_names]
        act = snap["action"] if snap["policy_q"] is not None else np.full(len(names), np.nan)
        rows = []
        for n, a, v in zip(names, act, np.abs(snap["joint_vel"])):
            lv = _level(abs(a), ACTION) if np.isfinite(a) else 0
            w = 0 if not np.isfinite(a) else min(abs(a) / ACTION_BAR, 1.0) * 100
            rows.append(
                f"<tr style='height:1.35em'><td style='{CELL}'>{n}</td>"
                f"<td style='text-align:right'>{'—' if not np.isfinite(a) else f'{a:+5.2f}'}</td>"
                f"<td><div style='background:{COLORS[lv]};height:0.7em;width:{w:.0f}%'></div></td>"
                f"<td style='text-align:right;color:{COLORS[_level(v, SPEED)]}'>{v:4.1f}</td></tr>")
        return (f"<div style='{FONT}'><table style='{TABLE}'><colgroup><col style='width:42%'>"
                "<col style='width:17%'><col><col style='width:15%'></colgroup>"
                "<tr><th style='text-align:left'>joint</th><th>action</th><th></th>"
                f"<th>rad/s</th></tr>{''.join(rows)}</table></div>")

    def timing(self, snap: dict) -> str:
        """The loop's timing breakdown (mean / max ms over the last PERF_WINDOW steps), as
        ~/sim2real's base_policy prints it. A step has 1000 / control rate ms (20)."""
        perf, budget = snap["perf"], 1e3 * self.pol.dt
        rows = []
        for key in PERF_KEYS:
            mean, mx = perf.get(key, (float("nan"), float("nan")))
            if key == "period":  # should be the step itself
                lv = 0 if mx < 1.25 * budget else 1 if mx < 2 * budget else 2
            elif key == "total":  # must fit in the step
                lv = 0 if mx < 0.5 * budget else 1 if mx < budget else 2
            else:
                lv = 0
            num = "—" if math.isnan(mean) else f"{mean:6.2f}"
            top = "—" if math.isnan(mx) else f"{mx:6.2f}"
            rows.append(f"<tr style='height:1.45em'><td style='color:{COLORS[lv]}'>●</td>"
                        f"<td style='{CELL}'>{key}</td><td style='text-align:right'>{num}</td>"
                        f"<td style='text-align:right'>{top}</td></tr>")
        head = (f"<div style='{CELL}'>last {PERF_WINDOW} steps · step {budget:.0f} ms · "
                f"late {snap['late']}</div>")
        return (f"<div style='{FONT}'>{head}<table style='{TABLE}'><colgroup>"
                "<col style='width:1.2em'><col><col style='width:26%'><col style='width:26%'>"
                "</colgroup><tr><th></th><th style='text-align:left'>part</th>"
                f"<th style='text-align:right'>mean ms</th><th style='text-align:right'>max ms"
                f"</th></tr>{''.join(rows)}</table></div>")

    @staticmethod
    def policy_html(st: dict) -> str:
        """The running export; orange while switching (what it waits for), the last result."""
        busy = st.get("switching")
        color = BAR_CAP if busy else BAR_GREEN
        line2 = (f"<b style='color:{BAR_CAP}'>switching to {busy}</b> · {st['switch_state']}"
                 if busy else st.get("switch_note") or "")
        return (f"<div style='{FONT}'><div style='{CELL}'>running <b style='color:{color}'>"
                f"{st['policy']}</b></div><div style='{CELL}' title='{line2}'>{line2}</div></div>")

    def _list_exports(self) -> None:
        from gait_robot.switch import list_exports

        names = tuple(list_exports(self.switcher.root)) or (self.switcher.current.name,)
        if tuple(self.pick.options) != names:
            keep = self.pick.value
            self.pick.options = names
            if keep in names:
                self.pick.value = keep

    def _switch(self) -> None:
        why = self.switcher.request(self.pick.value)
        if why:
            print(f"viewer: switch refused: {why}\r")

    # -- controls ----------------------------------------------------------------------------
    def _gui(self, remote: bool) -> None:
        """The buttons first (they never move), then the readouts, fixed in size."""
        gui = self.server.gui
        if self.switcher is not None:
            from gait_robot.switch import list_exports

            with gui.add_folder("Policy"):
                self.policy_panel = gui.add_html(self.policy_html(self.switcher.status()))
                names = tuple(list_exports(self.switcher.root)) or (self.switcher.current.name,)
                cur = self.switcher.current.name
                self.pick = gui.add_dropdown("Deploy", names,
                                             initial_value=cur if cur in names else names[0])
                go = gui.add_button("Switch", hint="commands 0, stand, then ramp in the new "
                                                    "policy (2 s)")
                go.on_click(lambda _: self._switch())
        with gui.add_folder("Mode"):
            for label, mode in (("Init (i)", "init"), ("Policy (m)", "policy"),
                                ("Damp (o)", "damp")):
                b = gui.add_button(label, color="red" if mode == "damp" else None)
                b.on_click(lambda _, mode=mode: self._set(mode=mode))
        with gui.add_folder("Command" + (" (the remote's sticks win)" if remote else "")):
            self.speed_bar = gui.add_html(self.speed_html(None))
            walk = gui.add_button_group("Walk (w / back: s)", tuple(WALK))
            walk.on_click(lambda e: self._set(walk=e.target.value))
            speed = gui.add_button_group("Set speed (q / e)", ("-", "0", "+"))
            speed.on_click(lambda e: self._set(press={"-": "q", "0": "space",
                                                      "+": "e"}[e.target.value]))
            turn = gui.add_button_group("Turn", tuple(TURNS))
            turn.on_click(lambda e: self._set(turn=e.target.value))
            if self.keys is not None:
                add_teleop(self.server, self.keys.port)
        if self.goto is not None:
            from gait_robot.goto_panel import GoToPanel

            top = _speeds(self.pol)["max_speed"] or 0.7
            self.goto_panel = GoToPanel(gui, send=self.goto.request, max_speed=top,
                                        sources=tuple(self.goto.sources),
                                        source=self.goto.source)
        if self.arms is not None:
            from gait_robot.arm_panel import ArmPanel

            a = self.arms
            self.arm_panel = ArmPanel(gui, a.names, a.lo, a.hi, self.pol.default_pos[a.idx],
                                      send=a.request)
        self.show_ghost = gui.add_checkbox("Show the policy's target (blue)", initial_value=False)
        with gui.add_folder("Status"):
            self.panel = gui.add_html(f"<div style='{FONT}'>waiting for the robot</div>")
        with gui.add_folder("Timing (inference and breakdown)"):
            self.timing_panel = gui.add_html("")
        with gui.add_folder("Joints: action · speed", expand_by_default=False):
            self.joint_panel = gui.add_html("")

    def _set(self, mode=None, press=None, turn=None, walk=None) -> None:
        with self._lock:
            if mode:
                self._mode = mode
            if press:
                self._presses.append(press)
            if turn:
                self._turn = turn
            if walk:
                self._walk = walk

    # -- the control loop's side -------------------------------------------------------------
    def show(self, snap: dict) -> None:
        with self._lock:
            self._snap = snap

    def __call__(self, t: float):
        with self._lock:
            mode, self._mode = self._mode, None
            presses, self._presses = self._presses, []
            held = set(TURNS[self._turn]) | WALK[self._walk]
        src = "viewer"
        if self.keys is not None:
            keys, down = self.keys.take()
            held |= down
            for k in keys:
                if k in KEY_MODES:
                    if mode is None or KEY_MODES[k] == "damp":
                        mode, src = KEY_MODES[k], f"browser:{k}"
                else:
                    presses.append(k)
        return mode, Input(presses=presses, held=held), src

    def close(self) -> None:
        self._stop.set()
        if self.keys is not None:
            self.keys.close()
        self.server.stop()


def local_ips() -> list[str]:
    """This machine's IPv4 addresses, loopback left out (Linux), as (interface, address):
    where to open the viewer from another computer (gait-robot on the G1's Jetson)."""
    import fcntl
    import socket
    import struct

    out = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _, name in socket.if_nameindex():
            if name == "lo" or name.startswith(("docker", "veth", "br-")):  # not reachable
                continue
            try:  # SIOCGIFADDR
                raw = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))
            except OSError:  # no IPv4 address
                continue
            out.append((name, socket.inet_ntoa(raw[20:24])))
    return out


def _speeds(policy) -> dict:
    """The twist command's set speed and top speed (None without one)."""
    tw = next((t for t in getattr(policy, "terms", {}).values()
               if isinstance(t, TwistCommand)), None)
    return {"set_speed": None if tw is None else tw.speed,
            "max_speed": None if tw is None else tw.max_speed,
            "max_back_speed": None if tw is None else tw.max_back_speed,
            "back_capped": False if tw is None else tw.back_capped}


def snapshot(s, ctl) -> dict:
    """What the viewer needs from one control step (copies: the loop goes on)."""
    return {"joint_pos": np.array(s.joint_pos, float), "quat": np.array(s.quat, float),
            "joint_vel": np.array(s.joint_vel, float),
            "gyro": np.array(s.gyro, float),
            "policy_q": None if ctl.policy_q is None else np.array(ctl.policy_q, float),
            "gravity_obs": (np.array(ctl.obs["projected_gravity"][-3:], float)  # newest last
                            if "projected_gravity" in ctl.obs else None),
            "action": np.array(ctl.action, float), "mode": ctl.mode, "ramp": ctl.ramp,
            "refuse": None if ctl.mode == "policy" else ctl.refuse_policy(s),
            "tripped": ctl.tripped,
            "perf": dict(ctl.perf.report),
            "twist": np.array(ctl.policy.twist, float),
            "goto": None if getattr(ctl, "goto", None) is None else ctl.goto.status(),
            **_speeds(ctl.policy), "late": ctl.overruns,
            "stale": ctl.stale}
