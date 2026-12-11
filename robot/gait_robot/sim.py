"""`gait-robot-sim`: the MuJoCo stand-in for the robot, as its own program (as ~/sim2real's
base_sim.py). The policy program (gait-robot --robot sim) connects to it over ZMQ (link.py).

    uv run gait-robot-sim deploy/<export> [--no-viewer] [--port 8090] [--noslip N]

The model is the training simulator's own (gait-export's robot.mjb: one robot, the floor,
nominal physics). What differs from training is what a deployment changes:

- the motors are torque motors and the PD runs here at PD_HZ (500 Hz, the G1's low-level
  rate) on the latest low_cmd (kp = 0, kd = 0 until a command arrives: the robot is limp);
- the policy is another process, in real time, behind the low_state / low_cmd link;
- the robot starts hanging from an elastic band (a gantry: a spring-damper toward a point
  above the robot), joints at 0. In the viewer: Elastic Band > Enabled / Length, and Reset
  (hang the robot again, at the start).

The viewer (mjviser, Python >= 3.11: run this from the training environment) is optional.
Its "Keyboard teleop in the browser" sends this window's keys to gait-robot (as gait-robot's
own viewer does; browser_keys.py). "Policy (gait-robot)" shows gait-robot's speed bar and
draws the reference gait at the policy's gait clock as a ghost over the robot (sim_overlay.py;
the export's reference is found automatically, or --reference), and switches gait-robot to
another export under the same deploy folder (Switch: link.py's policy_ctl). "Decoupled arms
(WBC)" sends its checkbox and arm sliders to gait-robot the same way (runtime.ArmOverride),
and "Go to distance" its Execute / Stop (odometry.GoTo), shown with the distance really
walked (the simulator's ground truth) beside the odometry's.
--record saves the ground truth (pelvis pose, feet) at 50 Hz when the program stops.
--publish-odom /g1/odom publishes the ground-truth pelvis pose as a ROS 2 nav_msgs/Odometry
topic on DDS at 50 Hz (ros_odom.py; needs cyclonedds): a stand-in for the robot stack's
estimate, to try gait-robot's "/g1/odom" odometry in the simulator.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from gait_robot.browser_keys import KEY_PORT
from gait_robot.link import SimLink

PD_HZ = 500
RECORD_HZ = 50
VIEW_HZ = 30
BAND_HEIGHT = 3.0  # m: the band hangs from this height above the robot
BAND_STIFFNESS, BAND_DAMPING = 200.0, 100.0  # N/m, N s/m (as Unitree's / ~/sim2real's sim)
HANG_HEIGHT = 1.0  # m: the pelvis at a reset (the band then settles it)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class Sim:
    def __init__(self, export_dir: Path, noslip: int | None = None):
        import mujoco
        import yaml

        self.mj = mujoco
        cfg = yaml.safe_load((export_dir / "policy.yaml").read_text())
        self.joint_names = list(cfg["joint_names"])
        m = self.m = mujoco.MjModel.from_binary_path(str(export_dir / "robot.mjb"))
        m.opt.timestep = 1.0 / PD_HZ
        if noslip is not None:
            m.opt.noslip_iterations = int(noslip)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}")
               for n in self.joint_names]
        self.qadr, self.vadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.act = [next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == j) for j in jid]
        # position actuators -> torque motors (the PD is done here, explicitly)
        m.actuator_gainprm[self.act, 0] = 1.0
        m.actuator_biastype[self.act] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[self.act] = 0.0
        m.actuator_ctrlrange[self.act] = m.actuator_forcerange[self.act]
        m.actuator_ctrllimited[self.act] = 1
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
        self.gyro = m.sensor_adr[g]
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/torso_link")
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{n}") for n in FEET]
        self.d = mujoco.MjData(m)
        J = len(jid)
        self.cmd = np.zeros(3 * J)  # q, kp, kd: limp until the policy sends
        self.band_on, self.band_len = True, 0.0
        self.band_point = np.zeros(3)
        self.reset()

    def reset(self) -> None:
        mj, d = self.mj, self.d
        mj.mj_resetData(self.m, d)
        d.qpos[:3] = (0.0, 0.0, HANG_HEIGHT)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.qadr] = 0.0
        mj.mj_forward(self.m, d)
        self.band_on, self.band_len = True, 0.0
        self.band_point = np.array([0.0, 0.0, BAND_HEIGHT])
        self.cmd[:] = 0.0

    def set_band(self, on: bool, length: float | None = None) -> None:
        if on and not self.band_on:  # hang it again where it stands
            self.band_point = np.array([*self.d.xpos[self.torso, :2], BAND_HEIGHT])
        self.band_on = bool(on)
        if length is not None:
            self.band_len = float(length)

    def step(self) -> None:
        mj, d = self.mj, self.d
        J = len(self.qadr)
        q_des, kp, kd = self.cmd[:J], self.cmd[J:2 * J], self.cmd[2 * J:]
        d.ctrl[self.act] = kp * (q_des - d.qpos[self.qadr]) - kd * d.qvel[self.vadr]
        d.xfrc_applied[self.torso] = 0.0
        if self.band_on:
            x, v = d.xpos[self.torso], d.cvel[self.torso, 3:6]
            delta = self.band_point - x
            dist = np.linalg.norm(delta)
            u = delta / dist
            d.xfrc_applied[self.torso, :3] = (BAND_STIFFNESS * (dist - self.band_len)
                                              - BAND_DAMPING * float(v @ u)) * u
        mj.mj_step(self.m, d)

    def state(self):
        d = self.d
        return (d.qpos[self.qadr], d.qvel[self.vadr], d.qpos[3:7],
                d.sensordata[self.gyro:self.gyro + 3])


def serve(export_dir: Path, viewer_port: int | None, noslip: int | None = None,
          record: Path | None = None, stop=None, ready=None, keys_port: int | None = None,
          reference: Path | None = None, odom_topic: str | None = None,
          odom_domain: int = 0) -> None:
    """The real-time loop: PD + band + step at PD_HZ, low_state out every step, low_cmd and
    sim_ctl in. Until Ctrl-C (or `stop` is set, for scripted runs)."""
    sim = Sim(Path(export_dir), noslip)
    link = SimLink()
    J = len(sim.qadr)
    gui = (_Viewer(sim, viewer_port, keys_port, Path(export_dir), reference) if viewer_port
           else None)
    log = []
    dt = sim.m.opt.timestep
    rec_every, view_every = PD_HZ // RECORD_HZ, PD_HZ // VIEW_HZ
    odom = None
    if odom_topic:
        from gait_robot.ros_odom import dds_writer

        odom = dds_writer(odom_topic, odom_domain)
        print(f"publishing the ground truth on {odom_topic} (DDS rt{odom_topic}, "
              f"domain {odom_domain}) at {RECORD_HZ} Hz")
    if ready is not None:
        ready.set()
    print(f"simulator running ({PD_HZ} Hz); waiting for gait-robot --robot sim")
    t0, k, late = time.perf_counter(), 0, 0
    try:
        while stop is None or not stop.is_set():
            c = link.command(J)
            if c is not None:
                sim.cmd[:] = c
            for msg in link.controls():
                if msg.get("reset"):
                    sim.reset()
                if "band" in msg or "length" in msg:
                    sim.set_band(msg.get("band", sim.band_on), msg.get("length"))
            if gui is not None:
                gui.poll()
                for name in gui.switch_requests():  # (sent from this loop: zmq is one-thread)
                    if not link.policy_request(switch=name):
                        print(f"switch to {name}: gait-robot is not connected")
                for msg in gui.arm_requests():
                    link.policy_request(arms=msg)
                for msg in gui.goto_requests():
                    if not link.policy_request(goto=msg):
                        print("go to distance: gait-robot is not connected")
            sim.step()
            k += 1
            link.publish(k, *sim.state())
            if odom is not None and k % rec_every == 0:
                d = sim.d  # (qvel: world-frame linear, body-frame angular velocity)
                odom(d.qpos[:3], d.qpos[3:7], d.qvel[:3], d.qvel[3:6])
            if record is not None and k % rec_every == 0:
                log.append((time.time(), sim.d.qpos[:7].copy(), sim.d.xpos[sim.feet].copy(),
                            sim.band_on))
            if gui is not None and k % view_every == 0:
                gui.sync(link.status(), link.status_age())
            wait = t0 + k * dt - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                late += 1
                if late % 500 == 1:
                    print(f"simulator behind real time ({late} late steps)")
    except KeyboardInterrupt:
        pass
    finally:
        link.close()
        if record is not None and log:
            t, q, f, b = zip(*log)
            np.savez(record, t=np.array(t), qpos=np.array(q), feet=np.array(f),
                     band=np.array(b))


class _Viewer:
    """mjviser scene plus the gantry / reset controls (as ~/sim2real's base_sim GUI)."""

    def __init__(self, sim: Sim, port: int, keys_port: int | None = None,
                 export_dir: Path | None = None, reference: Path | None = None):
        import mujoco
        import viser
        from mjviser import ViserMujocoScene

        self.sim = sim
        self.server = viser.ViserServer(port=port, label="gait-robot-sim")
        self.scene = ViserMujocoScene(self.server, sim.m, num_envs=1)
        self.scene._tracked_body_id = sim.pelvis
        self.scene.camera_tracking_enabled = True
        self.scene.create_visualization_gui(camera_distance=3.0)
        gui = self.server.gui
        self.reset = gui.add_button("Reset (hang again)")
        self._reset_t = self.reset.update_timestamp
        with gui.add_folder("Elastic Band"):
            self.enabled = gui.add_checkbox("Enabled", initial_value=True)
            self.length = gui.add_slider("Length", min=0.0, max=2.0, step=0.05,
                                         initial_value=0.0)
        if keys_port:  # this window's keys to gait-robot (browser_keys.py)
            from gait_robot.browser_keys import add_teleop

            with gui.add_folder("Teleop (gait-robot)"):
                add_teleop(self.server, keys_port)
        self.policy = None
        if export_dir is not None:
            from gait_robot.sim_overlay import PolicyPanel

            self.policy = PolicyPanel(self.server, sim.m, mujoco, export_dir, reference)
            import threading

            import yaml

            from gait_robot.arm_panel import ArmPanel, from_policy_yaml

            self._arm_lock = threading.Lock()
            self._arm_msgs: list[dict] = []
            cfg = yaml.safe_load((Path(export_dir) / "policy.yaml").read_text())
            self.arm_panel = ArmPanel(gui, *from_policy_yaml(cfg), send=self._arms)
            from gait_robot.goto_panel import GoToPanel

            top = next((t["max_speed"] for t in cfg["observation"].values()
                        if t.get("type") == "twist_command"), 0.7)
            self._goto_msgs: list[dict] = []
            self._goto_start: tuple[int, np.ndarray, float] | None = None  # id, xy, yaw
            self.goto_panel = GoToPanel(gui, send=self._goto, max_speed=top)
        self._shown = (sim.band_on, sim.band_len)
        print(f"viewer: http://localhost:{port}")

    def poll(self) -> None:
        """GUI edits go to the simulator; scripted changes (sim_ctl) show in the GUI."""
        s = self.sim
        if self.reset.update_timestamp != self._reset_t:
            self._reset_t = self.reset.update_timestamp
            s.reset()
        gui = (bool(self.enabled.value), float(self.length.value))
        if gui != self._shown:
            s.set_band(*gui)
        elif (s.band_on, s.band_len) != self._shown:
            self.enabled.value, self.length.value = s.band_on, s.band_len
        self._shown = (s.band_on, s.band_len)

    def _arms(self, **msg) -> None:
        with self._arm_lock:
            self._arm_msgs.append(msg)

    def _goto(self, **msg) -> None:
        with self._arm_lock:
            self._goto_msgs.append(msg)

    def goto_requests(self) -> list[dict]:
        """Go to distance's Execute / Stop, for the simulator's loop to send."""
        if not hasattr(self, "_arm_lock"):
            return []
        with self._arm_lock:
            out, self._goto_msgs = self._goto_msgs, []
        return out

    def _goto_truth(self, st: dict | None) -> float | None:
        """The distance the pelvis really walked along its heading since the go-to began
        (from the first status that shows it: a few ms late)."""
        if not st or not st.get("id"):
            return None
        d = self.sim.d
        if self._goto_start is None or self._goto_start[0] != st["id"]:
            w, x, y, z = d.qpos[3:7]
            yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            self._goto_start = (st["id"], d.qpos[:2].copy(), yaw)
        _, xy0, yaw0 = self._goto_start
        return float((d.qpos[:2] - xy0) @ (np.cos(yaw0), np.sin(yaw0)))

    def arm_requests(self) -> list[dict]:
        """Decoupled-arms changes from the sliders, for the simulator's loop to send."""
        if not hasattr(self, "_arm_lock"):
            return []
        with self._arm_lock:
            out, self._arm_msgs = self._arm_msgs, []
        return out

    def switch_requests(self) -> list[str]:
        return self.policy.take_requests() if self.policy is not None else []

    def sync(self, status: dict | None = None, age: float = float("inf")) -> None:
        self.scene.update_from_mjdata(self.sim.d)
        if self.policy is not None:  # (drawn on the panel's own thread)
            sc = self.scene  # (mjviser's tracking shifts the world under the camera)
            track = sc.camera_tracking_enabled and sc._tracked_body_id is not None
            offset = -self.sim.d.xpos[sc._tracked_body_id] if track else None
            self.policy.update(status, age, self.sim.d.qpos, offset)
            st = status.get("goto") if status and age < 1.0 else None
            self.goto_panel.show(st, self._goto_truth(st))


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-robot-sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--port", type=int, default=8090, help="viewer port")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--noslip", type=int, default=None,
                    help="MuJoCo no-slip iterations (default: as trained, 0)")
    ap.add_argument("--record", type=Path, help="save the ground truth here on exit")
    ap.add_argument("--keys-port", type=int, default=KEY_PORT,
                    help="gait-robot's browser-key port (its --viewer-port + 1), for the "
                         "window's keyboard teleop")
    ap.add_argument("--publish-odom", metavar="TOPIC",
                    help="publish the ground-truth pelvis pose as this ROS 2 "
                         "nav_msgs/Odometry topic on DDS (e.g. /g1/odom; needs cyclonedds)")
    ap.add_argument("--odom-domain-id", type=int,
                    default=int(os.environ.get("ROS_DOMAIN_ID", "0")),
                    help="its DDS domain (ROS_DOMAIN_ID; default: that variable, else 0)")
    ap.add_argument("--reference", type=Path,
                    help="the export (.npz) for the reference-gait ghost (default: the one "
                         "policy.yaml names, from exports/)")
    a = ap.parse_args()
    serve(a.export_dir, None if a.no_viewer else a.port, a.noslip, a.record,
          odom_topic=a.publish_odom, odom_domain=a.odom_domain_id,
          keys_port=a.keys_port, reference=a.reference)


if __name__ == "__main__":
    main()
