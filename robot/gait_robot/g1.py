"""The real Unitree G1 as a runtime backend: MimicLite's inline path in ~/sim2real
(rl_policy/robot_io/g1.py, `--robot-io inline --robot g1`), the one its policies run on.

- startup: g1_debug_mode in its own short-lived process (unitree_sdk2py MotionSwitcherClient
  releases Unitree's motion controller), then -- only then -- unitree_interface, the C++ G1
  binding: create_robot(interface, G1, HG), control mode PR (ankles as pitch / roll), one
  read to prime it. unitree_sdk2py's and unitree_interface's DDS participants cannot both
  initialise in one process (~/sim2real's G1 setup runbook), hence the subprocess.
- state: read_low_state() gives the newest state (motor.q / dq in G1_JOINTS order, the
  policy's; imu.quat w x y z; imu.omega), read once per control step. Not unitree_sdk2py's
  per-message Python callbacks: on the Jetson those fall behind the robot's ~500 messages a
  second and the state ends up hundreds of ms old (~/sim2real's record_data.py) -- a policy
  acting on it shakes violently.
- commands: create_zero_command() with q_target, kp, kd (dq_target 0, tau_ff 0), then
  write_low_command(); one per control step, the motor drivers run the PD.
- remote (--remote only): unitree_sdk2py's rt/wirelesscontroller, read newest-only by a
  polling thread (as ~/sim2real's UnitreeJoystickController), created after unitree_interface.
- close(): zero (kp = kd = 0, limp) for CLOSE_SECONDS, so it surely reaches the robot. The
  binding has no close(): its object is kept alive (_KEEP) until the process ends, as
  ~/sim2real does. Dropping it runs its C++ destructor mid-process, which aborts in CycloneDDS
  (EntityDelegate::prevent_callbacks: Assertion `false') and left the motors damped.

unitree_interface: the prebuilt aarch64 / Python 3.10 wheel in robot/third_party/wheels (the
g1 extra installs it; not PyPI's unrelated package of the same name). It needs CycloneDDS
0.10.2's libddsc.so.0 / libddscxx.so.0, which it does not bundle: DDS_LIBS has them (from
Unitree's unitree_sdk2, thirdparty/lib/aarch64), loaded here before the binding, so nothing
has to be on LD_LIBRARY_PATH.
"""

from __future__ import annotations

import ctypes
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gait_robot.runtime import RobotState

# the G1's motor order (motor_state / motor_cmd index), = the policy's joint order
G1_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
DDS_LIBS = Path(__file__).resolve().parents[1] / "third_party" / "lib" / "aarch64"
MODE_MACHINE = 5  # the hardware the policy was trained for (checked if the state reports it)
STALE_SECONDS = 0.05  # the robot's tick not advancing this long: no fresh state
CLOSE_SECONDS, CLOSE_HZ = 0.3, 50  # zero sent this long at this rate on close
_KEEP: list = []  # unitree_interface robots, never destroyed before the process ends
JOY_POLL = 0.02  # s between remote reads
KEY_BITS = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "A": 8, "B": 9,
            "X": 10, "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15}


@dataclass
class Joystick:
    buttons: frozenset[str]
    lx: float
    ly: float
    rx: float
    ry: float


def debug_mode_subprocess(domain_id: int, interface: str) -> None:
    """g1_debug_mode in its own process (its DDS participant gone before unitree_interface)."""
    cmd = [sys.executable, "-m", "gait_robot.g1_debug_mode", "--interface", interface,
           "--domain-id", str(domain_id)]
    try:
        subprocess.run(cmd, check=True, timeout=30.0)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise RuntimeError("could not switch the G1 to debug mode (Unitree's motion "
                           "controller still active?)") from e


def load_dds_libs() -> None:
    """CycloneDDS for unitree_interface, from DDS_LIBS (on the robot's CPU only). Loaded by
    path before the binding, its libddsc.so.0 / libddscxx.so.0 needs are already met."""
    if platform.machine() != "aarch64":
        return
    for name in ("libddsc.so.0", "libddscxx.so.0"):  # libddscxx needs libddsc: this order
        ctypes.CDLL(str(DDS_LIBS / name))


def _remote_reader(domain_id: int, interface: str):
    """unitree_sdk2py's rt/wirelesscontroller, newest-only: a zero-arg read()."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

    ChannelFactoryInitialize(domain_id, interface)
    sub = ChannelSubscriber("rt/wirelesscontroller", WirelessController_)
    sub.Init(None, 0)
    return sub.Read


class G1Backend:
    """read() / send() / close() on a G1, plus joystick() (with remote=True)."""

    def __init__(self, joint_names, interface: str = "enP8p1s0", domain_id: int = 0,
                 remote: bool = False, iface=None, debug_mode=debug_mode_subprocess,
                 remote_reader=_remote_reader, log=print):
        if tuple(joint_names) != G1_JOINTS:
            raise ValueError("the policy's joint order is not the G1's motor order")
        self.J = len(G1_JOINTS)
        self.log = log
        self._robot = None
        self._closed = False
        self._joy = None
        self._joy_lock = threading.Lock()
        self._stop = threading.Event()
        debug_mode(domain_id, interface)
        if iface is None:
            load_dds_libs()
            try:
                import unitree_interface as iface
            except ImportError as e:
                raise ImportError("unitree_interface is not installed: `uv sync --extra g1` "
                                  "on the Jetson (quick-and-easy.md)") from e
        self._robot = iface.create_robot(interface, iface.RobotType.G1, iface.MessageType.HG)
        _KEEP.append(self._robot)
        self._robot.set_control_mode(iface.ControlMode.PR)
        first = self._robot.read_low_state()  # prime it, as ~/sim2real
        mode = getattr(first, "mode_machine", None)
        if mode is not None and int(mode) != MODE_MACHINE:
            self.close()
            raise RuntimeError(f"the G1 reports mode_machine {int(mode)}; the policy was trained "
                               f"for {MODE_MACHINE} (different hip / wrist motors)")
        self._tick, self._tick_t = getattr(first, "tick", None), time.monotonic()
        if remote:
            read = remote_reader(domain_id, interface)
            threading.Thread(target=self._poll_remote, args=(read,), daemon=True).start()

    # -- backend ----------------------------------------------------------------------------
    def read(self) -> RobotState | None:
        ls = self._robot.read_low_state()
        tick = getattr(ls, "tick", None)
        now = time.monotonic()
        if tick is not None:  # the robot's own clock: not advancing = no fresh state
            if tick != self._tick:
                self._tick, self._tick_t = tick, now
            elif now - self._tick_t > STALE_SECONDS:
                return None
        return RobotState(
            joint_pos=np.asarray(ls.motor.q[: self.J], dtype=np.float64).copy(),
            joint_vel=np.asarray(ls.motor.dq[: self.J], dtype=np.float64).copy(),
            quat=np.asarray(ls.imu.quat, dtype=np.float64).copy(),
            gyro=np.asarray(ls.imu.omega, dtype=np.float64).copy())

    def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        cmd = self._robot.create_zero_command()
        cmd.q_target = np.asarray(q, dtype=np.float32).copy()
        cmd.dq_target = np.zeros(self.J, dtype=np.float32)
        cmd.tau_ff = np.zeros(self.J, dtype=np.float32)
        cmd.kp = np.asarray(kp, dtype=np.float32).tolist()
        cmd.kd = np.asarray(kd, dtype=np.float32).tolist()
        self._robot.write_low_command(cmd)

    # -- remote -----------------------------------------------------------------------------
    def _poll_remote(self, read) -> None:
        while not self._stop.is_set():
            try:
                msg = read()
                if msg is not None:
                    keys = int(getattr(msg, "keys", 0))
                    joy = Joystick(
                        buttons=frozenset(k for k, b in KEY_BITS.items() if keys >> b & 1),
                        lx=float(msg.lx), ly=float(msg.ly), rx=float(msg.rx), ry=float(msg.ry))
                    with self._joy_lock:
                        self._joy = joy
            except Exception:  # noqa: BLE001, S110 -- a bad message: keep polling
                pass
            time.sleep(JOY_POLL)

    def joystick(self) -> Joystick | None:
        with self._joy_lock:
            return self._joy

    def close(self) -> None:
        """Zero (kp = kd = 0: limp, no resistance) for CLOSE_SECONDS. The robot object stays
        alive (_KEEP): destroying it mid-process aborts in CycloneDDS."""
        self._stop.set()
        if self._robot is None or self._closed:
            return
        self._closed = True
        q = np.asarray(self._robot.read_low_state().motor.q[: self.J], dtype=np.float64)
        for _ in range(int(CLOSE_SECONDS * CLOSE_HZ)):
            self.send(q, np.zeros(self.J), np.zeros(self.J))
            time.sleep(1.0 / CLOSE_HZ)
