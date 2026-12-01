"""The real Unitree G1 as a runtime backend, through unitree_sdk2py (DDS over Ethernet).

Follows the deploy path proven on G1s in ~/sim2real (scripts/g1/real_bridge.py and
rl_policy/robot_io/g1_debug_mode.py), in this process instead of behind a ZMQ bridge:

- startup: release Unitree's own motion controller with MotionSwitcherClient (CheckMode /
  ReleaseMode until no mode is active, 1 s apart), so the low-level commands are the only
  ones the motors get;
- state: "rt/lowstate" (unitree_hg LowState_): motor_state[i].q / dq for the joints in
  G1_JOINTS order (the policy's order), imu_state.quaternion (w x y z), imu_state.gyroscope;
- commands: "rt/lowcmd" (unitree_hg LowCmd_): mode_pr 0 (ankles as pitch / roll),
  mode_machine as the robot reports it, every motor mode 1, the joints with q, kp, kd (dq 0,
  tau 0) and the unused slots with Unitree's stop values, and the CRC; one command per
  control step (the motor drivers run the PD);
- joystick: "rt/wirelesscontroller" (unitree_go WirelessController_), buttons as bits of
  `keys`, sticks lx / ly / rx / ry.

Added here: the robot's mode_machine must be the one the policy was trained for (5: hip
pitch 7520-14, wrists 4010); read() returns None when the state is older than
STALE_SECONDS (the runtime then switches to damping); close() leaves the motors damping.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from types import ModuleType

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
POS_STOP, VEL_STOP = 2.146e9, 16000.0  # Unitree's "no target" values (unused slots)
MODE_PR = 0  # ankle joints commanded as pitch / roll
MODE_MACHINE = 5  # the hardware the policy was trained for
STALE_SECONDS = 0.05  # lowstate arrives at 500 Hz; older than this: no fresh state
RELEASE_DELAY = 1.0  # s between ReleaseMode tries (as ~/sim2real)
KEY_BITS = {"R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "A": 8, "B": 9,
            "X": 10, "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15}


@dataclass
class Joystick:
    buttons: frozenset[str]
    lx: float
    ly: float
    rx: float
    ry: float


def _sdk() -> dict[str, ModuleType | object]:
    """The unitree_sdk2py pieces used here (imported only when a robot is used)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelPublisher,
        ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC
    return {"MotionSwitcherClient": MotionSwitcherClient,
            "ChannelFactoryInitialize": ChannelFactoryInitialize,
            "ChannelPublisher": ChannelPublisher, "ChannelSubscriber": ChannelSubscriber,
            "LowCmd_default": unitree_hg_msg_dds__LowCmd_, "LowCmd_": LowCmd_,
            "LowState_": LowState_, "WirelessController_": WirelessController_, "CRC": CRC}


def release_motion_control(sdk: dict, log=print) -> None:
    """Switch the G1 to debug mode: release Unitree's controller until none is active."""
    msc = sdk["MotionSwitcherClient"]()
    msc.SetTimeout(5.0)
    msc.Init()
    while True:
        status, result = msc.CheckMode()
        if status != 0 or result is None:
            raise RuntimeError(f"cannot query the G1's motion mode: status={status} {result!r}")
        if not result.get("name"):
            log("G1 in debug mode (no motion controller active)")
            return
        log(f"releasing the G1 motion mode {result.get('name')!r}")
        status, _ = msc.ReleaseMode()
        if status != 0:
            raise RuntimeError(f"cannot release the G1's motion mode: status={status}")
        time.sleep(RELEASE_DELAY)


class G1Backend:
    """read() / send() / close() on a G1, plus joystick()."""

    def __init__(self, joint_names, interface: str = "enP8p1s0", domain_id: int = 0,
                 sdk: dict | None = None, log=print, wait_s: float = 5.0):
        if tuple(joint_names) != G1_JOINTS:
            raise ValueError("the policy's joint order is not the G1's motor order")
        self.sdk = sdk = sdk or _sdk()
        self.log = log
        self.J = len(G1_JOINTS)
        self._lock = threading.Lock()
        self._state = None
        self._state_t = 0.0
        self._joy = None
        sdk["ChannelFactoryInitialize"](domain_id, interface)
        release_motion_control(sdk, log)
        self._pub = sdk["ChannelPublisher"]("rt/lowcmd", sdk["LowCmd_"])
        self._pub.Init()
        self._sub = sdk["ChannelSubscriber"]("rt/lowstate", sdk["LowState_"])
        self._sub.Init(self._on_state, 10)
        self._joy_sub = sdk["ChannelSubscriber"]("rt/wirelesscontroller",
                                                 sdk["WirelessController_"])
        self._joy_sub.Init(self._on_joy, 10)
        t0 = time.monotonic()
        while self._state is None:
            if time.monotonic() - t0 > wait_s:
                raise RuntimeError(f"no rt/lowstate from the G1 on {interface!r} "
                                   f"within {wait_s} s (cable, interface, domain id?)")
            time.sleep(0.01)
        mode = int(self._state.mode_machine)
        if mode != MODE_MACHINE:
            raise RuntimeError(f"the G1 reports mode_machine {mode}; the policy was trained "
                               f"for {MODE_MACHINE} (different hip / wrist motors)")
        self._crc = sdk["CRC"]()
        self._cmd = sdk["LowCmd_default"]()
        self._cmd.mode_pr = MODE_PR
        self._cmd.mode_machine = mode
        for m in self._cmd.motor_cmd:
            m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 1, POS_STOP, VEL_STOP, 0.0, 0.0, 0.0
        self._last_kd = np.zeros(self.J)

    # -- DDS callbacks (their own threads): keep the latest message --------------------------
    def _on_state(self, msg) -> None:
        with self._lock:
            self._state, self._state_t = msg, time.monotonic()

    def _on_joy(self, msg) -> None:
        with self._lock:
            self._joy = msg

    # -- backend ----------------------------------------------------------------------------
    def read(self) -> RobotState | None:
        with self._lock:
            msg, t = self._state, self._state_t
        if msg is None or time.monotonic() - t > STALE_SECONDS:
            return None
        ms = msg.motor_state
        return RobotState(
            joint_pos=np.array([ms[i].q for i in range(self.J)], dtype=np.float64),
            joint_vel=np.array([ms[i].dq for i in range(self.J)], dtype=np.float64),
            quat=np.array(msg.imu_state.quaternion, dtype=np.float64),
            gyro=np.array(msg.imu_state.gyroscope, dtype=np.float64))

    def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
        for i, m in enumerate(self._cmd.motor_cmd[: self.J]):
            m.q, m.dq, m.kp, m.kd, m.tau = float(q[i]), 0.0, float(kp[i]), float(kd[i]), 0.0
        self._last_kd = np.array(kd, dtype=np.float64)
        self._cmd.crc = self._crc.Crc(self._cmd)
        self._pub.Write(self._cmd)

    def joystick(self) -> Joystick | None:
        with self._lock:
            msg = self._joy
        if msg is None:
            return None
        keys = int(getattr(msg, "keys", 0))
        return Joystick(buttons=frozenset(k for k, b in KEY_BITS.items() if keys >> b & 1),
                        lx=float(msg.lx), ly=float(msg.ly), rx=float(msg.rx), ry=float(msg.ry))

    def close(self) -> None:
        """Leave the motors damping (no stiffness): the robot sags instead of holding a
        last target forever."""
        s = self.read()
        if s is not None:
            kd = self._last_kd if self._last_kd.any() else np.ones(self.J)
            self.send(s.joint_pos, np.zeros(self.J), kd)
