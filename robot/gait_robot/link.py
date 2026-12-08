"""The simulator <-> policy link over ZMQ (as ~/sim2real's sim: low_state / low_cmd topics).

    low_state  sim -> policy, every physics step: [tick, joint q (J), joint dq (J),
               pelvis quaternion w x y z (4), gyro (3)]
    low_cmd    policy -> sim, every control step: [q target (J), kp (J), kd (J)]
    sim_ctl    anyone -> sim: JSON {"band": bool, "length": m, "reset": bool} (the gantry and
               reset buttons, for scripted runs)
    policy_status  policy -> sim, every control step: JSON of what the sim's viewer shows
               beside the robot (the command, set / top speeds, the gait clock), display only

The simulator binds all four; the policy side connects. GAIT_LINK_PORT=<base> moves the
ports to base .. base+3 (a second sim + controller pair beside a running one). float64
arrays, newest only (CONFLATE): a late reader gets the latest state, never a backlog.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import zmq

from gait_robot.runtime import RobotState

HOST = "127.0.0.1"
PORT_BASE = 5690  # (~/sim2real uses 5590/5591)
PORTS = {"low_state": 0, "low_cmd": 1, "sim_ctl": 2, "policy_status": 3}  # from the base
STALE_SECONDS = 0.05  # the sim publishes at 500 Hz; older than this: no fresh state


def _sub(ctx, addr: str, bind: bool) -> zmq.Socket:
    s = ctx.socket(zmq.SUB)
    s.setsockopt(zmq.CONFLATE, 1)
    s.setsockopt(zmq.SUBSCRIBE, b"")
    s.setsockopt(zmq.LINGER, 0)
    s.bind(addr) if bind else s.connect(addr)
    return s


def _pub(ctx, addr: str, bind: bool) -> zmq.Socket:
    s = ctx.socket(zmq.PUB)
    s.setsockopt(zmq.SNDHWM, 1)
    s.setsockopt(zmq.LINGER, 0)
    s.bind(addr) if bind else s.connect(addr)
    return s


def addr(name: str, host: str = HOST) -> str:
    base = int(os.environ.get("GAIT_LINK_PORT", PORT_BASE))
    return f"tcp://{host}:{base + PORTS[name]}"


def recv_latest(sock: zmq.Socket) -> bytes | None:
    try:
        return sock.recv(flags=zmq.NOBLOCK)
    except zmq.Again:
        return None


class SimLink:
    """The simulator's side: publish states, take the latest command / gantry messages."""

    def __init__(self, host: str = "*"):
        ctx = zmq.Context.instance()
        self.state = _pub(ctx, addr("low_state", host), bind=True)
        self.cmd = _sub(ctx, addr("low_cmd", host), bind=True)
        self.ctl = ctx.socket(zmq.PULL)
        self.ctl.setsockopt(zmq.LINGER, 0)
        self.ctl.bind(addr("sim_ctl", host))
        self.status_sub = _sub(ctx, addr("policy_status", host), bind=True)
        self._status: dict | None = None
        self._status_t = 0.0

    def status(self) -> dict | None:
        """gait-robot's latest policy_status (None until one arrives)."""
        b = recv_latest(self.status_sub)
        if b is not None:
            try:
                self._status, self._status_t = json.loads(b), time.monotonic()
            except ValueError:
                pass
        return self._status

    def status_age(self) -> float:
        """Seconds since the last policy_status (inf: none yet)."""
        return time.monotonic() - self._status_t if self._status is not None else float("inf")

    def publish(self, tick: int, q, dq, quat, gyro) -> None:
        msg = np.concatenate(([tick], q, dq, quat, gyro)).astype(np.float64)
        try:
            self.state.send(msg.tobytes(), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def command(self, J: int) -> np.ndarray | None:
        b = recv_latest(self.cmd)
        if b is None:
            return None
        c = np.frombuffer(b, dtype=np.float64)
        return c if c.size == 3 * J else None

    def controls(self) -> list[dict]:
        out = []
        while (b := recv_latest(self.ctl)) is not None:
            try:
                out.append(json.loads(b))
            except ValueError:
                pass
        return out

    def close(self) -> None:
        for s in (self.state, self.cmd, self.ctl, self.status_sub):
            s.close(linger=0)


class SimBackend:
    """The policy's side: a backend (read / send / close) for the simulator."""

    def __init__(self, joint_names, host: str = HOST, wait_s: float = 10.0):
        self.J = len(joint_names)
        ctx = zmq.Context.instance()
        self.state = _sub(ctx, addr("low_state", host), bind=False)
        self.cmd = _pub(ctx, addr("low_cmd", host), bind=False)
        self.ctl = ctx.socket(zmq.PUSH)
        self.ctl.setsockopt(zmq.LINGER, 1000)
        self.ctl.connect(addr("sim_ctl", host))
        self.status_pub = _pub(ctx, addr("policy_status", host), bind=False)
        self._last: RobotState | None = None
        self._last_t = 0.0
        t0 = time.monotonic()
        while self.read() is None:
            if time.monotonic() - t0 > wait_s:
                raise RuntimeError(f"no low_state from the simulator at {host} within "
                                   f"{wait_s} s (is gait-robot-sim running?)")
            time.sleep(0.01)

    def read(self) -> RobotState | None:
        b = recv_latest(self.state)
        if b is not None:
            s = np.frombuffer(b, dtype=np.float64)
            J = self.J
            if s.size == 1 + 2 * J + 7:
                self._last = RobotState(joint_pos=s[1:1 + J].copy(),
                                        joint_vel=s[1 + J:1 + 2 * J].copy(),
                                        quat=s[1 + 2 * J:5 + 2 * J].copy(),
                                        gyro=s[5 + 2 * J:8 + 2 * J].copy())
                self._last_t = time.monotonic()
        if self._last is None or time.monotonic() - self._last_t > STALE_SECONDS:
            return None
        return self._last

    def send(self, q, kp, kd) -> None:
        msg = np.concatenate((q, kp, kd)).astype(np.float64)
        try:
            self.cmd.send(msg.tobytes(), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def status(self, msg: dict) -> None:
        """For the sim's viewer (policy_status): display only, dropped if nobody listens."""
        try:
            self.status_pub.send(json.dumps(msg).encode(), flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def sim_control(self, **msg) -> None:
        """Gantry / reset messages to the simulator (band=bool, length=m, reset=True)."""
        self.ctl.send(json.dumps(msg).encode())

    def close(self) -> None:
        for s in (self.state, self.cmd, self.ctl, self.status_pub):
            s.close(linger=0 if s is not self.ctl else 1000)
