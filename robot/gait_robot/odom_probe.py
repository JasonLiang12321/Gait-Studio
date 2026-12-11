"""Does the G1 still publish Unitree's own odometry once its motion controller is released?

Listens (never writes) to Unitree's odometer topics, unitree_go SportModeState_:

    rt/odommodestate      500 Hz (Unitree's docs)
    rt/lf/odommodestate    20 Hz

and every LOG_EVERY seconds logs, per topic: how many new samples arrived (a new `stamp`),
the newest position / velocity / yaw rate, how far the position moved since the last line,
and the mode / error code. "no samples" means the topic is silent.

    gait-robot ../deploy/<walk> --robot g1 --log-odom      inline, after the release (g1.py)
    python -m gait_robot.odom_probe [--interface enP8p1s0]  on its own (e.g. before the release)

Inline it runs in gait-robot's process on unitree_sdk2py's DDS participant, as the remote
does (created after unitree_interface). Reads are newest-only from a polling thread, so at
500 Hz the count is the samples *seen*, not all that were sent; the 20 Hz topic counts all.
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np

TOPICS = ("rt/odommodestate", "rt/lf/odommodestate")
LOG_EVERY = 2.0  # s
POLL = 0.005  # s between reads, per topic


def sdk_reader(domain_id: int, interface: str, topic: str):
    """unitree_sdk2py newest-only reader for one SportModeState_ topic: read(timeout)."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    from gait_robot.g1 import sdk_channels

    sdk_channels(domain_id, interface)
    sub = ChannelSubscriber(topic, SportModeState_)
    sub.Init(None, 0)
    return sub.Read


class _Topic:
    def __init__(self, name: str):
        self.name = name
        self.lock = threading.Lock()
        self.n = 0  # new samples since the last log line
        self.total = 0
        self.last = None  # newest sample
        self.stamp = None
        self.logged_pos = None


class OdomProbe:
    """Polls each topic in its own daemon thread; log lines every LOG_EVERY s."""

    def __init__(self, domain_id: int = 0, interface: str = "enP8p1s0", log=print,
                 reader=sdk_reader, every: float = LOG_EVERY):
        self.log, self.every = log, every
        self._stop = threading.Event()
        self.topics = [_Topic(t) for t in TOPICS]
        for tp in self.topics:
            read = reader(domain_id, interface, tp.name)
            threading.Thread(target=self._poll, args=(tp, read), daemon=True).start()
        threading.Thread(target=self._report, daemon=True).start()

    def _poll(self, tp: _Topic, read) -> None:
        while not self._stop.is_set():
            try:
                msg = read(0.1)
            except Exception:  # noqa: BLE001 -- keep listening
                msg = None
            if msg is not None:
                stamp = (int(msg.stamp.sec), int(msg.stamp.nanosec))
                with tp.lock:
                    if stamp != tp.stamp or stamp == (0, 0):
                        tp.n += 1
                        tp.total += 1
                    tp.stamp, tp.last = stamp, msg
            time.sleep(POLL)

    def lines(self) -> list[str]:
        """One line per topic, and reset the counts (called every LOG_EVERY s)."""
        out = []
        for tp in self.topics:
            with tp.lock:
                n, msg, tp.n = tp.n, tp.last, 0
                total = tp.total
            if msg is None:
                out.append(f"odom {tp.name}: no samples")
                continue
            pos = np.asarray(msg.position, dtype=float)
            moved = 0.0 if tp.logged_pos is None else float(np.linalg.norm(pos - tp.logged_pos))
            tp.logged_pos = pos
            vel = np.asarray(msg.velocity, dtype=float)
            out.append(
                f"odom {tp.name}: {n / self.every:5.1f} new/s (total {total})  "
                f"pos {pos[0]:+.3f} {pos[1]:+.3f} {pos[2]:+.3f} m (moved {moved:.3f})  "
                f"vel {vel[0]:+.2f} {vel[1]:+.2f} {vel[2]:+.2f} m/s  "
                f"yaw rate {float(msg.yaw_speed):+.2f}  mode {int(msg.mode)}  "
                f"err {int(msg.error_code)}  stamp {msg.stamp.sec}.{msg.stamp.nanosec:09d}")
        return out

    def _report(self) -> None:
        while not self._stop.wait(self.every):
            for line in self.lines():
                self.log(line)

    def close(self) -> None:
        self._stop.set()


def main() -> None:
    ap = argparse.ArgumentParser(prog="odom_probe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interface", default="enP8p1s0")
    ap.add_argument("--domain-id", type=int, default=0)
    a = ap.parse_args()
    probe = OdomProbe(a.domain_id, a.interface)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        probe.close()


if __name__ == "__main__":
    main()
