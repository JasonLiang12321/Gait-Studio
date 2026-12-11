"""A ROS 2 odometry topic (nav_msgs/msg/Odometry, e.g. /g1/odom) read straight off DDS -- no
ROS install, nothing to source. Uses CycloneDDS's Python binding (installed with
unitree_sdk2py, the g1 extra) with the message types of ros_msgs.py:

    ROS topic /g1/odom            ->  DDS topic "rt/g1/odom"
    nav_msgs/msg/Odometry         ->  DDS type  "nav_msgs::msg::dds_::Odometry_"
    ROS_DOMAIN_ID                 ->  DDS domain id

The reader is best effort, newest only, so it matches a reliable or best-effort ROS publisher
(rmw_cyclonedds or rmw_fastrtps). A polling thread keeps the newest sample.

Connected to:
    uses     ros_msgs.py (message types), cyclonedds
    used by  robot.py (TopicOdometry as a GoTo source), sim.py (dds_writer for --publish-odom)


Entry point (check a topic before driving with it):
    python -m gait_robot.ros_odom [--topic /g1/odom] [--domain-id N] [--interface IF]
        prints what arrives: rate, pose, frames
"""

from __future__ import annotations

import math
import threading
import time

STALE_S = 0.5  # s without a sample: not usable
POLL_S = 0.002  # s between takes
RATE_WINDOW_S = 1.0

INTERFACE_CONFIG = """<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS><Domain Id="any"><General><Interfaces>
  <NetworkInterface name="{name}" priority="default" multicast="default"/>
</Interfaces></General></Domain></CycloneDDS>"""

_domains: dict[int, object] = {}  # kept alive for the process


def participant(domain_id: int, interface: str | None = None):
    """A DomainParticipant on `domain_id` (on `interface` only, if given). If this process
    already has that domain (unitree_sdk2py's, for the remote), it is shared."""
    from cyclonedds.core import DDSException
    from cyclonedds.domain import Domain, DomainParticipant

    if domain_id not in _domains:
        try:
            _domains[domain_id] = (Domain(domain_id, INTERFACE_CONFIG.format(name=interface))
                                   if interface else None)
        except DDSException:  # it exists already, configured by its creator
            _domains[domain_id] = None
    return DomainParticipant(domain_id)


def dds_reader(topic: str, domain_id: int, interface: str | None = None):
    """A newest-only best-effort reader of nav_msgs/Odometry on ROS topic `topic`; returns
    take() -> list of samples."""
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic

    dp = participant(domain_id, interface)
    from gait_robot.ros_msgs import Odometry_

    tp = Topic(dp, "rt" + topic, Odometry_)
    reader = DataReader(dp, tp, Qos(Policy.Reliability.BestEffort,
                                    Policy.History.KeepLast(1),
                                    Policy.Durability.Volatile))
    return lambda: reader.take(N=64)


def dds_writer(topic: str, domain_id: int, interface: str | None = None,
               frame_id: str = "odom", child_frame_id: str = "pelvis"):
    """A publisher of nav_msgs/Odometry on ROS topic `topic` (gait-robot-sim's ground truth,
    as a stand-in for the robot stack's estimate); returns
    write(position xyz, orientation wxyz, linear velocity, angular velocity)."""
    from cyclonedds.pub import DataWriter
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.topic import Topic

    from gait_robot import ros_msgs as m

    dp = participant(domain_id, interface)
    tp = Topic(dp, "rt" + topic, m.Odometry_)
    writer = DataWriter(dp, tp, Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(1)))
    zeros = [0.0] * 36

    def write(pos, wxyz, lin=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0)) -> None:
        now = time.time()
        w, x, y, z = (float(v) for v in wxyz)
        writer.write(m.Odometry_(
            header=m.Header_(stamp=m.Time_(sec=int(now), nanosec=int(now % 1 * 1e9)),
                             frame_id=frame_id),
            child_frame_id=child_frame_id,
            pose=m.PoseWithCovariance_(
                pose=m.Pose_(position=m.Point_(*(float(v) for v in pos)),
                             orientation=m.Quaternion_(x=x, y=y, z=z, w=w)),
                covariance=zeros),
            twist=m.TwistWithCovariance_(
                twist=m.Twist_(linear=m.Vector3_(*(float(v) for v in lin)),
                               angular=m.Vector3_(*(float(v) for v in ang))),
                covariance=zeros)))
    return write


def yaw_xyzw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class TopicOdometry:
    """The newest pose from the topic, as LegOdometry's interface (pose, update, problem)."""

    stance = None  # (LegOdometry's: which foot; a topic has none)

    def __init__(self, topic: str = "/g1/odom", domain_id: int = 0,
                 interface: str | None = None, take=None, clock=time.monotonic):
        self.topic, self.domain_id = topic, domain_id
        self.clock = clock
        self._lock = threading.Lock()
        self._pose: tuple[float, float, float] | None = None
        self._t: float | None = None
        self._times: list[float] = []
        self.frames = ("", "")  # header.frame_id, child_frame_id
        self.count = 0
        self.error: str | None = None
        self._stop = threading.Event()
        self._take = take
        if take is None:
            try:
                self._take = dds_reader(topic, domain_id, interface)
            except Exception as e:  # noqa: BLE001 -- no DDS: the leg odometry still works
                self.error = f"no DDS reader: {e!r}"
        if self._take is not None:
            threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self) -> None:
        while not self._stop.wait(POLL_S):
            try:
                samples = self._take()
            except Exception as e:  # noqa: BLE001
                self.error = f"read failed: {e!r}"
                continue
            if samples:
                self.ingest(samples[-1], len(samples))

    def ingest(self, msg, n: int = 1) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        now = self.clock()
        with self._lock:
            self._pose = (float(p.x), float(p.y), yaw_xyzw(q.x, q.y, q.z, q.w))
            self._t = now
            self.frames = (msg.header.frame_id, msg.child_frame_id)
            self.count += n
            self._times = [t for t in self._times if now - t < RATE_WINDOW_S] + [now] * n

    # -- the odometry interface ------------------------------------------------------------
    def update(self, joint_pos, quat) -> None:  # (the topic updates itself)
        pass

    def reset(self) -> None:
        pass

    def age(self) -> float:
        with self._lock:
            return float("inf") if self._t is None else self.clock() - self._t

    def rate(self) -> float:
        now = self.clock()
        with self._lock:
            return sum(now - t < RATE_WINDOW_S for t in self._times) / RATE_WINDOW_S

    def problem(self) -> str | None:
        """Why it cannot be used now, or None."""
        if self.error and self._t is None:
            return self.error
        age = self.age()
        if age == float("inf"):
            return f"no {self.topic} message yet (domain {self.domain_id})"
        if age > STALE_S:
            return f"{self.topic} stale ({age:.1f} s)"
        return None

    def pose(self) -> tuple[float, float, float]:
        with self._lock:
            return self._pose if self._pose is not None else (math.nan, math.nan, math.nan)

    def info(self) -> dict:
        return {"topic": self.topic, "domain": self.domain_id, "rate": self.rate(),
                "age": self.age(), "frames": list(self.frames), "problem": self.problem()}

    def close(self) -> None:
        self._stop.set()


def main() -> None:
    import argparse
    import os

    ap = argparse.ArgumentParser(prog="python -m gait_robot.ros_odom", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", default="/g1/odom")
    ap.add_argument("--domain-id", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    ap.add_argument("--interface", default=None)
    a = ap.parse_args()
    od = TopicOdometry(a.topic, a.domain_id, a.interface)
    print(f"listening to {a.topic} (DDS rt{a.topic}, domain {a.domain_id}); Ctrl-C stops")
    try:
        while True:
            time.sleep(1.0)
            x, y, yaw = od.pose()
            i = od.info()
            print(f"{i['rate']:6.1f} Hz  x {x:+.3f} y {y:+.3f} yaw {math.degrees(yaw):+.1f}°  "
                  f"frames {i['frames'][0]!r} -> {i['frames'][1]!r}  "
                  f"{i['problem'] or 'ok'}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
