"""Switch the G1 to debug mode: release Unitree's own motion controller so the policy can drive
the motors.

    python -m gait_robot.g1_debug_mode --interface enP8p1s0 [--domain-id 0]

Asks MotionSwitcherClient which controller is active and releases it, RELEASE_DELAY s apart,
until none is. Runs as its own short-lived process before unitree_interface is imported
(g1.G1Backend starts it): unitree_sdk2py's DDS participant and unitree_interface's cannot
both initialise in one process on the G1.

Connected to:
    used by  g1.py, which runs it as a subprocess
"""

from __future__ import annotations

import argparse
import time

RELEASE_DELAY = 1.0  # s between ReleaseMode tries (as ~/sim2real)


def switch_to_debug_mode(domain_id: int, interface: str, release_delay: float = RELEASE_DELAY,
                         log=print) -> None:
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(domain_id, interface)
    msc = MotionSwitcherClient()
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
        time.sleep(release_delay)


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait_robot.g1_debug_mode")
    ap.add_argument("--interface", required=True)
    ap.add_argument("--domain-id", type=int, default=0)
    ap.add_argument("--release-delay", type=float, default=RELEASE_DELAY)
    a = ap.parse_args()
    switch_to_debug_mode(a.domain_id, a.interface, a.release_delay)


if __name__ == "__main__":
    main()
