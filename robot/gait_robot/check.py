"""gait-deploy-check: the deploy runtime against the training env, before it runs anywhere.

    uv run gait-deploy-check deploy/<export>      (needs policy.onnx, policy.yaml, trace.npz)

gait-export records trace.npz: a scripted drive in the training simulator with, per control
step, what the robot measures (encoder angles, joint velocities, pelvis orientation, gyro),
the keys pressed / held, and the policy's observation and action. This replays the
measurements and keys through the runtime (runtime.DeployPolicy, entering policy mode at step
0) and compares each observation term and the action with the training env's.

A term of the right size but built wrong (order, frame, history direction, offset) shows as a
large difference. Exits non-zero if anything is over tolerance.

Connected to:
    uses     runtime.py (DeployPolicy), the trace.npz from gait_studio/rl/export.py
    used by  the gait-deploy-check command
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gait_robot.runtime import DeployPolicy, Input, RobotState

OBS_TOL = 1e-4  # float32 rounding in the training env vs float64 here
# actions (and the action history): the training phase clock runs in float32, this one in
# float64; after 15 s they differ by ~2e-5, which moves the action by ~4e-4
ACTION_TOL = 1e-3


def replay(export_dir: Path, robot: int) -> dict:
    tr = np.load(export_dir / "trace.npz")
    pol = DeployPolicy(export_dir)
    names = list(pol.terms)
    if names != [str(n) for n in tr["term_names"]]:
        raise SystemExit(f"terms: policy.yaml {names} vs trace {list(tr['term_names'])}")
    bounds = np.cumsum([0, *tr["term_dims"]])
    done = tr["done"][robot]
    steps = int(np.argmax(done[1:])) + 1 if done[1:].any() else len(done)  # up to a reset
    worst = dict.fromkeys(names, 0.0)
    at = dict.fromkeys(names, -1)
    act_diff = cmd_diff = 0.0
    for t in range(steps):
        s = RobotState(joint_pos=tr["joint_pos"][robot, t], joint_vel=tr["joint_vel"][robot, t],
                       quat=tr["root_quat_w"][robot, t], gyro=tr["root_ang_vel_b"][robot, t])
        inp = Input(presses=str(tr["keys"][t]).split(), held=set(str(tr["held"][t]).split()))
        if t == 0:
            pol.reset(s)  # entering policy mode
        obs = pol.observe(s, inp)
        want = tr["obs"][robot, t]
        for i, n in enumerate(names):
            d = float(np.abs(obs[n] - want[bounds[i]:bounds[i + 1]]).max())
            if d > worst[n]:
                worst[n], at[n] = d, t
        cmd_diff = max(cmd_diff, float(np.abs(pol.twist - tr["command"][robot, t]).max()))
        act_diff = max(act_diff, float(np.abs(pol.act(obs) - tr["action"][robot, t]).max()))
    return {"steps": steps, "terms": worst, "at": at, "action": act_diff, "command": cmd_diff}


def check(export_dir: Path) -> bool:
    n = np.load(export_dir / "trace.npz")["obs"].shape[0]
    ok_all = True
    for r in range(n):
        res = replay(export_dir, r)
        print(f"robot {r}: {res['steps']} steps")
        for name, d in res["terms"].items():
            ok = d <= (ACTION_TOL if name == "actions" else OBS_TOL)
            ok_all &= ok
            where = "" if ok else f" (worst at step {res['at'][name]})"
            print(f"  {'ok ' if ok else 'BAD'} {name:18s} max |diff| {d:.2e}{where}")
        ok = res["action"] <= ACTION_TOL and res["command"] <= OBS_TOL
        ok_all &= ok
        print(f"  {'ok ' if ok else 'BAD'} {'action':18s} max |diff| {res['action']:.2e}"
              f"   (command {res['command']:.2e})")
    print("\nall observations and actions match the training env" if ok_all else
          "\nFAILED: the deploy observations differ from training")
    return ok_all


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(0 if check(Path(sys.argv[1])) else 1)


if __name__ == "__main__":
    main()
