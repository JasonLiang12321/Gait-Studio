"""gait-sim2sim: an export's scripted drive on the deploy stack, next to the same drive in the
training simulator for comparison.

    uv run gait-sim2sim deploy/<export> [--noslip N] [--viewer PORT]

The deploy side is gait-robot-sim2sim (robot/gait_robot/sim2sim.py). The training side is
mjlab with nominal physics (no randomisation, no pushes): 8 robots that start standing in
policy mode at the same moment of the drive and get the same keyboard commands
(gait_robot.sim2sim.TIMELINE). Both are scored with gait_robot.sim2sim.segment_metrics and
printed side by side.

Connected to:
    uses     task.py (the training env), robot/gait_robot/sim2sim.py (deploy drive, TIMELINE,
             metrics), robot/gait_robot/runtime.py
    used by  the gait-sim2sim command
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from gait_robot.runtime import Input, TwistCommand
from gait_robot.sim2sim import (
    END,
    GANTRY,
    TIMELINE,
    Run,
    drive_deploy,
    mean_rows,
    segment_metrics,
    table,
)

ROBOTS = 8
NOMINAL = ("foot_friction", "encoder_bias", "base_com", "foot_solref", "pd_gains", "armature",
           "joint_friction", "push_robot")  # randomisation events left out


def drive_training(export_dir: Path, robots: int = ROBOTS) -> list[Run]:
    import torch
    import yaml
    os.environ.setdefault("GAIT_ROA_STAGE", "student")
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from gait_studio.rl.task import register

    src = yaml.safe_load((export_dir / "policy.yaml").read_text())
    task = register(Path("exports") / src["source"]["reference"])
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = robots
    for k in NOMINAL:
        cfg.events.pop(k, None)
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    agent = load_rl_cfg(task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(venv, asdict(agent), device=dev)
    runner.load(src["source"]["checkpoint"], load_cfg={"actor": True}, strict=True,
                map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    tw, g = env.command_manager.get_term("twist"), env.command_manager.get_term("gait")
    robot = env.scene["robot"]
    feet = [robot.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    mc = src["observation"]["command"]

    def hold(v, w):
        tw.is_standing_env[:] = False
        tw.is_forward_env[:] = False
        tw.is_turn_in_place_env[:] = False
        tw.vel_command_b[:] = torch.tensor([v, 0.0, w], device=dev)

    def zero_clock(ids):
        g.phase[ids] = 0.0
        g.v_ref[ids] = 0.0
        g.v_signed[ids] = 0.0
        g.direction[ids] = 1.0

    tw._resample_command = lambda ids: hold(0.0, 0.0)  # the deploy side starts at 0
    g._resample_command = zero_clock
    env.reset()
    obs = venv.get_observations()
    # the keys through the runtime's own command class (its set speed, w held to walk, the
    # backwards range), as the deploy drive
    events, held, keyboard = list(TIMELINE), set(), TwistCommand(**mc)
    out = type("Out", (), {"twist": None})()
    rec = {k: [] for k in ("t", "pos", "quat", "feet", "cmd")}
    t = GANTRY["policy"]
    while t < END:
        while events and t >= events[0][0]:
            _, keys, h, _ = events.pop(0)
            held = set(h)
            keyboard.update(None, Input(presses=list(keys), held=held), out)
        keyboard.update(None, Input(held=held), out)
        hold(float(out.twist[0]), float(out.twist[2]))
        with torch.no_grad():
            obs, *_ = venv.step(policy(obs))
        t += env.step_dt
        d = robot.data
        rec["t"].append(t)
        rec["pos"].append(d.root_link_pos_w.cpu().numpy())
        rec["quat"].append(d.root_link_quat_w.cpu().numpy())
        rec["feet"].append(d.body_link_pos_w[:, feet].cpu().numpy())
        rec["cmd"].append(tw.command.cpu().numpy())
    env.close()
    tt = np.array(rec["t"])
    R = {k: np.stack(v, 1) for k, v in rec.items() if k != "t"}
    return [Run(t=tt, pos=R["pos"][i], quat=R["quat"][i], feet=R["feet"][i], cmd=R["cmd"][i])
            for i in range(robots)]


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-sim2sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export_dir", type=Path)
    ap.add_argument("--noslip", type=int, default=None)
    ap.add_argument("--viewer", type=int, metavar="PORT")
    a = ap.parse_args()
    rows = segment_metrics(drive_deploy(a.export_dir, a.noslip, a.viewer))
    ref = mean_rows([segment_metrics(r) for r in drive_training(a.export_dir)])
    print(f"\nrobot runtime + MuJoCo backend ({a.export_dir})\n" + table(rows))
    print(f"\ntraining simulator (nominal physics, mean of {ROBOTS} robots)\n" + table(ref))
    if any(r["fell"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
