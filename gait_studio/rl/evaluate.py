"""`gait-eval`: how well a trained policy walks at each speed, and how close to the style.

    uv run gait-eval --reference exports/my_walk.npz [--checkpoint PATH] [--robots 16]

Rolls the policy out at fixed commands (no pushes, no observation noise) -- standing,
speed bands 0.1 .. v0 walking straight, walking while turning, turning in place -- and
after a warm-up reports per command:

  speed, turn       achieved forward speed (m/s) and yaw rate (rad/s), mean
  falls             falls (events; a robot that falls is reset and keeps going)
  legs°, upper°     joint-angle RMS error vs the reference (degrees)
  bodies cm         key-body position error vs the reference (relative to the pelvis)
  height cm         pelvis height error
  contacts %        feet whose ground contact matches the reference (walking only)
  feet cm           standing only: how far the feet moved (should be ~0)

The table is printed and saved as JSON next to the checkpoint. The default checkpoint is
the newest in logs/rsl_rl/gait_style_<export>/.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

WARMUP_S = 3.0
SECONDS = 10.0


def commands(v0: float) -> list[tuple[str, float, float]]:
    bands = [round(v, 3) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) if v < v0 - 0.02]
    out = [("stand", 0.0, 0.0)]
    out += [("walk", v, 0.0) for v in [*bands, round(v0, 3)]]
    out += [("walk+turn", round(0.6 * v0, 3), w) for w in (0.5, -0.5)]
    out += [("turn in place", 0.0, w) for w in (0.5, -0.5)]
    return out


def latest_checkpoint(reference: Path, log_root: Path = Path("logs/rsl_rl")) -> Path:
    runs = sorted((log_root / f"gait_style_{reference.stem}").glob("*/model_*.pt"),
                  key=lambda p: (p.parent.name, int(p.stem.split("_")[1])))
    if not runs:
        raise SystemExit(f"no checkpoints under {log_root / f'gait_style_{reference.stem}'}")
    return runs[-1]


def evaluate(reference: Path, checkpoint: Path, robots: int = 16, seconds: float = SECONDS,
             device: str | None = None) -> list[dict]:
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.lab_api.math import quat_apply_inverse

    from gait_studio.rl.style_rewards import LEG_JOINTS, UPPER_JOINTS
    from gait_studio.rl.task import register

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    task = register(reference)
    v0 = float(np.load(reference)["v0"])
    cmds = commands(v0)
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = robots * len(cmds)
    cfg.events.pop("push_robot", None)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    agent = load_rl_cfg(task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(venv, asdict(agent), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    tw = env.command_manager.get_term("twist")
    g = env.command_manager.get_term("gait")
    robot = g.robot
    C = torch.tensor([[v, 0.0, w] for _, v, w in cmds for _ in range(robots)], device=device)

    def hold() -> None:
        tw.is_standing_env[:] = False
        tw.is_forward_env[:] = False
        tw.is_turn_in_place_env[:] = False
        tw.vel_command_b[:] = C

    feet = [robot.body_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    body_ids = [robot.body_names.index(n) for n in g.ref.body_names]
    contact = env.scene["feet_ground_contact"]
    n_all = len(C)
    acc = {k: torch.zeros(n_all, device=device) for k in
           ("vx", "wz", "legs", "upper", "bodies", "height", "contact")}
    falls = torch.zeros(n_all, device=device)
    drift = torch.zeros(n_all, device=device)
    hold()
    obs = venv.get_observations()
    T, warm = int(seconds / env.step_dt), int(WARMUP_S / env.step_dt)
    foot0 = None
    for t in range(T):
        hold()
        with torch.no_grad():
            obs, _, dones, _ = venv.step(policy(obs))
        falls += dones.float()
        if t < warm:
            continue
        d = robot.data
        if foot0 is None:
            foot0 = d.body_link_pos_w[:, feet, :2].clone()
        moved = (d.body_link_pos_w[:, feet, :2] - foot0).norm(dim=-1).max(-1).values
        drift = torch.maximum(drift, moved)
        acc["vx"] += d.root_link_lin_vel_b[:, 0]
        acc["wz"] += d.root_link_ang_vel_b[:, 2]
        jerr = (d.joint_pos - g.target["joint_pos"]) ** 2
        acc["legs"] += jerr[:, LEG_JOINTS].mean(-1)
        acc["upper"] += jerr[:, UPPER_JOINTS].mean(-1)
        h = 0.5 * g.travel_heading()
        z = torch.zeros_like(h)
        q = torch.stack((torch.cos(h), z, z, torch.sin(h)), -1)[:, None]
        rel = quat_apply_inverse(q.expand(-1, len(body_ids), -1),
                                 d.body_link_pos_w[:, body_ids] - d.root_link_pos_w[:, None])
        acc["bodies"] += (rel - g.target["body_pos"]).norm(dim=-1).mean(-1)
        acc["height"] += (d.root_link_pos_w[:, 2] - g.target["pelvis_pos"][:, 2]).abs()
        found = contact.data.found > 0
        acc["contact"] += (found == g.ref_contact).float().mean(-1)
    n = T - warm
    rows = []
    for i, (kind, v, w) in enumerate(cmds):
        s = slice(i * robots, (i + 1) * robots)
        m = {k: float(a[s].mean() / n) for k, a in acc.items()}
        rows.append({
            "command": kind, "speed_cmd": v, "turn_cmd": w,
            "speed": round(m["vx"], 3), "turn": round(m["wz"], 3),
            "falls": int(falls[s].sum()),
            "legs_deg": round(float(np.degrees(np.sqrt(m["legs"]))), 1),
            "upper_deg": round(float(np.degrees(np.sqrt(m["upper"]))), 1),
            "bodies_cm": round(100 * m["bodies"], 1),
            "height_cm": round(100 * m["height"], 1),
            "contacts_pct": round(100 * m["contact"], 0) if kind != "stand" else None,
            "feet_cm": round(100 * float(drift[s].mean()), 1) if kind == "stand" else None,
        })
    env.close()
    return rows


def table(rows: list[dict]) -> str:
    head = (f"{'command':<14}{'cmd':>12} | {'speed':>6}{'turn':>7} {'falls':>5} | "
            f"{'legs°':>6}{'upper°':>7}{'bodies cm':>10}{'height cm':>10}{'contacts %':>11}"
            f"{'feet cm':>8}")
    out = [head, "-" * len(head)]
    for r in rows:
        cmd = f"{r['speed_cmd']:.2f}, {r['turn_cmd']:+.1f}"
        c = "" if r["contacts_pct"] is None else f"{r['contacts_pct']:.0f}"
        f = "" if r["feet_cm"] is None else f"{r['feet_cm']:.1f}"
        out.append(f"{r['command']:<14}{cmd:>12} | {r['speed']:>6.3f}{r['turn']:>7.2f} "
                   f"{r['falls']:>5} | {r['legs_deg']:>6.1f}{r['upper_deg']:>7.1f}"
                   f"{r['bodies_cm']:>10.1f}{r['height_cm']:>10.1f}{c:>11}{f:>8}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--checkpoint", type=Path, help="default: the newest for this export")
    ap.add_argument("--robots", type=int, default=16, help="robots per command")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    ckpt = a.checkpoint or latest_checkpoint(a.reference)
    rows = evaluate(a.reference, ckpt, a.robots, a.seconds, a.device)
    print(f"\n{ckpt}\n")
    print(table(rows))
    out = ckpt.with_name(f"eval_{ckpt.stem}.json")
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {out}")
