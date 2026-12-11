"""gait-eval: how well a trained policy walks at each speed, and how close it is to the style.

    uv run gait-eval --reference exports/my_walk.npz [--checkpoint PATH] [--robots 16]

Drives the policy at fixed commands -- standing, walking straight at speeds from 0.1 to v0,
walking while turning, turning in place -- with no pushes and no observation noise, and after
a warm-up reports per command:

  speed, turn       forward speed (m/s) and yaw rate (rad/s) achieved, mean
  falls             falls (a robot that falls is reset and keeps going)
  legs°, upper°     joint-angle RMS error against the reference (degrees)
  bodies cm         key-body position error against the reference (relative to the pelvis)
  height cm         pelvis height error
  contacts %        feet whose ground contact matches the reference (walking only)
  feet cm           standing only: how far the feet moved (should be ~0)

reliability, averaged over time:

  slip cm/s         how fast feet on the ground slide (sole sites), mean
  drift cm/s        sideways speed averaged over the run, per robot (sway cancels out)
  veer °/s          turning that was not asked for, per robot (walking / standing only)
  still °/s         standing only: mean joint speed (should be ~0: no fidgeting)

and per step (a time average hides a foot dragged at liftoff):

  slide cm/step     how far a foot slides on the floor per step, mean
  >2cm %            share of steps that slide more than 2 cm
  late s/step       how long a foot stays down after the reference has lifted it

The table is printed and saved as JSON next to the checkpoint. The default checkpoint is the
newest in logs/rsl_rl/gait_style_<export>/.

Connected to:
    uses     task.py (the env), style_rewards.py (error measures)
    used by  the gait-eval command, teleop.py (checkpoint lookup)
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

WARMUP_S = 3.0
SECONDS = 10.0


def commands(v0: float, back: float = 0.0) -> list[tuple[str, float, float]]:
    bands = [round(v, 3) for v in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8) if v < v0 - 0.02]
    out = [("stand", 0.0, 0.0)]
    out += [("walk", v, 0.0) for v in [*bands, round(v0, 3)]]
    if back > 0:  # step 19: walking backwards (speeds negative)
        back_bands = [v for v in (0.1, 0.2, 0.3, 0.4) if v < back - 0.02]
        out += [("walk back", -v, 0.0) for v in [*back_bands, round(back, 3)]]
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
    from gait_studio.rl.task import back_speed, register

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    task = register(reference)
    v0 = float(np.load(reference)["v0"])
    cmds = commands(v0, back_speed(v0))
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
    sites = [robot.site_names.index(n) for n in ("left_foot", "right_foot")]
    body_ids = [robot.body_names.index(n) for n in g.ref.body_names]
    contact = env.scene["feet_ground_contact"]
    n_all = len(C)
    acc = {k: torch.zeros(n_all, device=device) for k in
           ("vx", "wz", "legs", "upper", "bodies", "height", "contact", "vy", "still")}
    slip, slip_n = torch.zeros(n_all, device=device), torch.zeros(n_all, device=device)
    falls = torch.zeros(n_all, device=device)
    # per step (a step: one reference touchdown of a foot to the next)
    cur_slide, cur_late = torch.zeros(n_all, 2, device=device), torch.zeros(n_all, 2, device=device)
    step_n, slide_sum = torch.zeros(n_all, device=device), torch.zeros(n_all, device=device)
    over2, late_sum = torch.zeros(n_all, device=device), torch.zeros(n_all, device=device)
    u_prev = None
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
        u = torch.stack((g.phase, (g.phase - 0.5) % 1.0), -1)
        if t < warm:
            u_prev = u.clone()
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
        th = g.travel_heading()
        acc["vy"] += -torch.sin(th) * d.root_link_lin_vel_w[:, 0] + torch.cos(th) * d.root_link_lin_vel_w[:, 1]
        acc["still"] += d.joint_vel.abs().mean(-1)
        on = found.float()
        slip += (d.site_lin_vel_w[:, sites, :2].norm(dim=-1) * on).sum(-1)
        slip_n += on.sum(-1)
        speed = d.site_lin_vel_w[:, sites, :2].norm(dim=-1)
        cur_slide += speed * on * env.step_dt
        cur_late += on * (u >= g.ref.liftoff_at(g.v_ref).float()[:, None]).float() * env.step_dt
        # that foot's reference touched down: the clock wrapped (forward), or ran back past
        # liftoff (backwards: the reversed swing ends there)
        lo = g.ref.liftoff_at(g.v_ref).float()[:, None]
        back = (g.direction < 0)[:, None]
        landed = torch.where(back, (u_prev >= lo) & (u < lo), u < u_prev)
        done = landed & (dones[:, None] == 0)
        fresh = dones[:, None].bool().expand_as(done)
        step_n += done.float().sum(-1)
        slide_sum += (cur_slide * done).sum(-1)
        over2 += ((cur_slide > 0.02) & done).float().sum(-1)
        late_sum += (cur_late * done).sum(-1)
        cur_slide[done | fresh] = 0.0
        cur_late[done | fresh] = 0.0
        u_prev = u.clone()
    n = T - warm
    rows = []
    for i, (kind, v, w) in enumerate(cmds):
        s = slice(i * robots, (i + 1) * robots)
        m = {k: float(a[s].mean() / n) for k, a in acc.items()}
        straight = kind in ("stand", "walk", "walk back")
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
            "slip_cms": round(100 * float(slip[s].sum() / slip_n[s].sum().clamp(min=1)), 1),
            "drift_cms": round(100 * float((acc["vy"][s] / n).abs().mean()), 1),
            "veer_degs": (round(float(np.degrees(float((acc["wz"][s] / n).abs().mean()))), 2)
                          if straight else None),
            "still_degs": (round(float(np.degrees(m["still"])), 2) if kind == "stand"
                           else None),
            **_per_step(kind, step_n[s], slide_sum[s], over2[s], late_sum[s]),
        })
    env.close()
    return rows


def _per_step(kind: str, n, slide, over2, late) -> dict:
    """Per-step columns (none while standing: no steps)."""
    total = float(n.sum())
    if kind == "stand" or total == 0:
        return {"slide_cm_step": None, "slide_over2_pct": None, "late_s_step": None}
    return {"slide_cm_step": round(100 * float(slide.sum()) / total, 2),
            "slide_over2_pct": round(100 * float(over2.sum()) / total, 0),
            "late_s_step": round(float(late.sum()) / total, 2)}


def _opt(r: dict, key: str, digits: int) -> str:
    return "" if r.get(key) is None else f"{r[key]:.{digits}f}"


def table(rows: list[dict]) -> str:
    head = (f"{'command':<14}{'cmd':>12} | {'speed':>6}{'turn':>7} {'falls':>5} | "
            f"{'legs°':>6}{'upper°':>7}{'bodies cm':>10}{'height cm':>10}{'contacts %':>11}"
            f"{'feet cm':>8} | {'slip cm/s':>9}{'drift cm/s':>11}{'veer °/s':>9}{'still °/s':>10} | "
            f"{'slide cm/step':>13}{'>2cm %':>7}{'late s/step':>12}")
    out = [head, "-" * len(head)]
    for r in rows:
        cmd = f"{r['speed_cmd']:.2f}, {r['turn_cmd']:+.1f}"
        c = "" if r["contacts_pct"] is None else f"{r['contacts_pct']:.0f}"
        f = "" if r["feet_cm"] is None else f"{r['feet_cm']:.1f}"
        out.append(f"{r['command']:<14}{cmd:>12} | {r['speed']:>6.3f}{r['turn']:>7.2f} "
                   f"{r['falls']:>5} | {r['legs_deg']:>6.1f}{r['upper_deg']:>7.1f}"
                   f"{r['bodies_cm']:>10.1f}{r['height_cm']:>10.1f}{c:>11}{f:>8} | "
                   f"{_opt(r, 'slip_cms', 1):>9}{_opt(r, 'drift_cms', 1):>11}{_opt(r, 'veer_degs', 2):>9}"
                   f"{_opt(r, 'still_degs', 2):>10} | {_opt(r, 'slide_cm_step', 2):>13}"
                   f"{_opt(r, 'slide_over2_pct', 0):>7}{_opt(r, 'late_s_step', 2):>12}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-eval", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--checkpoint", type=Path, help="default: the newest for this export")
    ap.add_argument("--robots", type=int, default=16, help="robots per command")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--forward-only", action="store_true",
                    help="no backwards commands: a policy trained before step 19")
    a = ap.parse_args()
    if a.forward_only:
        os.environ["GAIT_BACKWARDS"] = "0"
    ckpt = a.checkpoint or latest_checkpoint(a.reference)
    rows = evaluate(a.reference, ckpt, a.robots, a.seconds, a.device)
    print(f"\n{ckpt}\n")
    print(table(rows))
    out = ckpt.with_name(f"eval_{ckpt.stem}.json")
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {out}")
