"""Command-line entry points for training and playing a style policy.

    uv run gait-train --reference exports/my_walk.npz [mjlab train options]
    uv run gait-play  --reference exports/my_walk.npz [mjlab play options]
    uv run gait-roa   --reference exports/my_walk.npz [--teacher-iters N ...] [mjlab options]

gait-train and gait-play register the task for the export (task.register) and pass every
other option to mjlab's own train / play scripts unchanged (e.g. --agent.max-iterations
3000, --env.scene.num-envs 2048, --gpu-ids 0, --viewer viser, --checkpoint-file ...).

gait-roa trains a policy for the real robot as three gait-train runs in a row -- teacher,
distill, fine-tune (roa.py) -- each starting from the last checkpoint of the one before.
--teacher / --student start from an existing teacher or student and skip those runs.

Logs and checkpoints go to logs/rsl_rl/gait_style_<export name>/.

Connected to:
    uses     task.py (registers the task), roa.py via GAIT_ROA_* variables, mjlab's train / play
    used by  the gait-train, gait-play and gait-roa commands
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _split_args(prog: str) -> tuple[Path, list[str]]:
    ap = argparse.ArgumentParser(prog=prog, add_help=False)
    ap.add_argument("--reference", required=True, type=Path,
                    help="the export (.npz) from Gait Studio's Export for training")
    known, rest = ap.parse_known_args()
    if not known.reference.is_file():
        ap.error(f"no such export: {known.reference}")
    return known.reference, rest


def _run(prog: str, mjlab_main) -> None:
    reference, rest = _split_args(prog)
    from gait_studio.rl.task import register
    task = register(reference)
    sys.argv = [prog, task, *rest]
    mjlab_main()


def train() -> None:
    from mjlab.scripts.train import main
    _run("gait-train", main)


def play() -> None:
    from mjlab.scripts.play import main
    _run("gait-play", main)


# iterations per stage (2026-12-10, from the roa20b runs: teacher reward flat past ~5000,
# distill loss flat by ~800, fine-tune veer still improving at 3000)
ROA_ITERS = {"teacher": 6000, "distill": 1000, "finetune": 4000}


def _last_checkpoint(reference: Path, run_name: str) -> Path:
    runs = sorted(Path("logs/rsl_rl", f"gait_style_{reference.stem}").glob(f"*_{run_name}"))
    ckpts = sorted(runs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])) \
        if runs else []
    if not ckpts:
        raise SystemExit(f"gait-roa: no checkpoint from the {run_name} run")
    return ckpts[-1].resolve()


def roa() -> None:
    """The full teacher -> student -> fine-tune training (gait_studio/rl/roa.py), each
    stage a gait-train run handing its checkpoint to the next. --teacher / --student start
    from an existing checkpoint instead (skipping the stages before)."""
    ap = argparse.ArgumentParser(prog="gait-roa", description=roa.__doc__)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--name", default="roa", help="run-name prefix (<name>_teacher ...)")
    for st, n in ROA_ITERS.items():
        ap.add_argument(f"--{st}-iters", type=int, default=n)
    ap.add_argument("--teacher", type=Path, help="a trained teacher: skip that stage")
    ap.add_argument("--student", type=Path, help="a distilled student: skip to fine-tuning")
    a, rest = ap.parse_known_args()
    if not a.reference.is_file():
        ap.error(f"no such export: {a.reference}")
    ckpt = {"teacher": a.teacher and a.teacher.resolve(),
            "distill": a.student and a.student.resolve()}
    if ckpt["distill"] and not ckpt["teacher"]:
        ap.error("--student needs --teacher (the fine-tune starts from the teacher's critic)")
    for st in ("teacher", "distill", "finetune"):
        if ckpt.get(st):
            print(f"gait-roa: {st}: using {ckpt[st]}", flush=True)
            continue
        env = {**os.environ, "GAIT_ROA_STAGE": st}
        if ckpt["teacher"]:
            env["GAIT_ROA_TEACHER"] = str(ckpt["teacher"])
        if ckpt.get("distill"):
            env["GAIT_ROA_STUDENT"] = str(ckpt["distill"])
        run = f"{a.name}_{st}"
        iters = getattr(a, f"{st}_iters")
        print(f"gait-roa: {st}: {iters} iterations ({run})", flush=True)
        subprocess.run([sys.executable, "-c", "from gait_studio.rl.cli import train; train()",
                        "--reference", str(a.reference), "--agent.run-name", run,
                        "--agent.max-iterations", str(iters), *rest], env=env, check=True)
        ckpt[st] = _last_checkpoint(a.reference, run)
        print(f"gait-roa: {st}: {ckpt[st]}", flush=True)
    print(f"gait-roa: done. Drive it:\n  GAIT_ROA_STAGE=student uv run gait-teleop "
          f"--reference {a.reference} --checkpoint {ckpt['finetune']}")
