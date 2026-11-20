"""`gait-train` / `gait-play`: mjlab's train and play scripts for the style task.

    uv run gait-train --reference exports/my_walk.npz [mjlab train options]
    uv run gait-play  --reference exports/my_walk.npz [mjlab play options]

The export decides the task (speed range now; the style in later steps); everything after
it is passed to mjlab unchanged (e.g. --agent.max-iterations 3000, --env.scene.num-envs
2048, --gpu-ids 0, --viewer viser, --checkpoint-file ...). Logs go to
logs/rsl_rl/gait_style_<export name>/.
"""

from __future__ import annotations

import argparse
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
