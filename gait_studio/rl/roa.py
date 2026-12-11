"""Teacher -> student -> fine-tune training (MimicLite-style) for a policy that runs on a real G1.

A policy for the robot may only use the robot's own sensors, which makes it hard to train
directly. So training is three runs in a row, chosen by GAIT_ROA_STAGE; each changes the env
(apply) and the training algorithm (runner_cls):

  teacher   sees what only the simulator knows (base linear velocity, no history), with the
            command delay and randomised physics of sim2real.py. PPO with mirror symmetry
            (symmetry.GaitRunner).
  distill   the student -- the robot's real sensors, with HISTORY steps (0.34 s) of gyro,
            gravity, joints and actions -- drives, and learns the teacher's action in every
            state it visits (rsl_rl Distillation: DAgger with behaviour cloning). The teacher
            reads its own observation group ("teacher"). The student's exploration noise is
            copied from the teacher and frozen. GAIT_ROA_TEACHER: the teacher's checkpoint.
  finetune  PPO with mirror symmetry on the student, starting from the student's weights and
            the teacher's critic (GAIT_ROA_TEACHER, and GAIT_ROA_STUDENT: the distilled
            checkpoint). GAIT_ROA_STUDENT may also be a fine-tuned checkpoint, to continue
            with its own critic. GAIT_ROA_FT_STD (optional): a fixed exploration std.
  student   the student's env with a plain runner, to play, drive or evaluate a distilled or
            fine-tuned checkpoint (GAIT_ROA_STAGE=student uv run gait-teleop ...).

Distilled checkpoints are also saved in the ordinary policy format, so play / teleop / eval
load them. `uv run gait-roa --reference ...` (cli.py) runs teacher, distill and fine-tune in a
row.

Connected to:
    uses     sim2real.py (teacher physics and delay), symmetry.py (GaitRunner)
    used by  task.py (apply, runner_cls), cli.py's gait-roa (sets GAIT_ROA_* per run)
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import TYPE_CHECKING

import torch
from mjlab.rl import MjlabOnPolicyRunner

from gait_studio.rl import sim2real
from gait_studio.rl.symmetry import GaitRunner

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg

STAGES = ("teacher", "distill", "finetune", "student")
HISTORY = 17  # control steps (0.34 s): MimicLite's history reaches 16 steps back
DISTILL = {"class_name": "Distillation", "num_learning_epochs": 2, "gradient_length": 8,
           "learning_rate": 1e-3, "max_grad_norm": 1.0, "loss_type": "mse"}
FINETUNE_LR = 1e-4  # MimicLite fine-tunes at a third of its training rate; adaptive after


def stage() -> str:
    s = os.environ.get("GAIT_ROA_STAGE", "")
    if s and s not in STAGES:
        raise ValueError(f"GAIT_ROA_STAGE={s!r}: one of {STAGES}")
    return s


def apply(cfg: ManagerBasedRlEnvCfg, s: str) -> None:
    """Change the env config for stage `s`, in place (instead of sim2real.apply)."""
    if s == "teacher":
        sim2real.apply(cfg, skip=("obs",))
        return
    if s == "distill":  # the teacher's own view, as it was trained (noise included)
        cfg.observations["teacher"] = deepcopy(cfg.observations["actor"])
    sim2real.apply(cfg, history=HISTORY)


def _strip(model_cfg: dict) -> dict:
    """mjlab's runner drops unset optional model configs (MLPModel rejects them)."""
    m = dict(model_cfg)
    for opt in ("cnn_cfg", "distribution_cfg"):
        if m.get(opt) is None:
            m.pop(opt, None)
    if m.get("rnn_type") is None:
        for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            m.pop(opt, None)
    return m


def _load(path_var: str, device) -> dict:
    path = os.environ.get(path_var)
    if not path:
        raise ValueError(f"{path_var}: the checkpoint this stage starts from")
    return torch.load(path, map_location=device, weights_only=False)


class DistillRunner(MjlabOnPolicyRunner):
    """rsl_rl's DistillationRunner on mjlab's runner (env state and logging kept)."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu",
                 **kwargs) -> None:
        teacher = _load("GAIT_ROA_TEACHER", device)
        actor = _strip(train_cfg.pop("actor"))
        train_cfg.pop("critic", None)
        train_cfg["student"], train_cfg["teacher"] = deepcopy(actor), deepcopy(actor)
        train_cfg["obs_groups"] = {"student": ("actor",), "teacher": ("teacher",)}
        train_cfg["algorithm"] = dict(DISTILL)
        super().__init__(env, train_cfg, log_dir, device)
        self.alg.load(teacher, {"teacher": True}, strict=True)
        std = teacher["actor_state_dict"]["distribution.std_param"]
        with torch.no_grad():
            self.alg.student.distribution.std_param.copy_(std)
        self.alg.student.distribution.std_param.requires_grad_(False)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not self.alg.teacher_loaded:
            raise ValueError("no teacher loaded (GAIT_ROA_TEACHER)")
        super().learn(num_learning_iterations, init_at_random_ep_len)

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        d = torch.load(path, weights_only=False)  # also as an ordinary policy checkpoint,
        d["actor_state_dict"] = d["student_state_dict"]  # for play / teleop / evals
        torch.save(d, path)


class FinetuneRunner(GaitRunner):
    """PPO (with mirror symmetry) starting from the student and the teacher's critic."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu",
                 **kwargs) -> None:
        train_cfg["algorithm"]["learning_rate"] = FINETUNE_LR
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        student = _load("GAIT_ROA_STUDENT", device)
        if "critic_state_dict" in student:  # a fine-tuned student: carry on with its critic
            actor, critic = student["actor_state_dict"], student["critic_state_dict"]
        else:  # distilled: the teacher's critic
            actor = student["student_state_dict"]
            critic = _load("GAIT_ROA_TEACHER", device)["critic_state_dict"]
        self.alg.load({"actor_state_dict": actor, "critic_state_dict": critic},
                      {"actor": True, "critic": True}, strict=True)
        std = os.environ.get("GAIT_ROA_FT_STD")
        if std:  # explore exactly as much as a robot's action noise (fixed, not learned)
            with torch.no_grad():
                self.alg.actor.distribution.std_param.fill_(float(std))
            self.alg.actor.distribution.std_param.requires_grad_(False)


def runner_cls():
    return {"distill": DistillRunner, "finetune": FinetuneRunner}.get(stage(), GaitRunner)


__all__ = ["apply", "stage", "runner_cls", "DistillRunner", "FinetuneRunner", "HISTORY"]
