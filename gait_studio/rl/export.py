"""gait-export: package a trained policy for the real G1 -- everything robot/gait_robot needs.

    uv run gait-export --reference exports/my_walk.npz \\
                       --checkpoint logs/.../model_1999.pt [--out deploy/my_walk]

Writes to OUT:

- policy.onnx: input "policy" (the actor observation, unbatched), output "action" (one per
  joint). The observation normaliser is built in, so the robot side feeds raw observations.
  Opset 18 / IR <= 9, which the G1's onboard ONNX Runtime 1.16 can load.
- policy.yaml: joint order (the policy's, which is the G1's motor order), PD gains, default
  pose, action scale, joint limits, control rate, and the observation terms in the policy's
  order, each naming the robot/gait_robot/runtime.py term that rebuilds it from the robot's
  measurements. History is listed oldest first, as mjlab stacks it.
- robot.mjb: the training simulator's robot and floor (one robot, nominal physics), for the
  MuJoCo stand-in (robot/gait_robot/sim.py).
- trace.npz: a scripted 15 s drive in the training env (what the robot measured, the keys,
  each observation and action), for gait-deploy-check.
- <reference>.npz: a copy of the export the policy was trained on, for gait-robot-sim's
  reference ghost (policy.yaml's source names it, with its gait_sha256).

The policy may only use what a G1 can measure (the distilled student network,
GAIT_ROA_STAGE=student by default here); a term the robot cannot provide, such as base
linear velocity, stops the export. The ONNX file is checked against the PyTorch policy on
observations from a short rollout.

Connected to:
    uses     task.py (the env), gait_command.py, ../reference.py, and
             robot/gait_robot/runtime.py (each observation term must exist there)
    used by  the gait-export command; its output is what robot/gait_robot runs
"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

CHECK_ROBOTS = 32
CHECK_STEPS = 250  # control steps (5 s)
CHECK_TOL = 1e-4  # max |action difference| between ONNX and PyTorch
# training observation term -> deploy runtime term (robot/gait_robot/runtime.py TERMS)
HISTORY_TERMS = {"base_ang_vel": "ang_vel_history", "projected_gravity": "gravity_history",
                 "joint_pos": "joint_pos_rel_history", "joint_vel": "joint_vel_history",
                 "actions": "action_history"}


def _history_steps(h: int) -> list[int]:
    """Deploy history indices (0 = now) in mjlab's order: oldest first."""
    return list(range(h - 1, -1, -1)) if h else [0]


def observation_terms(env, ref) -> dict:
    """The actor's terms (policy order) as deploy runtime terms."""
    from gait_studio.rl.gait_command import ACCEL
    from gait_studio.rl.task import TURN_RATE
    # step 19: the backwards range the policy was trained with (0: forward only)
    back = float(env.command_manager.get_term("gait").cfg.back_speed)

    om = env.observation_manager
    out = {}
    for name in om.active_terms["actor"]:
        c = om.get_term_cfg("actor", name)
        if c.scale is not None or c.clip is not None:
            raise ValueError(f"{name}: scale / clip are not supported by the export")
        if c.history_length and not c.flatten_history_dim:
            raise ValueError(f"{name}: unflattened history is not supported")
        if name == "base_ang_vel" and c.params.get("sensor_name") != "robot/imu_ang_vel":
            raise ValueError("base_ang_vel: expected the pelvis IMU gyro")
        if name in HISTORY_TERMS:
            out[name] = {"type": HISTORY_TERMS[name],
                         "history_steps": _history_steps(c.history_length)}
        elif name == "command":
            out[name] = {"type": "twist_command", "max_speed": float(ref.v0),
                         "max_turn": float(TURN_RATE), "max_back_speed": back}
        elif name == "gait_phase":
            out[name] = {"type": "gait_phase", "v0": float(ref.v0),
                         "cadence0": float(ref.cadence0), "stand_ramp": float(ref.stand_ramp),
                         "accel": float(ACCEL), "back_speed": back}
        elif name == "base_lin_vel":
            raise ValueError("base_lin_vel: a G1 cannot measure it; export a student "
                             "(GAIT_ROA_STAGE=student) checkpoint")
        else:
            raise ValueError(f"{name}: no deploy observation for this term")
        if name in ("command", "gait_phase") and c.history_length:
            raise ValueError(f"{name}: history is not supported for commands")
    return out


def _joint_ids(env) -> tuple[list[str], list[int], list[int]]:
    """Joint names (policy order), their MuJoCo joint ids and actuator ids."""
    import mujoco

    robot = env.scene["robot"]
    m = env.sim.mj_model
    names = list(robot.joint_names)
    ctrl = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in names]
    if min(jids) < 0:
        raise ValueError("robot joints not found in the model")
    return names, jids, [ctrl[n] for n in names]


def deploy_config(env, ref, reference: Path, checkpoint: Path) -> dict:
    """policy.yaml for robot/gait_robot."""
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    names, jids, ids = _joint_ids(env)
    if action.action_dim != len(names):
        raise ValueError("the action must drive every joint (in robot order)")
    m = env.sim.mj_model
    kp = m.actuator_gainprm[ids, 0]
    kd = -m.actuator_biasprm[ids, 2]
    default = robot.data.default_joint_pos[0].cpu().numpy()
    offset = action._offset[0].cpu().numpy()
    if not np.allclose(default, offset):
        raise ValueError("the action offset is not the default pose")
    scale = action._scale[0].cpu().numpy() if hasattr(action._scale, "cpu") \
        else np.full(len(names), float(action._scale))
    exact = lambda vals: {n: float(v) for n, v in zip(names, vals)}
    return {
        "observation": observation_terms(env, ref),
        "joint_names": names,
        "joint_kp": exact(kp),
        "joint_kd": exact(kd),
        "default_joint_pos": exact(default),
        "action_scale": [float(s) for s in scale],
        "joint_limits": {n: [float(a), float(b)] for n, (a, b) in zip(names, m.jnt_range[jids])},
        "effort_limits": exact(m.actuator_forcerange[ids, 1]),
        "control_hz": round(1 / env.step_dt),
        "source": {"reference": reference.name, "gait_sha256": ref.gait_sha256,
                   "checkpoint": str(checkpoint)},
    }


def save_robot_model(env, path: Path) -> None:
    """The training simulator's model (one robot and the floor, nominal physics)."""
    import mujoco

    mujoco.mj_saveModel(env.sim.mj_model, str(path), None)


def export_onnx(runner, obs_dim: int, path: Path) -> None:
    import onnx
    import torch

    model = runner.alg.get_policy().as_onnx(verbose=False).to("cpu").eval()
    torch.onnx.export(model, (torch.zeros(obs_dim),), str(path), export_params=True,
                      opset_version=18, input_names=["policy"], output_names=["action"],
                      dynamic_axes={}, dynamo=False)
    m = onnx.load(str(path))
    if m.ir_version > 9:  # the G1's onboard ONNX Runtime 1.16 reads IR <= 9
        m.ir_version = 9
        onnx.save(m, str(path))
    onnx.checker.check_model(onnx.load(str(path)))


def check_onnx(env, venv, policy, path: Path) -> float:
    """Max |ONNX - PyTorch| action on observations from a rollout of the policy itself."""
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    obs = venv.get_observations()
    worst = 0.0
    for t in range(CHECK_STEPS):
        with torch.no_grad():
            act = policy(obs)
        if t % 10 == 0:
            x = obs["actor"].cpu().numpy().astype(np.float32)
            a = act.cpu().numpy()
            for i in range(len(x)):
                (o,) = sess.run(None, {"policy": x[i]})
                worst = max(worst, float(np.abs(o - a[i]).max()))
        obs, *_ = venv.step(act)
    return worst


def to_yaml(conf: dict) -> str:
    """Plain YAML: no anchors for repeated lists, short number lists on one line."""
    import yaml

    class Dumper(yaml.SafeDumper):
        def ignore_aliases(self, data):
            return True

    def seq(d, data):
        flow = all(isinstance(x, (int, float)) for x in data)
        return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)

    Dumper.add_representer(list, seq)
    return yaml.dump(conf, Dumper=Dumper, sort_keys=False, width=100)


# The trace's drive, in keyboard terms (the deploy twist_command's keys), so the deploy side
# can replay it through its own command class: (control step, key presses, keys held from
# then on). 15 s with the hold-to-walk keys (e / up, q / down set the speed, w held walks):
# stand, walk at 0.3 / 0.6, turn left while walking, top speed, release w (stop, the set
# speed kept), turn right in place, lower the set speed standing, space, w held at 0;
# step 19: set speed -0.2 (backwards; held at 0 when the policy has no backwards range),
# walk back, turn left walking back, stop.
TRACE_SCRIPT = ((50, ("e",) * 6, ("w",)), (150, ("up",) * 6, ("w",)), (250, (), ("w", "a")),
                (350, (), ("w",)), (400, ("e",) * 5, ("w",)), (500, (), ()),
                (560, (), ("d",)), (660, ("q",) * 3, ()), (700, ("space",), ("w",)),
                (750, ("e",) * 4, ("s",)), (820, ("e",) * 20, ("s",)), (850, (), ("s", "a")),
                (900, ("space",), ()))  # s held: backwards (820: past the cap, held there)
TRACE_STEPS = 950
TRACE_ROBOTS = 4


def trace_commands(max_speed: float, max_turn: float, max_back_speed: float = 0.0):
    """Per control step: (key presses, held keys, forward speed, yaw rate) of TRACE_SCRIPT,
    the speed and turn from the robot runtime's own keyboard class (TwistCommand), so the
    trace follows its rules whenever they change."""
    from types import SimpleNamespace

    from gait_robot.runtime import Input, TwistCommand

    events = {s: (k, h) for s, k, h in TRACE_SCRIPT}
    keyboard = TwistCommand(max_speed, max_turn, max_back_speed=max_back_speed)
    out = SimpleNamespace(twist=None)
    held = ()
    for t in range(TRACE_STEPS):
        keys = ()
        if t in events:
            keys, held = events[t]
        keyboard.update(None, Input(presses=list(keys), held=set(held)), out)
        yield keys, held, float(out.twist[0]), float(out.twist[2])


def record_trace(env, policy, conf: dict, path: Path) -> None:
    """Drive TRACE_ROBOTS robots through TRACE_SCRIPT from a reset (phase 0, as the deploy
    clock starts) and save, per control step, what the robot measures (encoder angles with
    their bias, joint velocities, pelvis orientation, gyro), the keys, the observation and
    the action: the deploy side replays the measurements and keys through its own
    observation classes and must reproduce the observation and action."""
    import torch

    tw, g = env.command_manager.get_term("twist"), env.command_manager.get_term("gait")
    robot = env.scene["robot"]
    om = env.observation_manager
    gyro = om.get_term_cfg("actor", "base_ang_vel")
    tw.cfg.resampling_time_range = (1e9, 1e9)  # the script alone sets the command

    def zero_clock(ids):
        g.phase[ids] = 0.0
        g.v_ref[ids] = 0.0
        g.v_signed[ids] = 0.0
        g.direction[ids] = 1.0

    g._resample_command = zero_clock
    cmd = conf["observation"]["command"]
    n = TRACE_ROBOTS
    rec = {k: [] for k in ("joint_pos", "joint_vel", "root_quat_w", "root_ang_vel_b",
                           "command", "obs", "action", "done")}
    keys_log, held_log = [], []
    def hold(v: float, w: float) -> None:
        tw.is_standing_env[:] = False
        tw.is_forward_env[:] = False
        tw.is_turn_in_place_env[:] = False
        tw.vel_command_b[:] = torch.tensor([v, 0.0, w], device=env.device)

    tw._resample_command = lambda ids: hold(0.0, 0.0)  # the deploy side starts at 0
    obs, _ = env.reset()
    act = None  # set at step 0, used from step 1
    for t, (keys, held, v, w) in enumerate(trace_commands(cmd["max_speed"], cmd["max_turn"],
                                                              cmd.get("max_back_speed", 0.0))):
        if t > 0:  # step t's command, then the step that observation t comes from
            hold(v, w)
            obs, _, term, trunc, _ = env.step(act)
            rec["done"].append((term | trunc)[:n].cpu().numpy())
        else:
            rec["done"].append(np.zeros(n, dtype=bool))
        x = obs["actor"]
        with torch.no_grad():
            act = policy({"actor": x})
        d = robot.data
        rec["joint_pos"].append(d.joint_pos_biased[:n].cpu().numpy())
        rec["joint_vel"].append(d.joint_vel[:n].cpu().numpy())
        rec["root_quat_w"].append(d.root_link_quat_w[:n].cpu().numpy())
        rec["root_ang_vel_b"].append(gyro.func(env, **gyro.params)[:n].cpu().numpy())
        rec["command"].append(tw.command[:n].cpu().numpy())
        rec["obs"].append(x[:n].cpu().numpy())
        rec["action"].append(act[:n].cpu().numpy())
        keys_log.append(" ".join(keys))
        held_log.append(" ".join(held))
    np.savez_compressed(path, **{k: np.stack(v, 1) for k, v in rec.items()},
                        keys=np.array(keys_log), held=np.array(held_log),
                        term_names=np.array(om.active_terms["actor"]),
                        term_dims=np.array([d[0] for d in om.group_obs_term_dim["actor"]]))


def export(reference: Path, checkpoint: Path, out: Path, device: str | None = None) -> dict:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from gait_studio.reference import Reference
    from gait_studio.rl.task import register

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    task = register(reference)
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = CHECK_ROBOTS
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    agent = load_rl_cfg(task)
    venv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(venv, asdict(agent), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    ref = Reference(str(reference), device="cpu")

    out.mkdir(parents=True, exist_ok=True)
    conf = deploy_config(env, ref, reference, checkpoint.resolve())
    obs_dim = int(env.observation_manager.group_obs_dim["actor"][0])
    export_onnx(runner, obs_dim, out / "policy.onnx")
    (out / "policy.yaml").write_text(to_yaml(conf))
    # the reference beside it (policy.yaml's source.reference): gait-robot-sim's reference
    # ghost finds it in the deploy folder itself
    if Path(reference).resolve() != (out / Path(reference).name).resolve():
        shutil.copy2(reference, out / Path(reference).name)
    save_robot_model(env, out / "robot.mjb")
    diff = check_onnx(env, venv, policy, out / "policy.onnx")
    record_trace(env, policy, conf, out / "trace.npz")
    env.close()
    return {"obs_dim": obs_dim, "max_diff": diff, "out": out}


def main() -> None:
    ap = argparse.ArgumentParser(prog="gait-export", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="default: deploy/<export name>")
    ap.add_argument("--forward-only", action="store_true",
                    help="no backwards commands: a policy trained before step 19")
    a = ap.parse_args()
    if a.forward_only:
        os.environ["GAIT_BACKWARDS"] = "0"
    os.environ.setdefault("GAIT_ROA_STAGE", "student")
    r = export(a.reference, a.checkpoint, a.out or Path("deploy", a.reference.stem))
    ok = r["max_diff"] <= CHECK_TOL
    print(f"wrote {r['out']}/policy.onnx (input policy[{r['obs_dim']}], output action) and "
          f"policy.yaml\nONNX vs PyTorch: max |action diff| {r['max_diff']:.2e} "
          f"({'ok' if ok else 'TOO LARGE'}, tolerance {CHECK_TOL:g})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
