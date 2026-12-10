# G1 Gait Studio

Design the *style* of a walk for the Unitree G1 in your browser. Train a policy that walks
in that style at any speed, from standing still up to the speed you designed. Then try it in
a simulator and run it on the real robot.

<p align="center">
  <img src="docs/media/studio.gif" width="49%" alt="Designing a walk in Gait Studio">
  <img src="docs/media/speeds.gif" width="49%" alt="One designed walk generated at five speeds">
</p>
<p align="center">
  <img src="docs/media/train_sim.gif" width="45%" alt="The trained policy in the training simulator">
  <img src="docs/media/deploy_sim.gif" width="36%" alt="The exported policy in the robot simulator">
</p>
<p align="center"><sub>
Top: designing the penguin waddle in Gait Studio; the same walk at 0.80, 0.48, 0.30, 0.10
and 0 m/s. Bottom: the trained policy in the training simulator, and the exported policy in
the robot simulator.
</sub></p>

- [How it works](#how-it-works)
- [Install](#install)
- [Quick start](#quick-start)
- [1. Design a walk](#1-design-a-walk)
- [2. Train a policy](#2-train-a-policy)
- [3. Export it for the robot](#3-export-it-for-the-robot)
- [4. Try it in the simulator](#4-try-it-in-the-simulator)
- [5. Run it on the real G1](#5-run-it-on-the-real-g1)
- [Controls](#controls)
- [The viewers](#the-viewers)
- [Limits and troubleshooting](#limits-and-troubleshooting)
- [For developers](#for-developers)

---

## Overview

Design **one step**: four key poses (Contact, Down,
Passing, Up), shaped with sliders such as height, lean, knee lift and arm swing, or by moving individual joints on the robot. The other
step is its mirror image.

From that one step, the tool generates the walk at every slower speed, down to standing
still, and saves it as a **reference file**. A reinforcement-learning policy then learns to
follow speed and turn commands while moving like the reference. Reliability is rewarded
above style: the policy is trained not to slip, drift or fidget. The finished policy is
exported as an ONNX file, and one program runs it both in a simulator and on the real G1.

```
 Design            Train              Export            Run
 gait-studio  ──►  gait-roa      ──►  gait-export  ──►  gait-robot-sim + gait-robot   (simulator)
 exports/          logs/rsl_rl/       deploy/           gait-robot --robot g1         (real G1)
 <walk>.npz        .../model_N.pt     <walk>/
```

---

## Install

You need:
- Linux.
- [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU for training. Designing a walk and running the simulator don't need one.

```bash
git clone <this repo> && cd <repo>
uv sync                     # Python 3.12 and every dependency, including the simulator
```

Run every command below from the repo root, unless a section says otherwise.

Training logs to [Weights & Biases](https://wandb.ai) by default. Run `uv run wandb login`
once, or add `--agent.logger tensorboard` to train offline.

---

## Quick start

```bash
# 1. design: open http://localhost:8080, then File → Export for training → exports/my_walk.npz
uv run gait-studio --gait gaits/penguin_waddle.yaml

# 2. train (about 4 h on one RTX 4090)
uv run gait-roa --reference exports/my_walk.npz

# 3. export for the robot, then check the export
uv run gait-export --reference exports/my_walk.npz \
    --checkpoint logs/rsl_rl/gait_style_my_walk/<date>_roa_finetune/model_3999.pt
uv run gait-deploy-check deploy/my_walk

# 4. try it in the simulator: two terminals
uv run gait-robot-sim deploy/my_walk                 # terminal 1: simulator, viewer at http://localhost:8090
uv run gait-robot deploy/my_walk --robot sim         # terminal 2: the controller; type keys here
```

In terminal 2:
1. Press `i`.
2. In the simulator viewer, lower **Elastic Band → Length** until the feet touch the floor.
3. Press `m`.
4. Untick **Elastic Band → Enabled**.
5. Press `e` a few times to set a speed, then hold `w` to walk.
6. Press `o` to stop.

---

## 1. Design a walk

![Gait Studio](docs/media/studio.png)

```
uv run gait-studio [--gait gaits/default.yaml] [--port 8080] [--ui-scale 1.2]
```

Open http://localhost:8080. You edit the **left step**. The right step is its mirror and
follows automatically.

1. **Start from** one of the walks in `gaits/`. There's default, march, sneak, bouncy,
   swagger, penguin_waddle, catwalk_strut, nutcracker, race_walk, sumo_stomp, zombie_shamble
   and more.
2. Shape it with the **Style** sliders. Each slider changes every pose at once:

   | Slider | Range | What it does |
   |---|---|---|
   | Height | 45–85 cm | pelvis height (crouch); the feet stay put |
   | Lean | −20–35° | torso lean |
   | Knee lift | −20–110° | how high the swinging thigh lifts |
   | Heel kick | −30–140° | how far the swinging knee folds back |
   | Arm swing | 0–170° | arm swing fore and aft |
   | Elbows | −10–125° | elbow bend |
   | Bounce | 0–15 cm | up and down over a step |
   | Sway | 0–15 cm | side to side over a step |
   | Step length | 5–70 cm | how far each step goes |
   | Step time | 0.25–1 s | how long each step takes |

   The walk's top speed is step length ÷ step time.
3. **Optional:** fine-tune single poses. Click a body part and turn its joint rings.
4. Check the result. **Watch at** plays the walk at any slower speed, down to standing still.
   **Walk backwards** plays it in reverse. Problems such as joint limits or jerky joints show
   up in red on the phase bar, with the joint named.
5. **File → Save as…** keeps the design as a `.yaml`. **⬇ Export for training…** writes the
   reference file, `exports/<walk>.npz`.

Two options are on by default. **Auto step time** slows the step down when a joint would
move too fast. **Lock planted feet** keeps the standing foot fixed on the floor.

**Open…** also accepts an exported `.npz`, so you can edit the walk inside it again.

**How slower speeds are made:** slower walking takes shorter *and* slower steps, as
people's does, with the feet kept planted and the style kept. Below 0.3 m/s the walk fades
into the standing pose. Turning in place and walking backwards are generated from the same
step. A separate document will explain this in detail.

---

## 2. Train a policy

![The trained policy in the training simulator](docs/media/train_sim.gif)

```
uv run gait-roa --reference exports/<walk>.npz
```

This trains the policy in three stages, one after the other. Each stage writes its own run
folder in `logs/rsl_rl/gait_style_<walk>/`.

| Stage | Run folder | Iterations | What happens |
|---|---|---|---|
| teacher | `<date>_roa_teacher` | 6000 | learns the walk with perfect information from the simulator, under random physics, pushes and delays |
| distill | `<date>_roa_distill` | 1000 | a *student* that sees only what the real robot can sense learns to copy the teacher |
| fine-tune | `<date>_roa_finetune` | 4000 | the student keeps training on its own |

The result is the last checkpoint of the fine-tune run, `model_3999.pt`. That's the one
to export.

**Useful options:**
- `--teacher-iters N`, `--distill-iters N`, `--finetune-iters N` change the stage lengths.
- `--teacher PATH` or `--student PATH` reuse a finished stage and skip it.
- Any other option is passed to mjlab's trainer, for example `--env.scene.num-envs 4096`
  or `--gpu-ids 1`.

**What it learns.** The commands cover:
- forward speed from standing still up to the walk's top speed;
- backwards up to half of that, and at most 0.5 m/s;
- turning up to 0.5 rad/s, also in place.

**Check a policy** before exporting it:

```
GAIT_ROA_STAGE=student uv run gait-eval --reference exports/<walk>.npz --checkpoint <model.pt>
```

For each speed band it prints the speed and turn the policy reached, falls, how far it was
from the style, foot slip and drift while standing. The table is also saved as JSON next to
the checkpoint.

`GAIT_ROA_STAGE=student` tells the tool that the checkpoint is a student. To watch a policy
in the training simulator, use `gait-play`:

```
GAIT_ROA_STAGE=student uv run gait-play --reference exports/<walk>.npz --viewer viser --checkpoint-file <model.pt>
```

---

## 3. Export it for the robot

```
uv run gait-export --reference exports/<walk>.npz --checkpoint <model.pt>   # → deploy/<walk>/
uv run gait-deploy-check deploy/<walk>
```

`gait-export` writes a folder that holds everything the robot side needs:

| File | Contents |
|---|---|
| `policy.onnx` | the policy network |
| `policy.yaml` | joint order, gains, default pose, limits, speed range, and the source checkpoint |
| `robot.mjb` | the robot model for the simulator |
| `trace.npz` | a short recorded drive from training, for the check |
| `<walk>.npz` | the reference, for the simulator's reference ghost |

`gait-deploy-check` replays the recorded drive through the robot-side program. It checks
that every input and output matches training. **Run it after every export.** It exits with
an error if anything differs.

Every folder in `deploy/` is a policy. The viewers can switch between them while the program
runs.

---

## 4. Try it in the simulator

### Scripted test, no keyboard needed

```
uv run gait-robot-sim2sim deploy/<walk> [--viewer 8095]
```

This hangs the robot on a simulated gantry, starts the policy and releases it. Then it drives
a fixed route:
- stand;
- walk at 0.3, 0.6 and 0.85 m/s;
- turn while walking;
- stop;
- turn in place;
- walk backwards.

For each part it prints the speed and turn reached, sideways drift, foot slip, steps per
second and falls. `gait-sim2sim` runs the same route in the training simulator too, for
comparison.

### Drive it yourself

![The robot simulator](docs/media/deploy_sim_gantry.png)

```
uv run gait-robot-sim deploy/<walk>                # terminal 1: the simulator, viewer at http://localhost:8090
uv run gait-robot deploy/<walk> --robot sim        # terminal 2: the controller; type keys here
```

The simulator works like the real robot: the robot starts hanging from a gantry, and the
controller is a separate program. Follow the [session order](#session-order) and the
[controls](#controls).

The simulator's viewer has these folders:

| Folder | Use |
|---|---|
| **Elastic Band** | the gantry: **Length** lowers the robot, untick **Enabled** to release it |
| **Reset** | hangs the robot on the gantry again |
| **Policy** | the speed bar; **Show reference gait** draws the designed walk as a ghost over the robot; **Deploy → Switch** changes to another policy in `deploy/` |

The controller opens a second viewer on http://localhost:8091. See
[The viewers](#the-viewers).

---

## 5. Run it on the real G1

> **Not yet tested on a real robot.** Start on the gantry, and keep a hand on the stop key
> (`o`, or R2 on the remote).

**Before you start:**
- The robot is powered on and hanging on the gantry.
- The robot reports **mode_machine 5**. The program refuses to start otherwise.
- The stock rubber hands are fitted.

The controller runs on the G1's onboard computer (the Jetson). That computer uses its own
Python 3.10 environment in `robot/`, because the G1's SDK only supports Python 3.10.

**Once, set up the Jetson:**

```bash
# on your PC: copy the export over (deploy/ isn't in git)
rsync -a deploy/<walk> <user>@<jetson>:<repo>/deploy/

# on the Jetson
cd <repo>/robot
uv sync --extra g1
uv run --extra g1 python -c "from gait_robot.g1 import load_dds_libs; load_dds_libs(); import unitree_interface; print('OK')"
```

The robot's SDK comes from [robot/third_party/](robot/third_party/) and installs with
`uv sync --extra g1`. Don't `pip install unitree-interface`: the package of that name on
PyPI is a different one.

**Run, on the Jetson:**

```bash
cd <repo>/robot
uv run --extra g1 gait-robot ../deploy/<walk> --robot g1
uv run --extra g1 gait-robot ../deploy/<walk> --robot g1 --remote --record run.npz   # drive with the Unitree remote, record every step
```

At startup the program takes over from Unitree's own controller. The motors start limp
(**damp**). To run from a PC wired to the robot instead, add `--interface <name>`: the
network interface on 192.168.123.x (`ip -4 -br addr`).

---

## Controls

The keys are the same in the simulator and on the real robot. Type them in the terminal
running `gait-robot`.

| Key | Remote (`--remote`) | Does |
|---|---|---|
| `i` | A | **init**: move to the standing pose over 2 s and hold it |
| `m` | R1 | **policy**: hand over to the policy over 2 s, standing still |
| `o` | R2 | **damp**: motors go limp. **This is the stop.** R2 overrides every other button. |
| `w` (hold) | left stick forward | walk forward at the set speed |
| `s` (hold) | left stick back | walk backwards at the set speed |
| `e` / ↑, `q` / ↓ | | set speed up / down by 0.05 m/s |
| `a` / ←, `d` / → (hold) | right stick sideways | turn left / right |
| space | B | set speed to 0 |
| Ctrl-C | | quit (motors go limp) |

### Session order

1. `i` while the robot hangs.
2. Lower the robot until its feet carry its weight.
3. Check the policy viewer: the drawn robot matches the real one, the gravity arrow points
   straight down, and the checks are green.
4. `m`, and wait for "Ramp done".
5. Release the gantry.
6. `e` to set a speed, then hold `w` to walk.

### Stopping

- `o` makes the robot go limp, so it sags. Once it's off the gantry, this is the stop.
- `i` holds the standing pose. That's fine on the gantry, but on the floor the robot can't
  balance in it and falls.
- **Automatic stop:** the program goes limp on its own when any of these happens:
  - a joint moves faster than 12 rad/s, which is flailing (normal walking peaks around
    8 rad/s);
  - the control loop stalls for more than 0.1 s;
  - the robot's state stops arriving.
- **`m` is refused** while the robot is tilted more than 30°.

### Keys from the browser

In a terminal, a held key stops repeating when you press another one. Letting go of `a`
while still holding `w` stops the robot, and you have to press `w` again. To avoid this,
drive from a browser instead:
1. Tick *Keyboard teleop in the browser* in either viewer.
2. Click the 3D view, then use the same keys.

If the browser tab loses focus or the connection drops, all keys are released and the robot
stops.

---

## The viewers

**The simulator viewer** (http://localhost:8090) shows the simulated robot. See
[Drive it yourself](#drive-it-yourself).

**The policy viewer** (http://localhost:8091) comes from `gait-robot`, in the simulator and
on the real robot. It shows what the policy *sees*, so you can tell whether it's being fed
the right data:

| Shows | What to look for |
|---|---|
| **Robot** | Drawn only from the joint sensors and the IMU. It should look like the real robot. |
| **Orange arrow** | Gravity as the policy sees it. It should point **straight down**. |
| **Blue ghost** ("Show the policy's target") | The pose the policy asks for. Before `m`, the policy already runs, but nothing is sent: you see what it would do. |
| **Checks** (green / orange / red) | tilt, gyro, joint limits, action size, late or missing data |
| **Buttons** | Init, Policy, Damp, speed and turn, the same as the keys |
| **Policy** (folder) | switch to another policy in `deploy/` |
| **Timing**, **Joints** (folders) | control-loop timing; each joint's action and speed |

On the real robot, `gait-robot` prints one `viewer: http://<ip>:8091` line for each of the
Jetson's network addresses. Open the one on your network, or tunnel it:
`ssh -L 8091:localhost:8091 -L 8092:localhost:8092 <user>@<jetson-ip>`. The browser keys use
port 8092.

`--no-viewer` turns the policy viewer off.

---

## Limits and troubleshooting

**Limits:**
- **Movement:** forward, backwards and turning only. No sideways walking.
- **Speed:** forward speed tops out at the designed speed.
- **Physics:** the designed walk isn't checked for balance or motor torque. The policy
  learns what's physically possible, so an extreme style may come out toned down.
- **Crouch:** below about 60 cm pelvis height, the ankles reach their limit. The studio
  warns you.
- **Slip:** the simulator slips less than training does, so it can't predict slip on a
  real floor.
- **Re-export after code changes:** an exported `.npz` is a snapshot. After the
  walk-generation code changes, export the walk again before training.

**Running a second simulator.** The simulator and controller talk over ports 5690–5694.
To run a second pair next to the first:
1. Put the same `GAIT_LINK_PORT=<base>` (for example 5790) in front of both commands.
2. Give the simulator another `--port` and `--keys-port`.
3. Give `gait-robot` another `--viewer-port`.

---

## For developers

### Code map

| Path | Role |
|---|---|
| `gait_studio/app.py`, `editor.py`, `dialogs.py` | the browser app (viser), editing and undo, file dialogs |
| `gait_studio/engine.py` | one step → the walk at any speed |
| `gait_studio/gait.py` | the `gait.yaml` format |
| `gait_studio/export.py`, `reference.py` | writes the reference `.npz`; reads it in training (torch) |
| `gait_studio/rl/task.py` | the training environment (built on mjlab's G1 velocity task): commands, rewards |
| `gait_studio/rl/style_rewards.py`, `trust_rewards.py` | style and reliability rewards |
| `gait_studio/rl/sim2real.py`, `roa.py` | randomised physics and delays; the three training stages |
| `gait_studio/rl/cli.py`, `evaluate.py`, `export.py`, `sim2sim.py` | gait-train, gait-roa, gait-play, gait-eval, gait-export, gait-sim2sim |
| `robot/gait_robot/runtime.py` | the 50 Hz control loop, policy inputs, modes and safety stops |
| `robot/gait_robot/robot.py`, `viewer.py`, `switch.py` | gait-robot, its viewer, policy switching |
| `robot/gait_robot/g1.py` | the real G1 connection |
| `robot/gait_robot/sim.py`, `link.py` | gait-robot-sim and its link to the controller |
| `robot/gait_robot/check.py`, `sim2sim.py` | gait-deploy-check, gait-robot-sim2sim |
| `gaits/` | saved walks |
| `exports/`, `deploy/`, `logs/` | references, robot exports and training runs (all git-ignored) |

`gait-train --reference <npz> [mjlab options]` trains a single stage. It's mainly for
experiments, because its policy uses simulator-only information and can't run on the robot.

```
uv run pytest                    # repo root
cd robot && uv run pytest        # robot side (a fake SDK, no robot needed)
```

### The reference file (`exports/<walk>.npz`)

It holds a full-body pose for every speed (0.01 m/s apart, up to the top speed) at 200
points of the gait cycle:
- joint angles and velocities;
- pelvis position, orientation and velocity;
- 13 key bodies relative to the pelvis.

It also holds:
- the contact timing for each speed;
- a stepping-in-place cycle for turning;
- the source `gait_yaml` with its SHA-256.

Values are in the walking frame: x forward, y left, z up, with the floor at z = 0.

```python
from gait_studio.reference import Reference

ref = Reference("exports/my_walk.npz", device="cuda")   # arguments: scalars or (N,) tensors
phase = (phase + ref.cadence(v) * dt) % 1.0
target = ref.lookup(v, phase)          # dict of (N, ...) tensors: joint_pos, body_pos, pelvis_quat, ...
feet = ref.contact(v, phase)           # (N, 2) bool, left / right foot down
```

### The gait file (`gaits/<walk>.yaml`)

```yaml
schema_version: 2
robot: unitree_g1_mjlab
symmetric: true                # keyframes cover the left step; the right is mirrored
motion:
  speed: 0.702                 # m/s, measured from the poses
  cadence: 0.95                # gait cycles per second
  timing: {liftoff: 0.6, foot_flat: 0.06, heel_off: 0.42, heel_strike_angle: 0.15, toe_off_angle: 0.3}
  keyframes:                   # phases in [0, 0.5)
  - phase: 0.0
    label: contact             # contact / down / passing / up, or an in-between
    pelvis: {dx: 0.0, y: 0.0, z: 0.75, roll: 0.0, pitch: 0.02, yaw: 0.0}
    joints: {left_hip_pitch_joint: -0.34, ...}   # all 29, rad
```

### The robot side

`robot/` is its own package (`gait_robot`). It runs on Python 3.10, because the G1's SDK
needs it. The main environment installs it too, without the SDK, so the simulator commands
run from the repo root.

Every 20 ms, `runtime.run` does four things:
1. Reads the robot's state: joint positions and velocities, IMU orientation and gyro.
2. Builds the policy's input: the last 17 readings of the sensors and of the policy's own
   actions, plus the command and the gait phase. That's 1586 numbers, in `policy.yaml`
   order.
3. Runs the ONNX policy.
4. Sends joint targets with the gains in `policy.yaml`. The motor drivers run the PD loop.

The real robot and the simulator plug in as backends with the same `read` / `send`
interface. The real robot's is [g1.py](robot/gait_robot/g1.py). The simulator's is
[link.py](robot/gait_robot/link.py), which talks to [sim.py](robot/gait_robot/sim.py) over
ZMQ.
