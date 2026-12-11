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

- [Overview](#overview)
- [Install](#install)
- [Quick start](#quick-start)
- [1. Design a walk](#1-design-a-walk)
- [2. Train a policy](#2-train-a-policy)
- [3. Export it for the robot](#3-export-it-for-the-robot)
- [4. Try it in the simulator](#4-try-it-in-the-simulator)
- [5. Run it on the real G1](#5-run-it-on-the-real-g1)
- [Controls](#controls)
- [The viewers](#the-viewers)
- [Go to distance](#go-to-distance)
- [Limits and troubleshooting](#limits-and-troubleshooting)
- [For developers](#for-developers)

---

## Overview

Design **one step**: four key poses (Contact, Down, Passing, Up), shaped with sliders such
as height, lean, knee lift and arm swing, or joint by joint. The other step is its mirror.

From that step the tool generates the walk at every slower speed, down to standing still,
and saves it as a **reference file**. A reinforcement-learning policy learns to follow speed
and turn commands while moving like the reference; not slipping, drifting or fidgeting is
rewarded above style. The policy is exported as ONNX, and one program runs it both in a
simulator and on the real G1.

```
 Design            Train              Export            Run
 gait-studio  ──►  gait-roa      ──►  gait-export  ──►  gait-robot-sim + gait-robot   (simulator)
 exports/          logs/rsl_rl/       deploy/           gait-robot --robot g1         (real G1)
 <walk>.npz        .../model_N.pt     <walk>/
```

---

## Install

Linux, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for training (designing and
simulating don't need one).

```bash
git clone <this repo> && cd <repo>
uv sync                     # Python 3.12 and every dependency, including the simulator
```

Run commands from the repo root unless a section says otherwise. Training logs to
[Weights & Biases](https://wandb.ai): run `uv run wandb login` once, or add
`--agent.logger tensorboard` to train offline.

---

## Quick start

```bash
# 1. design: open http://localhost:8080, then File → Export for training → exports/my_walk.npz
uv run gait-studio --gait gaits/penguin_waddle.yaml

# 2. train (about 4 h on one RTX 4090, see Train a policy)
uv run gait-roa --reference exports/my_walk.npz

# 3. export for the robot, then check the export
uv run gait-export --reference exports/my_walk.npz \
    --checkpoint logs/rsl_rl/gait_style_my_walk/<date>_roa_finetune/model_3999.pt
uv run gait-deploy-check deploy/my_walk

# 4. try it in the simulator: two terminals
uv run gait-robot-sim deploy/my_walk                 # terminal 1: simulator, viewer at http://localhost:8090
uv run gait-robot deploy/my_walk --robot sim         # terminal 2: the controller; type keys here
```

In terminal 2: press `i`; in the simulator viewer lower **Elastic Band → Length** until the
feet touch the floor; press `m`; untick **Elastic Band → Enabled**; press `e` a few times to
set a speed and hold `w` to walk; `o` stops.

---

## 1. Design a walk

![Gait Studio](docs/media/studio.png)

```
uv run gait-studio [--gait gaits/default.yaml] [--port 8080] [--ui-scale 1.2]
```

Open http://localhost:8080. You edit the **left step**; the right step mirrors it.

1. **Start from** a walk in `gaits/`: default, march, sneak, bouncy, swagger,
   penguin_waddle, catwalk_strut, nutcracker, race_walk, sumo_stomp, zombie_shamble and more.
2. Shape it with the **Style** sliders, each of which changes every pose at once:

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

   Top speed = step length ÷ step time.
3. **Optional:** click a body part and turn its joint rings to fine-tune single poses.
4. **Check it.** **Watch at** plays any slower speed, down to standing; **Walk backwards**
   plays it in reverse. Joint limits and jerky joints show in red on the phase bar.
5. **File → Save as…** keeps the `.yaml`; **⬇ Export for training…** writes
   `exports/<walk>.npz`. **Open…** also reads an exported `.npz` back.

**Auto step time** (slows the step when a joint would move too fast) and **Lock planted
feet** are on by default.

Slower speeds take shorter *and* slower steps, as people do, with the feet planted and the
style kept; below 0.3 m/s the walk fades into standing. Turning in place and walking
backwards come from the same step.

---

## 2. Train a policy

![The trained policy in the training simulator](docs/media/train_sim.gif)

```
uv run gait-roa --reference exports/<walk>.npz
```

Three runs, one after the other, each in its own folder under `logs/rsl_rl/gait_style_<walk>/`:

| Run | Folder | Iterations | What happens |
|---|---|---|---|
| teacher | `<date>_roa_teacher` | 6000 | learns the walk with perfect simulator information, under random physics, pushes and delays |
| distill | `<date>_roa_distill` | 1000 | a *student* that sees only what the real robot senses learns to copy the teacher |
| fine-tune | `<date>_roa_finetune` | 4000 | the student keeps training on its own |

Export the fine-tune run's last checkpoint, `model_3999.pt`.

**Training time** with the defaults (8192 robots, one RTX 4090, measured on five gaits):

| Run | Time |
|---|---|
| teacher | ~2 h (up to 2 h 25 min) |
| distill | ~16 min |
| fine-tune | ~1 h 45 min |
| **total** | **~4 h** |

Fewer robots (`--env.scene.num-envs`) or a smaller GPU take longer.

- `--teacher-iters N`, `--distill-iters N`, `--finetune-iters N` change the run lengths.
- `--teacher PATH` / `--student PATH` reuse a finished run and skip it.
- Other options go to mjlab's trainer, e.g. `--env.scene.num-envs 4096`, `--gpu-ids 1`.

Commands cover forward speed from 0 to the walk's top speed, backwards up to half of that
(at most 0.5 m/s), and turning up to 0.5 rad/s, also in place.

**Check a policy** before exporting (`GAIT_ROA_STAGE=student` marks a student checkpoint):

```
GAIT_ROA_STAGE=student uv run gait-eval --reference exports/<walk>.npz --checkpoint <model.pt>
GAIT_ROA_STAGE=student uv run gait-play --reference exports/<walk>.npz --viewer viser --checkpoint-file <model.pt>
```

`gait-eval` prints, per speed band, the speed and turn reached, falls, distance from the
style, foot slip and drift (also saved as JSON next to the checkpoint). `gait-play` shows it
in the training simulator.

---

## 3. Export it for the robot

```
uv run gait-export --reference exports/<walk>.npz --checkpoint <model.pt>   # → deploy/<walk>/
uv run gait-deploy-check deploy/<walk>
```

| File | Contents |
|---|---|
| `policy.onnx` | the policy network |
| `policy.yaml` | joint order, gains, default pose, limits, speed range, source checkpoint |
| `robot.mjb` | the robot model, for the simulator and leg odometry |
| `trace.npz` | a short recorded drive from training, for the check |
| `<walk>.npz` | the reference, for the simulator's reference ghost |

`gait-deploy-check` replays the recorded drive through the robot-side program and fails if
any input or output differs from training. **Run it after every export.**

Every folder in `deploy/` is a policy; the viewers can switch between them while running.

---

## 4. Try it in the simulator

![The robot simulator](docs/media/deploy_sim_gantry.png)

```
uv run gait-robot-sim deploy/<walk>                # terminal 1: the simulator, viewer at http://localhost:8090
uv run gait-robot deploy/<walk> --robot sim        # terminal 2: the controller; type keys here
```

The simulator behaves like the real robot: the robot starts on a gantry and the controller
is a separate program. Follow the [session order](#session-order).

| Simulator viewer folder | Use |
|---|---|
| **Elastic Band** | the gantry: **Length** lowers the robot, untick **Enabled** to release it |
| **Reset** | hangs the robot on the gantry again |
| **Policy** | the speed bar; **Show reference gait** draws the designed walk as a ghost; **Switch** changes policy |
| **Go to distance** | as in the policy viewer, plus the distance really walked ([Go to distance](#go-to-distance)) |

---

## 5. Run it on the real G1

> **Not yet tested on a real robot.** Start on the gantry, and keep a hand on the stop key
> (`o`, or R2 on the remote).

Before you start: the robot is on and hanging on the gantry, reports **mode_machine 5**
(the program refuses otherwise), and has the stock rubber hands.

The controller runs on the G1's Jetson, in its own Python 3.10 environment in `robot/` (the
G1's SDK only supports 3.10).

**Once, set up the Jetson:**

```bash
# on your PC: copy the export over (deploy/ isn't in git)
rsync -a deploy/<walk> <user>@<jetson>:<repo>/deploy/

# on the Jetson
cd <repo>/robot
uv sync --extra g1
uv run --extra g1 python -c "from gait_robot.g1 import load_dds_libs; load_dds_libs(); import unitree_interface; print('OK')"
```

The SDK installs from [robot/third_party/](robot/third_party/). Don't
`pip install unitree-interface`: the PyPI package of that name is a different one.

**Run, on the Jetson:**

```bash
cd <repo>/robot
uv run --extra g1 gait-robot ../deploy/<walk> --robot g1
uv run --extra g1 gait-robot ../deploy/<walk> --robot g1 --remote --record run.npz   # Unitree remote, record every step
```

The program takes over from Unitree's controller at startup; the motors start limp
(**damp**). From a PC wired to the robot, add `--interface <name>` (the interface on
192.168.123.x, see `ip -4 -br addr`).

---

## Controls

The same keys in the simulator and on the robot, typed in the `gait-robot` terminal.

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
3. In the policy viewer: the drawn robot matches the real one, the gravity arrow points
   straight down, the checks are green.
4. `m`, and wait for "Ramp done".
5. Release the gantry.
6. `e` to set a speed, then hold `w`.

### Stopping

- `o` makes the robot go limp. Off the gantry, this is the stop.
- `i` holds the standing pose: fine on the gantry, but on the floor the robot can't balance
  in it and falls.
- The program goes limp on its own when a joint moves faster than 12 rad/s (flailing; normal
  walking peaks near 8), the control loop stalls for more than 0.1 s, or the robot's state
  stops arriving. `m` is refused while the robot is tilted more than 30°.

### Keys from the browser

A terminal stops repeating a held key when you press another, so letting go of `a` while
holding `w` stops the robot. To avoid this, tick *Keyboard teleop in the browser* in either
viewer, click the 3D view, and use the same keys. If the tab loses focus or the connection
drops, all keys are released and the robot stops.

---

## The viewers

**The simulator viewer** (http://localhost:8090): see [the simulator](#4-try-it-in-the-simulator).

**The policy viewer** (http://localhost:8091) comes from `gait-robot`, in the simulator and
on the robot. It shows what the policy *sees*, so you can tell whether it is fed the right
data:

| Shows | What to look for |
|---|---|
| **Robot** | Drawn only from the joint sensors and the IMU. It should look like the real robot. |
| **Orange arrow** | Gravity as the policy sees it. It should point **straight down**. |
| **Blue ghost** ("Show the policy's target") | The pose the policy asks for. Before `m` the policy already runs without sending anything, so you see what it would do. |
| **Checks** (green / orange / red) | tilt, gyro, joint limits, action size, late or missing data |
| **Buttons** | Init, Policy, Damp, speed and turn, as the keys |
| **Policy** (folder) | switch to another policy in `deploy/` |
| **Go to distance** (folder) | walk a set distance, see below |
| **Timing**, **Joints** (folders) | control-loop timing; each joint's action and speed |

On the robot, `gait-robot` prints a `viewer: http://<ip>:8091` line per network address.
Open the one on your network, or tunnel:
`ssh -L 8091:localhost:8091 -L 8092:localhost:8092 <user>@<jetson-ip>` (8092 carries the
browser keys). `--no-viewer` turns the viewer off.

---

## Go to distance

The **Go to distance** folder (both viewers) walks a set distance straight ahead, closed
loop: enter a distance in metres (negative walks backwards) and a top speed, press
**Execute**. It steers back onto the line it started on and brakes as it nears the goal
(in simulation it stops within ~5 cm at 0.3 m/s, ~10 cm at 0.7 m/s). Any key, button or stick takes over; **Stop**, a mode
change or a policy switch cancels it. The policy must be running (`m`).

The **Odometry** dropdown picks what it measures distance with, at any time:

- **leg odometry** (default): kinematics of the planted foot plus the IMU's heading. No
  extra hardware; drifts a few centimetres per metre, more if the feet slip.
- **a DDS topic**, for a robot stack that already estimates its pose (e.g. lidar SLAM).
  `gait-robot` subscribes to `--odom-topic` (default `/g1/odom`, `none` to disable) on
  `--odom-domain-id` (default `ROS_DOMAIN_ID`, else 0), optionally on `--odom-interface`.
  The topic is read straight off DDS, with no ROS install, and must be a ROS 2
  **`nav_msgs/msg/Odometry`**: only `pose.pose.position` x / y and the yaw of
  `pose.pose.orientation` are used, in a fixed frame such as `odom` or `map`. If no message
  arrives for 0.5 s, a running go-to stops. This needs `cyclonedds`: on the Jetson it comes
  with `--extra g1`; in the root environment add `uv run --with cyclonedds ...`.

To check a topic, `uv run --extra g1 python -m gait_robot.ros_odom --topic /g1/odom` (in
`robot/`) prints its rate and pose. To try the topic path in the simulator, start both
programs with `uv run --with cyclonedds` and add `--publish-odom /g1/odom` to
`gait-robot-sim`: it publishes the simulated robot's true pose there.

---

## Limits and troubleshooting

- **Movement:** forward, backwards and turning only; no sideways walking. Forward speed tops
  out at the designed speed.
- **Physics:** the design isn't checked for balance or torque. The policy learns what's
  possible, so an extreme style may come out toned down.
- **Crouch:** below about 60 cm pelvis height the ankles hit their limit; the studio warns.
- **Slip:** the simulator slips less than training does, so it can't predict slip on a real
  floor.
- **Re-export after code changes:** an exported `.npz` is a snapshot; export the walk again
  after the walk-generation code changes.
- **A second simulator:** the simulator and controller talk on ports 5690–5694. For a second
  pair, put the same `GAIT_LINK_PORT=<base>` (e.g. 5790) before both commands, and give the
  simulator another `--port` / `--keys-port` and `gait-robot` another `--viewer-port`.

---

## For developers

### Code map

| Path | Role |
|---|---|
| `gait_studio/app.py`, `editor.py`, `dialogs.py` | the browser app (viser), editing and undo, file dialogs |
| `gait_studio/engine.py` | one step → the walk at any speed |
| `gait_studio/gait.py` | the `gait.yaml` format |
| `gait_studio/export.py`, `reference.py` | writes the reference `.npz`; reads it in training (torch) |
| `gait_studio/rl/task.py` | the training environment (mjlab's G1 velocity task): commands, rewards |
| `gait_studio/rl/style_rewards.py`, `trust_rewards.py` | style and reliability rewards |
| `gait_studio/rl/sim2real.py`, `roa.py` | randomised physics and delays; teacher / distill / fine-tune |
| `gait_studio/rl/cli.py`, `evaluate.py`, `export.py` | gait-train, gait-roa, gait-play, gait-eval, gait-export |
| `robot/gait_robot/runtime.py` | the 50 Hz control loop, policy inputs, modes and safety stops |
| `robot/gait_robot/robot.py`, `viewer.py`, `switch.py` | gait-robot, its viewer, policy switching |
| `robot/gait_robot/odometry.py`, `ros_odom.py` | leg odometry, go to distance, the DDS odometry topic |
| `robot/gait_robot/g1.py` | the real G1 connection |
| `robot/gait_robot/sim.py`, `link.py` | gait-robot-sim and its link to the controller |
| `robot/gait_robot/check.py` | gait-deploy-check |
| `gaits/` | saved walks |
| `exports/`, `deploy/`, `logs/` | references, robot exports and training runs (all git-ignored) |

`gait-train --reference <npz> [mjlab options]` trains a single run whose policy uses
simulator-only information, so it can't run on the robot; it's for experiments.

```
uv run pytest                    # repo root
cd robot && uv run pytest        # robot side (a fake SDK, no robot needed)
```

### The reference file (`exports/<walk>.npz`)

A full-body pose for every speed (0.01 m/s apart, up to the top speed) at 200 points of the
gait cycle: joint angles and velocities; pelvis position, orientation and velocity; 13 key
bodies relative to the pelvis. Also the contact timing per speed, a stepping-in-place cycle
for turning, and the source `gait_yaml` with its SHA-256. Walking frame: x forward, y left,
z up, floor at z = 0.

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

`robot/` is its own package (`gait_robot`) on Python 3.10, for the G1's SDK. The main
environment installs it too, without the SDK, so the simulator commands run from the repo
root.

Every 20 ms, `runtime.run`:
1. reads the robot's state: joint positions and velocities, IMU orientation and gyro;
2. builds the policy input: the last 17 readings of the sensors and of the policy's own
   actions, plus the command and the gait phase (1586 numbers, in `policy.yaml` order);
3. runs the ONNX policy;
4. sends joint targets with the gains in `policy.yaml`; the motor drivers run the PD loop.

The real robot ([g1.py](robot/gait_robot/g1.py)) and the simulator
([link.py](robot/gait_robot/link.py), ZMQ to [sim.py](robot/gait_robot/sim.py)) plug in
as backends with the same `read` / `send` interface.
