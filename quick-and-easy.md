# Quick and easy

The whole pipeline on one page: author a walk, train a policy, export it, check it, run it in
the stand-in simulator, then on the real G1. Most of this page is about deployment. The
README covers authoring and training in depth.

```
gait-studio ──► exports/<walk>.npz ──► gait-roa ──► logs/.../model_N.pt
  (author)        (reference)          (train)        (checkpoint)
                                                          │
                                                     gait-export
                                                          ▼
                       deploy/<walk>/  policy.onnx  policy.yaml  robot.mjb  trace.npz
                                                          │
             gait-deploy-check ─ gait-robot-sim2sim ─ gait-robot (--robot sim │ g1)
```

## 1. Author a walk (Gait Studio)

```
uv run gait-studio [--gait gaits/default.yaml]        # http://localhost:8080
```

Shape the walk, then **Export for training**, which writes `exports/<walk>.npz`. That file
holds a pose for every (speed, phase), plus the cadence and contact rules.
Code: `gait_studio/` (app, editor, engine, export).

## 2. Train (needs the GPU, run from the repo root)

```
uv run gait-roa --reference exports/exaggerated_walk.npz         # teacher → distill → finetune
```

- **Logs:** each stage writes a run to `logs/rsl_rl/gait_style_<walk>/`, with metrics in
  wandb (project `gait-style`).
- **Which stage loads:** `GAIT_ROA_STAGE=student` in front of a command loads the deployable
  policy, which uses only the robot's sensors plus 17 steps of history.
- **Current golden:**
  `logs/rsl_rl/gait_style_exaggerated_walk/2026-11-28_02-40-20_roa_finetune5/model_1999.pt`

| Command | What it's for |
|---|---|
| `GAIT_ROA_STAGE=student uv run gait-teleop --reference exports/exaggerated_walk.npz --checkpoint <pt>` | drive it in the browser, in the training simulator |
| `GAIT_ROA_STAGE=student uv run gait-eval --reference ... --checkpoint <pt>` | speed, turn, style, slip and drift table |

Code: `gait_studio/rl/` (`task.py` env, `style_rewards.py` / `trust_rewards.py`,
`sim2real.py` randomisation, `roa.py` stages, `cli.py` commands).

## 3. Export for the robot

```
uv run gait-export --reference exports/exaggerated_walk.npz --checkpoint <pt>   # → deploy/exaggerated_walk/
```

| File | Contents |
|---|---|
| `policy.onnx` | the student network with the normaliser inside. Input `policy` (1586 floats), output `action` (29). |
| `policy.yaml` | joint order, kp/kd, default pose, action scale, joint and torque limits, 50 Hz, and the observation terms in order |
| `robot.mjb` | the training robot and floor, for the stand-in simulator (needs MuJoCo 3.11.0) |
| `trace.npz` | a 15 s scripted drive recorded in training, with every observation and action, for the parity check |

`deploy/` is git-ignored. Code: [gait_studio/rl/export.py](gait_studio/rl/export.py).

## 4. The robot side: `robot/` (its own Python 3.10 environment)

The G1's SDK (cyclonedds) only builds for Python 3.10, so the deploy code is a separate
package, `gait_robot`. It runs the same on a laptop or on the robot's Orin.

```
cd robot
uv sync --extra sim             # stand-in simulator (MuJoCo 3.11.0)
uv sync --extra sim --extra g1  # plus unitree_sdk2py, for the real robot
uv run pytest                   # 16 tests (a fake SDK, no robot needed)
```

The training environment also installs `gait_robot`, without the SDK. So
`gait-robot-sim` with its browser viewer, and `gait-sim2sim`, run from the repo root.

### 4a. Parity check: run it after every export

```
uv run gait-deploy-check deploy/exaggerated_walk
```

This replays `trace.npz` through the deploy runtime. Every observation term and action
must match training: observations within 1e-4, actions within 1e-3. A reversed history, a
wrong frame or a wrong offset shows up as a large difference, and the check exits non-zero.

### 4b. Scripted sim-to-sim: no keyboard needed

```
uv run gait-sim2sim deploy/exaggerated_walk          # repo root: deploy sim and training sim side by side
uv run gait-robot-sim2sim deploy/exaggerated_walk    # robot/: deploy sim only
```

It starts the robot on the gantry: init, lower the band, policy, release. Then it drives a
fixed timeline: stand, walk 0.3 / 0.6 / 0.85 m/s, turn while walking, stop, turn in place.
For each segment it prints speed, turn, drift, slip, step rate and falls.

### 4c. Manual session in the stand-in simulator: two terminals

```
uv run gait-robot-sim deploy/exaggerated_walk                    # T1, repo root: sim + viewer http://localhost:8090
cd robot && uv run gait-robot ../deploy/exaggerated_walk --robot sim   # T2: the controller, keyboard here
```

The viewer's **Elastic Band** folder is the gantry. **Reset** hangs the robot again.

### 4d. The real G1

**Before you start:**
- The robot is powered on and hanging on the gantry.
- The robot must report **mode_machine 5**. The program refuses to start otherwise.
- Use the stock rubber hands.

It runs on the G1's onboard Jetson, as ~/sim2real's tracking.py does with `--robot-io inline`.
There the robot's network interface is `enP8p1s0`, which is the default.

**Once:** copy the export to the Jetson. `deploy/` is git-ignored, so `git pull` alone
won't bring it.

```bash
rsync -a deploy/exaggerated_walk <user>@<jetson>:~/custom_walk/deploy/
```

**On the Jetson:**

```bash
cd ~/custom_walk/robot
uv run --extra g1 gait-robot ../deploy/exaggerated_walk --robot g1
uv run --extra g1 gait-robot ../deploy/exaggerated_walk --robot g1 --remote --record run.npz   # Unitree remote, record every step
```

From a PC wired to the robot instead, pass its Ethernet interface with `--interface`
(`ip -4 -br addr` lists them; it's the one on 192.168.123.x).

At startup it releases Unitree's own motion controller, then the motors sit in **damp**.

### Controls (both sim and real)

| Keyboard (this terminal) | Remote (`--remote`) | Does |
|---|---|---|
| `i` | A | **init**: move to the default pose over 10 s |
| `m` | R1 | **policy**: ramp from the held command to the policy's over 2 s (speed held at 0), then walk |
| `o` | R2 (beats any other button) | **damp**: no stiffness, the robot sags. This is the stop. |
| `w` / ↑, `s` / ↓ | left stick forward | speed ± 0.05 m/s per press, 0 to 0.853 m/s |
| `a` / ←, `d` / → (held) | right stick sideways | turn ± 0.5 rad/s |
| space | B | speed 0 |
| Ctrl-C | | quit, leaving the motors damping |

**Session order:**
1. `i` while hanging.
2. Lower until the feet carry the weight.
3. `m`, and wait for "Ramp done".
4. Release the band.
5. `w` to walk.

Speed and turn changes print as they happen, and a status line (mode, speed, turn, late
steps, stale steps) prints every 5 s. If the robot's state is older than 50 ms, it drops to
damp by itself. `--record` saves every step: time, mode, measured joints, IMU, command,
action.

## 5. Where deployment is wired

### One control step, 50 Hz ([runtime.py:329](robot/gait_robot/runtime.py#L329) `run`)

```
backend.read() ─► RobotState(joint_pos, joint_vel, quat, gyro)        stale (>50 ms) → damp
events(t)      ─► (mode, Input, source)                               keyboard / remote / script
Controller.step:
   damp   → q = measured, kp = 0, kd
   init   → q = blend(start, default pose, 10 s), kp, kd
   policy → DeployPolicy.observe → act (ONNX) → target, blended over the 2 s ramp
backend.send(q, kp, kd)                                               motor drivers run the PD
```

### Observation: 1586 floats, in `policy.yaml` order ([runtime.py:78-216](robot/gait_robot/runtime.py#L78-L216))

| Term | Built from | Size |
|---|---|---|
| `base_ang_vel` | IMU gyro | 3 × 17 |
| `projected_gravity` | gravity direction from the IMU quaternion | 3 × 17 |
| `joint_pos` | encoders minus the default pose | 29 × 17 |
| `joint_vel` | motor-reported dq | 29 × 17 |
| `actions` | the previous raw actions | 29 × 17 |
| `command` | (speed, 0, turn) from keys or sticks | 3 |
| `gait_phase` | sin/cos of the walk clock (rate follows speed, holds when standing) | 2 |

History runs oldest → newest, as mjlab stacks it. A reset fills the sensor histories with
the current reading and zeros the action history.

### Action → motor command ([runtime.py:262](robot/gait_robot/runtime.py#L262), [g1.py:166](robot/gait_robot/g1.py#L166))

```
target = clip(default_pose + action × action_scale, joint limits)
LowCmd: mode_pr 0, mode_machine 5, per joint {mode 1, q target, dq 0, kp, kd, tau 0}, unused slots stopped, CRC
```

kp/kd are mjlab's G1 gains, which match the mode-5 motors. Training had no feed-forward
torque, so `tau` is 0.

### Backends: the same `read` / `send` / `close` interface

| | Real G1: [g1.py](robot/gait_robot/g1.py) `G1Backend` | Stand-in: [link.py](robot/gait_robot/link.py) `SimBackend` ↔ [sim.py](robot/gait_robot/sim.py) |
|---|---|---|
| state | DDS `rt/lowstate`: motor q/dq, IMU quaternion and gyro | ZMQ `low_state` on port 5690, every 2 ms |
| command | DDS `rt/lowcmd` | ZMQ `low_cmd` on 5691. The sim runs the PD at 500 Hz with torque motors. |
| inputs | DDS `rt/wirelesscontroller` | keyboard. ZMQ `sim_ctl` on 5692 carries band and reset messages. |
| startup | MotionSwitcherClient releases Unitree's control; checks mode_machine 5 and joint order | waits for the sim's first state |
| exit | damping | damping |

### File map: deployment only

| File | Role |
|---|---|
| [gait_studio/rl/export.py](gait_studio/rl/export.py) | `gait-export`: ONNX, yaml, mjb, trace |
| [gait_studio/rl/sim2sim.py](gait_studio/rl/sim2sim.py) | `gait-sim2sim`: deploy sim vs training sim |
| [robot/gait_robot/runtime.py](robot/gait_robot/runtime.py) | observation terms, `DeployPolicy`, `Controller` (modes, ramp), the 50 Hz `run` loop |
| [robot/gait_robot/robot.py](robot/gait_robot/robot.py) | `gait-robot`: CLI, keyboard, remote, status display, recording |
| [robot/gait_robot/g1.py](robot/gait_robot/g1.py) | real G1 backend (unitree_sdk2py, following ~/sim2real's tested path) |
| [robot/gait_robot/sim.py](robot/gait_robot/sim.py) | `gait-robot-sim`: MuJoCo stand-in, PD, elastic-band gantry, viewer |
| [robot/gait_robot/link.py](robot/gait_robot/link.py) | ZMQ link between the sim and the controller |
| [robot/gait_robot/check.py](robot/gait_robot/check.py) | `gait-deploy-check`: parity against `trace.npz` |
| [robot/gait_robot/sim2sim.py](robot/gait_robot/sim2sim.py) | `gait-robot-sim2sim`: scripted gantry and drive, with metrics |
| [robot/pyproject.toml](robot/pyproject.toml) | Python 3.10; pins MuJoCo 3.11.0 and the unitree_sdk2py fork and revision ~/sim2real uses |

### Known gaps

- **Slip:** the stand-in simulator slips less than training, so it can't predict slip on the
  real floor.
- **Late steps:** a late step is sent as soon as it's ready and the loop catches up with
  back-to-back steps; none are skipped. Watch `late` in the status line, especially on the
  Orin, where inference hasn't been timed yet.
- **Real robot:** not tested yet. The first session is on the gantry.
