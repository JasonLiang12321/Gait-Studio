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

The sim's viewer (8090) has the **Elastic Band** folder, which is the gantry, and **Reset**,
which hangs the robot again. `gait-robot` opens its own viewer on 8091 (see 4e).

Only one sim and controller pair can use the default link ports (5690–5692). To run a second
pair beside it, put the same `GAIT_LINK_PORT=<base>` in front of both commands, for example
`GAIT_LINK_PORT=5790`, and add `--port` to the sim and `--viewer-port` to `gait-robot`.

### 4d. The real G1

**Before you start:**
- The robot is powered on and hanging on the gantry.
- The robot must report **mode_machine 5**. The program refuses to start otherwise.
- Use the stock rubber hands.

It runs on the G1's onboard Jetson, the way MimicLite's policies run there (sim2real's
`--robot-io inline`).
There the robot's network interface is `enP8p1s0`, which is the default.

**Once:** copy the export to the Jetson. `deploy/` is git-ignored, so `git pull` alone
won't bring it.

```bash
rsync -a deploy/exaggerated_walk <user>@<jetson>:~/custom_walk/deploy/
```

**Once on the Jetson:**

```bash
cd ~/custom_walk/robot
uv sync --extra g1
```

This also installs `unitree_interface`, the C++ G1 binding MimicLite runs on, from the wheel
in [robot/third_party/wheels](robot/third_party/wheels/) (ARM with Python 3.10 only). Two
things to know:
- Don't `pip install unitree-interface` from PyPI. That's an unrelated pure-Python package
  with the same name and version.
- The binding needs CycloneDDS 0.10.2 (`libddsc`, `libddscxx`), which isn't inside the
  wheel. The repo carries Unitree's builds in
  [robot/third_party/lib/aarch64](robot/third_party/lib/aarch64/), and `g1.py` loads them
  before the binding, so nothing needs installing or adding to `LD_LIBRARY_PATH`.

**On the Jetson:**

```bash
cd ~/Gait-Studio/robot
uv run --extra g1 gait-robot ../deploy/exaggerated_walk --robot g1
uv run --extra g1 gait-robot ../deploy/exaggerated_walk --robot g1 --remote --record run.npz   # Unitree remote, record every step
```

From a PC wired to the robot instead, pass its Ethernet interface with `--interface`
(`ip -4 -br addr` lists them; it's the one on 192.168.123.x).

At startup it releases Unitree's own motion controller, then the motors sit in **damp**.

### Controls (both sim and real)

| Keyboard (this terminal) | Remote (`--remote`) | Does |
|---|---|---|
| `i` | A | **init**: move to the default pose over 2 s, as ~/sim2real tracking.py: each step the target is `q + (default − q) × progress` from the pose measured then, progress 0 → 1, then it holds the default pose. Pressing it again restarts from the current pose. |
| `m` | R1 | **policy**: ramp from the held command to the policy's over 2 s (speed held at 0), then walk |
| `o` | R2 (beats any other button) | **damp**: no stiffness, the robot sags. This is the stop. |
| `w` (held) | left stick forward | walk at the set speed; let go to stop |
| `e` / ↑, `q` / ↓ | | set speed ± 0.05 m/s per press, 0 to 0.853 m/s (kept) |
| `a` / ←, `d` / → (held) | right stick sideways | turn ± 0.5 rad/s |
| space | B | set speed 0 |
| Ctrl-C | | quit: the motors get zero (limp) for 0.3 s; once commands stop, the G1 damps them itself |

A terminal repeats only the newest key held: `w` then `a` keeps walking while turning, but
letting go of `a` with `w` still down stops the robot (press `w` again). The viewer has the
same controls (Walk stop / walk, Set speed − 0 +) and a green speed bar: the commanded
speed, a tick at the set speed, full width the top speed.

**Keys in the browser** (no terminal limit: hold `w` and `a`, let go of either): tick
*Keyboard teleop in the browser* in the viewer, click the 3D view, then use the same keys,
`i` / `m` / `o` included. A badge bottom left shows "keys -> robot" (red: the robot's key
port is unreachable). The keys go to the robot on the viewer's port + 1 (8092): on the
robot, both 8091 and 8092 must be reachable from the laptop (through an SSH tunnel, forward
both). Switching tabs or windows lets go of all keys; a tab not heard from for 0.5 s (closed,
Wi-Fi lost) holds nothing, so the robot stops. While ticked, WASD / QE no longer move the
camera (drag with the mouse).

In sim, the gait-robot-sim window has the same checkbox (*Teleop (gait-robot)*): tick it
there to drive from the sim's view instead. Its keys go to gait-robot on 8092 (another
`--viewer-port`: start the sim with `--keys-port <that + 1>`). Ticked, the box stays ticked
for every tab of that window, also ones opened later.

**Session order:**
1. `i` while hanging.
2. Lower until the feet carry the weight.
3. Check the viewer: the drawn robot matches the real one, the gravity arrow points straight
   down, and the checks are green.
4. `m`, and wait for "Ramp done".
5. Release the band.
6. `e` to set a speed (the tick on the viewer's speed bar), then hold `w` to walk.

**Stopping:**
- `i` and `o` act on the next step, whatever the policy is doing.
- On the gantry, `i` holds the robot in the default pose. Free on the floor, `i` doesn't
  balance, so the robot falls over (in the sim it went down within 1.5 s).
- `o` lets it sag. If something goes wrong once it's off the gantry, `o` is the stop.
- A watchdog thread sends damping if the control loop itself stalls for more than 0.1 s.

**Automatic guard** (in `runtime.Controller`, so the sim and the real robot both have it):
- **Joint speed only:** during policy, if any joint moves faster than 12 rad/s in 2 of the
  last 10 steps (0.2 s), it switches to damp and logs `GUARD -> damp: joint speed …` with the
  joint's name.
- **Calibrated in the sim:**
  - normal walking and stopping peaks at 7.9 rad/s;
  - lifted or dropped mid-policy, it tripped at +0.46 s and +0.54 s, as the flailing started
    (before the guard: up to 23 rad/s until stopped by hand).
- **`m` refused:** `policy refused: tilted …` when the robot is tilted over 30° (fallen).
- **On the real robot:** the threshold comes from the sim. Check it on the gantry with
  `--record`: real encoder speeds must stay well under 12 rad/s in normal walking.

### 4e. The policy-check viewer: http://localhost:8091 (`--no-viewer` to skip)

**On the real robot** `gait-robot` runs on the Jetson over SSH, and the viewer is served
from there to every network interface. At startup it prints one `viewer: http://<ip>:8091`
line per network address of the Jetson. From the laptop, either:
- open the one on the network your laptop shares with the robot, or
- tunnel it and open `http://localhost:8091`:
  `ssh -L 8091:localhost:8091 <user>@<jetson-ip>`

  The tunnel also works when only SSH gets through.

| Shows | What it tells you |
|---|---|
| **Solid robot** | Drawn only from the encoders and the IMU orientation, which is exactly what the policy receives. If it doesn't look like the real robot (an arm the wrong way, a tilt the robot doesn't have), the policy is being fed wrong data. The robot doesn't know where it is, so it's drawn over the origin with the lowest foot on the floor, even while hanging. |
| **Orange arrow** | Gravity as the policy observes it (its `projected_gravity` input), drawn 0.3 m in front of the pelvis and moving with it. It should point **straight down**. If it tilts, the policy's gravity input and the IMU orientation disagree: a frame, sign or history-order bug. |
| **Blue ghost** (off by default; tick "Show the policy's target") | The pose the policy commands. The gap to the robot is mostly torque: `kp·(target − measured)`, so standing knees and ankles sit 15–40° off. In damp and init the policy runs on the live measurements but **nothing it outputs is sent** (the preview), so you see what it would do before `m`. In policy mode, it's the actual target. |
| **Checks** (green / orange / red) | tilt and gravity vector, gyro, joints within limits, the policy's largest action (training: 99 % under 2.1), its target against the measured pose, late and stale steps |
| **Buttons** (top of the panel, fixed in place) | Init, Policy, Damp, speed and turn; same as the keys. A damp from any source wins. |
| **Timing** (folder) | the control loop's breakdown, as sim2real's `tracking.py` prints it: mean and max ms over the last 100 steps for read state, inputs, observe, policy (ONNX inference), control, send, the total step and the period (20 ms). Total goes orange past 10 ms and red past 20 ms; period goes orange past 25 ms. |
| **Joints: action · speed** (folder) | every joint's raw action (bar: \|action\| out of 8) and measured speed (rad/s) |

In a healthy walk the checks are mostly green. In the sim, re-hanging a robot that was in
policy mode turned gyro, action and target-vs-measured red (5.9 rad/s, 7.1, 83°).

## 5. Where deployment is wired

### One control step, 50 Hz ([runtime.py:399](robot/gait_robot/runtime.py#L399) `run`)

```
backend.read() ─► RobotState(joint_pos, joint_vel, quat, gyro)        stale (>50 ms) → damp
events(t)      ─► (mode, Input, source)                               keyboard / remote / script
Controller.step:
   damp   → q = measured, kp = 0, kd
   init   → q = q_meas + (default pose − q_meas) × min(n / 100, 1), kp, kd  (2 s)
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
| state | `unitree_interface.read_low_state()`, the newest state, once per step: motor q/dq, IMU quaternion and gyro | ZMQ `low_state` on port 5690, every 2 ms |
| command | `write_low_command()`: q, kp, kd (dq 0, tau 0), PR mode | ZMQ `low_cmd` on 5691. The sim runs the PD at 500 Hz with torque motors. |
| inputs | keyboard, or with `--remote` unitree_sdk2py `rt/wirelesscontroller` read newest-only | keyboard. ZMQ `sim_ctl` on 5692 carries band and reset messages. |
| startup | a helper process releases Unitree's control (MotionSwitcherClient), then `unitree_interface` starts; checks mode_machine 5 and joint order | waits for the sim's first state |
| exit (Ctrl-C) | zero: kp = kd = 0 (limp), sent for 0.3 s so it surely arrives, then `close()` | zero: kp = kd = 0 (limp) |

### File map: deployment only

| File | Role |
|---|---|
| [gait_studio/rl/export.py](gait_studio/rl/export.py) | `gait-export`: ONNX, yaml, mjb, trace |
| [gait_studio/rl/sim2sim.py](gait_studio/rl/sim2sim.py) | `gait-sim2sim`: deploy sim vs training sim |
| [robot/gait_robot/runtime.py](robot/gait_robot/runtime.py) | observation terms, `DeployPolicy`, `Controller` (modes, ramp, preview), the 50 Hz `run` loop, the watchdog |
| [robot/gait_robot/robot.py](robot/gait_robot/robot.py) | `gait-robot`: CLI, keyboard, remote, status display, recording |
| [robot/gait_robot/viewer.py](robot/gait_robot/viewer.py) | the policy-check viewer: measured robot, policy ghost, checks, buttons |
| [robot/gait_robot/g1.py](robot/gait_robot/g1.py) | real G1 backend: MimicLite's inline path (`unitree_interface`), as ~/sim2real `--robot-io inline` |
| [robot/gait_robot/g1_debug_mode.py](robot/gait_robot/g1_debug_mode.py) | releases Unitree's motion controller, run as its own process before `unitree_interface` |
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


### CHECK wheel load (Jetson)

uv run --extra g1 python -c "from gait_robot.g1 import load_dds_libs; load_dds_libs(); import unitree_interface; print('unitree_interface OK')"
