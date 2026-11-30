# G1 Gait Studio

Author the *style* of a walk for the Unitree G1 in the browser, then export it as a
reference that an RL policy learns to imitate at any speed from standing still to the
speed you authored.

```
uv run gait-studio [--gait gaits/default.yaml] [--port 8080] [--ui-scale 1.2]
```

Open the printed URL (default http://localhost:8080).

- [Authoring a walk](#authoring-a-walk)
- [How one motion becomes every speed](#how-one-motion-becomes-every-speed)
- [The export file](#the-export-file-npz)
- [Reading it in training](#reading-it-in-training)
- [A worked lookup](#a-worked-lookup)
- [Suggested training setup](#suggested-training-setup)
- [The gait file](#the-gait-file-gaityaml)
- [Training](#training)
- [Limits](#limits)
- [Code map](#code-map)

---

## Authoring a walk

You author one step: the **left step**, phases 0 to 0.5 of the gait cycle. The right step
is its mirror and can't be edited.

1. **Start from** a saved walk in `gaits/`: default, march, sneak, butt_kicks, high_knees,
   bouncy or swagger.
2. Shape it with the **Style** sliders. Each one changes every pose at once, and one drag
   is one undo step:

   | Slider | Range | What it does |
   |---|---|---|
   | Height | 45–85 cm | pelvis height (crouch); the feet stay put |
   | Lean | −20–35° | torso lean at the waist |
   | Knee lift | −20–110° | how high the swinging thigh lifts (high knees) |
   | Heel kick | −30–140° | how far the swinging knee folds back (butt kicks) |
   | Arm swing | 0–170° | arm swing fore and aft |
   | Elbows | −10–125° | elbow bend |
   | Bounce | 0–15 cm | up and down over a step |
   | Sway | 0–15 cm | side to side over a step |
   | Step length | 5–70 cm | how far each step goes |
   | Step time | 0.25–1 s | how long each step takes |

   **Speed = step length / step time.** You don't set it directly.
3. Optionally fine-tune individual poses. Click a body part and turn its joint rings, or
   use the filmstrip: select frames, then **Add to timestep**.
4. **Watch at** plays the motion slower, down to 0 m/s, to check how it scales.
5. **File → Save as…**, then **⬇ Export for training…**

**Auto step time** (on by default) lengthens the step time when a joint would exceed the
max joint speed. **Lock planted feet** (on by default) keeps stance feet fixed on the floor
and solves the legs by inverse kinematics.

All File buttons (**Open…**, **Save as…**, **Export for training…**) open your desktop's
file dialog, starting in the current folder. It uses zenity if installed, otherwise Tk.
**Open…** accepts a gait `.yaml` or an export `.npz`. An export opens its embedded gait,
which then saves as the `.yaml` beside it.

---

## How one motion becomes every speed

The motion you author walks at its own speed **v₀**. Every slower speed is generated from
it; nothing faster is generated. The examples use the default gait:
v₀ = 0.702 m/s, cadence₀ = 0.95 cycles/s.

### Terms

| Term | Meaning | Default gait |
|---|---|---|
| step | one foot moving forward and landing | |
| cycle (stride) | two steps, left then right; the motion repeats every cycle | |
| cadence | cycles per second | 0.95 (= 114 steps/min) |
| step time | 1 / (2 · cadence) | 0.53 s |
| stride length | v / cadence, distance per cycle | 0.74 m |
| step length | stride length / 2 | 0.37 m |
| phase | position in the cycle, 0 → 1; 0 = left heel strike, 0.5 = right heel strike | |
| stance / swing | foot on the ground / in the air | stance = 60 % of the cycle |

### Cadence: an exact rule

```
cadence(v) = cadence₀ · √( max(v, 0.3) / v₀ )
```

| v (m/s) | 0 – 0.3 | 0.4 | 0.5 | 0.702 |
|---|---|---|---|---|
| cadence | 0.621 (fixed) | 0.717 | 0.802 | 0.95 |

**Above 0.3 m/s,** step length and step rate both shrink with √(v/v₀), so their ratio stays
constant (people walk this way). The planted feet's fore-aft travel is scaled to the new
stride. The swing keeps its shape and is shifted to match, and IK re-solves the legs.

**Below 0.3 m/s** (`stand_ramp`), the step rate stays at its 0.3 m/s value. The 0.3 m/s
motion is blended toward the standing pose by `w = v / 0.3`: joint angles, pelvis, and the
heel-toe roll. At 0 the robot stands still with both feet flat. The standing pose has level
soles resting on the floor, so stopping causes no jump.

### Contacts: also exact rules

With `u` = phase since that foot touched down (left: `phase`; right: `(phase − 0.5) % 1`):

```
foot down   u < liftoff                     (0.6)
heel down   u < heel_off                    (0.42)
toe down    foot_flat ≤ u < liftoff         (0.06 ≤ u < 0.6)
at v = 0    both feet down
```

```
phase:   0.0        0.1                 0.5        0.6                  1.0
left:    |■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■|..... swing .........|
right:   |■■■■■■■■■■|...... swing ......|■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■|
         [both down]   [left only]       [both down]   [right only]
```

The contact pattern is the same at every speed above 0, because timing is a fraction of
the cycle. At slower speeds the cycle takes longer in seconds, but the pattern doesn't
change.

---

## The export file (`.npz`)

**⬇ Export for training…** writes **one file** containing only what training needs. Below
are the default gait's numbers (71 speeds, 9.2 MB, about 8 s to export).

### Grid

| Key | Shape | Contents |
|---|---|---|
| `speeds` | (S,) | 0, 0.01, 0.02, … up to v₀, which is always the last row. The last 0.01 point is dropped if it lies within 0.0025 of v₀. Default: 0 … 0.69, 0.702 → **S = 71** |
| `phase` | (P,) | 0, 0.005, … 0.995 → **P = 200**; column `i` is phase `i / 200` |

S = number of 0.01 m/s steps from 0 to v₀, plus v₀ itself. It differs per gait: the
0.853 m/s exaggerated walk has 87, butt kicks (0.514) has 53.

### Pose table: one full pose per (speed, phase), float32

| Key | Shape | Units | Contents |
|---|---|---|---|
| `joint_pos` | (S, P, 29) | rad | joint angles, in `joint_names` order |
| `joint_vel` | (S, P, 29) | rad/s | joint velocities at that speed's cadence |
| `pelvis_pos` | (S, P, 3) | m | x = forward surge about the steady v·t, y = sway, z = height |
| `pelvis_quat` | (S, P, 4) | wxyz | pelvis orientation (tilt and twist) |
| `pelvis_lin_vel` | (S, P, 3) | m/s | pelvis velocity, including the forward speed |
| `pelvis_ang_vel` | (S, P, 3) | rad/s | pelvis angular velocity |
| `body_pos` | (S, P, 13, 3) | m | key-body positions **relative to the pelvis** |
| `body_quat` | (S, P, 13, 4) | wxyz | key-body orientations |

**Frame.** All values are in the *travel frame*: x along the walking direction, y left,
z up, floor at z = 0. `body_pos` is pelvis-relative but **not rotated** with the pelvis. A
reward that compares body positions should rotate the robot's own bodies into its heading
before comparing.

**Key bodies** (`body_names`) are the same set mjlab's G1 tracking task uses:
`left_hip_roll_link`, `left_knee_link`, `left_ankle_roll_link`, `right_hip_roll_link`,
`right_knee_link`, `right_ankle_roll_link`, `torso_link`, `left_shoulder_roll_link`,
`left_elbow_link`, `left_wrist_yaw_link`, `right_shoulder_roll_link`, `right_elbow_link`,
`right_wrist_yaw_link`.

**Joints** (`joint_names`) are in MuJoCo qpos order, which matches mjlab's G1 entity:

```
 0-5   left  hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll
 6-11  right hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll
12-14  waist yaw, roll, pitch
15-21  left  shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
22-28  right shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
```

### Rule numbers (scalars)

| Key | Default | Used for |
|---|---|---|
| `v0` | 0.702 | top speed; commands are clamped to [0, v0] |
| `cadence0` | 0.95 | cadence at v0 |
| `stand_ramp` | 0.3 | where the fade to standing starts; cadence floor; contact-weight ramp |
| `liftoff` | 0.6 | foot leaves the ground at this local phase |
| `foot_flat` | 0.06 | heel-only contact before this |
| `heel_off` | 0.42 | heel lifts (rolling onto the toes) here |

They're stored as float32, so 0.6 reads back as 0.6000000238. The reader rounds them to 6
decimals.

### Identity

| Key | Contents |
|---|---|
| `joint_names` (29), `body_names` (13) | column order |
| `schema_version` | 2 |
| `gait_yaml` | the source gait as text; **Open…** this `.npz` to edit it again |
| `gait_sha256` | fingerprint of `gait_yaml`; record it with a training run to know exactly which motion was imitated |

Nothing else is in the file. There are no clips: a clip at any speed can be generated from
the table.

---

## Reading it in training

`gait_studio.reference.Reference` loads the file onto a device and answers batched queries
in torch. Each argument can be a scalar or an (N,) tensor, one entry per environment.

```python
from gait_studio.reference import Reference

ref = Reference("exports/my_walk.npz", device="cuda")

ref.speed_range                    # (0.0, v0)
ref.cadence(v)                     # (N,) cycles/s, exact rule
ref.contact(v, phase)              # (N, 2) bool [left, right], exact rule
ref.heel_contact(v, phase)         # (N, 2) bool
ref.toe_contact(v, phase)          # (N, 2) bool
ref.contact_weight(v)              # (N,) min(v / stand_ramp, 1)
ref.lookup(v, phase)               # dict of (N, ...) tensors, one per pose-table field
ref.joint_names, ref.body_names, ref.gait_yaml, ref.gait_sha256
```

**`lookup`** interpolates each field from four table entries:

1. **Speed:** the two rows around v, weight `ws = (v − speeds[i]) / (speeds[i+1] − speeds[i])`.
   v is clamped to [0, v0].
2. **Phase:** the two columns around `phase · 200`, weight `wp` = its fractional part. Column
   199 blends into column 0, because the cycle repeats.
3. `value = (1−ws)(1−wp)·c₀₀ + (1−ws)·wp·c₀₁ + ws(1−wp)·c₁₀ + ws·wp·c₁₁`
4. **Quaternions** are flipped to the same hemisphere, blended and re-normalised.

**Cost:** about 2 ms on CPU for 4096 environments (lookup, contacts and cadence together).

**Accuracy:** checked against the generator run exactly at in-between speeds (0.005, 0.155,
0.337, 0.508 m/s, …), the worst joint error is under 0.05°.

---

## A worked lookup

Default gait, one robot commanded to **0.337 m/s**, previous phase 0.2000, dt = 0.02 s.

```
cadence = 0.95 · √(0.337 / 0.702) = 0.6582 cycles/s
phase   = 0.2000 + 0.6582 · 0.02  = 0.2132

speed:  0.337 lies between rows 0.33 and 0.34            → ws = 0.7
phase:  0.2132 · 200 = 42.64 → columns 42 (0.210), 43 (0.215) → wp = 0.64
```

Left knee (rad):

```
                 phase 0.210   phase 0.215
speed 0.33         0.8418        0.8371
speed 0.34         0.8414        0.8368

at 0.210:  0.3·0.8418 + 0.7·0.8414 = 0.84152
at 0.215:  0.3·0.8371 + 0.7·0.8368 = 0.83689
result:    0.36·0.84152 + 0.64·0.83689 = 0.8386 rad (48.05°)
generator run exactly at 0.337: 0.8386
```

Contacts at phase 0.2132: left `u = 0.2132 < 0.6` → down; right `u = 0.7132 ≥ 0.6` → in the
air. So `[True, False]`, with weight `min(0.337 / 0.3, 1) = 1`.

---

## Suggested training setup

This is a starting point, not a tested recipe.

**Per environment, every control step (50 Hz, dt = 0.02 s):**

```python
phase = (phase + ref.cadence(cmd_v) * dt) % 1.0
tgt   = ref.lookup(cmd_v, phase)
foot  = ref.contact(cmd_v, phase)
w_c   = ref.contact_weight(cmd_v)
```

**Commands.** At reset, sample `cmd_v` uniformly in `[0, v0]`, and resample it now and
then during the episode. The phase keeps running when the speed changes: only its rate
changes, so the reference morphs smoothly. Start each episode at a random phase.

**Observations:** the usual proprioception (joint positions and velocities, projected
gravity, base angular velocity, last action), plus `cmd_v`, `sin(2π·phase)` and
`cos(2π·phase)`. Use sin/cos rather than phase itself, because phase jumps from 0.999 back
to 0.

**Rewards** (exponential kernels `exp(−error² / σ²)` are typical):

| Term | Compare |
|---|---|
| joint pose | `joint_pos` vs `tgt["joint_pos"]` |
| joint velocity | `joint_vel` vs `tgt["joint_vel"]` (small weight) |
| key bodies | robot body positions relative to its pelvis, rotated into its heading, vs `tgt["body_pos"]` |
| pelvis height and tilt | pelvis z vs `tgt["pelvis_pos"][..., 2]`; roll and pitch from `tgt["pelvis_quat"]` |
| speed | base forward velocity vs `cmd_v` |
| contacts | measured foot contact vs `foot`, **multiplied by `w_c`**, so at a standstill the policy isn't pushed into tiny shuffle steps |

**Standing.** At `cmd_v = 0` every target is the same still pose with both feet down.

---

## The gait file (`gait.yaml`)

Schema 2 holds one motion:

```yaml
schema_version: 2
robot: unitree_g1_mjlab
symmetric: true                # keyframes cover the left step; the right is mirrored
motion:
  speed: 0.702                 # m/s, measured from the poses (not set directly)
  cadence: 0.95                # cycles/s
  timing:                      # fractions of the cycle
    liftoff: 0.6               # foot leaves the ground
    foot_flat: 0.06            # heel → flat
    heel_off: 0.42             # heel lifts
    heel_strike_angle: 0.15    # rad, toe up at touchdown
    toe_off_angle: 0.3         # rad, toe down at liftoff
  keyframes:                   # phases in [0, 0.5)
  - phase: 0.0
    label: contact             # contact / down / passing / up, or in-between
    pelvis: {dx: 0.0, y: 0.0, z: 0.75, roll: 0.0, pitch: 0.02, yaw: 0.0}
    joints: {left_hip_pitch_joint: -0.34, ...}   # all 29, rad
```

`dx` is the pelvis' fore-aft offset from steady motion at the speed: world x = v·t + dx.
Older schema 1 files (`anchors:`, several motions) still open: the motion nearest 0.7 m/s
is kept, and they save as schema 2.

---

## Training

`gait_studio/rl/` trains a G1 locomotion controller in the style of an export, with mjlab
(MuJoCo Warp + rsl_rl PPO), then drives it from the keyboard. Training needs an NVIDIA GPU.
Device and environment count are options, not fixed (`--gpu-ids`, `--env.scene.num-envs`).

```
uv run gait-train  --reference exports/my_walk.npz [--agent.max-iterations 10000 ...]
uv run gait-roa    --reference exports/my_walk.npz [--teacher-iters 10000 ...]
uv run gait-eval   --reference exports/my_walk.npz [--checkpoint PATH]
uv run gait-teleop --reference exports/my_walk.npz [--checkpoint PATH]
uv run gait-play   --reference exports/my_walk.npz --viewer viser --checkpoint-file PATH
```

- **gait-train:** everything after `--reference` goes to mjlab's `train` unchanged. Logs and
  checkpoints go to `logs/rsl_rl/gait_style_<export>/`. Metrics go to wandb, project
  `gait-style`, tagged with the export's name and fingerprint (`--agent.logger tensorboard`
  for offline).
- **gait-roa:** the full step-16 training for a real G1, in one go:
  - **Teacher** (10000 iterations): sees the simulator's true velocity, with command delay and
    randomised physics.
  - **Distill** (1500): a student with only the robot's own sensors and 0.34 s of history
    learns to act like the teacher.
  - **Fine-tune** (7000): PPO on the student.

  Each stage is a gait-train run (`roa_teacher`, `roa_distill`, `roa_finetune`) and hands its
  checkpoint to the next. `--teacher PATH` / `--student PATH` reuse a finished stage;
  options after these go to every gait-train run. To play, drive or evaluate the result, put
  `GAIT_ROA_STAGE=student` in front of gait-teleop / gait-eval / gait-play.
- **gait-eval:** rolls a checkpoint (default: the newest for that export) out at fixed
  commands and prints, per speed band, the achieved speed and turn, falls, the style error
  (joint degrees, key-body cm, pelvis height, contact match) and standing foot drift.
  The table is also saved as JSON beside the checkpoint.
- **gait-teleop:** one robot in the browser viewer, camera following it, keyboard in
  control:

  | Key | Does |
  |---|---|
  | ↑ / W | speed + 0.05 m/s per press (kept, like cruise control; up to v0) |
  | ↓ / S | speed − 0.05 m/s per press (down to 0: stands still) |
  | ← / A, → / D | turn left / right while held (0.5 rad/s) |
  | Space | stop |

  The robot eases into a new speed at 0.5 m/s². The Twist panel's sliders show and also
  set the command. The blue ghost is the reference the robot was trained to match.

### What the controller learns

| Step | Adds |
|---|---|
| 1 | task from mjlab's G1 flat velocity task: forward speed 0..v0 (from the export), turning ±0.5 rad/s, 20 % standing still; mjlab's gait-shaping rewards left out; its pushes, noise and randomisation kept (for a real G1 later) |
| 2 | `gait` command: per-robot phase clock and reference target (speed eased in at 0.5 m/s²), phase observed as sin/cos, ghost robot and contact markers in the viewer |
| 3 | style rewards (`style_rewards.py`): joints, key bodies, pelvis height and tilt, contacts; 10 % turn-in-place commands, during which the legs are free and the upper body keeps its style; hip yaw free while turning |
| 4 | `gait-eval` |
| 5 | keyboard teleop (`teleop.py`) and `gait-teleop` |

---

## Limits

- **Forward walking and turning only,** from 0 to the authored speed, turning up to
  ±0.5 rad/s. No sideways or backwards walking. Turning in place doesn't follow the style's
  legs (the reference stands still at 0 m/s); the upper body keeps it.
- **The reference is kinematic.** Feet are locked to the floor and joints are kept within
  soft limits, but balance and torques are not checked. The policy learns what's
  physically possible.
- **Deep crouches** below about 60 cm pelvis height reach the ankle pitch limit. The app
  warns and names the joint.
- **After changing the generator code, re-export.** An export is a frozen snapshot: that's
  what makes training runs reproducible.

---

## Code map

| File | Role |
|---|---|
| `gait_studio/app.py` | the browser app (viser) |
| `gait_studio/editor.py` | edits, undo/redo, Style controls |
| `gait_studio/engine.py` | keyframes → motion; `motion_at_speed`, `cadence_at`, foot-lock solver |
| `gait_studio/gait.py` | `gait.yaml` model, validation, contact timing |
| `gait_studio/export.py` | builds and writes the export `.npz` |
| `gait_studio/reference.py` | training-side reader (torch) |
| `gait_studio/dialogs.py` | native Open / Save dialogs |
| `gaits/` | saved walks |
| `exports/` | git-ignored place for exports (`*.npz` is ignored everywhere) |

```
uv run pytest          # 206 tests, ~3 min
```
