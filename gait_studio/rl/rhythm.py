"""Step rhythm: a penalty for short steps, and training metrics for taps and limps.

- no_short_steps (reward term, a bounded penalty): at each touchdown, how much shorter than
  SHORT x the export's swing time that foot's time in the air was (0..1). Discourages
  balancing by putting a foot down early or tapping. Uneven left / right timing (limping) is
  scored by style_rewards.step_symmetry instead.
- rhythm_metric (logged only, not a reward): per command group (slow, walk, turn in place),
  running rates of taps (a foot landing again less than TAP cycles after its last
  touchdown), limps (a touchdown more than LIMP cycles away from half a cycle after the
  other foot's) and the mean left / right timing asymmetry.

Steps are counted in cycles of the gait clock, only while the clock runs, only after two
touchdowns since it (re)started, and not for PUSH_GRACE s after a push (a recovery step is
allowed). Contacts shorter than BOUNCE s are treated as chatter, not steps.

Connected to:
    used by  task.py (reward term and logged metric)
"""

from __future__ import annotations

import torch

SHORT = 0.6  # of the export's swing: a shorter time in the air is a short step
PUSH_GRACE = 1.0  # s
PUSH_DV = 0.25  # m/s: a jump in pelvis velocity within one step this large is a push
BOUNCE = 0.06  # s: a foot up for less is contact chatter (a bouncing heel), not a step


class _StepClock:
    """Per robot and foot: touchdowns this step, cycles since each foot's last touchdown and
    liftoff, whether both are known, and a grace window after pushes."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.prev = torch.ones(n, 2, dtype=torch.bool, device=dev)
        self.since_down = torch.zeros(n, 2, device=dev)
        self.since_up = torch.zeros(n, 2, device=dev)
        self.air_s = torch.zeros(n, 2, device=dev)  # seconds since liftoff
        self.downs = torch.zeros(n, 2, device=dev)  # touchdowns since the clock started
        self.ups = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.phase_prev = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.vel_prev = torch.zeros(n, 2, device=dev)
        self.grace = torch.zeros(n, device=dev)
        self.step = -1

    def reset(self, ids) -> None:
        self.prev[ids] = True
        self.since_down[ids] = 0.0
        self.since_up[ids] = 0.0
        self.air_s[ids] = 0.0
        self.downs[ids] = 0.0
        self.ups[ids] = False
        self.fresh[ids] = True
        self.grace[ids] = 0.0

    def update(self, env, g, on: torch.Tensor):
        """Advance once per env step (several terms may ask). Returns (down, running)."""
        if self.step == env.common_step_counter:
            return self._down, self._running
        self.step = env.common_step_counter
        down, up = on & ~self.prev, ~on & self.prev
        self.prev = on.clone()
        self.air_s = torch.where(up, torch.zeros_like(self.air_s), self.air_s + env.step_dt)
        down = down & (self.air_s >= BOUNCE)  # a bounce is not a touchdown
        self.phase_prev = torch.where(self.fresh, g.phase, self.phase_prev)
        self.fresh[:] = False
        adv = (g.direction * (g.phase - self.phase_prev)) % 1.0  # (step 19: either way)
        self.phase_prev = g.phase.clone()
        twist = env.command_manager.get_command(g.cfg.twist_command)
        running = (g.v_ref > 0) | (twist[:, 2] != 0)
        self.since_down += adv[:, None]
        self.since_up += adv[:, None]
        # measurable: both feet landed (since the clock started) before this step
        self._known_both = (self.downs >= 1).all(-1, keepdim=True)
        # touchdowns count from the clock's start: a stand in between starts afresh
        self.downs = torch.where(running[:, None], self.downs + down.float(),
                                 torch.zeros_like(self.downs))
        self.ups = torch.where(running[:, None], self.ups | up, torch.zeros_like(self.ups))
        self.since_up = torch.where(up, torch.zeros_like(self.since_up), self.since_up)
        self._air = self.since_up.clone()  # time in the air of a foot landing now
        self._other = self.since_down.flip(-1).clone()
        self._own = self.since_down.clone()
        self.since_down = torch.where(down, torch.zeros_like(self.since_down), self.since_down)
        v = g.robot.data.root_link_lin_vel_w[:, :2]
        pushed = (v - self.vel_prev).norm(dim=-1) > PUSH_DV
        self.vel_prev = v.clone()
        self.grace = torch.where(pushed, torch.full_like(self.grace, PUSH_GRACE),
                                 (self.grace - env.step_dt).clamp(min=0.0))
        self._running_clock = running
        self._down, self._running = down, running & (self.grace <= 0)
        return self._down, self._running

    def known(self) -> torch.Tensor:
        """(N, 2) the last step of this foot is measurable: both feet have landed since the
        clock started, and this foot has lifted."""
        return self._known_both & self.ups


def _clock(env, owner) -> _StepClock:
    c = getattr(env, "_gait_step_clock", None)
    if c is None:
        c = _StepClock(env)
        env._gait_step_clock = c
    owner.clock = c
    return c


def _swing(g) -> torch.Tensor:
    """(N,) the export's swing, in cycles, at each robot's speed (turning in place: its row)."""
    swing = 1.0 - g.ref.liftoff_at(g.v_ref)
    if g.ref.in_place is not None:
        t = g.turn_in_place
        swing = (1 - t) * swing + t * (1.0 - g.ref.in_place_liftoff)
    return swing


class no_short_steps:
    """Penalty (use a negative weight): at each touchdown, 1 - air / (SHORT x export swing),
    clamped to 0..1, held until that foot's next touchdown (dense, as step_timing: a
    one-step event of this size cost ~0.4 % of the reward of a robot tapping 11 times in
    10 s); summed over the feet, so at most 2 a step. 0 while the clock stands."""

    def __init__(self, cfg, env):
        _clock(env, self)
        self.held = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.clock.reset(ids)
        self.held[ids] = 0.0

    def __call__(self, env, command_name: str, sensor_name: str, short: float = SHORT
                 ) -> torch.Tensor:
        g = env.command_manager.get_term(command_name)
        down, running = self.clock.update(env, g, env.scene[sensor_name].data.found > 0)
        want = (short * _swing(g))[:, None]
        deficit = (1.0 - self.clock._air / want).clamp(0.0, 1.0)
        land = down & self.clock.known()
        self.held = torch.where(land, deficit, self.held)
        self.held = torch.where(self.clock._running_clock[:, None], self.held,
                                torch.zeros_like(self.held))
        # pushed: a recovery step is not charged (but a held charge stands)
        self.held = torch.where(land & ~running[:, None], torch.zeros_like(self.held), self.held)
        return self.held.sum(-1)


# -- training metrics (W&B: Episode_Metrics/...) ----------------------------------------------
# The rhythm problems hid in averages: a robot limping at 0.1 m/s scored like an even one in
# every reward curve. These rates are kept per command group, so they show on their own.

GROUPS = {"slow": (0.05, 0.25), "walk": (0.25, 10.0), "turn": None}
METRIC_WINDOW = 200  # env steps (~8 iterations): the running rates' time constant
LIMP = 0.15  # cycles: a touchdown this far from half a cycle after the other foot's is a limp
TAP = 0.6  # cycles: a touchdown sooner after the same foot's last one is a tap


class rhythm_metric:
    """One rate for one command group, as a running value over METRIC_WINDOW steps, reported
    for every robot (reduce="last": the logger shows the group's value, not diluted by robots
    in other groups). kind: "taps" (touchdowns < 0.6 cycle after the same foot's, per robot
    per 10 s), "limps" (touchdowns more than LIMP cycle off even, per 10 s), "asymmetry"
    (mean |cycles after the other foot's - 0.5| at touchdowns)."""

    def __init__(self, cfg, env):
        self.events = torch.zeros((), device=env.device)
        self.amount = torch.zeros((), device=env.device)
        self.value = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None) -> None:
        pass  # running over the whole training, not per episode

    def __call__(self, env, command_name: str, group: str, kind: str) -> torch.Tensor:
        c = getattr(env, "_gait_step_clock", None)
        if c is None or not hasattr(c, "_down"):
            return self.value
        g = env.command_manager.get_term(command_name)
        in_place = g.turn_in_place > 0.5
        if GROUPS[group] is None:
            member = in_place
        else:
            lo, hi = GROUPS[group]
            member = ~in_place & (g.v_ref >= lo) & (g.v_ref < hi)
        member = member & c._running
        land = c._down & c.known() & member[:, None]
        a = 1.0 / METRIC_WINDOW
        if kind == "asymmetry":
            off = (c._other - 0.5).abs()
            ev, amt = (off * land).sum(), land.sum().float()
        else:
            bad = (c._own < TAP) if kind == "taps" else ((c._other - 0.5).abs() > LIMP)
            ev = (land & bad).sum().float()
            amt = member.sum().float() * env.step_dt / 10.0  # robot-10-seconds in the group
        self.events = (1 - a) * self.events + a * ev
        self.amount = (1 - a) * self.amount + a * amt
        self.value[:] = self.events / self.amount.clamp(min=1e-6)
        return self.value
