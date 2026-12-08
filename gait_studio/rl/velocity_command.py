"""The speed / turn command ("twist"): mjlab's uniform velocity command, plus

- a share of commands that turn in place (speed 0, turning), which mjlab's sampler almost
  never produces (its standing commands don't turn, random speeds are rarely ~0);
- step 20: the walk-straight share (mjlab's rel_forward_envs) at any speed from 0 to the top
  speed: mjlab raises those to at least 0.3 m/s (hard-coded), and the random draws pair
  nearly every slow speed with a turn, so slow straight walking (<= 0.2 m/s, |turn| < 0.02)
  was ~0.3 % of training and the policies stood still when told 0.05 m/s;
- step 20b (`exclusive_shares`): every command is exactly one kind, drawn with these shares
  (mjlab's flags overlap and override each other: 20 % standing came out as 15 %):
      standing          rel_standing_envs        all 0
      turn in place     rel_turn_in_place_envs   speed 0, |turn| in [max/2, max]
      walk straight     rel_forward_envs         speed uniform over the whole range
                                                 (backwards too), no turn
      slow straight     rel_slow_envs            |speed| uniform in `slow_speed`, backwards
                                                 with `slow_back_share`, no turn
      random            the rest                 mjlab's: speed and turn uniform;
- browser-viewer sliders for only what this task commands: forward speed (-back .. v0) and
  turning (mjlab's sliders also need a sideways range, which is fixed at 0 here), driven
  by the keyboard too (teleop.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

if TYPE_CHECKING:
    from collections.abc import Callable

    import viser
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class StyleVelocityCommand(UniformVelocityCommand):
    cfg: StyleVelocityCommandCfg

    def __init__(self, cfg: StyleVelocityCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.is_turn_in_place_env = torch.zeros(self.num_envs, dtype=torch.bool,
                                                device=self.device)
        self.is_slow_env = torch.zeros_like(self.is_turn_in_place_env)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)  # the random draws (and mjlab's own flags)
        if self.cfg.exclusive_shares:
            self._resample_exclusive(env_ids)
            return
        fwd = env_ids[self.is_forward_env[env_ids]]
        if len(fwd) > 0 and self.cfg.forward_min is not None:  # step 20: not >= 0.3 m/s
            hi = self.cfg.ranges.lin_vel_x[1]
            self.vel_command_b[fwd, 0] = torch.empty(len(fwd), device=self.device).uniform_(
                min(self.cfg.forward_min, hi), hi)
            self.vel_command_w[fwd] = self.vel_command_b[fwd]
        r = torch.empty(len(env_ids), device=self.device)
        turn = r.uniform_(0.0, 1.0) < self.cfg.rel_turn_in_place_envs
        self.is_turn_in_place_env[env_ids] = turn
        ids = env_ids[turn]
        if len(ids) > 0:
            self.is_standing_env[ids] = False
            self.is_forward_env[ids] = False
            lo, hi = self.cfg.ranges.ang_vel_z
            mag = torch.empty(len(ids), device=self.device).uniform_(0.5 * hi, hi)
            sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[ids, 0] = 0.0
            self.vel_command_b[ids, 1] = 0.0
            self.vel_command_b[ids, 2] = (sign * mag).clamp(lo, hi)

    def _resample_exclusive(self, env_ids: torch.Tensor) -> None:
        c, dev, n = self.cfg, self.device, len(env_ids)
        shares = torch.tensor([c.rel_standing_envs, c.rel_turn_in_place_envs,
                               c.rel_forward_envs, c.rel_slow_envs], device=dev)
        assert float(shares.sum()) <= 1.0 + 1e-6, "command shares add up to more than 1"
        kind = torch.searchsorted(shares.cumsum(0), torch.rand(n, device=dev), right=True)
        stand, tip, straight, slow = (kind == k for k in range(4))
        self.is_standing_env[env_ids] = stand
        self.is_turn_in_place_env[env_ids] = tip
        self.is_forward_env[env_ids] = straight  # (mjlab's name; here either direction)
        self.is_slow_env[env_ids] = slow
        lo, hi = c.ranges.lin_vel_x
        ids = env_ids[straight]
        if len(ids) > 0:
            self.vel_command_b[ids, 0] = torch.empty(len(ids), device=dev).uniform_(lo, hi)
            self.vel_command_b[ids, 1:] = 0.0
        ids = env_ids[slow]
        if len(ids) > 0:
            a, b = c.slow_speed
            mag = torch.empty(len(ids), device=dev).uniform_(a, b)
            back = (torch.rand(len(ids), device=dev) < c.slow_back_share) & (lo < 0)
            self.vel_command_b[ids, 0] = torch.where(back, -mag.clamp(max=-lo),
                                                     mag.clamp(max=hi))
            self.vel_command_b[ids, 1:] = 0.0
        ids = env_ids[tip]
        if len(ids) > 0:
            _, top = c.ranges.ang_vel_z
            mag = torch.empty(len(ids), device=dev).uniform_(0.5 * top, top)
            sign = torch.where(torch.rand(len(ids), device=dev) < 0.5, -1.0, 1.0)
            self.vel_command_b[ids, :2] = 0.0
            self.vel_command_b[ids, 2] = sign * mag
        self.vel_command_b[env_ids[stand]] = 0.0
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # -- browser viewer: forward speed and turning only ----------------------------------------

    def create_gui(self, name: str, server: viser.ViserServer, get_env_idx: Callable[[], int],
                   on_change: Callable[[], None] | None = None,
                   request_action: Callable[[str, Any], None] | None = None) -> None:
        r = self.cfg.ranges
        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=self.cfg.teleop)
            speed = server.gui.add_slider("Speed (m/s)", min=r.lin_vel_x[0],
                                          max=max(r.lin_vel_x[1], r.lin_vel_x[0] + 0.01),
                                          step=0.01, initial_value=max(r.lin_vel_x[0], 0.0))
            turn = server.gui.add_slider("Turn (rad/s)", min=r.ang_vel_z[0],
                                         max=r.ang_vel_z[1], step=0.05, initial_value=0.0)
            stop = server.gui.add_button("Stop")

            @stop.on_click
            def _(_) -> None:
                speed.value, turn.value = max(r.lin_vel_x[0], 0.0), 0.0

            # Step 5: keyboard teleop (arrows / WASD / Space) drives these sliders
            from gait_studio.rl import teleop
            self.keyboard = teleop.attach(server, enabled, speed, turn,
                                          max_speed=r.lin_vel_x[1], turn_rate=r.ang_vel_z[1],
                                          track_camera=self.cfg.teleop,
                                          min_speed=min(r.lin_vel_x[0], 0.0))

        self._joystick_enabled = enabled
        self._joystick_sliders = [speed, turn]
        self._joystick_get_env_idx = get_env_idx

    def compute(self, dt, env_ids=None) -> None:
        enabled = self._joystick_enabled
        self._joystick_enabled = None  # (the parent would map the sliders to x, y, z)
        try:
            super().compute(dt, env_ids)
        finally:
            self._joystick_enabled = enabled
        if enabled is not None and enabled.value:
            idx = self._joystick_get_env_idx()
            speed, turn = self._joystick_sliders
            self.vel_command_b[idx, 0] = speed.value
            self.vel_command_b[idx, 1] = 0.0
            self.vel_command_b[idx, 2] = turn.value


@dataclass(kw_only=True)
class StyleVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_turn_in_place_envs: float = 0.0
    """Share of commands that turn in place (speed 0, |turn| in [max/2, max])."""
    exclusive_shares: bool = False
    """Step 20b: each command is one kind, drawn with the shares above plus rel_slow_envs
    (rel_standing_envs and rel_forward_envs then mean exactly that share)."""
    rel_slow_envs: float = 0.0
    """Step 20b: share of slow, straight commands (needs exclusive_shares)."""
    slow_speed: tuple[float, float] = (0.03, 0.3)
    """Step 20b: their |speed| range, m/s (clamped to the command range)."""
    slow_back_share: float = 1.0 / 3.0
    """Step 20b: share of them that walk backwards (when the range goes backwards)."""
    forward_min: float | None = 0.0
    """Step 20: the walk-straight share's speeds are uniform in [forward_min, top speed]
    (None: mjlab's, raised to at least 0.3 m/s)."""
    teleop: bool = False
    """Viewer starts with the sliders / keyboard in control (no random commands)."""

    def build(self, env: ManagerBasedRlEnv) -> StyleVelocityCommand:
        return StyleVelocityCommand(self, env)
