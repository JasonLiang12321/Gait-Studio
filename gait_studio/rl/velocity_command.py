"""The speed / turn command ("twist"): mjlab's uniform velocity command, plus

- a share of commands that turn in place (speed 0, turning), which mjlab's sampler almost
  never produces (its standing commands don't turn, random speeds are rarely ~0);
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

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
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
    teleop: bool = False
    """Viewer starts with the sliders / keyboard in control (no random commands)."""

    def build(self, env: ManagerBasedRlEnv) -> StyleVelocityCommand:
        return StyleVelocityCommand(self, env)
