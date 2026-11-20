"""The training side of an export (`gait_studio.export`): batched, on the GPU.

    ref = Reference("walk.npz", device="cuda")
    phase = (phase + ref.cadence(v) * dt) % 1.0      # (N,) per environment
    target = ref.lookup(v, phase)                     # dict of (N, ...) tensors
    contact = ref.contact(v, phase)                   # (N, 2) bool [left, right]
    w = ref.contact_weight(v)                         # (N,) fade the contact reward to 0 at 0 m/s

Poses come from the table, linear in speed (between its rows, clamped to 0 .. v0) and in
phase (periodic); quaternions are blended and re-normalised. Cadence, contacts and the
contact weight are exact rules from the motion's numbers stored with the table:

    cadence(v)        = cadence0 * sqrt(max(v, stand_ramp) / v0)            cycles/s
    u                 = phase (left), (phase - 0.5) % 1 (right)             since touchdown
    contact           = u < liftoff                  (both feet down at v = 0)
    heel / toe down   = u < heel_off / foot_flat <= u < liftoff
    contact_weight(v) = min(v / stand_ramp, 1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_QUAT_FIELDS = ("pelvis_quat", "body_quat")
_TABLE_FIELDS = ("joint_pos", "joint_vel", "pelvis_pos", "pelvis_quat", "pelvis_lin_vel",
                 "pelvis_ang_vel", "body_pos", "body_quat")
_STILL = 1e-6  # m/s: at or below this the robot stands (both feet down)


class Reference:
    def __init__(self, path: str | Path, device: str | torch.device = "cpu"):
        with np.load(path) as d:
            data = {k: d[k] for k in d.files}
        self.device = torch.device(device)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)  # noqa: E731
        self.table = {k: t(data[k]) for k in _TABLE_FIELDS}
        self.speeds, self.phases = t(data["speeds"]), t(data["phase"])
        self.v0, self.cadence0 = float(data["v0"]), float(data["cadence0"])
        self.stand_ramp = float(data["stand_ramp"])
        # timing is authored to 4 decimals; undo float32's 0.6 -> 0.6000000238
        self.liftoff, self.foot_flat, self.heel_off = (
            round(float(data[k]), 6) for k in ("liftoff", "foot_flat", "heel_off"))
        self.joint_names = [str(n) for n in data["joint_names"]]
        self.body_names = [str(n) for n in data["body_names"]]
        self.gait_yaml = str(data["gait_yaml"])
        self.gait_sha256 = str(data["gait_sha256"])

    @property
    def speed_range(self) -> tuple[float, float]:
        return 0.0, self.v0

    def _v(self, v) -> torch.Tensor:
        return torch.as_tensor(v, dtype=torch.float32, device=self.device).clamp(0.0, self.v0)

    def cadence(self, v) -> torch.Tensor:
        """Gait cycles per second at speed v (two steps per cycle)."""
        v = self._v(v)
        return self.cadence0 * torch.sqrt(v.clamp(min=self.stand_ramp) / self.v0)

    def contact_weight(self, v) -> torch.Tensor:
        """How much foot contacts count at speed v: 1 from stand_ramp up, fading to 0 at 0."""
        return (self._v(v) / self.stand_ramp).clamp(max=1.0)

    def _local(self, phase) -> torch.Tensor:
        # float64: a phase exactly on a timing boundary lands on the same side as the generator
        ph = torch.as_tensor(phase, device=self.device).to(torch.float64) % 1.0
        return torch.stack((ph, (ph - 0.5) % 1.0), dim=-1)  # (..., 2) [left, right]

    def _still(self, v, flags: torch.Tensor) -> torch.Tensor:
        return flags | (self._v(v) <= _STILL).unsqueeze(-1)

    def contact(self, v, phase) -> torch.Tensor:
        """(..., 2) bool: [left, right] foot on the ground."""
        return self._still(v, self._local(phase) < self.liftoff)

    def heel_contact(self, v, phase) -> torch.Tensor:
        return self._still(v, self._local(phase) < self.heel_off)

    def toe_contact(self, v, phase) -> torch.Tensor:
        u = self._local(phase)
        return self._still(v, (u >= self.foot_flat) & (u < self.liftoff))

    def lookup(self, v, phase) -> dict[str, torch.Tensor]:
        """Every table field at speed v and phase (both (N,) or scalars)."""
        v, ph = torch.broadcast_tensors(
            self._v(v), torch.as_tensor(phase, dtype=torch.float32, device=self.device) % 1.0)
        batch = v.shape
        v, ph = v.reshape(-1), ph.reshape(-1)
        S, P = len(self.speeds), len(self.phases)
        i0 = (torch.searchsorted(self.speeds, v.contiguous(), right=True) - 1).clamp(0, max(S - 2, 0))
        i1 = (i0 + 1).clamp(max=S - 1)
        gap = self.speeds[i1] - self.speeds[i0]
        ws = torch.where(gap > 0, (v - self.speeds[i0]) / gap.clamp(min=1e-9),
                         torch.zeros_like(v))
        x = ph * P
        j0 = x.floor().long() % P
        j1 = (j0 + 1) % P
        wp = x - x.floor()
        out = {}
        for k, arr in self.table.items():
            c00, c01, c10, c11 = arr[i0, j0], arr[i0, j1], arr[i1, j0], arr[i1, j1]
            shape = (-1,) + (1,) * (c00.dim() - 1)
            a, b = ws.reshape(shape), wp.reshape(shape)
            if k in _QUAT_FIELDS:  # same hemisphere as c00, blend, normalise
                c01, c10, c11 = (torch.where((c * c00).sum(-1, keepdim=True) < 0, -c, c)
                                 for c in (c01, c10, c11))
            val = (1 - a) * ((1 - b) * c00 + b * c01) + a * ((1 - b) * c10 + b * c11)
            if k in _QUAT_FIELDS:
                val = val / val.norm(dim=-1, keepdim=True)
            out[k] = val.reshape(batch + val.shape[1:])
        return out
