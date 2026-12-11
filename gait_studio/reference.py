"""Reads an exported motion during training: batched reference poses and contact rules, on the GPU.

    ref = Reference("walk.npz", device="cuda")
    phase = (phase + ref.cadence(v) * dt) % 1.0      # (N,) one per environment
    target = ref.lookup(v, phase)                     # dict of (N, ...) tensors
    contact = ref.contact(v, phase)                   # (N, 2) bool [left, right]
    w = ref.contact_weight(v)                         # (N,) fades contact rewards to 0 at 0 m/s

Poses are interpolated from the export's table (export.py): linearly in speed (clamped to
0 .. v0) and in phase (wrapping round); quaternions are blended and re-normalised. Cadence and
contacts are exact rules from the motion's numbers:

    cadence(v)        = cadence0 * sqrt(max(v, stand_ramp) / v0)       cycles/s
    u                 = phase (left), (phase - 0.5) % 1 (right)        time since touchdown
    contact           = u < liftoff(v)                  (both feet down at v = 0)
    heel / toe down   = u < heel_off(v) / foot_flat(v) <= u < liftoff(v)
    contact_weight(v) = min(v / stand_ramp, 1)

The timing depends on speed (slower steps keep the swing time and stay down longer; see
engine.timing_at). Older exports have one timing for every speed.

Connected to:
    reads    the .npz written by export.py
    used by  rl/gait_command.py (the training target), rl/export.py (copied into deploy),
             robot/gait_robot/sim_overlay.py (the reference ghost)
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
        # per-speed timing (S, 3): liftoff, foot_flat, heel_off (schema 3; else constant)
        if "liftoff_v" in data:
            cols = [np.round(data[k].astype(np.float64), 6)
                    for k in ("liftoff_v", "foot_flat_v", "heel_off_v")]
        else:
            n = len(data["speeds"])
            cols = [np.full(n, x) for x in (self.liftoff, self.foot_flat, self.heel_off)]
        self.timing_table = torch.as_tensor(np.stack(cols, -1), dtype=torch.float64,
                                            device=self.device)
        # stepping in place, for turning in place (schema 4): one row, (P, ...) per field
        self.in_place = ({k: t(data[f"inplace_{k}"]) for k in _TABLE_FIELDS}
                         if "inplace_joint_pos" in data else None)
        self.in_place_liftoff = (round(float(data["inplace_liftoff"]), 6)
                                 if self.in_place is not None else None)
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

    def _timing(self, v, k: int) -> torch.Tensor:
        """Timing column k (0 liftoff, 1 foot_flat, 2 heel_off) at speed v, float64."""
        v = self._v(v)
        flat = v.reshape(-1).contiguous()
        S = len(self.speeds)
        i0 = (torch.searchsorted(self.speeds, flat, right=True) - 1).clamp(0, max(S - 2, 0))
        i1 = (i0 + 1).clamp(max=S - 1)
        gap = (self.speeds[i1] - self.speeds[i0]).double()
        w = torch.where(gap > 0, (flat - self.speeds[i0]).double() / gap.clamp(min=1e-9),
                        torch.zeros_like(gap))
        col = self.timing_table[:, k]
        out = (1 - w) * col[i0] + w * col[i1]
        return torch.round(out * 1e6).div(1e6).reshape(v.shape)

    def liftoff_at(self, v) -> torch.Tensor:
        """Share of the cycle each foot stays down at speed v (float64, shape of v)."""
        return self._timing(v, 0)

    def contact(self, v, phase) -> torch.Tensor:
        """(..., 2) bool: [left, right] foot on the ground."""
        u, lo = torch.broadcast_tensors(self._local(phase), self.liftoff_at(v)[..., None])
        return self._still(v, u < lo)

    def heel_contact(self, v, phase) -> torch.Tensor:
        u, ho = torch.broadcast_tensors(self._local(phase), self._timing(v, 2)[..., None])
        return self._still(v, u < ho)

    def toe_contact(self, v, phase) -> torch.Tensor:
        u = self._local(phase)
        ff, lo = self._timing(v, 1)[..., None], self.liftoff_at(v)[..., None]
        return self._still(v, (u >= ff) & (u < lo))

    def lookup_in_place(self, phase) -> dict[str, torch.Tensor]:
        """Every field of the stepping-in-place row at `phase` ((N,)), linear in phase."""
        ph = torch.as_tensor(phase, dtype=torch.float32, device=self.device).reshape(-1) % 1.0
        P = len(self.phases)
        x = ph * P
        j0 = x.floor().long() % P
        j1 = (j0 + 1) % P
        wp = x - x.floor()
        out = {}
        for k, arr in self.in_place.items():
            c0, c1 = arr[j0], arr[j1]
            b = wp.reshape((-1,) + (1,) * (c0.dim() - 1))
            if k in _QUAT_FIELDS:
                c1 = torch.where((c1 * c0).sum(-1, keepdim=True) < 0, -c1, c1)
            val = (1 - b) * c0 + b * c1
            if k in _QUAT_FIELDS:
                val = val / val.norm(dim=-1, keepdim=True)
            out[k] = val
        return out

    def contact_in_place(self, phase) -> torch.Tensor:
        """(..., 2) bool: feet down while stepping in place."""
        return self._local(phase) < self.in_place_liftoff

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
