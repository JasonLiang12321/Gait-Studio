"""Read a Gait Studio export's reference table (torch-free; copied into every export).

    from reference import Reference
    ref = Reference("exports/my_walk_20261119-120000")      # folder or reference_table.npz
    ref.speed_range                                         # (0.0, top authored speed)
    f = ref.cadence(0.5)                                    # gait cycles/s at 0.5 m/s
    phase = (phase + f * dt) % 1.0                          # integrate phase (A3)
    frame = ref.lookup(0.5, phase)                          # dict of arrays for that moment
    frame["joint_pos"], frame["body_pos"], frame["contact"]

Lookup is linear in speed (between the table's speeds, clamped to its range) and in phase
(periodic). Quaternions are blended and re-normalised (hemisphere-aligned). Positions are in
the treadmill frame: x is relative to the ground moving back at the speed (add v * t for a
world track). Contacts are the nearest sample's booleans.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TABLE = "reference_table.npz"
_QUAT_FIELDS = ("pelvis_quat", "foot_quat", "body_quat")
_BOOL_FIELDS = ("contact", "heel_contact", "toe_contact")


class Reference:
    def __init__(self, path: str | Path):
        path = Path(path)
        if path.is_dir():
            path = path / TABLE
        with np.load(path) as data:
            self.data = {k: data[k] for k in data.files}
        self.speeds = self.data["speeds"].astype(np.float64)
        self.phases = self.data["phase"].astype(np.float64)
        self.joint_names = [str(n) for n in self.data["joint_names"]]
        self.body_names = [str(n) for n in self.data["body_names"]]
        self.fields = [k for k, v in self.data.items()
                       if v.ndim >= 2 and v.shape[:2] == (len(self.speeds), len(self.phases))]

    @property
    def speed_range(self) -> tuple[float, float]:
        return float(self.speeds[0]), float(self.speeds[-1])

    def _speed_weights(self, v: float) -> tuple[int, int, float]:
        v = float(np.clip(v, self.speeds[0], self.speeds[-1]))
        j = int(np.clip(np.searchsorted(self.speeds, v) - 1, 0, len(self.speeds) - 2)) \
            if len(self.speeds) > 1 else 0
        if len(self.speeds) == 1:
            return 0, 0, 0.0
        s0, s1 = self.speeds[j], self.speeds[j + 1]
        return j, j + 1, float((v - s0) / (s1 - s0)) if s1 > s0 else 0.0

    def cadence(self, v: float) -> float:
        """Gait cycles per second at speed v (two steps per cycle)."""
        i, j, w = self._speed_weights(v)
        c = self.data["cadence"]
        return float((1 - w) * c[i] + w * c[j])

    def lookup(self, v: float, phase: float) -> dict[str, np.ndarray]:
        """Every per-sample field at speed v and phase (cycle fraction, 0 = left touchdown)."""
        i, j, ws = self._speed_weights(v)
        P = len(self.phases)
        x = (phase % 1.0) * P
        a, b = int(x) % P, (int(x) + 1) % P
        wp = x - int(x)
        out = {}
        for k in self.fields:
            arr = self.data[k]
            if k in _BOOL_FIELDS:
                si = i if ws < 0.5 else j
                out[k] = arr[si, a if wp < 0.5 else b].copy()
                continue
            corners = ((arr[i, a], (1 - ws) * (1 - wp)), (arr[i, b], (1 - ws) * wp),
                       (arr[j, a], ws * (1 - wp)), (arr[j, b], ws * wp))
            if k in _QUAT_FIELDS:
                ref = corners[0][0]
                acc = np.zeros_like(ref, dtype=np.float64)
                for q, w in corners:
                    sign = np.sign(np.sum(q * ref, axis=-1, keepdims=True))
                    sign[sign == 0] = 1.0
                    acc += w * sign * q
                out[k] = acc / np.linalg.norm(acc, axis=-1, keepdims=True)
            else:
                out[k] = sum(w * c.astype(np.float64) for c, w in corners)
        out["phase"] = np.array(phase % 1.0)
        out["speed"] = np.array(float(np.clip(v, *self.speed_range)))
        return out
