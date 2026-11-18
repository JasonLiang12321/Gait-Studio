"""Make a motion kinematically feasible by re-timing it: keep every pose, move them in time.

Given a joint speed limit, `make_feasible` searches the poses' phases (and the foot-down
time, when Down sits on the toe-off) for the timing whose planted feet slide least and whose
joints move least per cycle. Then it lowers the cadence just enough that no joint goes faster
than the limit. The motion's speed follows (it always comes from the steps).

What is kept:
- every pose (pelvis and joints), unchanged
- each pose stays in its part of the step (both feet down, or the left foot only), so the
  feet it has planted are still the planted ones
- Contact stays on the heel strike; a pose sitting on the other foot's toe-off moves with
  it; poses keep their order
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
from scipy.optimize import minimize

from gait_studio import gait as G
from gait_studio.engine import NUM_SAMPLES, pose_metrics
from gait_studio.gait import Anchor
from gait_studio.robot import Robot

GAP = 0.02  # min phase between poses (and from the part's ends)
LIFTOFF_RANGE = (0.54, 0.72)  # foot-down time the search may use (cycle fraction)
SLIP_CAP = 0.01  # m: the result never slides more than this, nor more than before
SLIP_SCALE = 0.01  # m: below the cap, 1 cm of slide costs as much as...
PEAK_WEIGHT = 10.0  # ...a tenth of the original peak joint speed (fewer steps/min lost)
MOVE_COST = 1.0  # discourages moving poses for nothing


@dataclasses.dataclass
class FeasibleResult:
    anchor: Anchor  # the re-timed copy
    phases_before: dict[int, float]  # keyframe index -> phase
    phases_after: dict[int, float]
    liftoff: tuple[float, float]  # before, after
    cadence: tuple[float, float]
    slip: tuple[float, float]  # m
    peak_speed: tuple[float, float]  # rad/s at the cadence before / after
    limit: float  # rad/s

    def summary(self, labels: list[str]) -> str:
        moved = [f"{labels[i]} φ {self.phases_before[i]:.3f}→{self.phases_after[i]:.3f}"
                 for i in self.phases_after if abs(self.phases_after[i]
                                                   - self.phases_before[i]) > 5e-4]
        out = ["Moved " + ", ".join(moved) if moved else "Poses kept in place"]
        if abs(self.liftoff[1] - self.liftoff[0]) > 5e-4:
            out.append(f"foot down {self.liftoff[0] * 100:.0f}→{self.liftoff[1] * 100:.0f}%")
        out.append(f"slide {self.slip[0] * 100:.1f}→{self.slip[1] * 100:.1f} cm")
        out.append(f"fastest joint {self.peak_speed[0]:.1f}→{self.peak_speed[1]:.1f} rad/s "
                   f"(limit {self.limit:g})")
        if abs(self.cadence[1] - self.cadence[0]) > 1e-4:
            out.append(f"{self.cadence[0] * 120:.0f}→{self.cadence[1] * 120:.0f} steps/min")
        return "; ".join(out) + "."


def _parts(anchor: Anchor) -> list[tuple[int, str]]:
    """For each keyframe: ("fixed" | "down" | "double" | "single") -- which part of the step it
    belongs to and how it may move."""
    d = anchor.timing.double_support
    out = []
    for i, k in enumerate(anchor.keyframes):
        if abs(k.phase) < 5e-4:
            out.append((i, "fixed"))  # Contact on the heel strike
        elif abs(k.phase - d) < 5e-4:
            out.append((i, "down"))  # on the other foot's toe-off: moves with the liftoff
        elif k.phase < d:
            out.append((i, "double"))
        else:
            out.append((i, "single"))
    return out


def _apply(anchor: Anchor, parts, x: np.ndarray, fit_liftoff: bool) -> Anchor | None:
    """The anchor re-timed by search variables x (None if they break the order)."""
    a = copy.deepcopy(anchor)
    t = a.timing
    n_free = len(x) - (1 if fit_liftoff else 0)
    lo_ = float(np.clip(x[-1], *LIFTOFF_RANGE)) if fit_liftoff else t.liftoff
    if fit_liftoff:
        gap = t.liftoff - t.heel_off
        if t.flat_foot:
            a.timing = G.Timing.flat(round(lo_, 4))
        else:
            a.timing = dataclasses.replace(t, liftoff=round(lo_, 4),
                                           heel_off=round(max(t.foot_flat, lo_ - gap), 4))
    d = a.timing.double_support
    u = np.clip(x[:n_free], 0.0, 1.0)
    j = 0
    for i, part in parts:
        k = a.keyframes[i]
        if part == "down":
            k.phase = d
        elif part == "double":
            k.phase = GAP + u[j] * max(d - 2 * GAP, 0.0)
            j += 1
        elif part == "single":
            k.phase = d + GAP + u[j] * max(G.STEP_SPAN - d - 2 * GAP, 0.0)
            j += 1
    a.keyframes.sort(key=lambda k: k.phase)
    ph = [k.phase for k in a.keyframes]
    if any(b - a_ < GAP * 0.5 for a_, b in zip(ph, ph[1:])):
        return None
    if [k.label for k in a.keyframes] != [anchor.keyframes[i].label for i, _ in parts]:
        return None  # poses must keep their order
    try:
        G.validate_timing(a.timing, "search")
    except G.GaitValidationError:
        return None
    return a


def make_feasible(robot: Robot, anchor: Anchor, max_joint_speed: float,
                  max_iter: int = 160) -> FeasibleResult:
    """Re-time `anchor` (a copy is returned) as described in the module docstring."""
    anchor = copy.deepcopy(anchor)
    anchor.keyframes.sort(key=lambda k: k.phase)
    parts = _parts(anchor)
    d = anchor.timing.double_support
    x0 = []
    for i, part in parts:
        ph = anchor.keyframes[i].phase
        if part == "double":
            x0.append((ph - GAP) / max(d - 2 * GAP, 1e-6))
        elif part == "single":
            x0.append((ph - d - GAP) / max(G.STEP_SPAN - d - 2 * GAP, 1e-6))
    fit_liftoff = any(p == "down" for _, p in parts)
    if fit_liftoff:
        x0.append(anchor.timing.liftoff)
    x0 = np.clip(np.array(x0, float), 0.0, 1.0) if not fit_liftoff else np.concatenate(
        [np.clip(np.array(x0[:-1], float), 0.0, 1.0), [x0[-1]]])
    slip0, peak0, _ = pose_metrics(robot, anchor, NUM_SAMPLES)
    cap = min(pose_metrics(robot, anchor)[0], SLIP_CAP)  # (on the search's grid)

    def cost(x):
        a = _apply(anchor, parts, x, fit_liftoff)
        if a is None:
            return 1e6
        slip, peak, _ = pose_metrics(robot, a)
        over = max(0.0, slip - cap) / 1e-3  # hard-ish cap: each mm over costs a lot
        return ((slip / SLIP_SCALE) ** 2 + PEAK_WEIGHT * (peak / peak0) ** 2
                + MOVE_COST * float(np.sum((x - x0) ** 2)) + 1e3 * over ** 2)

    best = x0
    if len(x0):
        res = minimize(cost, x0, method="Nelder-Mead",
                       options={"maxiter": max_iter, "xatol": 1e-3, "fatol": 1e-4,
                                "initial_simplex": _simplex(x0, fit_liftoff)})
        if res.fun < cost(x0):
            best = res.x
    out = _apply(anchor, parts, best, fit_liftoff) or anchor
    slip1, peak1, _ = pose_metrics(robot, out, NUM_SAMPLES)  # the full trajectory's grid
    cadence = min(anchor.cadence, max_joint_speed / max(peak1, 1e-9))
    out.cadence = round(float(cadence), 4)
    if peak1 * out.cadence > max_joint_speed:  # rounding
        out.cadence = float(np.floor(max_joint_speed / peak1 * 1e4) / 1e4)
    return FeasibleResult(
        anchor=out,
        phases_before={i: anchor.keyframes[i].phase for i, _ in parts},
        phases_after={i: next(k.phase for k in out.keyframes
                              if k.label == anchor.keyframes[i].label
                              and np.array_equal(k.joints, anchor.keyframes[i].joints))
                      for i, _ in parts},
        liftoff=(anchor.timing.liftoff, out.timing.liftoff),
        cadence=(anchor.cadence, out.cadence),
        slip=(slip0, slip1),
        peak_speed=(peak0 * anchor.cadence, peak1 * out.cadence),
        limit=max_joint_speed)


def _simplex(x0: np.ndarray, fit_liftoff: bool) -> np.ndarray:
    steps = np.full(len(x0), 0.15)
    if fit_liftoff:
        steps[-1] = 0.03
    pts = [x0]
    for i in range(len(x0)):
        p = x0.copy()
        p[i] = p[i] + steps[i] if p[i] + steps[i] <= (1.0 if not (fit_liftoff and i == len(x0) - 1)
                                                      else LIFTOFF_RANGE[1]) else p[i] - steps[i]
        pts.append(p)
    return np.array(pts)
