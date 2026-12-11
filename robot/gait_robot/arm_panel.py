"""The "Decoupled arms" folder, shared by gait-robot's viewer and gait-robot-sim's.

A checkbox hands the 14 arm joints from the policy to the sliders (runtime.ArmOverride: the
policy keeps running with the same observations; only the arm targets it outputs are
replaced). One slider per joint, over its joint limits, starting at the default pose;
"Mask arm observations" shows the policy its own arm targets instead of the measured arms.
"Arms to default" puts every slider back. Every change calls send(on=..., mask=...,
q={name: rad}) with the whole state.
"""

from __future__ import annotations

import numpy as np

SIDES = ("left", "right")


def _label(name: str) -> str:
    n = name.removesuffix("_joint")
    for side in SIDES:
        n = n.removeprefix(f"{side}_")
    return n.replace("_", " ")


class ArmPanel:
    def __init__(self, gui, names, lo, hi, default, send, expand: bool = False):
        self.names = list(names)
        self.default = np.asarray(default, float)
        self.send = send
        self._quiet = False
        with gui.add_folder("Decoupled arms (WBC)", expand_by_default=expand):
            gui.add_markdown("Legs and waist: the policy. Arms: these sliders "
                             "(2 rad/s at most, handed over in 1 s).")
            self.on = gui.add_checkbox("Decouple arms", initial_value=False)
            self.on.on_update(lambda _: self._sync())
            self.mask = gui.add_checkbox(
                "Mask arm observations", initial_value=False,
                hint="the policy sees its own arm targets instead of the measured arms "
                     "(arm poses it never saw in training otherwise make it fall)")
            self.mask.on_update(lambda _: self._sync())
            home = gui.add_button("Arms to default")
            home.on_click(lambda _: self.home())
            self.sliders = []
            for side in SIDES:
                with gui.add_folder(f"{side.capitalize()} arm"):
                    for i, n in enumerate(self.names):
                        if not n.startswith(side):
                            continue
                        sl = gui.add_slider(_label(n), min=float(lo[i]), max=float(hi[i]),
                                            step=0.01, initial_value=float(default[i]))
                        sl.on_update(lambda _: self._moved())
                        self.sliders.append((n, sl))

    def values(self) -> dict[str, float]:
        return {n: float(sl.value) for n, sl in self.sliders}

    def _sync(self) -> None:
        """The whole state each time (a lost message is made good by the next)."""
        self.send(on=bool(self.on.value), mask=bool(self.mask.value), q=self.values())

    def _moved(self) -> None:
        if not self._quiet:
            self._sync()

    def home(self) -> None:
        self._quiet = True
        try:
            for n, sl in self.sliders:
                sl.value = float(self.default[self.names.index(n)])
        finally:
            self._quiet = False
        self._sync()


def from_policy_yaml(cfg: dict):
    """(names, lo, hi, default) of the arm joints from a policy.yaml."""
    from gait_robot.runtime import arm_joints

    joints = list(cfg["joint_names"])
    names = [joints[i] for i in arm_joints(joints)]
    lim = cfg["joint_limits"]
    return (names, np.array([lim[n][0] for n in names]), np.array([lim[n][1] for n in names]),
            np.array([cfg["default_joint_pos"][n] for n in names]))
