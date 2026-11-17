"""Viewer-side helpers that don't belong in mjviser (contract A11).

`RobotSkin` draws a robot pose as translucent single-colour meshes (one per body). It's
used for prev/next keyframe ghosts now, and later for the reference ghost next to a
running policy. mjviser's batched handles share one opacity, so ghosts live here.
"""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
import viser
from mjviser.conversions import merge_geoms

from gait_studio.robot import Robot

VISUAL_GROUP = 2


class RobotSkin:
    def __init__(self, server: viser.ViserServer, robot: Robot, name: str,
                 color: tuple[int, int, int], opacity: float = 0.3,
                 on_click_body: Callable[[int], None] | None = None, inflate: float = 1.0):
        """`on_click_body(body_id)` makes every body mesh clickable. `inflate` > 1 grows each
        mesh about its centre, so an overlay on the robot doesn't z-fight with it."""
        self.server, self.robot, self.name = server, robot, name
        m = robot.model
        self._data = robot.new_data()
        self._handles: list[tuple[int, viser.MeshHandle]] = []
        by_body: dict[int, list[int]] = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b > 0 and m.geom_group[g] == VISUAL_GROUP:
                by_body.setdefault(b, []).append(g)
        for b, geoms in by_body.items():
            mesh = merge_geoms(m, geoms)
            v = np.asarray(mesh.vertices, np.float64)
            c = 0.5 * (v.min(axis=0) + v.max(axis=0))
            v = c + inflate * (v - c)
            h = server.scene.add_mesh_simple(
                f"/{name}/{m.body(b).name}", vertices=v.astype(np.float32),
                faces=np.asarray(mesh.faces, np.uint32), color=color, opacity=opacity,
                flat_shading=False, cast_shadow=False, receive_shadow=False)
            if on_click_body is not None:
                h.on_click(lambda _, b=b: on_click_body(b))
            self._handles.append((b, h))
        self._visible = True
        self._shown: set[int] | None = None  # None: all bodies

    def show_bodies(self, bodies: set[int] | None) -> None:
        """Show only these bodies (None: all of them)."""
        self._shown = None if bodies is None else set(bodies)
        self.visible = self._visible

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, v: bool) -> None:
        self._visible = v
        for b, h in self._handles:
            want = v and (self._shown is None or b in self._shown)
            if h.visible != want:
                h.visible = want

    def set_qpos(self, qpos: np.ndarray) -> None:
        d = self._data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.robot.model, d)
        with self.server.atomic():
            for b, h in self._handles:
                if not h.visible:
                    continue
                h.position = d.xpos[b]
                h.wxyz = d.xquat[b]

    def remove(self) -> None:
        for _, h in self._handles:
            h.remove()
        self._handles.clear()
