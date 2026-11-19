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


class RobotStrip:
    """A row of robot poses (a filmstrip, like an animator's in-betweens laid side by side):
    one batched mesh per body with one instance per frame, so N frames cost no more scene
    handles than one robot. Frames are picked with a server-side ray cast (`pick`)."""

    def __init__(self, server: viser.ViserServer, robot: Robot, name: str):
        self.server, self.robot, self.name = server, robot, name
        m = robot.model
        self._meshes: list[tuple[int, np.ndarray, np.ndarray]] = []
        by_body: dict[int, list[int]] = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b > 0 and m.geom_group[g] == VISUAL_GROUP:
                by_body.setdefault(b, []).append(g)
        for b, geoms in by_body.items():
            mesh = merge_geoms(m, geoms)
            self._meshes.append((b, np.asarray(mesh.vertices, np.float32),
                                 np.asarray(mesh.faces, np.uint32)))
        self._handles: list[tuple[int, viser.BatchedMeshHandle]] = []
        self._datas: list[mujoco.MjData] = []
        self.offsets = np.zeros((0, 3))

    def __len__(self) -> int:
        return len(self._datas)

    def set_frames(self, qposes: np.ndarray, offsets: np.ndarray, colors: np.ndarray,
                   opacities: np.ndarray) -> None:
        """Show frame i as pose qposes[i] moved by offsets[i]."""
        n = len(qposes)
        while len(self._datas) < n:
            self._datas.append(self.robot.new_data())
        del self._datas[n:]
        for d, q in zip(self._datas, qposes):
            d.qpos[:] = q
            mujoco.mj_kinematics(self.robot.model, d)
        self.offsets = np.asarray(offsets, float).reshape(n, 3)
        if self._handles and len(self._handles[0][1].batched_positions) != n:
            self._remove_handles()
        with self.server.atomic():
            if not self._handles:
                for b, v, f in self._meshes:
                    h = self.server.scene.add_batched_meshes_simple(
                        f"/{self.name}/{self.robot.model.body(b).name}", vertices=v, faces=f,
                        batched_wxyzs=self._quats(b), batched_positions=self._positions(b),
                        batched_colors=np.asarray(colors, np.uint8),
                        batched_opacities=np.asarray(opacities, np.float32),
                        cast_shadow=False, receive_shadow=False)
                    self._handles.append((b, h))
                return
            for b, h in self._handles:
                h.batched_positions = self._positions(b)
                h.batched_wxyzs = self._quats(b)
            self.set_colors(colors, opacities)

    def set_colors(self, colors: np.ndarray, opacities: np.ndarray) -> None:
        with self.server.atomic():
            for _, h in self._handles:
                h.batched_colors = np.asarray(colors, np.uint8)
                h.batched_opacities = np.asarray(opacities, np.float32)

    def _positions(self, b: int) -> np.ndarray:
        return np.array([d.xpos[b] for d in self._datas], np.float32) + self.offsets

    def _quats(self, b: int) -> np.ndarray:
        return np.array([d.xquat[b] for d in self._datas], np.float32)

    def pick(self, origin: np.ndarray, direction: np.ndarray) -> tuple[int, float] | None:
        """(frame, distance) of the nearest frame this ray hits, or None."""
        groups = np.zeros(6, np.uint8)
        groups[VISUAL_GROUP] = 1
        geom = np.array([-1], np.int32)
        best = None
        for i, (d, off) in enumerate(zip(self._datas, self.offsets)):
            dist = mujoco.mj_ray(self.robot.model, d, np.asarray(origin, float) - off,
                                 np.asarray(direction, float), groups, 0, -1, geom)
            if dist >= 0 and geom[0] >= 0 and (best is None or dist < best[1]):
                best = (i, float(dist))
        return best

    def clear(self) -> None:
        """Remove every frame."""
        self._remove_handles()
        self._datas.clear()
        self.offsets = np.zeros((0, 3))

    def _remove_handles(self) -> None:
        for _, h in self._handles:
            h.remove()
        self._handles.clear()
