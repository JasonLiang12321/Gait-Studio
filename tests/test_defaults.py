import numpy as np
import pytest

from gait_studio import gait as G
from gait_studio.defaults import (
    DEFAULT_PATH,
    DEFAULT_STYLES,
    FootPlanner,
    default_gait,
    nominal_sole,
    solve_pose,
)
from gait_studio.gait import contact_state


@pytest.fixture(scope="module")
def gait():
    return G.load(DEFAULT_PATH)


def test_committed_default_is_current(robot, gait):
    """gaits/default.yaml must match the generator (regenerate with -m gait_studio.defaults)."""
    assert G.dumps(default_gait(robot)) == G.dumps(gait)


def test_keyframes_feasible(robot, gait):
    for a in gait.anchors:
        L = a.speed / a.cadence
        for k in a.keyframes:
            where = f"{a.name}/{k.label}"
            assert robot.within_soft_limits(k.joints).all(), where
            d = robot.fk(robot.qpos_from_pose(k.pelvis, k.joints, base_x=L * k.phase))
            for side in ("left", "right"):
                fg = robot.foot[side]
                lows = [robot.foot_pivot_world(d, side, p)[2] for p in ("heel", "toe")]
                assert min(lows) >= fg.radius - 1e-4, f"{where}/{side} below floor"
                c = contact_state(a.timing, k.phase, side)
                if c.in_contact:
                    z = robot.foot_pivot_world(d, side, c.pivot)[2]
                    assert np.isclose(z, fg.pivot_height(c.pivot), atol=1e-4), where
                    assert np.isclose(robot.sole_pitch_world(d, side), c.sole_pitch,
                                      atol=1e-4), where


def test_stance_foot_does_not_slip(robot, ik):
    """Across a stance, the flat-phase sole of the generator stays put in the world."""
    p = DEFAULT_STYLES[2]
    planner = FootPlanner(robot, p, nominal_sole(robot))
    t = p.timing
    pts = []
    for phi in np.linspace(t.foot_flat, t.heel_off, 6, endpoint=False):
        pelvis, joints = solve_pose(robot, p, phi, planner, ik)
        d = robot.fk(robot.qpos_from_pose(pelvis, joints, base_x=planner.L * phi))
        pts.append(robot.foot_pivot_world(d, "left", "flat"))
    assert np.ptp(np.array(pts), axis=0).max() < 1e-4


@pytest.mark.parametrize("style", DEFAULT_STYLES, ids=lambda s: s.name)
def test_generator_symmetric(robot, ik, style):
    """pose(phi + 0.5) == mirror(pose(phi)) for the default generator (contract A5)."""
    planner = FootPlanner(robot, style, nominal_sole(robot))
    for phi in (0.03, 0.17, 0.31, 0.44):
        p0, j0 = solve_pose(robot, style, phi, planner, ik)
        p1, j1 = solve_pose(robot, style, phi + 0.5, planner, ik)
        pm, jm = robot.mirror_pose(p0, j0)
        np.testing.assert_allclose(p1, pm, atol=1e-9)
        np.testing.assert_allclose(j1, jm, atol=2e-3)
