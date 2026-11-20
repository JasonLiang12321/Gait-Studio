import copy

import numpy as np
import pytest
import yaml

from gait_studio import gait as G
from gait_studio.defaults import DEFAULT_PATH
from gait_studio.gait import GaitValidationError, Timing, contact_state


@pytest.fixture(scope="module")
def default_dict():
    return yaml.safe_load(DEFAULT_PATH.read_text())


def test_roundtrip(default_dict):
    g = G.from_dict(default_dict)
    assert [a.name for a in g.anchors] == ["walk"] and g.motion.speed > 0.5
    g2 = G.loads(G.dumps(g))
    assert G.dumps(g2) == G.dumps(g)
    assert g2.sha256() == g.sha256()
    for a, b in zip(g.anchors, g2.anchors):
        for ka, kb in zip(a.keyframes, b.keyframes):
            np.testing.assert_allclose(ka.joints, kb.joints, atol=1e-6)


def test_save_load(tmp_path, default_dict):
    g = G.from_dict(default_dict)
    p = tmp_path / "g.yaml"
    G.save(g, p)
    assert G.load(p).sha256() == g.sha256()


def _broken(default_dict, mutate):
    d = copy.deepcopy(default_dict)
    mutate(d)
    with pytest.raises(GaitValidationError):
        G.from_dict(d)


@pytest.mark.parametrize("mutate", [
    lambda d: d["motion"]["keyframes"][0].update(phase=0.5),
    lambda d: d["motion"]["keyframes"][1].update(phase=0.0),
    lambda d: d["motion"]["keyframes"][0]["joints"].pop("left_knee_joint"),
    lambda d: d["motion"]["keyframes"][0]["joints"].update(bogus_joint=0.0),
    lambda d: d["motion"].update(colour="red"),
    lambda d: d["motion"]["timing"].update(liftoff=0.45),
    lambda d: d["motion"]["timing"].update(foot_flat=0.5),
    lambda d: d["motion"]["timing"].update(foot_flat=0.0),  # heel strike needs foot_flat
    lambda d: d.update(symmetric=False),
    lambda d: d.update(schema_version=3),
    lambda d: d["motion"].update(keyframes=[]),
    lambda d: d.update(anchors=[]),
])
def test_validation_errors(default_dict, mutate):
    _broken(default_dict, mutate)


def test_version_1_files_load_their_walking_motion(default_dict):
    """Old files held motions at several speeds; the one Gait Studio edited (nearest
    0.7 m/s) is kept and saves as version 2."""
    m = default_dict["motion"]
    slow = copy.deepcopy(m) | {"name": "slow", "speed": 0.35}
    old = {"schema_version": 1, "robot": default_dict["robot"], "symmetric": True,
           "anchors": [slow, copy.deepcopy(m) | {"name": "walk"}]}
    g = G.from_dict(old)
    assert [a.name for a in g.anchors] == ["walk"] and g.motion.speed == m["speed"]
    assert yaml.safe_load(G.dumps(g)) == default_dict


T = Timing(liftoff=0.6, foot_flat=0.06, heel_off=0.42, heel_strike_angle=0.15, toe_off_angle=0.3)


def test_contact_state_phases():
    c = contact_state(T, 0.0, "left")
    assert c.in_contact and c.pivot == "heel" and np.isclose(c.sole_pitch, -0.15)
    assert c.heel_contact and not c.toe_contact
    c = contact_state(T, 0.2, "left")
    assert c.pivot == "flat" and c.sole_pitch == 0 and c.heel_contact and c.toe_contact
    c = contact_state(T, 0.5, "left")
    assert c.pivot == "toe" and 0 < c.sole_pitch < 0.3 and c.toe_contact and not c.heel_contact
    c = contact_state(T, 0.7, "left")
    assert not c.in_contact and c.pivot == "swing" and c.sole_pitch is None


def test_contact_state_right_is_shifted():
    for phi in np.linspace(0, 1, 101, endpoint=False):
        a = contact_state(T, phi, "left")
        b = contact_state(T, (phi + 0.5) % 1.0, "right")
        assert a.pivot == b.pivot
        assert (a.sole_pitch is None and b.sole_pitch is None) or np.isclose(a.sole_pitch, b.sole_pitch)


def test_contact_state_double_support():
    both = [phi for phi in np.linspace(0, 1, 1000, endpoint=False)
            if contact_state(T, phi, "left").in_contact and contact_state(T, phi, "right").in_contact]
    assert np.isclose(len(both) / 1000, 2 * T.double_support, atol=2e-3)
    assert all(contact_state(T, p, "left").in_contact or contact_state(T, p, "right").in_contact
               for p in np.linspace(0, 1, 1000, endpoint=False))


def test_contact_pitch_continuous():
    phis = np.linspace(0, T.liftoff - 1e-9, 4001)
    pitch = np.array([contact_state(T, p, "left").sole_pitch for p in phis])
    assert np.max(np.abs(np.diff(pitch))) < 1e-3
    assert np.isclose(pitch[-1], 0.3, atol=1e-6)


def test_flat_foot_mode():
    t = Timing.flat(0.62)
    G.validate_timing(t, "flat")
    assert t.flat_foot
    for p in np.linspace(0, 0.619, 50):
        c = contact_state(t, p, "left")
        assert c.pivot == "flat" and c.sole_pitch == 0.0
