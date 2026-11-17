import warnings

import pytest

warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="session")
def robot():
    from gait_studio.robot import Robot

    return Robot.load()


@pytest.fixture(scope="session")
def ik(robot):
    from gait_studio.ik import LimbIK

    return LimbIK(robot)
