"""Running an exported policy (gait-export) on the G1 -- the real robot or a MuJoCo stand-in.

Programs (robot/pyproject.toml):
    gait-robot            the policy loop, on the simulated (--robot sim) or real (--robot g1)
                          robot, driven from the keyboard, the Unitree remote or the browser
    gait-robot-sim        the MuJoCo stand-in for the robot, as its own program
    gait-robot-sim2sim    a scripted gantry start and drive through the stand-in, with metrics
    gait-deploy-check     the runtime replayed against the training env's recorded trace

Modules:
    runtime.py        the control loop: observations, ONNX inference, modes, safety guard
    robot.py          gait-robot: wires the backend, inputs, viewer and extras together
    g1.py             the real G1 backend (unitree_interface); g1_debug_mode.py releases
                      Unitree's own motion controller first
    sim.py, link.py   gait-robot-sim and its ZMQ link to gait-robot
    viewer.py         gait-robot's browser viewer; browser_keys.py: keyboard teleop from it
    switch.py         switching to another export while running
    odometry.py       leg odometry and "go to distance"; goto_panel.py: its viewer folder
    ros_odom.py       a ROS 2 odometry topic (e.g. /g1/odom) read over DDS; ros_msgs.py:
                      its message types
    sim_overlay.py    gait-robot-sim's policy panel and reference ghost
    check.py, sim2sim.py     the checks behind gait-deploy-check and gait-robot-sim2sim

Its own environment (Python 3.10, like the robot SDK): `uv sync --extra sim --extra g1` in
robot/. The training environment uses it too (gait-export, gait-sim2sim), without the SDK.
"""
