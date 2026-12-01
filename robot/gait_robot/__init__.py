"""Running an exported policy (gait-export) outside the training simulator.

    runtime.py   the robot loop: observations from robot measurements, ONNX inference, the
                 damp / init / policy modes and joint-limit clipping, at 50 Hz on a backend
    robot.py     gait-robot: the policy on the simulated (--robot sim) or real (--robot g1)
                 G1, from this terminal's keys or the Unitree remote
    sim.py       gait-robot-sim: the MuJoCo stand-in as its own program (training robot model,
                 PD at 500 Hz, elastic-band gantry, viewer), as ~/sim2real's base_sim.py
    link.py      the simulator <-> policy ZMQ link (low_state / low_cmd / sim_ctl)
    g1.py        the real G1 backend: MimicLite's inline path (unitree_interface), as ~/sim2real
    check.py     gait-deploy-check: the runtime against the training env (trace.npz)
    sim2sim.py   gait-robot-sim2sim: a scripted gantry start and drive through the simulator,
                 with speed / turn / drift / slip / step-rate metrics per segment

Its own environment (Python 3.10, like the robot SDK): `uv sync --extra sim --extra g1` in
robot/. The training environment uses it too (gait-export, gait-sim2sim), without the SDK.
"""
