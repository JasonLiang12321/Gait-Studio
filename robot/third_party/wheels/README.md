# Deploy-only wheels

`unitree_interface-0.1.0-cp310-cp310-linux_aarch64.whl`: the prebuilt C++ G1 binding that
MimicLite runs on (~/sim2real `--robot-io inline`), copied from the robot's
~/sim2real/third_party/wheels. One compiled `unitree_interface.so`, aarch64, Python 3.10.

- sha256 `6c5f07297d0a456c4df887fb8121f5ca722ebd76df420ad778a08b173dd18844`
- installed by `uv sync --extra g1` on the Jetson ([../../pyproject.toml](../../pyproject.toml)
  points the `g1` extra at this file)
- needs CycloneDDS 0.10.2's `libddsc.so.0` / `libddscxx.so.0` (not bundled in the wheel):
  they are in [../lib/aarch64](../lib/aarch64/), and `gait_robot/g1.py` loads them before the
  binding
- not PyPI's `unitree-interface` 0.1.0, an unrelated pure-Python package of the same name
