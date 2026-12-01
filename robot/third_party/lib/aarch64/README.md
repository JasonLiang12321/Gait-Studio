# CycloneDDS 0.10.2 for unitree_interface (aarch64)

`unitree_interface` (../../wheels) links against CycloneDDS's C and C++ libraries but does not
bundle them. These are Unitree's builds of CycloneDDS 0.10.2 / cyclonedds-cxx 0.10.2 from
[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) (BSD-3-Clause),
`thirdparty/lib/aarch64` at commit b7fec6020eb9, saved under their sonames:

| file | from | sha256 |
|---|---|---|
| `libddsc.so.0` | `libddsc.so` | `d44b7eb58154808b495e96bcd0e4fb3bca230eee0f68b893b911795fe521a10f` |
| `libddscxx.so.0` | `libddscxx.so` | `e409c1c6476c548053e2d4029244ba39923d35c4b981646d18aeea9d949dc7bc` |

`gait_robot/g1.py` (`load_dds_libs`) loads them by path before importing the binding, so
nothing has to be on `LD_LIBRARY_PATH`. They provide every DDS symbol the binding imports.

CycloneDDS is available under the Eclipse Public License 2.0 or the Eclipse Distribution
License 1.0 (BSD-3-Clause): [LICENSE-cyclonedds](LICENSE-cyclonedds).
