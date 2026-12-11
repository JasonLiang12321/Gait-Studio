"""G1 constants -- joint names and order, robot id -- without importing mujoco or mjlab.

Modules that only need names (the gait file format, exports) import this and stay quick to
load. robot.Robot checks at load time that the compiled model uses the same joint order.

Connected to:
    used by  gait.py, robot.py, ik.py, engine.py, defaults.py, editor.py, app.py
"""

ROBOT_ID = "unitree_g1_mjlab"

# 29 hinge joints in qpos order (MJCF order). NOT the actuator order.
JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
NUM_JOINTS = len(JOINT_NAMES)
JOINT_INDEX = {n: i for i, n in enumerate(JOINT_NAMES)}

SIDES = ("left", "right")
LEG_JOINTS = {
    s: tuple(f"{s}_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch",
                                          "ankle_roll"))
    for s in SIDES
}
ARM_JOINTS = {
    s: tuple(f"{s}_{j}_joint" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                          "wrist_roll", "wrist_pitch", "wrist_yaw"))
    for s in SIDES
}
FOOT_BODY = {s: f"{s}_ankle_roll_link" for s in SIDES}
HAND_SITE = {s: f"{s}_palm" for s in SIDES}
PELVIS_BODY = "pelvis"

# Pelvis offset layout (contract A4).
PELVIS_FIELDS = ("dx", "y", "z", "roll", "pitch", "yaw")

# Joint groups with a rotate gizmo in the editor: group -> (joints, body the gizmo turns).
# The gizmo sits on the group's first joint and shows the body's orientation.
JOINT_GROUPS: dict[str, tuple[tuple[str, ...], str]] = {
    "waist": (("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), "torso_link"),
}
for _s in SIDES:
    JOINT_GROUPS[f"{_s}_hip"] = (LEG_JOINTS[_s][:3], f"{_s}_hip_yaw_link")
    JOINT_GROUPS[f"{_s}_knee"] = ((f"{_s}_knee_joint",), f"{_s}_knee_link")
    JOINT_GROUPS[f"{_s}_ankle"] = (LEG_JOINTS[_s][4:], f"{_s}_ankle_roll_link")
    JOINT_GROUPS[f"{_s}_shoulder"] = (ARM_JOINTS[_s][:3], f"{_s}_shoulder_yaw_link")
    JOINT_GROUPS[f"{_s}_elbow"] = ((f"{_s}_elbow_joint",), f"{_s}_elbow_link")
    JOINT_GROUPS[f"{_s}_wrist"] = (ARM_JOINTS[_s][4:], f"{_s}_wrist_yaw_link")
GROUP_OF_JOINT = {j: g for g, (js, _) in JOINT_GROUPS.items() for j in js}
