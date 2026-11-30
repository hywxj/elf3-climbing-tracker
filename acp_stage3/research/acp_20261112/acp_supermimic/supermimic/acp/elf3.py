"""ELF3 (29 DoF) for the contact pipeline on mjlab (MuJoCo-Warp), the same actuator model as the G1.

The joint order, effort/velocity limits and the reflected armature come from the model contract
``assets/elf3/php_contract.json`` (the source of truth of the ELF3-PHP stack); the implicit PD gains are the
contract's BeyondMimic model, stiffness = armature * (10 Hz natural frequency)^2 and damping ratio 2, and
the action scale is 0.25 * effort_limit / stiffness. The MJCF is the robot-only mirror
(``data/elf3_description/elf3_robot.xml``) of the native collision model; collision geoms touch the terrain
only (ground and boxes), there are no self-collisions. The model ends at the wrists: the hand contact slot
is the wrist link.
"""

from __future__ import annotations

import json
import os

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT = os.path.abspath(os.path.join(REPO, "..", "..", ".."))
DATA_DIR = os.path.join(REPO, "data")
PROJECT_DATA = os.path.join(PROJECT, "data")
MJCF_PATH = os.path.join(PROJECT_DATA, "elf3_description", "elf3_robot.xml")
COURSE_XML = os.path.join(PROJECT, "logs", "elf3_model", "native_collision_20261104_v2", "elf3_native_collision_course.xml")
CONTRACT_PATH = os.path.join(PROJECT, "assets", "elf3", "php_contract.json")
MOTION_DIR = os.path.join(PROJECT_DATA, "elf3_retarget", "acp_v35_20261125")
"""ACP bundles (``motions-*/<clip>_motion.npz`` + ``<clip>_terrain.npy``) exported from the ELF3 retarget."""
MOTION_GLOB = "*/*_motion.npz"

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0

_CONTRACT = json.load(open(CONTRACT_PATH))
JOINTS = _CONTRACT["joints"]
ELF3_JOINT_NAMES = list(_CONTRACT["joint_names"])
NUM_J = len(ELF3_JOINT_NAMES)
JOINT_NAMES = ELF3_JOINT_NAMES  # the uniform robot interface (see robots.py)

# The tracked bodies (the anchor/root is the torso). Every contact body's frame link is one of them.
TRACKED_BODIES = [
    "torso_link", "l_hip_z_link", "l_knee_y_link", "l_ankle_x_link",
    "r_hip_z_link", "r_knee_y_link", "r_ankle_x_link",
    "l_shoulder_z_link", "l_wrist_x_link", "l_wrist_y_link",
    "r_shoulder_z_link", "r_wrist_x_link", "r_wrist_y_link",
]  # fmt: skip

CONTACT_BODIES = {  # name: (target frame link, links whose collision geoms count)
    "left_foot": ("l_ankle_x_link", ("l_ankle_x_link",)),  # the sole spheres
    "right_foot": ("r_ankle_x_link", ("r_ankle_x_link",)),
    "left_knee": ("l_knee_y_link", ("l_knee_y_link",)),  # knee and shin hull
    "right_knee": ("r_knee_y_link", ("r_knee_y_link",)),
    # No hand geometry: the distal wrist housing (wrist_y) is the arm's support body; the flange (wrist_z)
    # never touches in the retarget and the proximal forearm tube (wrist_x) is the arm's middle body.
    "left_hand": ("l_wrist_y_link", ("l_wrist_y_link",)),
    "right_hand": ("r_wrist_y_link", ("r_wrist_y_link",)),
    "left_elbow": ("l_wrist_x_link", ("l_wrist_x_link",)),
    "right_elbow": ("r_wrist_x_link", ("r_wrist_x_link",)),
    "pelvis": ("torso_link", ("torso_link",)),
}
NB = len(CONTACT_BODIES)
HAND_BODIES: tuple[str, ...] = ()  # no hand geometry in the ELF3 model

# Payload parts welded to the wrist links: a gripper on the left hand, a 20 cm basket on the right. They are
# collision-only (not contact slots), not tracked bodies, and must stay clear of the terrain and of the body.
PART_GEOMS = {
    "left_gripper": ("l_gripper_palm", "l_gripper_finger0", "l_gripper_finger1"),
    "right_basket": ("r_basket_box",),
}
PART_GEOM_NAMES = tuple(g for geoms in PART_GEOMS.values() for g in geoms)
PART_SELF_BODIES = (
    "torso_link", "waist_z_link", "l_hip_y_link", "l_hip_z_link", "r_hip_y_link", "r_hip_z_link",
    "l_knee_y_link", "r_knee_y_link", "l_ankle_x_link", "r_ankle_x_link",
    "l_shoulder_y_link", "l_shoulder_z_link", "l_wrist_x_link", "l_wrist_y_link", "l_wrist_z_link",
)  # fmt: skip
"""Bodies the parts must not enter (the parts' own wrist chains are excluded in the MJCF)."""


def _kp(arm):
    return arm * NATURAL_FREQ**2


def _kd(arm):
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


def motor_of(joint_name: str) -> tuple[float, float, float]:
    """(effort limit, velocity limit, reflected armature) of an ELF3 joint."""
    j = JOINTS[joint_name]
    return float(j["effort"]), float(j["velocity"]), float(j["mjcf_armature"])


def action_scale(joint_name: str) -> float:
    effort, _, _ = motor_of(joint_name)
    return 0.25 * effort / _kp(motor_of(joint_name)[2])


def pd_params() -> tuple[list[float], list[float], list[float], list[float]]:
    """Per joint (ELF3_JOINT_NAMES order): stiffness, damping, effort limit, velocity limit."""
    kp, kd, eff, vel = [], [], [], []
    for n in ELF3_JOINT_NAMES:
        e, v, arm = motor_of(n)
        kp.append(_kp(arm)), kd.append(_kd(arm)), eff.append(e), vel.append(v)
    return kp, kd, eff, vel


DEFAULT_JOINT_POS = {".*": 0.0}  # the contract's default_pos is zero for every joint

STAND_HEIGHT = 1.07
"""Pelvis height above the ground when standing (measured: root z 1.47 m on the 0.40 m entry platform)."""


PART_KEEPOUT = [
    # (tracked body, box center in that body's frame, half sizes): the payload's 8 corners must stay clear.
    ("r_wrist_y_link", (0.11, 0.0, 0.10), (0.075, 0.075, 0.075)),  # 15 cm basket (wrist_z is collocated)
    ("l_wrist_y_link", (0.074, 0.0, 0.0), (0.045, 0.046, 0.034)),  # schematic gripper (palm + fingers)
]

BODY_KEEPOUT = [
    # (body, box center in that body's frame, half sizes) of the hip housings (native collision AABBs); reward only,
    # NOT a tracked body: the reward evaluates them with an all-body FK.
    ("r_hip_y_link", (0.0, 0.0, -0.002), (0.058, 0.063, 0.065)),
    ("l_hip_y_link", (0.001, 0.0, 0.002), (0.058, 0.063, 0.065)),
]


def default_joint_pos_list() -> list[float]:
    return [float(JOINTS[n]["default_pos"]) for n in ELF3_JOINT_NAMES]


def get_spec() -> mujoco.MjSpec:
    # The robot-only mirror of the native collision model (the course is the ACP box slots' job).
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    # No general self-collisions: every collision geom only touches the terrain, whose geoms keep contype 1.
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
    # Payload parts (contype 2) touch the terrain (contype 1) and the PART_SELF_BODIES (conaffinity gains bit 2).
    for name in PART_GEOM_NAMES:
        geom = spec.geom(name)
        geom.contype, geom.conaffinity = 2, 1
    for body_name in PART_SELF_BODIES:
        for geom in spec.body(body_name).geoms:
            if geom.contype or geom.conaffinity:
                geom.conaffinity |= 2
    return spec


def _actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
    acts = []
    for name in ELF3_JOINT_NAMES:
        effort, _, arm = motor_of(name)
        acts.append(BuiltinPositionActuatorCfg(target_names_expr=(name,), stiffness=_kp(arm), damping=_kd(arm),
                                               effort_limit=effort, armature=arm))  # fmt: skip
    return tuple(acts)


def robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 1.1), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=0.9),
    )
