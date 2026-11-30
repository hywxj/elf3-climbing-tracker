"""The robots the contact pipeline supports. Every robot module exposes the same interface: JOINT_NAMES, NUM_J,
TRACKED_BODIES, CONTACT_BODIES, NB, MJCF_PATH, MOTION_DIR, MOTION_GLOB, action_scale, pd_params,
default_joint_pos_list, get_spec and robot_cfg."""

from __future__ import annotations

from . import elf3, g1

ROBOTS = {"g1": g1, "elf3": elf3}
DEFAULT = "g1"


def resolve(name: str | None):
    """The robot module of ``name`` (``None``: the default robot)."""
    key = name or DEFAULT
    assert key in ROBOTS, f"unknown robot {key!r} (choices: {sorted(ROBOTS)})"
    return ROBOTS[key]


def kinematics(robot, device: str):
    """The torch forward kinematics of a robot module."""
    from .kinematics import ELF3Kinematics, G1Kinematics

    return ELF3Kinematics(device) if robot is elf3 else G1Kinematics(device)
