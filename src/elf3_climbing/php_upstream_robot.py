"""ELF3 asset/semantic bindings for the upstream PHP Holosoma terrain teacher."""

import re
from dataclasses import replace
from xml.etree import ElementTree as ET

from .paths import MJCF, URDF, USD


def actuators():
    from .robot_cfg import ELF3LITE_CFG

    return ELF3LITE_CFG.actuators


def elf_name(name):
    if name == "pelvis":
        return "waist_z_link"
    if name == "torso_link":
        return name
    for old, new in (
        ("left_", "l_"),
        ("right_", "r_"),
        ("foot_contact_point", "ankle_x_link"),
        ("pitch", "y"),
        ("roll", "x"),
        ("yaw", "z"),
        ("knee_joint", "knee_y_joint"),
        ("knee_link", "knee_y_link"),
        ("elbow_joint", "elbow_y_joint"),
        ("elbow_link", "elbow_y_link"),
    ):
        name = name.replace(old, new)
    return name


def motor_limits(names, property_name):
    values = {}
    for actuator in actuators().values():
        for name in names:
            if not any(re.fullmatch(rule, name) for rule in actuator.joint_names_expr):
                continue
            value = getattr(actuator, property_name)
            if isinstance(value, dict):
                (value,) = [v for rule, v in value.items() if re.fullmatch(rule, name)]
            values[name] = value
    if set(values) != set(names):
        raise ValueError(f"Incomplete ELF3 actuator {property_name}")
    return values


def configure(cfg, *, add_onpath_obstacle=False):
    from .robot_cfg import ELF3LITE_CFG
    from wbt_training.config_values.terrain import apply_terrain_preprocess

    if add_onpath_obstacle:
        raise ValueError("Use the fixed ELF3 course mesh for this teacher")
    cfg = apply_terrain_preprocess(cfg, add_onpath_obstacle=False)
    urdf = ET.parse(URDF)
    joints = {j.get("name"): j for j in urdf.findall("joint") if j.get("type") != "fixed"}
    names = list(joints)
    bodies = ["torso_link"] + [j.find("child").get("link") for j in joints.values()]
    if len(joints) != 29 or set(bodies) != {n.get("name") for n in urdf.findall("link")}:
        raise ValueError("Expected the bare 29-DOF ELF3 asset")
    robot = cfg.robot
    kg, kd = (motor_limits(names, p) for p in ("stiffness", "damping"))
    speed, effort = (motor_limits(names, p) for p in ("velocity_limit_sim", "effort_limit_sim"))
    control = replace(
        robot.control,
        stiffness={n.removesuffix("_joint"): kg[n] for n in names},
        damping={n.removesuffix("_joint"): kd[n] for n in names},
        implicit_actuator_builder=__name__ + ":actuators",
    )
    asset = replace(
        robot.asset,
        asset_root=str(USD.parent),
        usd_file=USD.name,
        urdf_file=str(URDF),
        xml_file=str(MJCF),
        robot_type="elf3",
    )
    lists = (
        "upper_dof_names",
        "upper_left_arm_dof_names",
        "upper_right_arm_dof_names",
        "lower_dof_names",
        "left_ankle_dof_names",
        "right_ankle_dof_names",
        "knee_dof_names",
        "hips_dof_names",
        "waist_dof_names",
        "arm_dof_names",
        "left_arm_dof_names",
        "right_arm_dof_names",
        "flip_sign_joint_names",
    )
    semantic = {
        k: [elf_name(x) for x in getattr(robot, k)] if getattr(robot, k) is not None else None
        for k in lists
    }
    for items in semantic.values():
        if items and not set(items) <= set(names):
            raise ValueError(f"Unknown joints in ELF3 mapping {items}")
    robot = replace(
        robot,
        **semantic,
        num_bodies=len(bodies),
        body_names=bodies,
        dof_names=names,
        key_bodies=["l_ankle_x_link", "r_ankle_x_link"],
        foot_body_name="ankle_x_link",
        foot_height_name="ankle_x_link",
        knee_name="knee_y_link",
        torso_name="torso_link",
        init_state=replace(
            robot.init_state,
            pos=list(ELF3LITE_CFG.init_state.pos),
            default_joint_angles=ELF3LITE_CFG.init_state.joint_pos,
        ),
        waist_yaw_dof_name="waist_z_joint",
        waist_roll_dof_name="waist_x_joint",
        waist_pitch_dof_name="waist_y_joint",
        symmetry_joint_names={
            elf_name(k): elf_name(v) for k, v in robot.symmetry_joint_names.items()
        },
        terminate_after_contacts_on=[elf_name(s) for s in robot.terminate_after_contacts_on],
        penalize_contacts_on=[elf_name(s) for s in robot.penalize_contacts_on],
        randomize_link_body_names=[elf_name(s) for s in robot.randomize_link_body_names],
        dof_pos_lower_limit_list=[float(j.find("limit").get("lower")) for j in joints.values()],
        dof_pos_upper_limit_list=[float(j.find("limit").get("upper")) for j in joints.values()],
        dof_vel_limit_list=[speed[n] for n in names],
        dof_effort_limit_list=[effort[n] for n in names],
        dof_armature_list=[0.0] * len(names),
        dof_joint_friction_list=[0.0] * len(names),
        control=control,
        asset=asset,
    )
    terms = dict(cfg.command.setup_terms)
    cmd = terms["motion_command"]
    motion = cmd.params["motion_config"]
    tracked = [elf_name(s) for s in motion.body_names_to_track]
    if not set(tracked) <= set(bodies):
        raise ValueError("Invalid ELF3 tracking body")
    motion = replace(
        motion,
        body_names_to_track=tracked,
        body_name_ref=[elf_name(s) for s in motion.body_name_ref],
    )
    terms["motion_command"] = replace(cmd, params={**cmd.params, "motion_config": motion})
    stops = dict(cfg.termination.terms)
    bad = stops["bad_tracking"]
    stops["bad_tracking"] = replace(
        bad,
        params={
            **bad.params,
            "body_names_to_track": tracked,
            "bad_motion_body_pos_body_names": [
                elf_name(s) for s in bad.params["bad_motion_body_pos_body_names"]
            ],
        },
    )
    rewards = dict(cfg.reward.terms)
    contact = rewards["undesired_contacts"]
    rewards["undesired_contacts"] = replace(
        contact,
        params={
            **contact.params,
            "undesired_contacts_body_names": r"^(?![lr]_ankle_x_link$)(?![lr]_wrist_z_link$).+$",
        },
    )
    return replace(
        cfg,
        robot=robot,
        command=replace(cfg.command, setup_terms=terms),
        termination=replace(cfg.termination, terms=stops),
        reward=replace(cfg.reward, terms=rewards),
    )
