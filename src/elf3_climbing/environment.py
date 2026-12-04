"""Independent Isaac Lab contact-conditioned tracker prototype (simulation only)."""

import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from .robot_cfg import ELF3LITE_CFG
from .reference import read_pack
from .paths import DEFAULT_PACK, URDF
from .gripper import specification, apply_usd_mass
from .protocol import (
    GripperRules,
    advance_gate,
    obb_separation,
    BackwardCurriculum,
    knee_training_phases,
    premature_step,
    completion_bonus,
    velocity_tracking_errors,
    held_velocity_target,
    tolerant_velocity_reward,
    flip_retention_failures,
)

PROPRIO_SIZE = 93  # angular velocity + gravity + q + qdot + previous action
OBS_SIZE = 5 * PROPRIO_SIZE + 63 * 2 + 8 * 4 + 3 + 2 + 4
CRITIC_SIZE = OBS_SIZE + 29 * 2 + 3 + 4


def conservative_robot_cfg():
    cfg = ELF3LITE_CFG.copy()
    cfg.prim_path = "/World/envs/env_.*/Robot"
    cfg.soft_joint_pos_limit_factor = 1.0
    xml = ET.parse(URDF).getroot()
    limits = {
        n.get("name"): n.find("limit") for n in xml.findall("joint") if n.find("limit") is not None
    }
    # Keep original gains, clamp only this copied config's effort/velocity limits.
    for actuator in cfg.actuators.values():
        for field, key in [("effort_limit_sim", "effort"), ("velocity_limit_sim", "velocity")]:
            original = getattr(actuator, field)
            values = {}
            for name, lim in limits.items():
                if any(re.fullmatch(pattern, name) for pattern in actuator.joint_names_expr):
                    value = (
                        next(v for pattern, v in original.items() if re.fullmatch(pattern, name))
                        if isinstance(original, dict)
                        else original
                    )
                    values[name] = min(float(lim.get(key)), float(value))
            setattr(actuator, field, values)
    return cfg


@configclass
class TrackerCfg(DirectRLEnvCfg):
    seed = 42
    decimation = 4
    episode_length_s = 2.0
    action_space = 29
    observation_space = OBS_SIZE
    state_space = CRITIC_SIZE
    sim = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.6, dynamic_friction=0.6, restitution=0.0, friction_combine_mode="min"
        ),
    )
    scene = InteractiveSceneCfg(num_envs=4, env_spacing=8.0, replicate_physics=True)
    robot_cfg = conservative_robot_cfg()
    reference_path: str = str(DEFAULT_PACK)
    segment: str = "flip"
    flat_ground: bool = False
    approach_end_frame: int = 128
    random_start: bool = False
    curriculum_enabled: bool = False
    reward_stage: str = "prior"
    preload_example: str | None = None
    knee_transfer_guide: str | None = None
    knee_wrist_contact: str = "full"
    knee_support_rule: str = "push-off"
    end_hold_steps: int = 50
    flip_hold_steps: int = 250
    extra_budget_steps: int = 100
    curriculum_step: float = 0.025
    linear_velocity_reward_tolerance: float = 0.05  # m/s error, not absolute speed
    angular_velocity_reward_tolerance: float = 0.1  # rad/s error
    action_scale: float = 1.0
    # Noise is disabled in the first interface/physics checks, not claimed sim2real-ready.
    height_noise_std: float = 0.0
    is_finite_horizon = True


class TrackerEnv(DirectRLEnv):
    def _configure_reference_geometry(self):
        pass

    def __init__(self, cfg, **kwargs):
        self.reference_np, self.reference_manifest = read_pack(cfg.reference_path)
        self._configure_reference_geometry()
        self.balance_only = cfg.segment == "balance"
        self.knee_entry = cfg.segment == "knee_entry"
        self.task_report = {"task": cfg.segment, "flip_required": True}
        if self.balance_only or cfg.flat_ground:
            from .balance import ground_standing_reference

            self.reference_np, self.task_report = ground_standing_reference(self.reference_np)
            if not self.balance_only:
                if cfg.segment not in ("flip", "approach", "walk"):
                    raise ValueError("Flat-ground override requires flip, approach or walk")
                self.task_report.update(
                    task="flip_ground_v1",
                    flip_required=True,
                    initial_wrist_angle_rad=self.task_report["wrist_target_rad"],
                    wrist_target_rad=GripperRules().target_angle,
                    scope="Flip reference on the initial foot-supporting ground; no approach or high platform",
                )
        if self.balance_only:
            cfg.curriculum_enabled = False
            cfg.random_start = False
            cfg.end_hold_steps = 250
            cfg.extra_budget_steps = 500
        segments = json.loads(str(self.reference_np["segments_json"]))
        segments["balance"] = [0, 0]
        self.flip_end_frame = int(segments["flip"][1])
        if cfg.segment == "walk":
            segments["walk"] = segments["flip"]
            cfg.end_hold_steps = cfg.flip_hold_steps
            self.task_report.update(
                task="flat_velocity_walk", scope="Flip, walk, change speed, stop"
            )
        if cfg.segment == "approach":
            if not cfg.flat_ground or cfg.approach_end_frame not in (self.flip_end_frame, 128, 173):
                raise ValueError("Approach requires flat ground and end frame 73, 128 or 173")
            segments["approach"] = [segments["flip"][0], cfg.approach_end_frame]
            self.task_report.update(
                task="flip_to_approach_continuation_v1",
                scope="Existing flip prefix then reference footsteps; no platform/support",
                reference_end_frame=cfg.approach_end_frame,
            )
        prepare = np.flatnonzero(
            np.isin(
                self.reference_np["phase"],
                [
                    "READY",
                    "GRIPPER_FLIP",
                    "PREPARED",
                    "WALK_LEFT_CLEAR",
                    "WALK_LEFT_LAND",
                    "WALK_RIGHT_CLEAR",
                    "APPROACH_READY",
                    "ARM_HOVER",
                    "FOREARMS",
                    "FOREARM_HOLD",
                ],
            )
        )
        segments["prepare"] = [int(prepare[0]), int(prepare[-1])]
        if cfg.segment not in segments:
            raise ValueError(f"Unknown reference segment {cfg.segment}")
        self.segment_start, self.segment_end = segments[cfg.segment]
        if self.knee_entry:
            cfg.end_hold_steps = 10
            self.task_report.update(platform_rise_m=self.reference_manifest["platform_rise_m"],
                                    required_knee="right", minimum_hold_s=0.20,
                                    segment_start="bilateral forearm hold")
        if cfg.segment in ("flip", "approach"):
            cfg.end_hold_steps = cfg.flip_hold_steps
            cfg.extra_budget_steps = max(cfg.extra_budget_steps, cfg.end_hold_steps + 50)
        cfg.episode_length_s = (
            self.segment_end - self.segment_start + 1 + cfg.extra_budget_steps
        ) * 0.02
        super().__init__(cfg, **kwargs)
        self.joint_ids, names = self.robot.find_joints(
            self.reference_np["joint_names"].tolist(), preserve_order=True
        )
        if names != self.reference_np["joint_names"].tolist() or self.robot.num_joints != 29:
            raise ValueError("ELF3 named joint mapping mismatch")
        if self.robot.body_names[0] != "torso_link":
            raise ValueError("Reference root is torso_link")
        self.site_ids = [
            self.robot.find_bodies(n, preserve_order=True)[0][0]
            for n in self.reference_np["site_bodies"].tolist()
        ]
        self.sensor_ids = [
            self.contacts.find_bodies(n, preserve_order=True)[0][0]
            for n in self.reference_np["site_bodies"].tolist()
        ]
        self.forbidden_sensor_ids = self.contacts.find_bodies(
            ["torso_link", "waist_z_link", "l_wrist_z_link", "r_wrist_z_link"]
        )[0]
        self.permitted_wrist_columns = [(col, self.contacts.body_names[body])
            for col, body in enumerate(self.forbidden_sensor_ids)
            if cfg.knee_wrist_contact in ("tabletop", "tabletop-touch") and self.contacts.body_names[body] in ("l_wrist_z_link", "r_wrist_z_link")]
        self.ref = {
            k: torch.as_tensor(v, device=self.device, dtype=torch.float32)
            for k, v in self.reference_np.items()
            if v.dtype.kind in "fiu b".replace(" ", "")
        }
        self.starts = torch.full(
            (self.num_envs,), self.segment_start, device=self.device, dtype=torch.long
        )
        if self.knee_entry:
            from .isaac_knee_entry import KneeContacts
            from .knee_reward import KneeEntryReward

            self.knee_contacts = KneeContacts(self)
            self.knee_reward = KneeEntryReward(self)
        self.guided_targets = None
        if cfg.knee_transfer_guide:
            from .knee_transfer import KneeTransferTargets

            self.guided_targets = KneeTransferTargets(self, cfg.preload_example, cfg.knee_transfer_guide)
        elif cfg.preload_example:
            from .guided_knee import GuidedKneeTargets
            self.guided_targets = GuidedKneeTargets(self, cfg.preload_example)
        self.actions = torch.zeros((self.num_envs, 29), device=self.device)
        self.previous_actions = self.actions.clone()
        self.targets = self.robot.data.default_joint_pos[:, self.joint_ids].clone()
        self.history = torch.zeros((self.num_envs, 5, PROPRIO_SIZE), device=self.device)
        self.history_steps = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.nominal = self.robot.data.default_joint_pos[:, self.joint_ids].clone()
        self.limits = self.robot.data.joint_pos_limits[:, self.joint_ids]
        self.grid = torch.cartesian_prod(
            torch.linspace(-0.8, 1.2, 9, device=self.device),
            torch.linspace(-0.6, 0.6, 7, device=self.device),
        )
        self.grid = torch.cat([self.grid, torch.zeros(63, 1, device=self.device)], dim=-1)
        self.last_metrics = {}
        self.completed = 0
        self.failed = 0
        self.successful = 0
        self.outcome_names = [
            "episodes",
            "successes",
            "timeout",
            "root_error",
            "orientation_error",
            "joint_error",
            "unexpected_contact",
            "premature_advance",
            "gripper_collision",
            "lost_flip",
            "premature_arm_contact",
        ]
        if self.knee_entry:
            self.outcome_names.extend(["sustained_wrist_support", "early_left_knee", "early_right_knee",
                                       "current_phase_episodes", "current_phase_successes"])
        self.outcome_counts = torch.zeros(
            len(self.outcome_names), dtype=torch.long, device=self.device
        )
        self.rules = GripperRules()
        self.curriculum = BackwardCurriculum(step=cfg.curriculum_step)
        if not cfg.curriculum_enabled:
            self.curriculum.phase = 0.0
        self.training_mode = False
        self.use_curriculum = False
        self.curriculum_events = []
        self.evaluation_start_phase = None
        self.ref_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        if cfg.knee_transfer_guide:
            self.reference_wait_steps = torch.zeros_like(self.ref_steps)
        self.gate_settle = self.ref_steps.clone()
        self.end_settle = self.ref_steps.clone()
        self.left_swing_seen = torch.zeros_like(self.ref_steps, dtype=torch.bool)
        self.gate_latched = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.gate_allowed = self.gate_latched.clone()
        self.assumed_prerequisite = self.gate_latched.clone()
        self.reset_phase = torch.zeros(self.num_envs, device=self.device)
        self.wrist_joint = self.reference_np["joint_names"].tolist().index("l_wrist_y_joint")
        if self.balance_only:
            self.rules.target_angle = self.task_report["wrist_target_rad"]
        self.fixed_wrist_target = float(self.rules.target_angle)
        self.wrist_body = self.robot.find_bodies("l_wrist_z_link", preserve_order=True)[0][0]
        self.approach_barrier = int(
            np.flatnonzero(self.reference_np["phase"] == "WALK_LEFT_CLEAR")[0]
        )
        self.hold_mask = torch.as_tensor(
            np.isin(self.reference_np["phase"], ["FOREARM_HOLD"]), device=self.device
        )
        delta = (
            self.ref["root_pos"][
                int(np.flatnonzero(self.reference_np["phase"] == "ARM_HOVER")[0]), :2
            ]
            - self.ref["root_pos"][0, :2]
        )
        self.advance_direction = delta / torch.linalg.vector_norm(delta)
        gc = specification()
        self.gripper_center = torch.tensor(gc["center_in_wrist_m"], device=self.device)
        self.gripper_half = torch.tensor(gc["half_size_m"], device=self.device)
        self.gripper_mount_quat = torch.tensor(gc["mount_quaternion_wxyz"], device=self.device)
        self.target_rates = torch.full((29,), 6.0, device=self.device)
        if cfg.knee_transfer_guide:
            self.target_rates.fill_(12.0)
            self.target_rates.clamp_(max=self.robot.data.joint_vel_limits[0, self.joint_ids])
        self.target_rates[self.wrist_joint] = 1.5

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        # Attach collision geometry and combine explicit inertials on the spawned
        # wrist only. Source USD files remain unchanged.
        from omni.physx.scripts.physicsUtils import add_ground_plane
        from pxr import Gf, UsdPhysics

        stage = self.sim.stage
        matches = [
            p
            for p in stage.Traverse()
            if p.GetPath().pathString.startswith("/World/envs/env_0/Robot/")
            and p.GetName() == "l_wrist_z_link"
            and p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot locate unique left wrist rigid body: {len(matches)}")
        if self.knee_entry:
            from .isaac_knee_entry import add_knee_colliders
            add_knee_colliders(stage, "/World/envs/env_0/Robot")
        gripper = specification()
        gc = sim_utils.CuboidCfg(
            size=tuple(np.array(gripper["half_size_m"]) * 2),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.4, 0.05)),
        )
        gc.func(
            str(matches[0].GetPath()) + "/ClimbingGripperEnvelope",
            gc,
            translation=tuple(gripper["center_in_wrist_m"]),
            orientation=tuple(gripper["mount_quaternion_wxyz"]),
        )
        self.gripper_mass_report = apply_usd_mass(matches[0])
        # Author the static z=0 plane locally. The stock grid references an online USD.
        half_width = max(
            50.0, self.cfg.scene.env_spacing * np.ceil(np.sqrt(self.cfg.scene.num_envs)) / 2
        )
        ground_path = add_ground_plane(
            stage, "/World/ground", "Z", half_width, Gf.Vec3f(0), Gf.Vec3f(0.35)
        )
        material = self.cfg.sim.physics_material
        ground_material_path = f"{ground_path}/physicsMaterial"
        material.func(ground_material_path, material)
        sim_utils.bind_physics_material(
            f"{ground_path}/CollisionPlane", ground_material_path, stage=stage
        )
        for i, (pos, quat, size) in enumerate(
            zip(
                self.reference_np["terrain_box_centers_w"],
                self.reference_np["terrain_box_quat_wxyz"],
                self.reference_np["terrain_box_half_sizes"],
            )
        ):
            # The height-query interface is deliberately restricted to yaw-only boxes.
            from scipy.spatial.transform import Rotation

            if not np.allclose(
                Rotation.from_quat(quat, scalar_first=True).as_matrix()[:, 2], [0, 0, 1], atol=1e-6
            ):
                raise ValueError("Tilted boxes need a different height-query implementation")
            bc = sim_utils.CuboidCfg(
                size=tuple(2 * size),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=0.002, rest_offset=0.0
                ),
                physics_material=self.cfg.sim.physics_material,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.5, 0.7)),
            )
            bc.func(
                f"/World/envs/env_0/Platform_{i}",
                bc,
                translation=tuple(pos),
                orientation=tuple(quat),
            )
        self.contacts = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/envs/env_.*/Robot/.*", update_period=0.0, history_length=4
            )
        )
        # Single-body filtered sensors distinguish terrain support from self-contact.
        self.support_sensors = {}
        bodies = self.reference_np["site_bodies"].tolist()
        if self.knee_entry:
            bodies += ["l_wrist_y_link", "r_wrist_y_link", "l_wrist_z_link", "r_wrist_z_link"]
        for body in dict.fromkeys(bodies):
            detailed_contacts = (
                self.knee_entry and (self.cfg.knee_wrist_contact in ("tabletop", "tabletop-touch") or body in (
                    "l_wrist_x_link", "r_wrist_x_link", "r_knee_y_link", "l_ankle_x_link", "r_ankle_x_link"))
            )
            self.support_sensors[body] = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/envs/env_.*/Robot/" + body,
                    update_period=0.0,
                    history_length=1,
                    max_contact_data_count_per_prim=16 if detailed_contacts else 4,
                    filter_prim_paths_expr=[
                        f"/World/envs/env_.*/Platform_{i}"
                        for i in range(len(self.reference_np["terrain_box_centers_w"]))
                    ],
                )
            )
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[ground_path])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contacts"] = self.contacts
        for body, sensor in self.support_sensors.items():
            self.scene.sensors["support_" + body] = sensor
        light = sim_utils.DomeLightCfg(intensity=1500.0)
        light.func("/World/Light", light)

    @property
    def first_landing(self):
        return self.cfg.segment == "approach" and self.segment_end == 128

    @property
    def required_hold_steps(self):
        return 3 if self.first_landing else self.cfg.end_hold_steps

    def frames(self):
        frame = self.starts + self.ref_steps
        if self.cfg.knee_transfer_guide:
            frame = frame - self.reference_wait_steps
        return frame.clamp(max=self.segment_end)

    def site_positions(self):
        d = self.robot.data
        quat = d.body_link_quat_w[:, self.site_ids]
        off = self.ref["site_offsets"].expand(self.num_envs, -1, -1)
        return d.body_link_pos_w[:, self.site_ids] + quat_apply(
            quat.reshape(-1, 4), off.reshape(-1, 3)
        ).reshape(self.num_envs, 8, 3)

    def support_forces(self):
        forces = []
        for body in self.reference_np["site_bodies"].tolist():
            matrix = self.support_sensors[body].data.force_matrix_w
            if matrix is None:
                raise RuntimeError("Filtered terrain contact reporting unavailable")
            forces.append(matrix[:, 0].sum(dim=1))
        return torch.stack(forces, dim=1)

    def gripper_state(self):
        from isaaclab.utils.math import quat_mul

        d = self.robot.data
        wrist_q = d.body_link_quat_w[:, self.wrist_body]
        q = quat_mul(wrist_q, self.gripper_mount_quat.expand(self.num_envs, -1))
        center = (
            d.body_link_pos_w[:, self.wrist_body]
            - self.scene.env_origins
            + quat_apply(wrist_q, self.gripper_center.expand(self.num_envs, -1))
        )
        basis = torch.eye(3, device=self.device).expand(self.num_envs, -1, -1)
        axes = (
            quat_apply(q[:, None, :].expand(-1, 3, -1).reshape(-1, 4), basis.reshape(-1, 3))
            .reshape(self.num_envs, 3, 3)
            .transpose(1, 2)
        )
        margins = []
        for c, bq, h in zip(
            self.ref["terrain_box_centers_w"],
            self.ref["terrain_box_quat_wxyz"],
            self.ref["terrain_box_half_sizes"],
        ):
            ba = quat_apply(bq.expand(3, -1), torch.eye(3, device=self.device)).T
            margins.append(obb_separation(center, axes, self.gripper_half, c, ba, h))
        clearance = torch.stack(margins, dim=1).amin(dim=1)
        angle_error = d.joint_pos[:, self.joint_ids[self.wrist_joint]] - self.rules.target_angle
        velocity = d.joint_vel[:, self.joint_ids[self.wrist_joint]]
        up_angle = torch.acos(axes[:, 2, 0].clamp(-1, 1))
        return angle_error, velocity, clearance, up_angle

    def height_observation(self):
        """Ground-truth 2.5-D height query; NOT raycasting, LiDAR or neural mapping."""
        root = self.robot.data.root_link_pos_w
        yaw = yaw_quat(self.robot.data.root_link_quat_w)
        xyz = quat_apply(
            yaw[:, None, :].expand(-1, 63, -1).reshape(-1, 4),
            self.grid.expand(self.num_envs, -1, -1).reshape(-1, 3),
        ).reshape(self.num_envs, 63, 3)
        xyz += root[:, None, :] - self.scene.env_origins[:, None, :]
        heights = torch.zeros((self.num_envs, 63), device=self.device)
        for c, q, s in zip(
            self.ref["terrain_box_centers_w"],
            self.ref["terrain_box_quat_wxyz"],
            self.ref["terrain_box_half_sizes"],
        ):
            local = quat_apply_inverse(
                q.expand(self.num_envs * 63, -1), (xyz - c).reshape(-1, 3)
            ).reshape(self.num_envs, 63, 3)
            inside = (local[..., :2].abs() <= s[:2]).all(-1)
            heights = torch.where(inside, torch.maximum(heights, c[2] + s[2]), heights)
        heights -= (root[:, 2] - self.scene.env_origins[:, 2])[:, None]
        if self.cfg.height_noise_std:
            heights += torch.randn_like(heights) * self.cfg.height_noise_std
        return torch.cat([heights.clamp(-3, 3), torch.ones_like(heights)], dim=-1)

    def _get_observations(self):
        d = self.robot.data
        i = self.frames()
        yaw = yaw_quat(d.root_link_quat_w)
        prop = torch.cat(
            [
                d.root_ang_vel_b * 0.25,
                d.projected_gravity_b,
                d.joint_pos[:, self.joint_ids] - self.nominal,
                d.joint_vel[:, self.joint_ids] * 0.05,
                self.actions,
            ],
            dim=-1,
        )
        first = self.history_steps < 0
        advance = (self.history_steps != self.episode_length_buf) & ~first
        self.history[advance, :-1] = self.history[advance, 1:].clone()
        self.history[advance, -1] = prop[advance]
        self.history[first] = prop[first, None, :].expand(-1, 5, -1)
        self.history_steps[:] = self.episode_length_buf
        commands = self.ref["contact_targets"][i].clone()
        valid = self.ref["contact_valid"][i].clone()
        blocked = ~self.gate_allowed & (self.starts < self.approach_barrier)
        commands[blocked] = 0
        commands[blocked, :2] = self.ref["site_pos"][self.segment_start, :2]
        valid[blocked] = 0
        valid[blocked, :2] = 1
        target = commands + self.scene.env_origins[:, None, :] - d.root_link_pos_w[:, None, :]
        target = quat_apply_inverse(
            yaw[:, None, :].expand(-1, 8, -1).reshape(-1, 4), target.reshape(-1, 3)
        ).reshape(self.num_envs, 8, 3)
        target = target * valid[..., None]
        final_position = self.ref["root_pos"][self.segment_end]
        if self.cfg.knee_transfer_guide:
            final_position = self.guided_targets.landing_root_pose[:3]
        goal = final_position + self.scene.env_origins - d.root_link_pos_w
        gate_goal = (
            self.ref["root_pos"][min(self.approach_barrier - 1, self.segment_end)]
            + self.scene.env_origins
            - d.root_link_pos_w
        )
        goal = torch.where(blocked[:, None], gate_goal, goal)
        if self.cfg.segment == "approach":
            # Preserve precisely the old flip actor's goal throughout its prefix.
            old_goal = (
                self.ref["root_pos"][self.flip_end_frame]
                + self.scene.env_origins
                - d.root_link_pos_w
            )
            goal = torch.where((i <= self.flip_end_frame)[:, None], old_goal, goal)
        goal = quat_apply_inverse(yaw, goal)
        _, _, clearance, _ = self.gripper_state()
        protocol_obs = torch.stack(
            [
                self.gate_allowed.float(),
                (self.gate_settle.float() / self.rules.settle_steps).clamp(max=1),
                clearance.clamp(-1, 1),
                (i >= self.approach_barrier).float(),
            ],
            dim=-1,
        )
        if self.cfg.segment == "approach":
            protocol_obs[:, 3] = (i > self.flip_end_frame).float()
        # Gripper clearance is a task command: contacts alone do not specify wrist roll.
        # Fixed per task, later supplied by the FSM; not a reference-pose observation.
        grip = torch.tensor(
            [self.fixed_wrist_target, float(not self.balance_only)], device=self.device
        ).expand(self.num_envs, -1)
        actor = torch.cat(
            [
                self.history.flatten(1),
                self.height_observation(),
                target.flatten(1),
                valid,
                goal,
                grip,
                protocol_obs,
            ],
            dim=-1,
        )
        # Privileged reference information only in critic/rewards, not actor/action baseline.
        critic = torch.cat(
            [
                actor,
                self.ref["joint_pos"][i],
                self.target_joint_velocities(i) * 0.05,
                self.ref["root_pos"][i] + self.scene.env_origins - d.root_link_pos_w,
                self.ref["root_quat"][i],
            ],
            dim=-1,
        )
        return {"policy": actor, "critic": critic}

    def _pre_physics_step(self, actions):
        if not torch.isfinite(actions).all():
            raise ValueError("Nonfinite action")
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-3.0, 3.0))
        if self.balance_only or self.knee_entry:
            # Hold the task wrist angle through its actuator.
            self.actions[:, self.wrist_joint] = (
                self.fixed_wrist_target - self.nominal[:, self.wrist_joint]
            ) / self.cfg.action_scale
        command = self._joint_command()
        desired = torch.clamp(
            command,
            self.limits[..., 0],
            self.limits[..., 1],
        )
        delta = (desired - self.targets).clamp(
            -self.target_rates * self.step_dt, self.target_rates * self.step_dt
        )
        self.targets.copy_((self.targets + delta).clamp(self.limits[..., 0], self.limits[..., 1]))

    def _joint_command(self):
        if self.guided_targets is not None:
            return self.guided_targets.desired(self.actions)
        return self.nominal + self.cfg.action_scale * self.actions

    def _apply_action(self):
        self.robot.set_joint_position_target(self.targets, joint_ids=self.joint_ids)

    def _measure(self):
        i = self.frames()
        d = self.robot.data
        position, orientation, joints = (
            self.ref["root_pos"][i], self.ref["root_quat"][i], self.ref["joint_pos"][i])
        if self.cfg.knee_transfer_guide:
            held = (i >= self.segment_end)[:, None]
            landing = self.guided_targets.landing_root_pose
            position = torch.where(held, landing[:3], position)
            orientation = torch.where(held, landing[3:], orientation)
            joints = torch.where(held, self.guided_targets.landing_joint_pos, joints)
        rooterr = torch.linalg.vector_norm(d.root_link_pos_w - self.scene.env_origins - position, dim=-1)
        dot = (d.root_link_quat_w * orientation).sum(-1).abs().clamp(0, 1)
        angle = 2 * torch.acos(dot)
        qerr = (d.joint_pos[:, self.joint_ids] - joints).square().mean(-1)
        return i, rooterr, angle, qerr

    def target_root_velocities(self, frames):
        if self.first_landing:
            return self.ref["root_lin_vel"][frames], self.ref["root_ang_vel"][frames]
        # These short experiments end in a held pose. During motion, follow the
        # reference velocity. Once its position is clamped, its velocity is zero.
        held = frames >= self.segment_end
        linear = held_velocity_target(self.ref["root_lin_vel"][frames], held)
        angular = held_velocity_target(self.ref["root_ang_vel"][frames], held)
        return linear, angular

    def target_joint_velocities(self, frames):
        if self.first_landing:
            return self.ref["joint_vel"][frames]
        return held_velocity_target(self.ref["joint_vel"][frames], frames >= self.segment_end)

    def _get_dones(self):
        d = self.robot.data
        ge, gv, clearance, up = self.gripper_state()
        settle, latched, allowed, ready = advance_gate(
            ge, gv, clearance, self.gate_settle, self.gate_latched, self.rules
        )
        if self.balance_only:
            # No flip gate or flip-completion requirement in the standing task.
            settle = torch.zeros_like(settle)
            latched = torch.zeros_like(latched)
            allowed = torch.ones_like(allowed)
            ready = torch.ones_like(ready)
        self.gate_settle.copy_(settle)
        self.gate_latched.copy_(latched)
        self.gate_allowed.copy_(allowed)
        next_frame = self.starts + self.ref_steps + 1
        barrier = self.flip_end_frame + 1 if self.first_landing else self.approach_barrier
        blocked = (
            (next_frame >= barrier) & ~self.gate_allowed & (self.starts < self.approach_barrier)
        )
        if self.cfg.knee_transfer_guide:
            gate = self.guided_targets.lift_gate_frame
            # Contact timestamps continue in physical steps while target frames wait.
            waiting = (self.starts < gate) & (self.frames() == gate) & ~self.knee_contacts.flight
            self.reference_wait_steps += waiting
        self.ref_steps += (~blocked).long()
        i, pos, angle, qerr = self._measure()
        monitored = self.contacts.data.net_forces_w[:, self.forbidden_sensor_ids]
        for col, body in self.permitted_wrist_columns:
            # Side and edge wrist loads are screened separately at individual contact points.
            top_z = self.support_sensors[body].data.force_matrix_w[:, 0, self.knee_contacts.upper, 2]
            monitored[:, col, 2] -= top_z.clamp_min(0)
        forbidden_force = torch.linalg.vector_norm(monitored, dim=-1)
        forbidden = forbidden_force.amax(-1) > 100.0
        local_root = d.root_link_pos_w - self.scene.env_origins
        feet = self.site_positions()[:, :2] - self.scene.env_origins[:, None, :]
        premature, foot_advance = premature_step(
            feet,
            self.ref["site_pos"][self.starts, :2],
            self.advance_direction,
            self.gate_latched,
            self.starts < self.approach_barrier,
            self.rules,
        )
        lost_flip, collision = flip_retention_failures(ge, clearance, self.gate_latched, self.rules)
        if self.balance_only:
            premature = torch.zeros_like(premature)
            lost_flip = torch.zeros_like(lost_flip)
        failure = (
            (pos > 0.45)
            | (angle > 1.1)
            | (qerr > 1.0)
            | forbidden
            | premature
            | collision
            | lost_flip
        )
        contact_forces = self.support_forces()
        forces = torch.linalg.vector_norm(contact_forces, dim=-1)
        early_arm = (forces[:, 2:4] > 3).any(-1) & ~self.gate_latched
        failure = failure | early_arm
        support = (forces[:, :2] > 5).all(-1)
        if self.knee_entry:
            support, invalid_support = self.knee_contacts.measure(i, feet)
            failure |= invalid_support
        if self.first_landing:
            # Remember physical swing before crediting a subsequent landing.
            left_rise = feet[:, 0, 2] - self.ref["site_pos"][self.flip_end_frame, 0, 2]
            self.left_swing_seen |= (
                self.gate_allowed
                & (i > self.flip_end_frame)
                & (i < self.segment_end)
                & (left_rise > 0.03)
                & (forces[:, 0] < 5)
                & (contact_forces[:, 1, 2] > 20)
            )
            landing_error = (feet[:, 0] - self.ref["site_pos"][self.segment_end, 0]).norm(dim=-1)
            support = self.left_swing_seen & (contact_forces[:, 0, 2] > 20) & (landing_error < 0.06)
        if self.cfg.segment == "prepare":
            point_error = torch.linalg.vector_norm(
                self.site_positions()[:, 2:6]
                - self.scene.env_origins[:, None, :]
                - self.ref["site_pos"][i, 2:6],
                dim=-1,
            )
            support = (
                support & (forces[:, 2:4] > 3).all(-1) & (point_error < 0.05).all(-1) & (up < 0.524)
            )
        root_speed = torch.linalg.vector_norm(d.root_link_lin_vel_w, dim=-1)
        root_angular_speed = torch.linalg.vector_norm(d.root_ang_vel_w, dim=-1)
        target_linear, target_angular = self.target_root_velocities(i)
        velocity_error, angular_velocity_error = velocity_tracking_errors(
            d.root_link_lin_vel_w, d.root_ang_vel_w, target_linear, target_angular
        )
        # Completion check only: never terminate a moving episode on absolute speed.
        stable = (velocity_error < 0.25) & (angular_velocity_error < 0.5)
        near_end = (
            (i >= self.segment_end)
            & ~failure
            & (pos < 0.15)
            & (angle < 0.4)
            & (qerr < 0.12)
            & support
            & stable
            & ready
        )
        self.end_settle.copy_(
            torch.where(near_end, self.end_settle + 1, torch.zeros_like(self.end_settle))
        )
        success = self.end_settle >= self.required_hold_steps
        expired = self.episode_length_buf >= (
            self.segment_end - self.starts + self.cfg.extra_budget_steps
        )
        timeout = success | expired
        if self.first_landing:
            expired |= self.starts + self.ref_steps >= self.segment_end + 15
            timeout = success | expired
        done = failure | timeout
        if self.training_mode:
            outcomes = [
                done.sum(),
                success.sum(),
                (expired & ~success & ~failure).sum(),
                (done & (pos > 0.45)).sum(),
                (done & (angle > 1.1)).sum(),
                (done & (qerr > 1.0)).sum(),
                (done & forbidden).sum(),
                (done & premature).sum(),
                (done & collision).sum(),
                (done & lost_flip).sum(),
                (done & early_arm).sum(),
            ]
            if self.knee_entry:
                measurements = self.knee_contacts.metrics
                outcomes.extend(
                    (done & measurements[name]).sum()
                    for name in ("wrist_support_failure", "left_knee_early", "right_knee_early")
                )
                on_current = (self.reset_phase - self.curriculum.phase).abs() < 1e-6
                outcomes.extend(((done & on_current).sum(), (success & on_current).sum()))
            self.outcome_counts += torch.stack(outcomes)
            if self.cfg.curriculum_enabled and done.any():
                self.curriculum.observe(success[done].tolist(), self.reset_phase[done].tolist())
        self.completed += int(done.sum())
        self.failed += int((done & ~success).sum())
        self.successful += int(success.sum())
        self.last_metrics = {
            "forbidden_body_force_N": forbidden_force.detach().clone(),
            "stable_hold_steps": self.end_settle.detach().clone(),
            "root_velocity_error_m_s": velocity_error.detach().clone(),
            "root_angular_velocity_error_rad_s": angular_velocity_error.detach().clone(),
            "root_speed_m_s": root_speed.detach().clone(),
            "root_angular_speed_rad_s": root_angular_speed.detach().clone(),
            "terminated": failure.detach().clone(),
            "expired": expired.detach().clone(),
            "failure_joint": (qerr > 1.0).detach().clone(),
            "root_error_m": pos.detach().clone(),
            "orientation_error_rad": angle.detach().clone(),
            "joint_rmse_rad": qerr.sqrt().detach().clone(),
            "success": success.detach().clone(),
            "left_swing_seen": self.left_swing_seen.clone(),
            "foot_force_N": forces[:, :2].detach().clone(),
            "failure_orientation": (angle > 1.1).detach().clone(),
            "failure_root": (pos > 0.45).detach().clone(),
            "failure_forbidden_contact": forbidden.detach().clone(),
            "premature_advance": premature.detach().clone(),
            "premature_arm_contact": early_arm.detach().clone(),
            "foot_advance_m": foot_advance.detach().clone(),
            "gripper_collision": collision.detach().clone(),
            "lost_flip": lost_flip.detach().clone(),
            "gripper_error_rad": ge.abs().detach().clone(),
            "gripper_speed_rad_s": gv.abs().detach().clone(),
            "gripper_clearance_m": clearance.detach().clone(),
            "gate_allowed": self.gate_allowed.detach().clone(),
            "gripper_ready": ready.detach().clone(),
            "assumed_prerequisite": self.assumed_prerequisite.detach().clone(),
            "reset_frame": self.starts.detach().clone(),
            "reference_frame": i.detach().clone(),
            "root_pose": torch.cat([local_root, d.root_link_quat_w], dim=-1).detach().clone(),
            "joint_pos": d.joint_pos[:, self.joint_ids].detach().clone(),
            "joint_vel": d.joint_vel[:, self.joint_ids].detach().clone(),
            "foot_reference_error_m": torch.linalg.vector_norm(
                self.site_positions()[:, :2]
                - self.scene.env_origins[:, None, :]
                - self.ref["site_pos"][i, :2],
                dim=-1,
            )
            .detach()
            .clone(),
            "trunk_tilt_rad": torch.acos((-d.projected_gravity_b[:, 2]).clamp(-1, 1))
            .detach()
            .clone(),
            "torque_ratio": (
                d.applied_torque[:, self.joint_ids].abs()
                / d.joint_effort_limits[:, self.joint_ids].clamp(min=1e-6)
            )
            .amax(-1)
            .detach()
            .clone(),
        }
        if self.knee_entry:
            self.last_metrics.update(self.knee_contacts.metrics)
        return failure, timeout

    def _get_rewards(self):
        i, pos, angle, qerr = self._measure()
        if self.knee_entry:
            return self.knee_reward.compute(i, pos, angle, qerr)
        d = self.robot.data
        qvel = (d.joint_vel[:, self.joint_ids] - self.target_joint_velocities(i)).square().mean(-1)
        mask = self.ref["contact_mask"][i]
        distance = (
            (self.site_positions() - self.scene.env_origins[:, None, :] - self.ref["site_pos"][i])
            .square()
            .sum(-1)
        )
        # Body-level force detection cannot distinguish two contact sites on one forearm.
        force = torch.linalg.vector_norm(self.support_forces(), dim=-1)
        contact = (torch.exp(-distance / 0.0025) * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        actual = ((force > 3).float() * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        smooth = (self.actions - self.previous_actions).square().mean(-1)
        torque = d.applied_torque[:, self.joint_ids].square().mean(-1)
        ge, gv, clearance, up = self.gripper_state()
        imitation_weight = 1.0 if self.cfg.reward_stage == "prior" else 0.35
        gripper_score = (1 - ge.abs() / 1.309).clamp(0, 1)
        forearm_orientation = torch.exp(-up.square() / 0.12) * self.hold_mask[i].float()
        flip_weight = 0.0 if self.balance_only else 1.0
        target_linear, target_angular = self.target_root_velocities(i)
        linear_velocity_error, angular_velocity_error = velocity_tracking_errors(
            d.root_link_lin_vel_w, d.root_ang_vel_w, target_linear, target_angular
        )
        linear_velocity_score = tolerant_velocity_reward(
            linear_velocity_error, self.cfg.linear_velocity_reward_tolerance
        )
        angular_velocity_score = tolerant_velocity_reward(
            angular_velocity_error, self.cfg.angular_velocity_reward_tolerance
        )
        reward = (
            imitation_weight * torch.exp(-qerr / 0.15)
            + 2.0 * torch.exp(-pos.square() / 0.04)
            + 2.0 * linear_velocity_score
            + 0.5 * angular_velocity_score
            + 0.5 * torch.exp(-angle.square() / 0.25)
            + imitation_weight * 0.1 * torch.exp(-qvel / 10)
            + flip_weight
            * (
                1.5 * gripper_score
                + 0.6 * torch.exp(-ge.square() / 0.01 - gv.square() / 0.0625)
                + 0.3 * forearm_orientation
            )
            + contact
            + 0.3 * actual
            - 0.02 * smooth
            - 0.00005 * torque
        ) * self.step_dt
        if self.first_landing:
            # Give feedback during swing as well as contact, using the same FK reference.
            moving = (i > self.flip_end_frame) & self.gate_allowed
            reward += 2.0 * self.step_dt * moving * torch.exp(-distance[:, 0] / 0.01)
        remaining = (
            self.segment_end - self.starts + self.cfg.extra_budget_steps - self.episode_length_buf
        )
        reward += (
            completion_bonus(remaining, self.step_dt) * self.last_metrics["success"].float()
            - self.reset_terminated.float()
        )
        reward -= 0.5 * (self.reset_time_outs & ~self.last_metrics["success"]).float()
        self.extras["log"] = {
            "Tracker/root_velocity_error_m_s": linear_velocity_error.mean(),
            "Tracker/root_angular_velocity_error_rad_s": angular_velocity_error.mean(),
            "RewardRate/linear_velocity_tracking": 2.0 * linear_velocity_score.mean(),
            "RewardRate/angular_velocity_tracking": 0.5 * angular_velocity_score.mean(),
            "Episodes/success_fraction": self.outcome_counts[1].float()
            / self.outcome_counts[0].clamp(min=1),
            "Episodes/timeout_fraction": self.outcome_counts[2].float()
            / self.outcome_counts[0].clamp(min=1),
            "Tracker/root_speed_m_s": torch.linalg.vector_norm(
                d.root_link_lin_vel_w, dim=-1
            ).mean(),
            "Tracker/gripper_speed_rad_s": gv.abs().mean(),
            "Tracker/root_error_m": pos.mean(),
            "Tracker/joint_rmse_rad": qerr.sqrt().mean(),
            "Tracker/reference_contact_score": contact.mean(),
            "Tracker/gripper_error_rad": ge.abs().mean(),
            "Tracker/gate_ready_fraction": self.gate_allowed.float().mean(),
            "Tracker/gripper_clearance_min_m": clearance.min(),
            "Curriculum/initial_phase": torch.tensor(self.curriculum.phase, device=self.device),
        }
        return reward

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)
        if self.evaluation_start_phase is not None:
            phase = self.evaluation_start_phase
            self.starts[env_ids] = self.segment_start + round(
                phase * (self.segment_end - self.segment_start)
            )
            self.reset_phase[env_ids] = phase
        elif self.use_curriculum and self.cfg.curriculum_enabled:
            phase = self.curriculum.phase
            if self.knee_entry:
                push_phase = None
                assisted = self.cfg.knee_support_rule == "assisted-push"
                if self.cfg.knee_support_rule in ("push-off", "assisted-push"):
                    push_phase = (self.knee_contacts.push_start - self.segment_start) / (self.segment_end - self.segment_start)
                phases = knee_training_phases(env_ids, phase, self.curriculum.step, push_phase, assisted=assisted)
                frames = (phases * (self.segment_end - self.segment_start)).round().long()
                self.starts[env_ids] = self.segment_start + frames
                self.reset_phase[env_ids] = phases.float()
            else:
                self.starts[env_ids] = self.segment_start + round(phase * (self.segment_end - self.segment_start))
                self.reset_phase[env_ids] = phase
        elif self.cfg.random_start:
            self.starts[env_ids] = torch.randint(
                self.segment_start,
                max(self.segment_start + 1, self.segment_end - 10),
                (n,),
                device=self.device,
            )
            self.reset_phase[env_ids] = (self.starts[env_ids] - self.segment_start) / max(
                1, self.segment_end - self.segment_start
            )
        else:
            self.starts[env_ids] = self.segment_start
            self.reset_phase[env_ids] = 0
        if self.knee_entry:
            self.knee_contacts.reset(env_ids)
            self.knee_reward.reset(env_ids)
        self.ref_steps[env_ids] = 0
        if self.cfg.knee_transfer_guide:
            self.reference_wait_steps[env_ids] = 0
            self.guided_targets.reset(env_ids)
        self.gate_settle[env_ids] = 0
        self.end_settle[env_ids] = 0
        self.left_swing_seen[env_ids] = False
        self.assumed_prerequisite[env_ids] = self.starts[env_ids] >= self.approach_barrier
        self.gate_latched[env_ids] = self.assumed_prerequisite[env_ids]
        self.gate_allowed[env_ids] = self.assumed_prerequisite[env_ids]
        if self.balance_only:
            self.gate_allowed[env_ids] = True
        i = self.starts[env_ids]
        pose = torch.cat(
            [self.ref["root_pos"][i] + self.scene.env_origins[env_ids], self.ref["root_quat"][i]],
            dim=-1,
        )
        # Isaac velocity setter expects root COM linear velocity; reference is link origin.
        offset = quat_apply(pose[:, 3:7], self.robot.data.body_com_pos_b[env_ids, 0])
        angular = self.ref["root_ang_vel"][i]
        velocity = torch.cat(
            [self.ref["root_lin_vel"][i] + torch.cross(angular, offset, dim=-1), angular], dim=-1
        )
        q = self.robot.data.default_joint_pos[env_ids].clone()
        qd = torch.zeros_like(q)
        q[:, self.joint_ids] = self.ref["joint_pos"][i]
        qd[:, self.joint_ids] = self.ref["joint_vel"][i]
        self.robot.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(velocity, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
        self.targets[env_ids] = self.ref["joint_pos"][i]
        self.robot.set_joint_position_target(
            self.targets[env_ids], joint_ids=self.joint_ids, env_ids=env_ids
        )
        self.actions[env_ids] = 0
        self.previous_actions[env_ids] = 0
        self.history_steps[env_ids] = -1

    def reference_pd_action(self):
        """Diagnostic only. Policy actions do not use this reference baseline."""
        i = (self.frames() + 1).clamp(max=self.segment_end)
        return (self.ref["joint_pos"][i] - self.nominal) / self.cfg.action_scale
