"""Full platform traversal using the Contact Tracker robot and motor interface."""

import numpy as np
import torch
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

from .contact_edge import sample_height_scan, scan_axes
from .contact_motion_guidance import MotionGuidance, MotionSample
from .contact_point_actor import EDGE_OBS_DIM, HISTORY_DIM, PROPRIO_DIM, point_sensor, yaw_local
from .contact_tracker_env import ContactTrackerEnv
from .contact_traversal import GroundRelease, TraversalProgress
from .isaac_knee_entry import top_face_points


class ContactTraversalEnv(ContactTrackerEnv):
    def __init__(self, cfg, args):
        self.traversal_args = args
        self.training_perception = args.eval_geometry_rehearsal
        self.start_kind = "platform" if args.task == "down" else "ground"
        self.verify_stand = False
        self.capture_lidar_pairs = False
        self.lidar_pairs = []
        super().__init__(cfg, point_observation=True, sim_lidar=args.sim_lidar,
                         either_knee=getattr(args, "either_knee", False))
        self.progress = TraversalProgress(self.body_weight_N, self.step_dt, down=args.task == "down",
                                          scale=args.traversal_reward_scale, strict=bool(args.motion_guidance_scale))
        self.guidance = None
        if args.motion_guidance_scale or args.motion_audit:
            self.guidance = MotionGuidance(self.body_weight_N, self.step_dt, args.platform_rise,
                                           down=args.task == "down", scale=args.motion_guidance_scale or 1.,
                                           recovery_weight=args.motion_recovery_weight, stage=args.motion_stage,
                                           lift_origin=getattr(args, "lift_origin", "measured"),
                                           drive_reward=getattr(args, "drive_reward", "product"))
            self.pelvis_id = self.robot.find_bodies("waist_z_link")[0][0]
            self.foot_hulls = self.targets.new_tensor(self.foot_hull_local)
            print("Collision foot bounds in link frame", self.foot_hulls.amin(1).tolist(),
                  self.foot_hulls.amax(1).tolist(), flush=True)
        self.knee_paid = self.progress.finished.clone()
        self.release = (GroundRelease(self.body_weight_N, self.step_dt, getattr(args, "single_lift_min_forward", 0.))
                        if args.task == "up" and self.guidance else None)
        self.staged_lift = getattr(args, "lift_criterion", "legacy") == "staged"
        self.transfer_rebalance = getattr(args, "transfer_rebalance", False)
        self.near_impact = getattr(args, "near_impact", False)
        self.midclimb_start = self.knee_paid.clone()
        self.rebuilt_midclimb = self.knee_paid.clone()
        self.brace_start = self.knee_paid.clone()
        self.near_start = self.knee_paid.clone()
        self.pair_brace = getattr(args, "lidar_distill_starts", "ground") == "ground-brace"
        self.impact_peak = self.body_weight_N.new_zeros(self.num_envs)
        self.com_crossing_best = self.impact_peak.clone()
        self.knee_budget = self.body_weight_N.new_zeros(self.num_envs)
        self.peak_load = self.knee_budget.clone()
        self.rebuild_support = self.knee_budget.clone()
        self.after_success = torch.zeros_like(self.progress.hold)
        self.drive_limit_dwell = torch.zeros_like(self.targets, dtype=torch.long)
        self.geometry_rehearsal = self.knee_paid.clone()
        self.prior_targets = self.targets.clone()
        self.reset_history_pending = self.knee_paid.clone()
        self.reset_history_data = self.targets.new_zeros((self.num_envs, 4, PROPRIO_DIM))
        self.knee_bank = None
        self.near_bank = None
        self.transition_bank = None
        self.brace_bank = None
        self.brace_eval_bank = None
        if args.task == "up" and args.start_pack is not None:
            self.load_knee_bank(args.start_pack)
        if args.task == "up" and args.transition_pack is not None:
            self.load_transition_bank(args.transition_pack)
        self.mass_fraction = self.knee_contacts.mass_fraction
        upright_height = float(self.reference_np["root_pos"][0, 2]) - self.knee_contacts.floor_z
        self.progress.stand_hip.fill_(max(.70, upright_height - .12))
        self.standing_height = upright_height
        if self.guidance is not None:
            self.guidance.filtered_upright_height.fill_(upright_height)
            self.guidance.stand_pelvis.fill_(max(.44, upright_height - .38))

    def _setup_scene(self):
        super()._setup_scene()
        from pxr import Usd, UsdGeom, UsdPhysics

        bodies = self.reference_np["site_bodies"].tolist()
        permitted = {*bodies[:4], *bodies[6:8], "l_wrist_y_link", "r_wrist_y_link", "l_wrist_z_link", "r_wrist_z_link"}
        root = self.sim.stage.GetPrimAtPath("/World/envs/env_0/Robot")
        if self.traversal_args.motion_guidance_scale or self.traversal_args.motion_audit:
            from itertools import product

            cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                        UsdGeom.Tokens.guide, UsdGeom.Tokens.render], False, True)
            self.foot_hull_local = []
            for name in bodies[:2]:
                foot = self.sim.stage.GetPrimAtPath(f"{root.GetPath()}/{name}")
                bounds = [
                    cache.ComputeRelativeBound(p, foot).ComputeAlignedRange()
                    for p in Usd.PrimRange(foot, Usd.TraverseInstanceProxies())
                    if p != foot and p.HasAPI(UsdPhysics.CollisionAPI)
                ]
                bounds = [b for b in bounds if not b.IsEmpty()]
                if bounds:
                    lo = np.min([tuple(b.GetMin()) for b in bounds], axis=0)
                    hi = np.max([tuple(b.GetMax()) for b in bounds], axis=0)
                else:
                    lo, hi = self._urdf_foot_bounds(name)
                self.foot_hull_local.append(list(product(*zip(lo, hi))))
        self.forbidden_support = {}
        surface_paths = [f"/World/envs/env_.*/Platform_{i}" for i in range(len(self.reference_np["terrain_box_centers_w"]))]
        surface_paths.append("/World/ground/CollisionPlane")
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            name = prim.GetName()
            if name in permitted or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            sensor = ContactSensor(ContactSensorCfg(prim_path=f"/World/envs/env_.*/Robot/{name}",
                                                    update_period=0., history_length=0,
                                                    filter_prim_paths_expr=surface_paths))
            self.forbidden_support[name] = sensor
            self.scene.sensors[f"traversal_safety_{name}"] = sensor
        if not self.forbidden_support:
            raise RuntimeError("No filtered body-contact safety sensors could be registered")

    @staticmethod
    def _urdf_foot_bounds(name):
        import xml.etree.ElementTree as ET

        import trimesh
        from scipy.spatial.transform import Rotation

        from .paths import URDF

        link = ET.parse(URDF).find(f"./link[@name='{name}']")
        vertices = []
        for shape in link.findall("collision"):
            mesh = shape.find("./geometry/mesh")
            if mesh is None:
                raise ValueError(f"Unsupported ELF3 foot collision element on {name}")
            origin = shape.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            points = trimesh.load_mesh(URDF.parent / mesh.get("filename"), process=False).vertices
            vertices.append(Rotation.from_euler("xyz", rpy).apply(points * scale) + xyz)
        points = np.concatenate(vertices)
        return points.min(0), points.max(0)

    def load_transition_bank(self, path):
        with np.load(path, allow_pickle=False) as pack:
            if (tuple(pack["joint_names"]) != tuple(self.reference_np["joint_names"])
                    or str(pack["source"]) not in ("mujoco_motor_rollout", "physx_traversal_rollout")):
                raise ValueError("Low-pose reset source or joint order differs")
            center = self.reference_np["terrain_box_centers_w"][self.knee_contacts.upper]
            if not np.allclose(pack["terrain_center_xy"], center[:2]):
                raise ValueError("Low-pose reset uses a different ledge")
            keys = ("root_pose", "joint_pos", "joint_vel", "prev_target", "root_lin_vel_w", "root_ang_vel_w")
            self.transition_bank = {key: self.targets.new_tensor(pack[key]) for key in keys}
            if "proprio_history" in pack:
                self.transition_bank["proprio_history"] = self.targets.new_tensor(pack["proprio_history"])
            new_top = float(self.knee_contacts.top_heights[0] - self.scene.env_origins[0, 2])
            self.transition_bank["root_pose"][:, 2] += new_top - float(pack["terrain_top"])
            source = str(pack["source"])
        print("Measured low-pose reset candidates", source, len(self.transition_bank["root_pose"]), flush=True)

    def _configure_reference_geometry(self):
        args = self.traversal_args
        self.reference_np = dict(self.reference_np)
        self.source_terrain_centers = self.reference_np["terrain_box_centers_w"].copy()
        center = self.reference_np["terrain_box_centers_w"].copy()
        half = self.reference_np["terrain_box_half_sizes"].copy()
        low, high = np.argsort(center[:, 2] + half[:, 2])
        floor = center[low, 2] + half[low, 2]
        bottom = center[high, 2] - half[high, 2]
        new_top = floor + args.platform_rise
        self.deck_offset = float(new_top - center[high, 2] - half[high, 2])
        center[high, 2] = (bottom + new_top) / 2
        half[high, 2] = (new_top - bottom) / 2
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_quat(self.reference_np["terrain_box_quat_wxyz"][high], scalar_first=True)
        delta = rot.inv().apply(self.reference_np["root_pos"][0] - center[high])
        face = int(np.argmax(np.abs(delta[:2]) / half[high, :2]))
        half[high, 1 - face] = .5 * args.platform_width
        self.reference_np.update(terrain_box_centers_w=center, terrain_box_half_sizes=half)
        self.reference_manifest = dict(self.reference_manifest, platform_rise_m=args.platform_rise)

    def load_knee_bank(self, path):
        with np.load(path, allow_pickle=False) as pack:
            if tuple(pack["joint_names"]) != tuple(self.reference_np["joint_names"]):
                raise ValueError("Physical reset pack joint order mismatch")
            force = pack["student_contact_force"]
            upper = (pack["terrain_box_centers_w"][:, 2] + pack["terrain_box_half_sizes"][:, 2]).argmax()
            tops = pack["terrain_box_centers_w"][:, 2] + pack["terrain_box_half_sizes"][:, 2]
            old_top = tops[upper]
            xy = pack["terrain_box_centers_w"][upper, :2]
            if not np.allclose(xy, self.reference_np["terrain_box_centers_w"][self.knee_contacts.upper, :2]):
                raise ValueError("Physical reset pack uses a different ledge")
            if "post_knee_hold_steps" not in pack:
                raise ValueError("Use measured PhysX knee-dwell trajectories")
            valid = (pack["contact_observed"] & (force[:, 7] >= .15 * float(self.body_weight_N[0]))
                     & (pack["post_knee_hold_steps"] >= round(.20 / self.step_dt))
                     & (pack["post_floor_load_N"] < 3).all(1))
            # Hold out whole original episodes using a distinct, fixed partition.
            episodes = np.unique(pack["episode_id"][valid])
            if len(episodes) < 2:
                raise ValueError("Need at least two qualified physical reset episodes")
            holdout = np.random.default_rng(582041).permutation(episodes)[:max(1, len(episodes) // 5)]
            self.knee_bank = {}
            if self.traversal_args.near_reset_fraction:
                pelvis_id = list(pack["body_names"]).index("waist_z_link")
                hip = pack["body_pos"][:, pelvis_id, :2]
                edge, outward = self.front_approach.edge.cpu().numpy(), self.front_approach.outward.cpu().numpy()
                # The upper quarter of medians in the recorded 2300 varied
                # knee-dwell bank is near 8.5 cm inside this front face.
                sufficiently_inward = -((hip - edge) @ outward) >= .085
                self.near_bank = {}
            for name, subset in (("evaluation", holdout), ("training", np.setdiff1d(episodes, holdout))):
                mask = valid & np.isin(pack["episode_id"], subset)
                fields = ("root_pose", "joint_pos", "joint_vel", "prev_target", "root_lin_vel_w", "root_ang_vel_w")
                bank = {key: self.targets.new_tensor(pack[key][mask]) for key in fields}
                nominal = pack["nominal"]
                proprio = np.concatenate((pack["joint_pos"] - nominal, pack["joint_vel"] * .05,
                                          pack["prev_target"] - nominal, pack["root_lin_vel_b"],
                                          pack["root_ang_vel_b"] * .25, pack["projected_gravity_b"]), axis=1)
                rows = np.flatnonzero(mask)
                past = rows[:, None] - np.arange(4, 0, -1)
                safe = ((past >= 0) & (pack["episode_id"][past] == pack["episode_id"][rows, None]))
                bank["proprio_history"] = self.targets.new_tensor(np.where(safe[:, :, None], proprio[past], 0.))
                new_top = float(self.knee_contacts.top_heights[0] - self.scene.env_origins[0, 2])
                bank["root_pose"][:, 2] += new_top - old_top
                if self.near_bank is None:
                    self.knee_bank[name] = bank
                else:
                    near = sufficiently_inward[rows] & (force[rows, 2:6].sum(1) >= .15 * float(self.body_weight_N[0]))
                    if len(np.unique(pack["episode_id"][rows[near]])) < 2 or not (~near).any():
                        raise ValueError(f"Insufficient measured near-pelvis states for {name}")
                    self.near_bank[name] = {key: values[near] for key, values in bank.items()}
                    self.knee_bank[name] = {key: values[~near] for key, values in bank.items()}
            print("Physical knee reset bank", {k: len(v["root_pose"]) for k, v in self.knee_bank.items()}, flush=True)

    def _reset_idx(self, env_ids):
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        super()._reset_idx(ids)
        self.progress.reset(ids)
        if self.guidance is not None:
            self.guidance.reset(ids)
        if self.release is not None:
            self.release.reset(ids)
        self.midclimb_start[ids] = self.rebuilt_midclimb[ids] = False
        self.brace_start[ids] = self.near_start[ids] = False
        self.impact_peak[ids] = self.com_crossing_best[ids] = 0
        self.knee_paid[ids] = False
        self.knee_budget[ids] = self.peak_load[ids] = 0
        self.reset_history_pending[ids] = False
        self.rebuild_support[ids] = 0
        self.after_success[ids] = 0
        self.drive_limit_dwell[ids] = 0
        self.geometry_rehearsal[ids] = False
        geometry_fraction = self.traversal_args.geometry_rehearsal_fraction if self.training_perception else 0.
        if geometry_fraction == 1.:
            self.geometry_rehearsal[ids] = True
        elif geometry_fraction:
            self.geometry_rehearsal[ids] = torch.rand(len(ids), device=self.device) < geometry_fraction
        if self.start_kind == "ground":
            return
        if self.start_kind == "mixed":
            draw = torch.rand(len(ids), device=self.device)
            physical = draw < self.traversal_args.knee_reset_fraction
            low = draw < self.traversal_args.low_reset_fraction
            near = ((draw >= self.traversal_args.low_reset_fraction)
                    & (draw < self.traversal_args.low_reset_fraction + self.traversal_args.near_reset_fraction))
            brace = torch.zeros_like(physical)
            if self.brace_bank is not None:
                brace = (~physical & (draw < self.traversal_args.knee_reset_fraction
                                      + self.traversal_args.brace_reset_fraction))
            selected = physical | brace
            ids, low, near, brace = ids[selected], low[selected], near[selected], brace[selected]
            self.midclimb_start[ids] = ~brace
            self.brace_start[ids] = brace
            self.near_start[ids] = near
        elif self.start_kind in ("low", "near", "knee"):
            self.midclimb_start[ids] = True
            self.near_start[ids] = self.start_kind == "near"
        elif self.start_kind == "brace":
            self.brace_start[ids] = True
        if not len(ids):
            return
        self.ground_start[ids] = False
        d = self.robot.data
        state = self.targets.new_zeros((len(ids), 6))
        pose = d.root_link_state_w[ids, :7].clone()
        joints = d.joint_pos[ids][:, self.joint_ids].clone()
        velocity = joints.new_zeros(joints.shape)
        previous = joints.clone()
        if self.start_kind == "platform":
            outward, side = self.front_approach.outward, self.front_approach.side
            offset = self.targets.new_tensor([self.traversal_args.down_reset_distance, 0.])
            xy = self.front_approach.edge - offset[0] * outward
            variation = (torch.rand((len(ids), 2), device=self.device) - .5) * .05
            pose[:, :2] = xy + self.scene.env_origins[ids, :2] + variation[:, :1] * outward + variation[:, 1:] * side
            pose[:, 2] = self.knee_contacts.top_heights[ids] + self.standing_height
            turn = self.targets.new_tensor([0., 0., 0., 1.]).expand(len(ids), -1)
            pose[:, 3:7] = quat_mul(turn, pose[:, 3:7])
        else:
            if self.start_kind == "low":
                bank = self.transition_bank
            elif self.start_kind == "brace":
                bank = self.brace_eval_bank
            elif self.start_kind == "near":
                bank = self.near_bank["evaluation"]
            else:
                bank = self.knee_bank["evaluation" if self.start_kind == "knee" else "training"]
            sample = torch.randint(len(bank["root_pose"]), (len(ids),), device=self.device)
            pose = bank["root_pose"][sample].clone()
            pose[:, :3] += self.scene.env_origins[ids]
            joints, velocity = bank["joint_pos"][sample], bank["joint_vel"][sample]
            previous = bank["prev_target"][sample]
            state[:, :3], state[:, 3:] = bank["root_lin_vel_w"][sample], bank["root_ang_vel_w"][sample]
            self._queue_reset_history(ids, bank, sample)
            banks = ((low, self.transition_bank), (near, self.near_bank["training"] if self.near_bank else None),
                     (brace, self.brace_bank)) if self.start_kind == "mixed" else ()
            for replace, bank in banks:
                if bank is None or not replace.any():
                    continue
                selected = torch.randint(len(bank["root_pose"]), (int(replace.sum()),), device=self.device)
                pose[replace] = bank["root_pose"][selected]
                pose[replace, :3] += self.scene.env_origins[ids[replace]]
                joints[replace], velocity[replace] = bank["joint_pos"][selected], bank["joint_vel"][selected]
                previous[replace] = bank["prev_target"][selected]
                state[replace, :3] = bank["root_lin_vel_w"][selected]
                state[replace, 3:] = bank["root_ang_vel_w"][selected]
                self._queue_reset_history(ids[replace], bank, selected)
            state[:, :3] += torch.cross(state[:, 3:], quat_apply(pose[:, 3:7], d.body_com_pos_b[ids, 0]), dim=1)
        q, qd = d.default_joint_pos[ids].clone(), torch.zeros_like(d.default_joint_pos[ids])
        q[:, self.joint_ids], qd[:, self.joint_ids] = joints, velocity
        self.robot.write_root_pose_to_sim(pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim(state, env_ids=ids)
        self.robot.write_joint_state_to_sim(q, qd, env_ids=ids)
        self.targets[ids] = previous
        self.actions[ids] = self.previous_actions[ids] = previous - self.nominal[ids]
        self.robot.set_joint_position_target(previous, joint_ids=self.joint_ids, env_ids=ids)

    def _queue_reset_history(self, ids, bank, sample):
        self.reset_history_pending[ids] = "proprio_history" in bank
        if "proprio_history" in bank:
            self.reset_history_data[ids] = bank["proprio_history"][sample]

    def actor_state(self, raw, lidar):
        if self.traversal_args.contact_observation == "measured":
            return raw
        estimated = self._estimated_actor_state(raw, lidar)
        geometry_estimates = getattr(self.traversal_args, "eval_geometry_estimated_contacts", False)
        if self.training_perception and self.traversal_args.geometry_rehearsal_fraction and not geometry_estimates:
            estimated["contact_force"] = torch.where(self.geometry_rehearsal[:, None], raw["contact_force"],
                                                       estimated["contact_force"])
        return estimated

    def _estimated_actor_state(self, raw, lidar):
        # FK landmarks and the measured height map are available at deployment.
        # This compatibility feature estimates support and contains no simulator contact data.
        h, valid, _ = lidar
        sites = yaw_local(raw["root_quat"], raw["site_pos"] - raw["root_pos"][:, None])
        xs, ys = scan_axes(h)
        x = ((sites[..., 0] - xs[0]) / (xs[1] - xs[0])).round().long()
        y = ((sites[..., 1] - ys[0]) / (ys[1] - ys[0])).round().long()
        offsets = h.new_tensor([-1, 0, 1]).long()
        dx, dy = torch.meshgrid(offsets, offsets, indexing="ij")
        x, y = x[..., None] + dx.flatten(), y[..., None] + dy.flatten()
        inside = (x >= 0) & (x < len(xs)) & (y >= 0) & (y < len(ys))
        index = x.clamp(0, len(xs)-1) * len(ys) + y.clamp(0, len(ys)-1)
        def sample(map_grid):
            return map_grid.flatten(1).gather(1, index.flatten(1)).reshape_as(index)
        clearance = h.new_tensor([.025, .025, .045, .045, .035, .035, .065, .065])
        gap = (sites[..., 2, None] - sample(h) - clearance[None, :, None]).abs()
        gap = gap.masked_fill(~(inside & sample(valid)), torch.inf).amin(-1)
        proxy = (1. - gap / .10).clamp(0, 1) * h.new_tensor([140, 140, 45, 45, 35, 35, 75, 75])
        return dict(raw, contact_force=proxy)

    def _pre_physics_step(self, actions):
        self.prior_targets.copy_(self.targets)
        super()._pre_physics_step(actions)

    def actor_terrain(self, raw, lidar):
        if lidar is None or not self.training_perception or not self.traversal_args.geometry_rehearsal_fraction:
            return lidar
        geom_h, geom_valid = sample_height_scan(
            raw["root_pos"], raw["root_quat"], self.ref["terrain_box_centers_w"],
            self.ref["terrain_box_half_sizes"], self.ref["terrain_box_quat_wxyz"])
        if self.capture_lidar_pairs and self.common_step_counter % 8 == 0:
            from .contact_learning import encode_contact_observation

            # Pair the same proprioception before launch. A separate setting
            # allows measured brace starts to stress the occluded view.
            selected_start = self.ground_start | self.brace_start if self.pair_brace else self.ground_start
            lanes = (self.geometry_rehearsal & selected_start & ~self.milestones.airborne
                     & (self.episode_length_buf > 0)).nonzero().flatten()
            if len(lanes):
                ids = lanes[torch.randperm(len(lanes), device=self.device)[:128]]
                state = {key: value[ids] for key, value in raw.items()}
                live_scan = tuple(value[ids] for value in lidar)
                teacher_scan = geom_h[ids], geom_valid[ids], state["terrain"]
                observations = []
                live_state = (self._estimated_actor_state(state, live_scan)
                              if self.traversal_args.contact_observation == "estimated" else state)
                for state_input, scan in ((state, teacher_scan), (live_state, live_scan)):
                    base = encode_contact_observation(state_input, self.nominal_absolute)
                    core, heights = point_sensor(base, state_input, None, None, None, lidar=scan)
                    observations.append((core, heights))
                self.pending_lidar_pair = ids, observations
        return (
            torch.where(self.geometry_rehearsal[:, None, None], geom_h, lidar[0]),
            torch.where(self.geometry_rehearsal[:, None, None], geom_valid, lidar[1]),
            torch.where(self.geometry_rehearsal[:, None], raw["terrain"], lidar[2]),
        )

    def _get_observations(self):
        obs = super()._get_observations()
        pending = self.reset_history_pending
        if pending.any():
            past = self.reset_history_data[pending]
            self.point_history.states[pending, :4] = past
            obs["policy"][pending, EDGE_OBS_DIM:EDGE_OBS_DIM + HISTORY_DIM] = past.flatten(1)
            self.reset_history_pending.zero_()
        pair = getattr(self, "pending_lidar_pair", None)
        if pair is not None:
            ids, observations = pair
            past = obs["policy"][ids, EDGE_OBS_DIM:EDGE_OBS_DIM + HISTORY_DIM]
            geom, lidar = (torch.cat((core, past, scan), 1) for core, scan in observations)
            self.lidar_pairs.append((geom, lidar, self.brace_start[ids].float().mean()))
            self.pending_lidar_pair = None
        if not self.traversal_args.asymmetric_critic:
            return obs
        # Append physical support/kinematics to the critic only.
        d = self.robot.data
        com = (d.body_com_pos_w * self.mass_fraction[:, :, None]).sum(1) - self.scene.env_origins
        com_v = (d.body_com_lin_vel_w * self.mass_fraction[:, :, None]).sum(1)
        force = self.contacts.data.net_forces_w.norm(dim=2) / self.body_weight_N[:, None]
        physical = torch.cat((com, com_v, force.clamp(max=3.), d.applied_torque[:, self.joint_ids] / 200), 1)
        obs["critic"] = torch.cat((obs["policy"], physical), 1)
        return obs

    def _pressure_patch(self, name, target_surface, heights, body):
        d = self.robot.data
        view = self.support_sensors[name].contact_physx_view
        rows, xyz, nz, valid, normal = top_face_points(view.get_contact_data(dt=self.cfg.sim.dt), target_surface, heights)
        weight = torch.where(valid, normal * nz, 0.)
        load = torch.zeros_like(heights).index_add_(0, rows, weight)
        point = xyz - self.scene.env_origins[rows]
        moment = heights.new_zeros((self.num_envs, 3)).index_add_(0, rows, point * weight[:, None])
        vel = d.body_com_lin_vel_w[rows, body] + torch.cross(
            d.body_com_ang_vel_w[rows, body], xyz - d.body_com_pos_w[rows, body], dim=1)
        slip = torch.zeros_like(heights).index_add_(0, rows, weight * vel[:, :2].norm(dim=-1))
        fallback = d.body_link_pos_w[:, body] - self.scene.env_origins
        centroid = torch.where(load[:, None] > 0, moment / load[:, None].clamp_min(1e-6), fallback)
        return load, centroid, slip / load.clamp_min(1e-6)

    def _arm_traction(self, name, box, heights, route):
        view = self.support_sensors[name].contact_physx_view
        friction, point, count, start = view.get_friction_data(dt=self.cfg.sim.dt)
        count = count[:, box].long()
        offset = count.cumsum(0) - count
        rows = torch.arange(len(count), device=heights.device).repeat_interleave(count)
        index = start[rows, box].long() + torch.arange(rows.numel(), device=heights.device) - offset[rows]
        on_top = (point[index, 2] - heights[rows]).abs() < .012
        forward = (friction[index, :2] @ route) * on_top
        return torch.zeros_like(heights).index_add_(0, rows, forward)

    def motion_sample(self, *, com, root, quat, aux, source, unsafe, done, action_rate):
        d, k = self.robot.data, self.knee_contacts
        foot_ids = self.site_ids[:2]
        foot_pose = d.body_link_pos_w[:, foot_ids] - self.scene.env_origins[:, None]
        rot = d.body_link_quat_w[:, foot_ids, None].expand(-1, -1, self.foot_hulls.shape[1], -1)
        hull = foot_pose[:, :, None] + quat_apply(rot, self.foot_hulls.expand_as(rot[..., :3]))
        edge, outward, side = self.front_approach.edge, self.front_approach.outward, self.front_approach.side
        rel = hull[..., :2] - edge
        down = self.progress.down
        surface = k.lower if down else k.upper
        heights = k.floor_heights if down else k.top_heights
        clearance = hull[..., 2].amin(2) - (heights - self.scene.env_origins[:, 2])[:, None]
        foot_patches = [self._pressure_patch(name, surface, heights, body)
                        for name, body in zip(k.foot_names, foot_ids)]
        load, points, slip = (torch.stack(v, 1) for v in zip(*foot_patches))
        contact = points[..., :2] - edge
        if down:
            inward = (rel @ outward).amin(2)
            contact_out = contact @ outward
            lateral = (contact @ side).abs()
            margin = torch.minimum(
                torch.minimum(contact_out - .09, 1.20 - contact_out), self.front_approach.half_width - .03 - lateral)
            gap = (margin.neg()).clamp_min(0)
        else:
            inward = -(rel @ outward).amax(2)
            platform = self.ref["terrain_box_centers_w"][k.upper]
            q = quat[:, :, None].expand_as(rot)
            local_hull = quat_apply_inverse(q, hull - platform)
            half = self.ref["terrain_box_half_sizes"][k.upper, :2] - .035
            delta = local_hull[..., :2].abs().amax(2) - half
            margin = -delta.amax(2)
            gap = delta.clamp_min(0).norm(dim=-1)
        arms = [*k.arm_names, "l_wrist_y_link", "r_wrist_y_link", "l_wrist_z_link", "r_wrist_z_link"]
        patches = [self._pressure_patch(name, k.upper, k.top_heights, self.robot.body_names.index(name))
                   for name in arms]
        arm_load = torch.stack([p[0] for p in patches], 1)
        arm_slip = (arm_load * torch.stack([p[2] for p in patches], 1)).sum(1) / arm_load.sum(1).clamp_min(1e-6)
        pelvis = d.body_link_pos_w[:, self.pelvis_id] - self.scene.env_origins
        target_z = heights - self.scene.env_origins[:, 2]
        rel_foot = foot_pose - pelvis[:, None]
        heading = quat_apply(d.root_link_quat_w, root.new_tensor([1., 0., 0.]).expand_as(root))[:, :2]
        route = outward if down else -outward
        heading_error = torch.atan2(heading @ side, heading @ route)
        com_vel = (d.body_com_lin_vel_w * self.mass_fraction[:, :, None]).sum(1)
        recent_push = ((self.ref_steps - k.push_step) <= round(.16 / self.step_dt))
        recent_push &= ~self.last_metrics["wrist_forbidden"]
        approach = (self.last_metrics["front_progress_m"] / .45).clamp(0, 1)
        approach *= self.ground_start & ~self.milestones.airborne
        return MotionSample(
            clearance, inward, margin, gap, points[..., :2], slip, load,
            arm_load.sum(1), aux[:, 2:].sum(1), arm_slip,
            com[:, :2], -((com[:, :2] - edge) @ outward), -((pelvis[:, :2] - edge) @ outward),
            pelvis[:, 2] - target_z, root[:, 2] - target_z,
            -d.projected_gravity_b[:, 2], d.root_link_lin_vel_w.norm(dim=1), d.root_link_lin_vel_w[:, 2],
            source, unsafe, done, heading_error, (root[:, :2] - edge) @ side,
            -((root[:, :2] - edge) @ outward), d.root_link_lin_vel_w[:, :2] @ route,
            com_vel[:, :2] @ route, com_vel[:, 2], -(rel_foot[..., :2] @ outward), rel_foot[..., 2],
            approach, recent_push, d.root_link_ang_vel_w.norm(dim=1), action_rate,
            self.last_metrics["bilateral_braced"], self.last_metrics["takeoff_observed"],
        )

    def _get_dones(self):
        fallen, _ = super()._get_dones()
        m, k, d = self.last_metrics, self.knee_contacts, self.robot.data
        sites = self.site_positions() - self.scene.env_origins[:, None]
        foot_contacts = [k.surface_loads(name) for name in k.foot_names]
        deck = torch.stack([load for load, _ in foot_contacts], dim=1)
        knees = [k.surface_loads(name, sites[:, i+6] + self.scene.env_origins)
                 for i, name in enumerate(k.knee_names)]
        knee = torch.stack([load for load, _ in knees], dim=1)
        aux = torch.cat((m["arm_support_top_N"], knee), 1)
        floor = m["foot_ground_patch_N"]
        root = m["root_pose"][:, :3]
        com = (d.body_com_pos_w * self.mass_fraction[:, :, None]).sum(1) - self.scene.env_origins
        inward = -(com[:, :2] - self.front_approach.edge) @ self.front_approach.outward
        relative = sites[:, :2] - self.ref["terrain_box_centers_w"][k.upper]
        quat = self.ref["terrain_box_quat_wxyz"][k.upper].expand(self.num_envs, 2, 4)
        local = quat_apply_inverse(quat, relative)
        inside = (local[:, :, :2].abs() <= self.ref["terrain_box_half_sizes"][k.upper, :2] - .015).all(2)
        gap = (sites[:, :2, :2] - self.front_approach.edge) @ self.front_approach.outward
        lateral = ((sites[:, :2, :2] - self.front_approach.edge) @ self.front_approach.side).abs()
        target_region = (gap > .09) & (gap < 1.20) & (lateral < self.front_approach.half_width - .03)
        sole_quat = d.body_link_quat_w[:, self.site_ids[:2]]
        sole_up = quat_apply(sole_quat, sole_quat.new_tensor([0., 0., 1.]).expand_as(sites[:, :2]))[:, :, 2]
        knee_impact = torch.stack([load + wrong for load, wrong in knees], 1).amax(1) > 2.4 * self.body_weight_N
        accidental_contact = torch.stack(
            [sensor.data.force_matrix_w[:, 0].norm(dim=-1).sum(1)
             for sensor in self.forbidden_support.values()], 1)
        nonfoot_sum = accidental_contact.sum(1) + aux.sum(1)
        heavy_contact = accidental_contact.amax(1) > 1.6 * self.body_weight_N
        common_collision = heavy_contact
        near_hit = near_danger = impact_increment = None
        if self.near_impact:
            off_patch = torch.stack([wrong for _, wrong in foot_contacts + knees], 1).amax(1)
            near_hit = torch.maximum(accidental_contact.amax(1), off_patch) / self.body_weight_N
            near_danger = self.near_start & (near_hit >= self.traversal_args.near_danger_bw)
            heavy_contact = heavy_contact | near_danger
            grade = torch.where(near_hit >= .60, 1., torch.where(near_hit >= .15, .2, 0.))
            grade = torch.where(near_danger, 3., grade) * self.near_start
            impact_increment = (grade - self.impact_peak).clamp_min(0)
            self.impact_peak.copy_(torch.maximum(self.impact_peak, grade))
        speed = d.root_link_lin_vel_w.norm(dim=1)
        angular = d.root_link_ang_vel_w.norm(dim=1)
        vz = d.root_link_lin_vel_w[:, 2]
        upright = -d.projected_gravity_b[:, 2]
        inverted = (upright < -.18) | ((root[:, 2] - k.floor_z < .56) & (upright < .38))
        unsafe = (fallen | knee_impact | heavy_contact | inverted
                  | ((root[:, :2] - self.front_approach.edge).norm(dim=1) > 3.0))
        down = self.progress.down
        if down:
            unsafe |= (floor.amax(1) > 2.4 * self.body_weight_N) | (vz < -1.35)
            region = target_region
            target, source = floor, deck
            target_aux, source_aux = torch.zeros_like(aux), aux.sum(1)
            root_height = root[:, 2] - k.floor_z
            legs = ((gap + .10) / .30).clamp(0, 1).mean(1)
        else:
            region = inside
            target, source = deck, floor
            target_aux, source_aux = aux, torch.zeros_like(speed)
            root_height = d.root_link_pos_w[:, 2] - k.top_heights
            legs = ((inside & (deck > 12)) | (knee > .15 * self.body_weight_N[:, None])).float().mean(1)
        self.peak_load.copy_(torch.maximum(self.peak_load, deck.sum(1) / self.body_weight_N))
        early = self.episode_length_buf <= round(.12 / self.step_dt)
        rebuilding_load = knee.amax(1) if self.either_knee else knee[:, 1]
        self.rebuild_support.copy_(torch.maximum(
            self.rebuild_support, early * rebuilding_load / self.body_weight_N))
        action_rate = (self.actions - self.previous_actions).abs().mean(1).clamp(max=1)
        torque_limit = (d.applied_torque[:, self.joint_ids].abs()
                        >= .98 * d.joint_effort_limits[:, self.joint_ids])
        self.drive_limit_dwell.copy_(torch.where(torque_limit, self.drive_limit_dwell + 1, 0))
        unsafe_drive = (self.drive_limit_dwell >= round(.10 / self.step_dt)).any(1)
        planted = motion = candidate = None
        if self.guidance is not None:
            motion = self.motion_sample(com=com, root=root, quat=quat, aux=aux,
                                        source=source.sum(1) + source_aux, unsafe=unsafe,
                                        done=m["expired"] | unsafe, action_rate=action_rate)
        if self.progress.strict:
            region &= motion.landing_margin >= 0
            # Use the load at legitimate surface contact points, including wrists.
            target = motion.foot_load
            nonfoot_sum = accidental_contact.sum(1) + motion.arm_load + motion.knee_load
        foothold_ready = None
        split_event = torch.zeros_like(unsafe)
        split_observed = split_event
        if self.release is not None:
            clear_floor = motion.clearance + self.traversal_args.platform_rise
            supported_push = (motion.recent_push & m["bilateral_braced"] & ~unsafe
                              & (m["arm_support_top_N"] > 3.).all(1))
            split_event = self.release.step(clear_floor, m["foot_ground_load_N"], deck, supported_push, inward)
            split_observed = self.release.observed.clone()
            supported_knee = knee.amax(1) >= .15 * self.body_weight_N
            two_feet_rebuilt = (motion.foot_load >= .10 * self.body_weight_N[:, None]).all(1)
            self.rebuilt_midclimb |= self.midclimb_start & early & ~unsafe & (supported_knee | two_feet_rebuilt)
            if self.staged_lift:
                foothold_ready = split_observed | m["takeoff_observed"] | self.rebuilt_midclimb
        terms, success = self.progress.step(
            target_feet=target, source_feet=source, target_aux=target_aux, source_aux=source_aux,
            leg_inside=legs, foot_region=region.all(1), inward=inward,
            near_edge=(1 - (inward - .15).abs() / .75).clamp(0, 1), root_above_target=root_height,
            speed=speed, angular_speed=angular, vz=vz, upright=upright, sole_up=sole_up,
            nonfoot=nonfoot_sum, unsafe=unsafe, slip=m["foot_ground_slip_m_s"].mean(1) * ~m["push_observed"],
            action_rate=action_rate, rise=self.traversal_args.platform_rise,
            pelvis_ready=None if motion is None else motion.pelvis_height >= self.guidance.stand_pelvis - .02,
            unsafe_drive=unsafe_drive,
        )
        baseline_terms = terms.copy()
        if motion is not None:
            motion = motion._replace(done=motion.done | (success & ~torch.full_like(success, self.verify_stand)))
            first_physical_sample = self.guidance.first.clone() if self.transfer_rebalance else None
            guided, planted = self.guidance.step(motion, foothold_ready=foothold_ready,
                                                  withhold_crossing=self.near_start if self.near_impact else None)
            candidate = {key: terms[key] for key in ("finish", "stability", "time", "safety")}
            candidate["time"] = candidate["time"] * ~self.progress.finished
            candidate.update(guided)
            if self.transfer_rebalance:
                over_edge = (motion.com_inward / .20).clamp(0, 1)
                loaded_support = ((motion.arm_load + motion.knee_load) > .15 * self.body_weight_N)
                over_edge *= loaded_support & ~unsafe
                candidate["com_crossing"] = (over_edge - self.com_crossing_best).clamp_min(0) * ~first_physical_sample
                self.com_crossing_best.copy_(torch.maximum(self.com_crossing_best, over_edge))
                candidate["first_release"] = split_event.float()
                candidate["ground_first_release"] = 3. * (split_event & self.ground_start & m["walked_to_edge"])
            if self.near_impact:
                candidate["near_collision"] = -impact_increment
            if self.traversal_args.motion_guidance_scale:
                terms = candidate
        old = m["reward"]
        if down:
            old = torch.zeros_like(old)
            knee_hold_bonus = ground_knee_bonus = paid_dwell = torch.zeros_like(old)
        else:
            knee_event = m["knee_reached"]
            knee_hold_bonus = 5 * knee_event * ~self.knee_paid
            ground_knee_bonus = 10 * m["success"] * ~self.knee_paid
            old = old - self.knee_paid * (5 * knee_event + 10 * m["success"])
            if self.transfer_rebalance:
                new_hold_bonus = 2 * knee_event * ~self.knee_paid * ~planted.any(1)
                old = old - knee_hold_bonus - .5 * ground_knee_bonus + new_hold_bonus
                knee_hold_bonus = new_hold_bonus
                ground_knee_bonus = .5 * ground_knee_bonus
            self.knee_paid |= knee_event
            dwell = 5 * self.step_dt * m["knee_contact"] * m["takeoff_observed"]
            if self.transfer_rebalance:
                paid_dwell = torch.minimum(.6 * dwell, (1.2 - self.knee_budget).clamp_min(0))
            else:
                paid_dwell = torch.minimum(dwell, (2.5 - self.knee_budget).clamp_min(0))
            old = old - dwell + paid_dwell
            self.knee_budget += paid_dwell
        self.extras["log"] = {f"Reward/{key}": value.mean() for key, value in terms.items()}
        self.extras["log"]["Reward/contact_tracker"] = old.mean()
        if not down:
            self.extras["log"].update({
                "KneeReward/dwell": paid_dwell.mean(),
                "KneeReward/hold_milestone": knee_hold_bonus.float().mean(),
                "KneeReward/ground_milestone": ground_knee_bonus.float().mean(),
            })
        self.extras["log"]["Task/stand_s"] = (self.progress.hold * self.step_dt).mean()
        raw_target = self.nominal + self.actions
        clamped = raw_target.clamp(self.limits[..., 0], self.limits[..., 1])
        tracking = (self.targets - d.joint_pos[:, self.joint_ids]).abs()
        self.extras["log"]["Control/joint_limit_fraction"] = ((raw_target - clamped).abs() > 1e-6).float().mean()
        self.extras["log"]["Control/rate_limit_fraction"] = (
            (clamped - self.prior_targets).abs() > self.target_rates * self.step_dt + 1e-6).float().mean()
        self.extras["log"]["Control/torque_at_limit"] = torque_limit.float().mean()
        self.extras["log"]["Control/target_error_rad"] = tracking.mean()
        if planted is not None:
            guidance = self.guidance
            stats = {
                "heading_error_deg": motion.heading_error.abs().rad2deg(),
                "com_forward_m_s": motion.com_forward, "com_up_m_s": motion.com_upward,
                "torso_forward_m_s": motion.torso_forward,
                "pelvis_inside_m": motion.pelvis_inward, "pelvis_retreat_m": guidance.retreat,
                "arm_load_bw": guidance.filtered[:, 2], "knee_load_bw": guidance.filtered[:, 3],
                "arm_unload_ratio": 1 - guidance.filtered[:, 2], "knee_unload_ratio": 1 - guidance.filtered[:, 3],
                "arm_slip_m_s": motion.arm_slip, "feet_load_bw": guidance.filtered[:, :2].sum(1),
                "left_clearance_m": motion.clearance[:, 0], "right_clearance_m": motion.clearance[:, 1],
                "left_inside_m": motion.inward[:, 0], "right_inside_m": motion.inward[:, 1],
                "left_target_load_n": motion.foot_load[:, 0], "right_target_load_n": motion.foot_load[:, 1],
                "body_transfer": guidance.body_transferred, "first_foot": planted.any(1),
                "both_feet": planted.all(1), "stall_s": guidance.stall_time,
                "stalled": guidance.failed, "recovery_attempt": guidance.tried_recovery,
                "recovery_success": guidance.recovered, "unsafe_overload": unsafe_drive,
                "dangerous_impact": knee_impact | heavy_contact, "completed": self.progress.finished,
                "lift_single": split_observed, "lift_double": m["takeoff_observed"],
            }
            if self.traversal_args.motion_audit:
                arms = [*k.arm_names, "l_wrist_y_link", "r_wrist_y_link", "l_wrist_z_link", "r_wrist_z_link"]
                route = self.front_approach.outward * (1. if down else -1.)
                impulse = sum(self._arm_traction(name, k.upper, k.top_heights, route) for name in arms)
                stats["arm_forward_impulse_n_s"] = impulse * self.step_dt
            if self.near_impact:
                stats["near_collision_load_bw"] = near_hit * self.near_start
                stats["near_dangerous_collision"] = near_danger
            self.extras["log"].update({f"Motion/{key}": value.float().mean() for key, value in stats.items()})
        self.after_success += self.progress.finished.long()
        verified = self.progress.hold * self.step_dt >= 3. - 1e-6
        finish = self.after_success * self.step_dt >= 2. + self.step_dt - 1e-6 if self.verify_stand else success
        expired = m["expired"] | finish
        stall_fail = self.guidance.failed if self.progress.strict else torch.zeros_like(success)
        m.update(reward=old + sum(terms.values()), reward_terms=dict(terms, contact_tracker=old),
                 success=success, terminated=unsafe | stall_fail, stand_verified=verified,
                 stand_hold_s=self.progress.hold * self.step_dt, target_foot_n=target, deck_foot_n=deck,
                 ground_foot_n=floor, knee_impact=knee_impact, root_lin_vel_w=d.root_link_lin_vel_w.clone(),
                 root_ang_vel_w=d.root_link_ang_vel_w.clone(), drive_target=self.targets.clone(),
                 support_aux_n=aux, com_pos=com,
                 complete_ground=success & self.ground_start, inward=inward, applied_torque=d.applied_torque[:, self.joint_ids],
                 unsafe_torso=inverted | fallen, unsafe_collision=heavy_contact, common_collision=common_collision,
                 near_collision_event=near_danger if self.near_impact else torch.zeros_like(heavy_contact),
                 near_start=self.near_start.clone() if self.near_impact else self.near_start,
                 knee_rebuilt=self.rebuild_support >= .15,
                 lift_single=split_observed, lift_double=m["takeoff_observed"],
                 early_bilateral_feet=early & (deck > .08 * self.body_weight_N[:, None]).all(1),
                 drive_saturation=torque_limit.float().mean(1))
        if motion is not None:
            m.update(motion=motion, success_first=planted.any(1), success_both=planted.all(1),
                     body_transfer=guidance.body_transferred.clone(), stalled=guidance.failed.clone(),
                     peak_stall_s=guidance.peak_stall.clone(), physical_stats=stats,
                     recovery_attempt=guidance.tried_recovery.clone(), recovery_success=guidance.recovered.clone(),
                     knee_dwell_reward=paid_dwell, knee_hold_reward=knee_hold_bonus, ground_knee_reward=ground_knee_bonus,
                     foothold_ready=torch.ones_like(unsafe) if foothold_ready is None else foothold_ready,
                     baseline_reward=old + sum(baseline_terms.values()),
                     guided_reward=old + sum(candidate.values()), guided_terms=candidate)
        return unsafe | stall_fail, expired
