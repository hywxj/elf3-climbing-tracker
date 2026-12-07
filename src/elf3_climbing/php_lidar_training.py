"""PHP distillation preset and a separate frozen-teacher LiDAR evaluation."""
from dataclasses import replace
import json
import os
from pathlib import Path

import torch
from wbt_training.utils.student_teacher import PhpDistillationPPO

from .php_upstream_robot import configure as configure_robot
from .php_lidar_student import RANGE_SHAPE


def forward_command(env):
    """Straight course operator command. No reference phase or terrain enters here."""
    command = torch.zeros((env.num_envs, 15), device=env.device)
    command[:, 1] = 1
    return command


def configure(cfg, **kwargs):
    groups = dict(cfg.observation.groups)
    depth = groups["depth_camera"]
    term = replace(depth.terms["depth_cam"], func="elf3_climbing.php_lidar_obs:CourseLidar",
                   params={"terrain_mesh_vertices": None, "terrain_mesh_faces": None})
    groups["depth_camera"] = replace(depth, terms={"depth_cam": term})
    teacher = groups["teacher_obs"]
    routing = replace(teacher.terms["which_motion"], params={
        "bad_motion_body_pos_body_names": ["l_ankle_x_link", "r_ankle_x_link", "l_wrist_z_link", "r_wrist_z_link"]
    })
    groups["teacher_obs"] = replace(teacher, terms={**teacher.terms, "which_motion": routing})
    actor = groups["actor_obs"]
    command = replace(actor.terms["velocity_command"], func=__name__ + ":forward_command")
    groups["actor_obs"] = replace(actor, terms={**actor.terms, "velocity_command": command})
    module = replace(cfg.algo.config.module, depth_backbone="elf3_climbing.php_lidar_student.LidarBackbone")
    algo = replace(cfg.algo, config=replace(cfg.algo.config, module=module))
    if os.getenv("ELF3_VALIDATE_LIDAR"):
        algo = replace(algo, _target_=__name__ + ".ValidateLidar")
    elif cfg.training.checkpoint:
        algo = replace(algo, _target_=__name__ + ".ResumeDistillation")
    cfg = replace(cfg, observation=replace(cfg.observation, groups=groups), algo=algo)
    return configure_robot(cfg, add_onpath_obstacle=False)


class ResumeDistillation(PhpDistillationPPO):
    def _collect_env_state(self):
        state = super()._collect_env_state()
        state["common_step_counter"] = self.env.common_step_counter
        return state

    def _restore_env_state(self, state):
        super()._restore_env_state(state)
        # Older WBT checkpoints omitted the counter used for termination thresholds.
        counter = (state or {}).get("common_step_counter", os.getenv("ELF3_PRIOR_ENV_STEPS"))
        if counter is not None:
            self.env.common_step_counter = int(counter)

    def learn(self):
        # The checkpoint iteration is the last completed update. The upstream
        # loop starts inclusively and takes a count of additional updates.
        self.current_learning_iteration += 1
        self.logging_helper.tot_timesteps = int(os.getenv("ELF3_PRIOR_SAMPLES", "0"))
        self.logging_helper.tot_time = float(os.getenv("ELF3_PRIOR_LEARN_TIME", "0"))
        print(f"Resuming at update {self.current_learning_iteration}, "
              f"num_envs={self.env.num_envs}, horizon={self.config.num_steps_per_env}, "
              f"optimizer_parameters_with_state={len(self.optimizer.state)}", flush=True)
        return super().learn(self.config.num_learning_iterations - self.current_learning_iteration)


class ValidateLidar(PhpDistillationPPO):
    @torch.inference_mode()
    def learn(self, *args, **kwargs):
        import numpy as np
        from .php_lidar_check import compare_packet

        self.policy.require_loaded_teachers()
        obs = self.env.reset_all()
        errors = []
        top_errors = []
        flat_errors = []
        edge_errors = []
        sensor = self.env.simulator.scene.sensors["height_scanner"]
        robot = self.env.simulator._robot
        torso = robot.find_bodies("torso_link")[0][0]
        lidar = self.env.observation_manager._term_instances["depth_camera"]["depth_cam"]
        previous = lidar.serial
        for step in range(70):
            _, teacher, _, frames = self._extract_groups(obs)
            if tuple(frames.shape[1:]) != RANGE_SHAPE:
                raise RuntimeError(f"Unexpected range image stack {frames.shape}")
            if step >= 15 and lidar.serial != previous:
                previous = lidar.serial
                images = frames[:, -1].cpu().numpy()
                hits = sensor.data.ray_hits_w.cpu().numpy()
                xyz = robot.data.body_pos_w[:, torso].cpu().numpy()
                quat = robot.data.body_quat_w[:, torso].cpu().numpy()
                if not errors:
                    print("RANGE_CHECK_INPUT", "valid_pixels", int((images>0).sum()), "max_m", float(images.max()),
                          "torso", xyz[0], quat[0], "teacher_center", hits[0,144],
                          "teacher_finite", int(np.isfinite(hits[...,2]).sum()), flush=True)
                errors.extend(compare_packet(*row) for row in zip(images, xyz, quat, hits))
                # Reference-only classification. Select visible horizontal terrain, excluding
                # returns from limbs and vertical risers; student images keep every return.
                selected = ((lidar.top_range == lidar.image) & (lidar.image < 100000)).view_as(frames[:,-1])
                visible = np.where(selected.cpu().numpy(), images, 0.)
                for row in zip(visible, xyz, quat, hits):
                    err = compare_packet(*row).reshape(17,17)
                    top_errors.append(err)
                    # Within 5 cm of a step, a height ray and the nearest echo can be on
                    # different decks. Report discontinuities separately from deck interiors.
                    z = row[-1][:,2].reshape(17,17)
                    patches = np.lib.stride_tricks.sliding_window_view(z,(3,3))
                    interior = np.ptp(patches,axis=(-1,-2)) < .04
                    measured = err[1:-1,1:-1]
                    flat_errors.append(measured[interior & np.isfinite(measured)])
                    edge_errors.append(measured[~interior & np.isfinite(measured)])
            action = self.policy.teacher_act(teacher)
            obs, *_ = self.env.step({"actions": action})
        errors = np.stack(errors).reshape(-1, 17, 17)
        valid = np.isfinite(errors)
        observed = errors[valid]
        if not observed.size:
            raise RuntimeError("No range-image pixels matched teacher height probes")
        result = dict(environments=self.env.num_envs, packet_samples=len(errors),
                      matched=int(valid.sum()), coverage=float(valid.mean()),
                      forward_coverage=float(valid[:,6:11,9:16].mean()), mae_m=float(observed.mean()),
                      median_m=float(np.median(observed)), p95_m=float(np.quantile(observed, .95)),
                      above_10cm=float((observed > .1).mean()))
        top = np.stack(top_errors)
        top_values = top[np.isfinite(top)]
        if not top_values.size:
            raise RuntimeError("No directly visible horizontal terrain samples")
        result.update(top_matches=int(top_values.size), top_mae_m=float(top_values.mean()),
                      top_p95_m=float(np.quantile(top_values, .95)),
                      top_coverage=float(np.isfinite(top).mean()),
                      top_forward_coverage=float(np.isfinite(top.reshape(-1,17,17)[:,6:11,9:16]).mean()))
        flat = np.concatenate(flat_errors)
        edge = np.concatenate(edge_errors)
        result.update(deck_matches=int(flat.size), deck_mae_m=float(flat.mean()) if flat.size else None,
                      edge_matches=int(edge.size), edge_mae_m=float(edge.mean()) if edge.size else None)
        print("LIVE_RANGE_HEIGHT_VALIDATION", json.dumps(result), flush=True)
        if not flat.size or result["deck_mae_m"] >= .05 or not result["top_forward_coverage"]:
            raise RuntimeError("Planar deck height comparison failed or lacked forward returns")
        Path(os.environ["ELF3_VALIDATE_LIDAR"]).write_text(json.dumps(result, indent=2))
        # This is a dedicated evaluation process; Kit teardown can hang on headless hosts.
        os._exit(0)
