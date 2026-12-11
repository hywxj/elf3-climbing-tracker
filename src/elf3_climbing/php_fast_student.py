"""Fast elevation-map student architecture, training preset and free-termination evaluator."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import torch
from torch import nn
from holosoma.managers.termination.terms.wbt import BadTrackingZOnly
from wbt_training.utils.student_teacher import PhpDistillationPPO

from .php_lidar_training import ResumeDistillation, configure as configure_base
from .php_rolling_map import MAP_SHAPE
from .php_student_starts import EvaluateStarts, EvaluationCommand


# Geometric phase windows by reference root x (m), compatible with ALL routes (route 0..3)
# and covering both descents (high2 -> exit and exit -> landing).
PHASE_X_WINDOWS = (
    (-0.45, 0.45),   # 1: entry_rise (0.40 m)
    (1.05, 1.95),    # 2: high1_ascent (1.00 m)
    (3.15, 4.05),    # 3: high2_ascent (1.00 m)
    (2.55, 3.15),    # 4: high1_descent (to 0.50 m trough)
    (4.65, 6.85),    # 5: high2_descent + exit_descent (to landing)
)
PHASES = ("rest", "entry_rise", "high1_ascent", "high2_ascent", "high1_descent", "high2_descent")


class ElevationMapBackbone(nn.Module):
    """Lightweight 2D CNN encoder for the (2, 26, 16) rolling elevation map."""

    def __init__(self, scandots_output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(MAP_SHAPE[0], 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 7 * 4, scandots_output_dim),
            nn.ELU(),
        )

    def forward(self, elev_map: torch.Tensor) -> torch.Tensor:
        return self.encoder(elev_map.float())


class FastElevationStudent(ResumeDistillation):
    """GPU-resident elevation-map distillation with phase-weighted DAgger."""

    def _build_storage(self):
        super()._build_storage()
        self.storage.register("teacher_phase", dtype=torch.long)
        self.storage.register("not_pause", dtype=torch.float)
        cmd = self.env.command_manager.get_state("motion_command")
        total = cmd.motion.time_step_total
        ref_x = cmd.motion._body_pos_w[:, cmd._root_body_index_in_motion, 0]
        phases = torch.zeros(total, dtype=torch.long, device=self.device)
        for idx, (x_lo, x_hi) in enumerate(PHASE_X_WINDOWS, start=1):
            phases[(ref_x >= x_lo) & (ref_x <= x_hi)] = idx
        self.teacher_phase = phases
        raw_weights = os.getenv("ELF3_PHASE_WEIGHTS", "1.0,1.0,1.0,1.0,1.0,1.0")
        weights = tuple(float(v) for v in raw_weights.split(","))
        assert len(weights) == len(PHASES), f"Expected {len(PHASES)} phase weights, got {weights}"
        self.phase_weights = torch.tensor(weights, device=self.device)
        self.entry_ppo_gate = float(os.getenv("ELF3_ENTRY_PPO_GATE", "1.0"))
        self.max_ppo_coef = float(os.getenv("ELF3_MAX_PPO_COEF", "0.70"))
        print(
            f"FastElevationStudent phase_weights={weights}, entry_ppo_gate={self.entry_ppo_gate}, "
            f"max_ppo_coef={self.max_ppo_coef}",
            flush=True,
        )

        # Mask out TRUE stand-still pause frames (both root AND joints motionless)
        # so imitation never reinforces freezing, while keeping vertical leg lifts
        # (like the 40 cm entry step where root_vxy ~ 0.03 m/s but knee/hip move fast!).
        root_v = cmd.motion._body_lin_vel_w[:, cmd._root_body_index_in_motion, :2].norm(dim=-1)
        joint_max_v = cmd.motion._joint_vel[:, cmd.motion._joint_indexes].abs().max(dim=-1).values
        still = ((root_v < 0.06) & (joint_max_v < 0.25)).cpu().tolist()
        not_pause = torch.ones(total, dtype=torch.float32, device=self.device)
        i = 0
        masked_count = 0
        while i < total:
            if still[i]:
                j = i
                while j < total and still[j]:
                    j += 1
                if j - i >= 20:
                    end_mask = max(i, j - 10)
                    not_pause[i:end_mask] = 0.0
                    masked_count += end_mask - i
                i = j
            else:
                i += 1
        self.not_pause_table = not_pause
        print(f"DAgger pause mask: zero-weighted {masked_count}/{total} stand-still frames", flush=True)

    def learn(self):
        if getattr(self, "_loaded_student", False):
            return super().learn()
        print(
            f"FastElevationStudent: envs={self.env.num_envs}, horizon={self.config.num_steps_per_env}, "
            f"warmup={self.config.distillation_warmup_steps}, dagger_end={self.config.dagger_end_epoch}, "
            f"depth_shape={self.depth_shape}",
            flush=True,
        )
        return PhpDistillationPPO.learn(self)

    def load(self, path):
        result = super().load(path)
        self._loaded_student = path is not None
        return result

    def _update_ppo_gate_stats(self, student_mean, teacher_actions):
        super()._update_ppo_gate_stats(student_mean, teacher_actions)
        cmd = self.env.command_manager.get_state("motion_command")
        self.storage["teacher_phase"][self.storage.step].copy_(self.teacher_phase[cmd.time_steps])
        self.storage["not_pause"][self.storage.step].copy_(self.not_pause_table[cmd.time_steps])

    def adjust_ppo_dagger_coeff(self, iteration):
        super().adjust_ppo_dagger_coeff(iteration)
        self.ppo_coef = min(self.ppo_coef, self.max_ppo_coef)

    def _update_step(self, mini_batch):
        phase = mini_batch["teacher_phase"]
        self._batch_supervision = self.phase_weights[phase] * mini_batch["not_pause"]
        # On entry_rise (phase == 1) only, keep strong DAgger supervision (low ppo_gate)
        # when entry_ppo_gate < 1.0, without changing PPO/DAgger balance on other phases.
        if "ppo_gate" in mini_batch and self.entry_ppo_gate < 1.0:
            entry_mask = (phase == 1).unsqueeze(-1)
            mini_batch["ppo_gate"] = torch.where(
                entry_mask,
                mini_batch["ppo_gate"].clamp(max=self.entry_ppo_gate),
                mini_batch["ppo_gate"],
            )
        # Avoid 0.0 * exp(inf) = NaN in upstream surrogate_per_sample while ppo_coef == 0.
        if not self._warmup_active and self.ppo_coef <= 0.0:
            return self._dagger_only_update(
                mini_batch["actor_obs"],
                mini_batch["depth_obs"],
                mini_batch["teacher_actions"],
            )
        # Guard against any rare inf/nan in critic height_scanner or GAE buffers
        if not torch.isfinite(mini_batch["critic_obs"]).all():
            mini_batch["critic_obs"] = torch.nan_to_num(mini_batch["critic_obs"], nan=0.0, posinf=2.0, neginf=-2.0)
        if not (torch.isfinite(mini_batch["returns"]).all() and torch.isfinite(mini_batch["advantages"]).all()):
            return self._dagger_only_update(
                mini_batch["actor_obs"],
                mini_batch["depth_obs"],
                mini_batch["teacher_actions"],
            )
        return super()._update_step(mini_batch)

    def _optimizer_step(self, loss):
        if not torch.isfinite(loss):
            print("WARNING: skipping non-finite loss step", flush=True)
            self.optimizer.zero_grad()
            return
        self.optimizer.zero_grad()
        loss.backward()
        if self.is_multi_gpu:
            self._reduce_parameters()
        bad_grad = False
        for p in self.policy.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                bad_grad = True
                break
        if bad_grad:
            print("WARNING: skipping non-finite gradient step", flush=True)
            self.optimizer.zero_grad()
            return
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        self.policy.project_action_std()

    def _dagger_loss_per_sample(self, student_mean, teacher_actions):
        loss = super()._dagger_loss_per_sample(student_mean, teacher_actions)
        valid = teacher_actions.ne(0.0).any(dim=-1)
        weight = self._batch_supervision * valid
        return loss * weight / weight.mean().clamp_min(0.5)

    def _post_epoch_logging(self, it, loss_dict):
        super()._post_epoch_logging(it, loss_dict)
        if it % 20 == 0:
            phase = self.storage["teacher_phase"].flatten()
            valid = self.storage["teacher_actions"].ne(0.0).any(dim=-1).flatten()
            total = torch.bincount(phase, minlength=len(PHASES))
            kept = torch.bincount(phase, weights=valid.float(), minlength=len(PHASES))
            cmd = self.env.command_manager.get_state("motion_command")
            counts = dict(zip(cmd.phase_names, cmd.reset_counts.tolist()))
            cmd.reset_counts.zero_()
            print(
                f"FAST_ELEV_STATS iter={it} valid={kept.int().tolist()}/{total.tolist()} resets={counts}",
                flush=True,
            )


class CourseSafetyTermination(BadTrackingZOnly):
    """Z-only tracking check plus course bounds and surgical 40 cm entry-stall guard."""

    def __call__(self, env, **kwargs):
        bad = super().__call__(env, **kwargs)
        origins = env.simulator.scene.env_origins
        root = env.simulator.robot_root_states[:, :3] - origins
        out_of_bounds = (root[:, 1].abs() > 1.5) | (root[:, 0] < -2.5) | (root[:, 0] > 9.5)
        # Only triggers when reference has already stepped onto the 0.40 m entry deck
        # while the robot remains stalled on the ground in front of x = 0.05 m.
        # Leaves high1 / trough / high2 / exit / landing termination completely untouched.
        cmd = env.command_manager.get_state("motion_command")
        ref = cmd.ref_pos_w - origins
        entry_stall = (
            (root[:, 0] < 0.05)
            & (ref[:, 0] >= 0.25)
            & (((ref[:, 2] - root[:, 2]) > 0.28) | ((ref[:, 0] - root[:, 0]) > 0.55))
        )
        return bad | out_of_bounds | entry_stall


class FastElevationEval(EvaluateStarts):
    """Load only student + ElevationMapBackbone on GPU for free-termination evaluation."""

    def load(self, path):
        self.checkpoint = Path(path)
        data = torch.load(path, map_location="cpu", weights_only=True)
        weights = data["model_state_dict"]
        for prefix in ("student", "depth_backbone"):
            subset = {
                k.removeprefix(prefix + "."): v
                for k, v in weights.items()
                if k.startswith(prefix + ".")
            }
            getattr(self.policy, prefix).load_state_dict(subset, strict=True)
        self.current_learning_iteration = int(data["iter"])


def _configure_elevation_obs(cfg):
    groups = dict(cfg.observation.groups)
    # 5-frame proprioception history (0.10 s) for contact/gait phase awareness
    hist = int(os.getenv("ELF3_ACTOR_HISTORY", "5"))
    groups["actor_obs"] = replace(groups["actor_obs"], history_length=hist)
    depth = groups["depth_camera"]
    term = replace(
        depth.terms["depth_cam"],
        func="elf3_climbing.php_rolling_map:RollingElevationMap",
        params={"obj_file_path": cfg.terrain.terrain_term.obj_file_path},
    )
    groups["depth_camera"] = replace(depth, terms={"depth_cam": term})
    module = replace(cfg.algo.config.module, depth_backbone=__name__ + ".ElevationMapBackbone")
    algo = replace(cfg.algo, config=replace(cfg.algo.config, module=module))
    return replace(cfg, observation=replace(cfg.observation, groups=groups), algo=algo)


def randomize_implicit_pd_gains(env, env_ids=None, **kwargs):
    """Per-joint-group implicit PD randomization covering PHP, BXI real-robot, and MuJoCo hybrid sets."""
    robot = getattr(env.simulator, "_robot", None)
    if robot is None or not hasattr(robot, "write_joint_stiffness_to_sim"):
        return
    if not hasattr(env, "_base_implicit_kp"):
        env._base_implicit_kp = robot.data.joint_stiffness.clone()
        env._base_implicit_kd = robot.data.joint_damping.clone()
        joint_names = list(getattr(robot, "joint_names", []))
        d = env._base_implicit_kp.shape[1]
        kp_lo = torch.full((1, d), 0.80, device=env.device)
        kp_hi = torch.full((1, d), 1.20, device=env.device)
        kd_lo = torch.full((1, d), 0.65, device=env.device)
        kd_hi = torch.full((1, d), 1.25, device=env.device)
        for i, name in enumerate(joint_names[:d]):
            if "waist" in name:
                kp_lo[0, i], kp_hi[0, i] = 0.85, 1.15
                kd_lo[0, i], kd_hi[0, i] = 0.70, 1.15
            elif "hip" in name or "knee" in name:
                # Covers BXI hip_z (0.77x kp) and hip_y/knee_y (1.40x kd)
                kp_lo[0, i], kp_hi[0, i] = 0.75, 1.15
                kd_lo[0, i], kd_hi[0, i] = 0.65, 1.45
            elif "ankle" in name:
                # Covers BXI soft ankles (0.61x kp, 0.55x kd) through PHP ankles (1.0x)
                kp_lo[0, i], kp_hi[0, i] = 0.55, 1.10
                kd_lo[0, i], kd_hi[0, i] = 0.50, 1.10
            elif any(k in name for k in ("shoulder", "elbow", "wrist")):
                # Covers BXI (0.56x-1.29x) through MuJoCo elbow-scheme strong arms (2.2x)
                kp_lo[0, i], kp_hi[0, i] = 0.55, 2.20
                kd_lo[0, i], kd_hi[0, i] = 0.45, 1.50
        env._dr_kp_lo, env._dr_kp_hi = kp_lo, kp_hi
        env._dr_kd_lo, env._dr_kd_hi = kd_lo, kd_hi
        print(
            f"Sim2Sim DR active: per-group implicit PD envelope "
            f"(waist/hip-knee[kd up to 1.45x]/ankle[kp 0.55-1.10]/arms[kp 0.55-2.20]), shape={tuple(env._base_implicit_kp.shape)}",
            flush=True,
        )
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    else:
        ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    n, d = ids.numel(), env._base_implicit_kp.shape[1]
    kp_s = env._dr_kp_lo + (env._dr_kp_hi - env._dr_kp_lo) * torch.rand((n, d), device=env.device)
    kd_s = env._dr_kd_lo + (env._dr_kd_hi - env._dr_kd_lo) * torch.rand((n, d), device=env.device)
    robot.write_joint_stiffness_to_sim(env._base_implicit_kp[ids] * kp_s, env_ids=ids)
    robot.write_joint_damping_to_sim(env._base_implicit_kd[ids] * kd_s, env_ids=ids)


def configure(cfg, **kwargs):
    cfg = configure_base(cfg)
    cfg = _configure_elevation_obs(cfg)

    # Progress-locked single-route command
    terms = dict(cfg.command.setup_terms)
    term = terms["motion_command"]
    motion = replace(term.params["motion_config"], use_adaptive_timesteps_sampler=True)
    terms["motion_command"] = replace(
        term,
        func="elf3_climbing.php_progress_command:ProgressLockedCommand",
        params={**term.params, "motion_config": motion},
    )

    # Optional Sim2Sim dynamics domain randomization (PD gains, 0-1 step action delay, stronger pushes)
    rand_cfg = cfg.randomization
    if os.getenv("ELF3_SIM2SIM_DR", "0") == "1":
        setup_r = dict(rand_cfg.setup_terms)
        reset_r = dict(rand_cfg.reset_terms)
        if "setup_action_delay_buffers" in setup_r:
            t_del = setup_r["setup_action_delay_buffers"]
            setup_r["setup_action_delay_buffers"] = replace(
                t_del, params={**t_del.params, "ctrl_delay_step_range": [0, 1], "enabled": True}
            )
        if "push_randomizer_state" in setup_r:
            t_push = setup_r["push_randomizer_state"]
            setup_r["push_randomizer_state"] = replace(
                t_push,
                params={**t_push.params, "max_push_vel": [0.15, 0.15, 0.08, 0.15, 0.15, 0.15], "enabled": True},
            )
        # Attach implicit PD randomization on reset (matches BXI/MuJoCo PD & contact solver gap)
        from holosoma.config_types.randomization import RandomizationTermCfg
        reset_r["randomize_implicit_pd_gains"] = RandomizationTermCfg(
            func=__name__ + ":randomize_implicit_pd_gains",
            params={"kp_range": [0.80, 1.20], "kd_range": [0.80, 1.25]},
        )
        rand_cfg = replace(rand_cfg, setup_terms=setup_r, reset_terms=reset_r)

    # Use Z-only tracking termination so timing/x lag does not kill episodes prematurely
    stop_terms = dict(cfg.termination.terms)
    if "bad_tracking" in stop_terms:
        bad = stop_terms["bad_tracking"]
        params = dict(bad.params)
        params["bad_ref_pos_threshold"] = 0.65
        params["bad_motion_body_pos_threshold"] = 0.65
        stop_terms["bad_tracking"] = replace(
            bad,
            func=__name__ + ":CourseSafetyTermination",
            params=params,
        )

    algo = replace(cfg.algo, _target_=__name__ + ".FastElevationStudent")
    return replace(
        cfg,
        command=replace(cfg.command, setup_terms=terms),
        randomization=rand_cfg,
        termination=replace(cfg.termination, terms=stop_terms),
        algo=algo,
    )


def configure_eval(cfg, **kwargs):
    cfg = configure_base(cfg)
    cfg = _configure_elevation_obs(cfg)
    terms = dict(cfg.command.setup_terms)
    terms["motion_command"] = replace(
        terms["motion_command"],
        func="elf3_climbing.php_student_starts:EvaluationCommand",
    )
    # Remove bad_tracking so evaluation reflects real reference-free deployment
    stop_terms = {k: v for k, v in cfg.termination.terms.items() if k != "bad_tracking"}
    steps = {k: v for k, v in cfg.curriculum.step_terms.items() if k != "relax_termination"}
    sim = cfg.simulator.config
    return replace(
        cfg,
        command=replace(cfg.command, setup_terms=terms),
        termination=replace(cfg.termination, terms=stop_terms),
        curriculum=replace(cfg.curriculum, step_terms=steps),
        simulator=replace(cfg.simulator, config=replace(sim, sim=replace(sim.sim, max_episode_length_s=80.0))),
        algo=replace(cfg.algo, _target_=__name__ + ".FastElevationEval"),
    )
