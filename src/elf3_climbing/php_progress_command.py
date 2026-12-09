"""Single-route, progress-locked reference command for PHP student distillation.

Fixes the structural hidden-variable issues in time-indexed distillation:
  1. Restricts resets to canonical route_0 by default (no 4-route timing ambiguity).
  2. Advances reference phase using robot progress (x, z) inside a bounded local
     window, so the frozen teacher always labels the robot's actual spatial state
     instead of getting masked out (which_motion = -1) when timing drifts.
  3. Compresses long stationary pauses in the reference so the student is not
     forced to guess when a 1.5-2.2 s stand-still ends.
"""
from __future__ import annotations

import os
import torch
from wbt_training.config_values.motion_command import PhpMotionCommand

from .php_dynamic_sampling import FailureRateSampler

ROUTE0_LEN = 2735


class ProgressLockedCommand(PhpMotionCommand):
    phase_names = ("ground", "entry_approach", "entry_top", "high1", "trough", "high2", "exit", "landing")

    def setup(self):
        super().setup()
        if self._expert_balancing_active():
            raise ValueError("ProgressLockedCommand requires single-teacher ELF3 motion buffer")
        self.single_route = os.getenv("ELF3_SINGLE_ROUTE", "1") == "1"
        self.progress_lock = os.getenv("ELF3_PROGRESS_LOCK", "0") == "1"

        ends = torch.where(self.motion.motion_ends)[0] + 1
        self.route0_end = int(ends[0].item())
        active_total = self.route0_end if self.single_route else self.motion.time_step_total

        cfg = self.motion_cfg
        self.adaptive_timesteps_sampler = FailureRateSampler(
            active_total,
            self.device,
            round(1 / self._env.dt),
            cfg.adaptive_kernel_size,
            cfg.adaptive_lambda,
            cfg.adaptive_uniform_ratio,
            cfg.adaptive_alpha,
        )
        self.step_mass = torch.full_like(self.time_steps, cfg.adaptive_alpha, dtype=torch.float32)

        # Precompute reference root (x, z) and stationary-pause mask for smooth progress locking
        root_pos = self.motion._body_pos_w[:, self._root_body_index_in_motion]
        self.ref_x_all = root_pos[:, 0].contiguous()
        self.ref_z_all = root_pos[:, 2].contiguous()
        # Detect frames where root moves < 0.08 m/s (long stand-still pauses)
        dx = torch.diff(self.ref_x_all, prepend=self.ref_x_all[:1]).abs() * 50.0
        dz = torch.diff(self.ref_z_all, prepend=self.ref_z_all[:1]).abs() * 50.0
        self.is_pause_frame = (dx + dz) < 0.08

        edges = self.ref_x_all.new_tensor((-0.35, 0.03, 1.52, 3.0, 3.62, 5.12, 6.63))
        self.frame_phases = torch.bucketize(self.ref_x_all, edges, right=True)
        self.reset_counts = torch.zeros(len(self.phase_names), dtype=torch.long, device=self.device)
        self.win_offsets = torch.arange(-3, 9, dtype=torch.long, device=self.device)  # [-3, +8]

        print(
            f"ProgressLockedCommand: single_route={self.single_route} (len={active_total}), "
            f"progress_lock={self.progress_lock}",
            flush=True,
        )

    def reset(self, env_ids):
        super().reset(env_ids)
        if not self._env.is_evaluating:
            ids = self._ensure_index_tensor(env_ids)
            if ids.numel():
                if self.single_route:
                    self.time_steps[ids] = self.time_steps[ids].clamp(0, self.route0_end - 2)
                phases = self.frame_phases[self.time_steps[ids]]
                self.reset_counts.scatter_add_(0, phases, torch.ones_like(phases))

    def step(self):
        # Record before super().step() advances by +1
        if not self._env.is_evaluating and self.progress_lock:
            t_prev = self.time_steps.clone()
            origins = self._env.simulator.scene.env_origins
            robot_root = self._env.simulator.robot_root_states[:, :3] - origins
            rx = robot_root[:, 0:1]
            rz = robot_root[:, 2:3]

            # Candidate frames in [t_prev - 3, t_prev + 8], clamped inside active route
            hi_limit = (self.route0_end - 1) if self.single_route else (self.motion.time_step_total - 1)
            cand = (t_prev[:, None] + self.win_offsets[None, :]).clamp(0, hi_limit)
            # Prevent crossing clip boundaries when multi-route
            if not self.single_route:
                clip_end = self.motion.motion_ends[cand]
                # keep candidates at or before any clip end
                cand = torch.where(clip_end, t_prev[:, None], cand)

            cx = self.ref_x_all[cand]
            cz = self.ref_z_all[cand]
            # Spatial distance + mild forward preference + nudge past stationary pause frames
            spatial_err = (cx - rx).abs() + 0.6 * (cz - rz).abs()
            step_delta = (self.win_offsets[None, :].float() - 1.0).abs() * 0.008
            pause_penalty = self.is_pause_frame[cand].float() * 0.03
            score = spatial_err + step_delta + pause_penalty
            best_idx = score.argmin(dim=1)
            target_t = cand.gather(1, best_idx[:, None]).squeeze(1)

            # Set time_steps to target_t - 1 so super().step()'s += 1 lands on target_t
            self.time_steps.copy_((target_t - 1).clamp(min=0))

        super().step()

        if not self._env.is_evaluating:
            obs_ts = self.time_steps.clamp(0, self.adaptive_timesteps_sampler.motion_time_step_total - 1)
            self.adaptive_timesteps_sampler.observe(obs_ts, self.step_mass)
