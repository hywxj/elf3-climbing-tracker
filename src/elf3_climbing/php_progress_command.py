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

from dataclasses import replace
import os
import torch
from wbt_training.config_values.motion_command import PhpMotionCommand

from .php_dynamic_sampling import FailureRateSampler

ROUTE0_LEN = 2735

# Spatial segment bounds (m) for stratified active-frame sampling (replaces manual loss weights).
STRATIFIED_SEGMENTS = (
    ("ground",        -9.99, -0.35),
    ("entry_step",    -0.35,  0.45),
    ("high1_step",     1.05,  1.95),
    ("high1_descent",  2.55,  3.15),
    ("high2_step",     3.15,  4.05),
    ("exit_descent",   4.65,  6.85),
    # Segment 6 ("flat_tops"): all remaining active frames (entry_top, high1_top, high2_top, exit_top, landing)
)


class StratifiedFailureSampler(FailureRateSampler):
    """70% uniform stratified sampling over 7 active spatial segments + 30% failure-rate adaptive.

    Guarantees every obstacle transition (even short 73-frame descents or 86-frame high1 climbs)
    receives balanced reset coverage without any pause-frame resets or loss-weight distortion.
    """

    def __init__(
        self,
        motion_time_step_total: int,
        device: torch.device,
        fps: int,
        adaptive_kernel_size: int,
        adaptive_lambda: float,
        adaptive_uniform_ratio: float,
        adaptive_alpha: float,
        seg_pools: list[torch.Tensor],
        active_frames: torch.Tensor,
        stratified_ratio: float = 0.70,
    ):
        super().__init__(
            motion_time_step_total,
            device,
            fps,
            adaptive_kernel_size,
            adaptive_lambda,
            adaptive_uniform_ratio,
            adaptive_alpha,
        )
        self.seg_pools = [p.to(device) for p in seg_pools if p.numel() > 0]
        self.active_frames = active_frames.to(device)
        self.stratified_ratio = float(stratified_ratio)
        # Map every frame [0..total-1] to its nearest active frame so adaptive samples never hit pauses
        all_idx = torch.arange(motion_time_step_total, device=device)
        pos = torch.searchsorted(self.active_frames, all_idx).clamp(0, self.active_frames.numel() - 1)
        self.snap_to_active = self.active_frames[pos]

    def sample_global_time_steps(self, num_samples: int) -> torch.Tensor:
        if num_samples <= 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        n_strat = int(round(num_samples * self.stratified_ratio))
        n_adapt = num_samples - n_strat

        parts = []
        if n_strat > 0 and self.seg_pools:
            seg_ids = torch.randint(0, len(self.seg_pools), (n_strat,), device=self.device)
            out = torch.empty(n_strat, dtype=torch.long, device=self.device)
            for s, pool in enumerate(self.seg_pools):
                mask = seg_ids == s
                cnt = int(mask.sum().item())
                if cnt > 0:
                    pick = torch.randint(0, pool.numel(), (cnt,), device=self.device)
                    out[mask] = pool[pick]
            parts.append(out)

        if n_adapt > 0:
            adapt = super().sample_global_time_steps(n_adapt).clamp(0, self.motion_time_step_total - 1)
            parts.append(self.snap_to_active[adapt])

        if len(parts) == 1:
            return parts[0]
        combined = torch.cat(parts, dim=0)
        perm = torch.randperm(combined.numel(), device=self.device)
        return combined[perm]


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
        # Precompute reference root (x, z) and true stand-still pause mask (root AND joints motionless)
        root_pos = self.motion._body_pos_w[:, self._root_body_index_in_motion]
        self.ref_x_all = root_pos[:, 0].contiguous()
        self.ref_z_all = root_pos[:, 2].contiguous()
        root_v = self.motion._body_lin_vel_w[:active_total, self._root_body_index_in_motion, :2].norm(dim=-1)
        joint_max_v = self.motion._joint_vel[:active_total, self.motion._joint_indexes].abs().max(dim=-1).values
        still = ((root_v < 0.06) & (joint_max_v < 0.25)).cpu().tolist()
        active_mask = torch.ones(active_total, dtype=torch.bool, device=self.device)
        i = 0
        while i < active_total:
            if still[i]:
                j = i
                while j < active_total and still[j]:
                    j += 1
                if j - i >= 20:
                    end_mask = max(i, j - 10)
                    active_mask[i:end_mask] = False
                i = j
            else:
                i += 1
        # Keep away from the last 2 frames of the clip
        active_mask[max(0, active_total - 2):] = False
        active_frames = torch.where(active_mask)[0]

        # Build 7 spatial segment pools over active frames
        rx_act = self.ref_x_all[:active_total]
        assigned = torch.zeros(active_total, dtype=torch.bool, device=self.device)
        seg_pools = []
        seg_summary = []
        for name, lo, hi in STRATIFIED_SEGMENTS:
            m = active_mask & (rx_act >= lo) & (rx_act < hi) & (~assigned)
            assigned |= m
            idx = torch.where(m)[0]
            seg_pools.append(idx)
            seg_summary.append(f"{name}={idx.numel()}")
        flat_idx = torch.where(active_mask & (~assigned))[0]
        seg_pools.append(flat_idx)
        seg_summary.append(f"flat_tops={flat_idx.numel()}")

        strat_ratio = float(os.getenv("ELF3_STRATIFIED_RATIO", "0.70"))
        self.adaptive_timesteps_sampler = StratifiedFailureSampler(
            active_total,
            self.device,
            round(1 / self._env.dt),
            cfg.adaptive_kernel_size,
            cfg.adaptive_lambda,
            cfg.adaptive_uniform_ratio,
            cfg.adaptive_alpha,
            seg_pools=seg_pools,
            active_frames=active_frames,
            stratified_ratio=strat_ratio,
        )
        self.step_mass = torch.full_like(self.time_steps, cfg.adaptive_alpha, dtype=torch.float32)

        # Mild reset pose perturbation (dx, dy, dyaw) so single-route training generalizes
        # to straight-on (0 deg) and slightly angled (+/-12 deg) approaches without route conflicts.
        yaw_rad = float(os.getenv("ELF3_RESET_YAW_RAD", "0.22"))
        xy_m = float(os.getenv("ELF3_RESET_XY_M", "0.08"))
        if hasattr(self, "init_pose_cfg") and self.init_pose_cfg is not None and not self._env.is_evaluating:
            rp = list(self.init_pose_cfg.root_pos)
            rr = list(self.init_pose_cfg.root_rot)
            rp[0] = max(float(rp[0]), xy_m)
            rp[1] = max(float(rp[1]), xy_m)
            rr[2] = max(float(rr[2]), yaw_rad)
            self.init_pose_cfg = replace(self.init_pose_cfg, root_pos=tuple(rp), root_rot=tuple(rr))

        # Detect frames where root moves < 0.08 m/s (for optional progress_lock)
        dx = torch.diff(self.ref_x_all, prepend=self.ref_x_all[:1]).abs() * 50.0
        dz = torch.diff(self.ref_z_all, prepend=self.ref_z_all[:1]).abs() * 50.0
        self.is_pause_frame = (dx + dz) < 0.08

        edges = self.ref_x_all.new_tensor((-0.35, 0.03, 1.52, 3.0, 3.62, 5.12, 6.63))
        self.frame_phases = torch.bucketize(self.ref_x_all, edges, right=True)
        self.reset_counts = torch.zeros(len(self.phase_names), dtype=torch.long, device=self.device)
        self.win_offsets = torch.arange(-3, 9, dtype=torch.long, device=self.device)  # [-3, +8]

        print(
            f"ProgressLockedCommand: single_route={self.single_route} (len={active_total}, "
            f"active={active_frames.numel()}), stratified={strat_ratio:.2f} [{', '.join(seg_summary)}], "
            f"reset_xy={xy_m:.2f}m, reset_yaw={yaw_rad:.2f}rad",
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
