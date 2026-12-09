"""Sample PHP reset phases according to recent failures per time spent there."""
from dataclasses import replace

import torch
from holosoma.managers.command.terms.wbt import AdaptiveTimestepsSampler
from wbt_training.config_values.motion_command import PhpMotionCommand

from .php_lidar_training import ResumeDistillation, configure as configure_lidar


class FailureRateSampler(AdaptiveTimestepsSampler):
    def init_buffers(self):
        super().init_buffers()
        self.bin_exposure = torch.zeros_like(self.bin_failed_count)
        frames = torch.arange(self.motion_time_step_total, device=self.device)
        self.frame_bins = (frames * self.num_bins) // self.motion_time_step_total

    def observe(self, frames, step_mass):
        self.bin_exposure.mul_(1 - self.adaptive_alpha)
        self.bin_exposure.scatter_add_(0, self.frame_bins[frames], step_mass)

    @property
    def sampling_probabilities(self):
        counts = torch.stack((self.bin_failed_count, self.bin_exposure)).unsqueeze(0)
        padded = torch.nn.functional.pad(counts, (0, self.adaptive_kernel_size - 1), mode="replicate")
        kernel = self.kernel.view(1, 1, -1).expand(2, 1, -1)
        failures, exposure = torch.nn.functional.conv1d(padded, kernel, groups=2).squeeze(0)
        # One prior visit with a 0.1% failure probability keeps unsampled bins reachable.
        # Square-root weights reduce abrupt shifts when one phase fails repeatedly.
        priority = ((failures + 0.001) / (exposure + 1.0)).sqrt()
        return priority / priority.sum()


class DynamicSamplingCommand(PhpMotionCommand):
    # Course positions are used only to report where resets actually land.
    phase_names = ("ground", "entry_approach", "entry_top", "high1", "trough", "high2", "exit", "landing")

    def setup(self):
        super().setup()
        if self._expert_balancing_active():
            raise ValueError("Dynamic sampling requires the single-teacher ELF3 motion buffer")
        cfg = self.motion_cfg
        self.adaptive_timesteps_sampler = FailureRateSampler(
            self.motion.time_step_total, self.device, round(1 / self._env.dt),
            cfg.adaptive_kernel_size, cfg.adaptive_lambda, cfg.adaptive_uniform_ratio, cfg.adaptive_alpha,
        )
        self.step_mass = torch.full_like(self.time_steps, cfg.adaptive_alpha, dtype=torch.float32)
        x_ref = self.motion._body_pos_w[:, self._root_body_index_in_motion, 0].contiguous()
        edges = x_ref.new_tensor((-0.35, 0.03, 1.52, 3.0, 3.62, 5.12, 6.63))
        self.frame_phases = torch.bucketize(x_ref, edges, right=True)
        self.reset_counts = torch.zeros(len(self.phase_names), dtype=torch.long, device=self.device)
        print("Dynamic reset sampling: smoothed failures per phase exposure, no fixed quotas", flush=True)

    def reset(self, env_ids):
        super().reset(env_ids)
        if not self._env.is_evaluating:
            ids = self._ensure_index_tensor(env_ids)
            phases = self.frame_phases[self.time_steps[ids]]
            self.reset_counts.scatter_add_(0, phases, torch.ones_like(phases))

    def step(self):
        super().step()
        if not self._env.is_evaluating:
            # These are the phases presented to the policy before its next action.
            self.adaptive_timesteps_sampler.observe(self.time_steps, self.step_mass)


class DynamicDistillation(ResumeDistillation):
    def _collect_env_state(self):
        state = super()._collect_env_state()
        sampler = self.env.command_manager.get_state("motion_command").adaptive_timesteps_sampler
        state["dynamic_sampling_failures"] = sampler.bin_failed_count
        state["dynamic_sampling_exposure"] = sampler.bin_exposure
        return state

    def _restore_env_state(self, state):
        super()._restore_env_state(state)
        # The former quota-based checkpoints carry no matching phase exposure.
        if state and "dynamic_sampling_exposure" in state:
            sampler = self.env.command_manager.get_state("motion_command").adaptive_timesteps_sampler
            sampler.bin_failed_count.copy_(state["dynamic_sampling_failures"])
            sampler.bin_exposure.copy_(state["dynamic_sampling_exposure"])

    def _post_epoch_logging(self, it, loss_dict):
        super()._post_epoch_logging(it, loss_dict)
        if it % 10 == 0 or not getattr(self, "_logged_sampling", False):
            cmd = self.env.command_manager.get_state("motion_command")
            counts = dict(zip(cmd.phase_names, cmd.reset_counts.tolist()))
            cmd.reset_counts.zero_()
            writer = self.logging_helper.writer
            for phase, count in counts.items():
                writer.add_scalar(f"Sampling/reset_fraction/{phase}", count / max(sum(counts.values()), 1), it)
            print(f"DYNAMIC_RESETS iteration={it} counts={counts}", flush=True)
            self._logged_sampling = True


def configure(cfg):
    cfg = configure_lidar(cfg)
    terms = dict(cfg.command.setup_terms)
    term = terms["motion_command"]
    motion = replace(term.params["motion_config"], use_adaptive_timesteps_sampler=True)
    terms["motion_command"] = replace(term, func=__name__ + ":DynamicSamplingCommand",
                                      params={**term.params, "motion_config": motion})
    return replace(cfg, command=replace(cfg.command, setup_terms=terms),
                   algo=replace(cfg.algo, _target_=__name__ + ".DynamicDistillation"))
