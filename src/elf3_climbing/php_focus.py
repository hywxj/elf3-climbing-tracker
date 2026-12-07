"""Failure-adaptive PHP resets with an explicit prior on second-platform foot placement."""
from dataclasses import replace

import torch
from holosoma.managers.command.terms.wbt import AdaptiveTimestepsSampler
from wbt_training.config_values.motion_command import PhpMotionCommand

from .php_lidar_training import ResumeDistillation, configure as configure_lidar


# Each interval begins 0.5 s before both reference wrists reach the second
# deck. Its end is the median onset of sustained first-foot support in the
# eight archived teacher ground-start traces for this route (seed 61991).
# Frames are local to each 50 Hz reference clip; the end is exclusive.
ROUTE_LENGTHS = (2735, 3149, 3199, 3748)
WINDOWS = ((1443, 1625), (1424, 1774), (1908, 2089), (2023, 2365))


class SecondPlatformSampler(AdaptiveTimestepsSampler):
    def sample_global_time_steps(self, num_samples):
        adaptive = super().sample_global_time_steps(num_samples)
        route = torch.randint(len(WINDOWS), (num_samples,), device=self.device)
        starts, ends = self.windows[route].unbind(1)
        focused = starts + (torch.rand(num_samples, device=self.device) * (ends - starts)).long()
        uniform = torch.randint(self.motion_time_step_total, (num_samples,), device=self.device)
        draw = torch.rand(num_samples, device=self.device)
        return torch.where(draw < .5, focused, torch.where(draw < .75, adaptive, uniform))


class SecondPlatformCommand(PhpMotionCommand):
    def setup(self):
        super().setup()
        lengths = torch.diff(torch.where(self.motion.motion_ends)[0] + 1,
                             prepend=torch.zeros(1, device=self.device, dtype=torch.long))
        if tuple(lengths.tolist()) != ROUTE_LENGTHS or self._expert_balancing_active():
            raise ValueError("The second-platform windows require the four archived ELF3 clips in order")
        config = self.motion_cfg
        sampler = SecondPlatformSampler(self.motion.time_step_total, self.device, round(1 / self._env.dt),
                                        config.adaptive_kernel_size, config.adaptive_lambda,
                                        config.adaptive_uniform_ratio, config.adaptive_alpha)
        starts = torch.cumsum(lengths, 0) - lengths
        sampler.windows = torch.tensor(WINDOWS, device=self.device) + starts[:, None]
        self.adaptive_timesteps_sampler = sampler
        self.reset_counts = torch.zeros(5, dtype=torch.long, device=self.device)
        print("Second-platform reset mixture: 50% target, 25% PHP adaptive, 25% uniform;", WINDOWS, flush=True)

    def reset(self, env_ids):
        super().reset(env_ids)
        if not self._env.is_evaluating:
            ids = self._ensure_index_tensor(env_ids)
            if ids.numel():
                frames = self.time_steps[ids, None]
                lo, hi = self.adaptive_timesteps_sampler.windows.unbind(1)
                inside = ((frames >= lo) & (frames < hi)).sum(0)
                self.reset_counts[:4] += inside
                self.reset_counts[4] += ids.numel() - inside.sum()


class FocusedDistillation(ResumeDistillation):
    def _collect_env_state(self):
        state = super()._collect_env_state()
        cmd = self.env.command_manager.get_state("motion_command")
        state["high2_failed_bins"] = cmd.adaptive_timesteps_sampler.bin_failed_count
        state["high2_reset_counts"] = cmd.reset_counts
        return state

    def _restore_env_state(self, state):
        super()._restore_env_state(state)
        if state and "high2_failed_bins" in state:
            cmd = self.env.command_manager.get_state("motion_command")
            cmd.adaptive_timesteps_sampler.bin_failed_count.copy_(state["high2_failed_bins"])
            cmd.reset_counts.copy_(state["high2_reset_counts"])

    def _post_epoch_logging(self, it, loss_dict):
        super()._post_epoch_logging(it, loss_dict)
        if it % 10 == 0:
            cmd = self.env.command_manager.get_state("motion_command")
            print("HIGH2_RESETS by_route_outside", cmd.reset_counts.tolist(),
                  "native_failure_mass", cmd.adaptive_timesteps_sampler.bin_failed_count.sum().item(), flush=True)


def configure(cfg):
    cfg = configure_lidar(cfg)
    terms = dict(cfg.command.setup_terms)
    term = terms["motion_command"]
    motion = replace(term.params["motion_config"], use_adaptive_timesteps_sampler=True)
    terms["motion_command"] = replace(term, func=__name__ + ":SecondPlatformCommand",
                                      params={**term.params, "motion_config": motion})
    return replace(cfg, command=replace(cfg.command, setup_terms=terms),
                   algo=replace(cfg.algo, _target_=__name__ + ".FocusedDistillation"))
