"""PHP teacher continuation with course-specific reset windows on the ELF3 registry."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from holosoma.agents.ppo.ppo import PPO
from holosoma.managers.command.terms.wbt import MotionCommand

from .php_upstream_robot import configure as configure_robot


class TraversalCommand(MotionCommand):
    def setup(self):
        super().setup()
        # Build global indices from the actual packed registry. All windows
        # refer to original frames; every reset may continue to its normal clip end.
        with np.load(self.motion_cfg.motion_file, allow_pickle=False) as motion:
            x = motion["joint_pos"][:, 0]
        # PHP loads this four-route registry as one packed MotionLoader. Clip
        # boundaries are motion_ends flags inside that file.
        ends = (torch.where(self.motion.motion_ends)[0] + 1).cpu().tolist()
        starts = [0, *ends[:-1]]
        assert len(starts) == 4 and len(x) == ends[-1]
        windows = []
        for start, end in zip(starts, ends):
            pos = x[start:end]
            # Packed terrain registries can translate each clip to its tile.
            # Align each start to the corresponding original reference.
            ref_dir = Path(self.cfg.params["course_registry"])
            with np.load(ref_dir / f"route_{len(windows)}_motion.npz") as ref:
                original = ref["joint_pos"][:, 0]
            np.testing.assert_allclose(pos - pos[0], original-original[0], atol=2e-4, rtol=0)
            def first(level):
                return start + int(np.flatnonzero(original >= level)[0])
            windows.append([start, first(-0.50), first(0.30), first(3.45), first(4.40)])
        self.course_windows = torch.tensor(windows, device=self.device)
        self.native_draw = self.adaptive_timesteps_sampler.sample_global_time_steps
        self.adaptive_timesteps_sampler.sample_global_time_steps = self.draw_course_starts
        self.logged_mix = False
        print("Course reset windows [ground, entry begin/end, high2 begin/end]", windows, flush=True)

    def draw_course_starts(self, n):
        native = self.native_draw(n)
        route = torch.randint(len(self.course_windows), (n,), device=self.device)
        ground, e0, e1, h0, h1 = self.course_windows[route].T
        u, phase = torch.rand((2, n), device=self.device)
        entry = e0 + (phase * (e1 - e0)).long()
        high2 = h0 + (phase * (h1 - h0)).long()
        result = torch.where(u < .30, ground, torch.where(u < .50, entry, torch.where(u < .70, high2, native)))
        if not self.logged_mix and n >= 512:
            counts = [int(m.sum()) for m in (u < .30, (u >= .30) & (u < .50),
                                             (u >= .50) & (u < .70), u >= .70)]
            print("Course reset counts [ground, entry, high2, PHP adaptive]", counts, flush=True)
            self.logged_mix = True
        return result


class ContinuationPPO(PPO):
    def learn(self):
        # Upstream starts its inclusive loop at the last *completed* label.
        # Advance once so model_30500 is exactly 500 updates after the parent.
        assert self.current_learning_iteration >= 30000
        self.current_learning_iteration += 1
        print("First continuation update", self.current_learning_iteration,
              "actor lr", self.actor_learning_rate, "critic lr", self.critic_learning_rate,
              "episode limit steps", self.env.max_episode_length, flush=True)
        return super().learn()


def configure(cfg, *, add_onpath_obstacle=False):
    registry = Path(cfg.training.registry_name.removeprefix("file://")).resolve(strict=True)
    cfg = configure_robot(cfg, add_onpath_obstacle=add_onpath_obstacle)
    groups = {}
    for field in ("setup_terms", "step_terms", "reset_terms"):
        terms = dict(getattr(cfg.command, field))
        term = terms["motion_command"]
        params = dict(term.params)
        if field == "setup_terms":
            params["course_registry"] = str(registry)
            assert params["motion_config"].use_adaptive_timesteps_sampler
            assert params["motion_config"].start_at_timestep_zero_prob == 0
        terms["motion_command"] = replace(term, func=__name__ + ":TraversalCommand", params=params)
        groups[field] = terms
    simcfg = cfg.simulator.config
    algo = replace(cfg.algo.config, max_actor_learning_rate=1e-4, max_critic_learning_rate=1e-4,
                   init_at_random_ep_len=False)
    return replace(cfg, command=replace(cfg.command, **groups),
                   algo=replace(cfg.algo, _target_=__name__ + ".ContinuationPPO", config=algo),
                   simulator=replace(cfg.simulator, config=replace(simcfg, sim=replace(
                       simcfg.sim, max_episode_length_s=80.0))))
