"""Evaluate joint-driven recovery from measured low/platform stance states."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import traceback

import numpy as np


def run(args):
    import torch
    from isaaclab.utils.math import quat_apply_inverse

    from elf3_climbing.contact_traversal_env import ContactTraversalEnv
    from elf3_climbing.contact_traversal_training import evaluate, write_json
    from elf3_climbing.environment import TrackerCfg

    cfg = TrackerCfg()
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    cfg.reference_path, cfg.segment = str(args.reference), "knee_entry"
    cfg.knee_wrist_contact, cfg.knee_support_rule = "tabletop", "assisted-push"
    task = SimpleNamespace(
        task="up", platform_rise=.60, platform_width=1.20, contact_observation=args.contact_observation,
        sim_lidar=True, eval_geometry_rehearsal=False, geometry_rehearsal_fraction=0.,
        start_pack=None, transition_pack=args.transition_pack, knee_reset_fraction=.0,
        low_reset_fraction=.0, brace_reset_fraction=.0, asymmetric_critic=True,
        traversal_reward_scale=1., motion_guidance_scale=.85, motion_recovery_weight=.30,
        motion_audit=args.audit, eval_envs=args.num_envs, collect_envs=args.num_envs, record=True,
    )
    env = ContactTraversalEnv(cfg, task)
    env.cfg.episode_length_s = args.seconds
    try:
        if args.reset_rows:
            rows = torch.tensor(args.reset_rows, device=env.device)
            env.transition_bank = {k: v[rows] for k, v in env.transition_bank.items()}
        with np.load(args.motor_trace, allow_pickle=False) as src:
            order = [src["joint_names"].tolist().index(n) for n in env.reference_np["joint_names"]]
            rng = np.random.default_rng(args.seed)
            if args.center_params:
                with np.load(args.center_params, allow_pickle=False) as source:
                    center = source["parameters"][args.center_lane, :7]
                    frame = source["chosen_source_frame"][args.center_lane]
                lower, upper = max(0, frame - 38), min(len(src["ctrl"]), frame + 39)
                frames = rng.integers(lower, upper, size=env.num_envs)
                frames[0] = frame
                params = (center + rng.normal(0., .09, size=(env.num_envs, 7))).clip(0, 1)
                params[0] = center
            else:
                frames = rng.integers(max(0, len(src["ctrl"]) - 1000), len(src["ctrl"]), size=env.num_envs)
                params = rng.uniform(0., 1., size=(env.num_envs, 7))
            base = env.targets.new_tensor(src["ctrl"][frames][:, order])
        p = env.targets.new_tensor(params)
        np.savez_compressed(args.output / "teacher_parameters.npz", chosen_source_frame=frames,
                            terminal_target=base.cpu().numpy(), parameters=p.cpu().numpy())
        names = env.reference_np["joint_names"].tolist()
        ankle_y = [names.index(f"{side}_ankle_y_joint") for side in ("l", "r")]
        ankle_x = [names.index(f"{side}_ankle_x_joint") for side in ("l", "r")]
        hip_y = [names.index(f"{side}_hip_y_joint") for side in ("l", "r")]
        hip_x = [names.index(f"{side}_hip_x_joint") for side in ("l", "r")]
        initial_target = env.targets.clone()

        class Teacher:
            def eval(self):
                pass

            def action_and_plan(self, observations):
                data = env.robot.data
                first = env.episode_length_buf == 0
                initial_target[first] = env.targets[first]
                launch_time = env.step_dt * env.episode_length_buf
                duration = .28 + 1.35 * p[:, 0]
                s = (launch_time / duration).clamp(0, 1)
                blend = (s.square() * (3 - 2 * s))[:, None]
                goal = torch.lerp(initial_target, base, blend)
                gravity = data.projected_gravity_b
                velocity = quat_apply_inverse(data.root_link_quat_w, data.root_link_lin_vel_w)
                feedback = velocity[:, 0] * (p[:, 3] - .50)
                pitch = (gravity[:, 0] * (p[:, 1] - .5) + feedback).clamp(-.22, .22)
                roll = (gravity[:, 1] * (p[:, 2] - .5) + velocity[:, 1] * (p[:, 4] - .5)).clamp(-.18, .18)
                goal[:, ankle_y] += (pitch * p[:, 5])[:, None]
                goal[:, hip_y] -= (pitch * (1 - p[:, 5]))[:, None]
                goal[:, ankle_x] += (roll * p[:, 6])[:, None]
                goal[:, hip_x] -= (roll * (1 - p[:, 6]))[:, None]
                action = goal - env.nominal
                logits = observations.new_full((len(observations), 8), -1.)
                return action, logits, observations.new_zeros((len(observations), 8, 3))

            plan_yaw_frame = True

        result, _ = evaluate(env, Teacher(), task, args.seed, "low", args.output / "low_teacher")
        write_json(args.output / "completion.json", result)
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--transition-pack", type=Path, required=True)
    parser.add_argument("--motor-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=192)
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--seed", type=int, default=99031)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reset-rows", type=int, nargs="+")
    parser.add_argument("--center-params", type=Path)
    parser.add_argument("--center-lane", type=int, default=0)
    parser.add_argument("--contact-observation", choices=("estimated", "measured"), default="measured")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    try:
        run(args)
    except Exception:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
