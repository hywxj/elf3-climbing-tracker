"""Train and independently score the single ground-to-knee contact planner/tracker."""

import argparse
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from .paths import OUTPUT
from .reference import digest
from .runner import LegacyRslAdapter, runner_config
from .training_control import save_checkpoint_atomically

REFERENCE = OUTPUT / "platform_contacts_20261120_070/isaac_v4_070_surface_reference/reference.npz"


def write_json(path, value):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def evaluate(env, actor, seed, path, record=False, *, ground=True, view_env=None, play_speed=0.5):
    """Count exactly the first episode in each lane; read pre-reset contact measurements."""
    env.stage_training = False
    obs, _ = env.reset(seed=seed)
    if view_env is not None:
        origin = env.scene.env_origins[view_env].cpu().numpy()
        start = env.robot.data.root_link_pos_w[view_env].cpu().numpy()
        centers = env.reference_np["terrain_box_centers_w"]
        tops = centers[:, 2] + env.reference_np["terrain_box_half_sizes"][:, 2]
        deck = centers[tops.argmax()] + origin
        forward = deck[:2] - start[:2]
        side = np.array([forward[1], -forward[0]]) / max(np.linalg.norm(forward), 1e-6)
        target = np.r_[0.5 * (start[:2] + deck[:2]), origin[2] + tops.max() + .08]
        env.sim.set_camera_view(eye=target + np.r_[3.0 * side, .9], target=target)
    actor.eval()
    size = env.num_envs
    live = torch.ones(size, device=env.device, dtype=torch.bool)
    measured_scan = getattr(env, "contact_lidar", None) is not None
    if measured_scan:
        from .contact_point_actor import MISSING_HEIGHT, N_POINTS

        visible_total = torch.zeros((), device=env.device)
    flags = {
        k: torch.zeros_like(live)
        for k in (
            "ground_start",
            "walked_to_edge",
            "bilateral_braced",
            "push_observed",
            "takeoff_observed",
            "right_knee_patch_touched",
            "knee_reached",
            "success",
        )
    }
    peaks = {
        k: torch.zeros(size, device=env.device)
        for k in (
            "walk_switches",
            "advance_m",
            "knee_hold_s",
            "right_knee_top_N",
            "right_knee_load_bodyweight",
        )
    }
    lengths = torch.zeros_like(live, dtype=torch.long)
    walked_push = torch.zeros_like(live)
    walked_takeoff = torch.zeros_like(live)
    walked_knee_touch = torch.zeros_like(live)
    ground_hold_peak = torch.zeros_like(peaks["knee_hold_s"])
    poses, joints, measurements = [], [], []
    trace_columns = (
        "walk_switches",
        "advance_m",
        "bilateral_braced",
        "right_knee_top_N",
        "right_knee_inside_edge_m",
        "knee_hold_s",
        "right_knee_load_bodyweight",
        "success",
    )
    for _ in range(int(env.max_episode_length) + 2):
        if view_env is not None:
            start_time = time.monotonic()
        if measured_scan:
            visible = (obs["policy"][:, -N_POINTS:] > MISSING_HEIGHT).float().mean(1)
            visible_total += (visible * live).sum()
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        m = env.last_metrics
        for name in flags:
            flags[name] |= live & m[name].bool()
        walked_push |= live & flags["walked_to_edge"] & m["bilateral_push"].bool()
        walked_takeoff |= live & walked_push & m["takeoff_observed"].bool()
        walked_knee_touch |= live & walked_takeoff & m["right_knee_patch_touched"].bool()
        ground_hold_peak = torch.where(
            live & flags["ground_start"] & walked_takeoff,
            torch.maximum(ground_hold_peak, m["knee_hold_s"]),
            ground_hold_peak,
        )
        for name, previous in peaks.items():
            peaks[name] = torch.where(live, torch.maximum(previous, m[name].float()), previous)
        lengths += live.long()
        if record:
            poses.append(m["root_pose"].detach().cpu().numpy().copy())
            joints.append(m["joint_pos"].detach().cpu().numpy().copy())
            measurements.append(
                torch.stack([m[k].float() for k in trace_columns], -1).cpu().numpy()
            )
        live &= ~(term | trunc)
        if view_env is not None:
            time.sleep(max(0., env.step_dt / play_speed - (time.monotonic() - start_time)))
        if not live.any():
            break
    if live.any():
        raise RuntimeError(f"{int(live.sum())} evaluation lanes exceeded the episode budget")
    counts = {name: int(value.sum()) for name, value in flags.items()}
    if counts["ground_start"] != (size if ground else 0):
        raise RuntimeError("Unexpected start in evaluation cohort")
    result = dict(
        seed=seed,
        episodes=size,
        counts=counts,
        after_walk={
            "push": int(walked_push.sum()),
            "takeoff": int(walked_takeoff.sum()),
            "knee_touch_after_takeoff": int(walked_knee_touch.sum()),
        },
        reached_0_20_s=int((peaks["knee_hold_s"] >= 0.20 - 1e-6).sum()),
        required_hold_s=round(
            getattr(getattr(env, "milestones", None), "hold_steps", 10) * env.step_dt, 6
        ),
        with_alternating_step=int((peaks["walk_switches"] > 0).sum()),
        peak={k: float(v.max()) for k, v in peaks.items()},
        median={k: float(v.median()) for k, v in peaks.items()},
        mean_episode_s=float(lengths.float().mean()) * env.step_dt,
        episode_limit_s=round(float(env.max_episode_length) * env.step_dt, 6),
        step_dt=float(env.step_dt),
        terrain_height_m=0.70,
        start="upright_ground" if ground else "archived_knee_start",
        minimum_knee_force_N=float(env.knee_contacts.total_mass[0]) * 9.81 * 0.15,
    )
    if measured_scan:
        result["mean_measured_contact_grid_fraction"] = float(visible_total / lengths.sum())
    if ground:
        result["full_course_hold_counts"] = {
            f"{seconds:.2f}s": int((ground_hold_peak >= seconds - 1e-6).sum())
            for seconds in (0.20, 0.50, 1.0, 1.5, 2.0)
            if seconds <= result["required_hold_s"] + 1e-6
        }
    if record:
        # Pick a representative of the most advanced measured event, then report its lane ID.
        rank = [flags["success"], walked_knee_touch, walked_takeoff, walked_push]
        rank.extend(
            flags[k]
            for k in (
                "walked_to_edge",
                "knee_reached",
                "right_knee_patch_touched",
                "bilateral_braced",
            )
        )
        rank += [peaks["knee_hold_s"], peaks["walk_switches"], peaks["advance_m"]]
        keys = [x.cpu().tolist() for x in rank]
        idx = max(range(size), key=lambda i: tuple(k[i] for k in keys))
        n = int(lengths[idx])
        np.savez_compressed(
            path.with_suffix(".npz"),
            dt=float(env.step_dt),
            lane=idx,
            root_pose=np.stack(poses[:n])[:, idx],
            joint_pos=np.stack(joints[:n])[:, idx],
            metrics=np.stack(measurements[:n])[:, idx],
            metric_names=trace_columns,
            joint_names=env.reference_np["joint_names"],
            start=result["start"],
        )
        result["recorded_lane"] = idx
        result["recorded_seconds"] = n * float(env.step_dt)
    write_json(path, result)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


class ContactRslAdapter(LegacyRslAdapter):
    @torch.no_grad()
    def step(self, actions):
        _, logits, points = self.actor.action_and_plan(self.obs["policy"])
        self.env.commit_plan(logits, points, yaw_frame=getattr(self.actor, "plan_yaw_frame", False))
        return super().step(actions)


def make_runner(env, args, actor, *, log_dir=None):
    from rsl_rl.runners import OnPolicyRunner

    adapter = ContactRslAdapter(env)
    config = runner_config(
        {
            "empirical_normalization": False,
            "num_steps_per_env": args.rollout_steps,
            "policy": {"init_noise_std": args.noise, "critic_hidden_dims": [192, 128]},
            "algorithm": {"learning_rate": args.learning_rate, "gamma": 0.995},
        }
    )
    batch_size = env.num_envs * args.rollout_steps
    if hasattr(actor, "point_spec"):
        # Tensor size grows with minibatch × bodies × scan cells for the contact planner.
        batch_slices = math.ceil(batch_size / 1536)
        config["algorithm"]["num_mini_batches"] = max(4, 1 << (batch_slices - 1).bit_length())
    config["algorithm"]["num_mini_batches"] = min(
        batch_size, config["algorithm"]["num_mini_batches"]
    )
    runner = OnPolicyRunner(adapter, config, device=env.device, log_dir=log_dir)
    runner.disable_logs = log_dir is None
    runner.logger_type = "tensorboard"
    runner.alg.policy.actor = actor.to(env.device)
    adapter.actor = runner.alg.policy.actor
    runner.alg.optimizer = torch.optim.Adam(runner.alg.policy.parameters(), lr=args.learning_rate)
    return runner


class DemonstrationReplay:
    """Rehearse physical drive targets and contact labels between PPO iterations."""

    def __init__(self, paths, device, seed, *, edge=False, point=False, stop_after_knee=False):
        from .contact_learning import load_examples

        examples = (
            load_examples(paths, edge=edge, point=True, stop_after_knee=stop_after_knee)
            if point
            else load_examples(paths, edge=edge)
        )
        self.train = [column.to(device) for column in examples["train"]]
        self.weights = examples["weights"].to(device)
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def update(self, runner, additional_loss=None):
        from .contact_learning import contact_imitation_loss

        actor = runner.alg.policy.actor
        idx = torch.multinomial(self.weights, 384, replacement=True, generator=self.generator)
        loss = contact_imitation_loss(actor, [column[idx] for column in self.train])
        runner.alg.optimizer.zero_grad(set_to_none=True)
        (loss if additional_loss is None else loss + additional_loss).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        runner.alg.optimizer.step()
        return loss.detach()


def run(args, out):
    from .environment import TrackerCfg
    from .contact_tracker_env import ContactTrackerEnv
    from .contact_learning import ContactActor
    from .contact_gait_actor import GaitContactActor

    cfg = TrackerCfg()
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    cfg.reference_path, cfg.segment = str(args.reference), "knee_entry"
    cfg.knee_wrist_contact, cfg.knee_support_rule = "tabletop", "assisted-push"
    cfg.random_start = cfg.curriculum_enabled = False
    cfg.preload_example = cfg.knee_transfer_guide = None
    weights = torch.load(args.weights, weights_only=True, map_location="cpu")
    keys = weights.get("model_state_dict", weights)
    gait = "backbone.0.weight" in keys or "actor.backbone.0.weight" in keys
    edge = int(keys.get("edge_spec", keys.get("actor.edge_spec", 0)))
    point = int(keys.get("point_spec", keys.get("actor.point_spec", 0)))
    if args.sim_lidar and not point:
        raise ValueError("--sim-lidar requires point-contact actor weights")
    if args.task != "knee":
        from .contact_point_actor import PointContactActor
        from .contact_traversal_env import ContactTraversalEnv
        from .contact_traversal_training import train

        if not point or "model_state_dict" not in weights:
            raise ValueError("Traversal requires the 9500 point-contact checkpoint")
        actor = PointContactActor()
        env = ContactTraversalEnv(cfg, args)
        try:
            env.cfg.episode_length_s = args.episode_seconds
            env.milestones.hold_steps = math.ceil(args.knee_hold_seconds / env.step_dt - 1e-8)
            train(env, actor, weights, args, out)
        finally:
            env.close()
        return
    if point:
        from .contact_point_actor import PointContactActor

        actor = PointContactActor()
        env = ContactTrackerEnv(
            cfg, point_observation=True, edge_observation=edge, sim_lidar=args.sim_lidar
        )
    elif edge:
        from .contact_edge import EdgeContactActor, EdgeGaitContactActor

        actor = EdgeGaitContactActor() if gait else EdgeContactActor()
        env = ContactTrackerEnv(cfg, edge_observation=edge)
    else:
        actor = GaitContactActor() if gait else ContactActor()
        env = ContactTrackerEnv(cfg)
    try:
        env.cfg.episode_length_s = args.episode_seconds
        env.milestones.hold_steps = math.ceil(args.knee_hold_seconds / env.step_dt - 1e-8)
        original_examples = weights.get("infos", {}).get("contract", {}).get("cloning_examples")
        if original_examples is None and args.weights.with_suffix(".json").is_file():
            original_examples = json.loads(args.weights.with_suffix(".json").read_text()).get(
                "samples"
            )
        if args.examples and args.iterations:
            env.load_demonstration_starts(args.examples, cloning_split_paths=original_examples)
        runner = make_runner(env, args, actor)
        actor = runner.alg.policy.actor
        schema = {
            "task": "single_contact_tracker_ground_to_right_knee_v1",
            "cloning_examples": original_examples,
            "required_knee_hold_s": round(env.milestones.hold_steps * env.step_dt, 6),
            "reference_sha256": digest(args.reference),
            "implementation": {
                name: digest(Path(__file__).with_name(name + ".py"))
                for name in (
                    "contact_tracker_env",
                    "contact_tracker_task",
                    "contact_learning",
                    "contact_examples",
                    "isaac_knee_entry",
                    "contact_plan_reward",
                )
            },
        }
        if gait:
            schema["implementation"]["contact_gait_actor"] = digest(
                Path(__file__).with_name("contact_gait_actor.py")
            )
        if edge:
            schema["implementation"]["contact_edge"] = digest(
                Path(__file__).with_name("contact_edge.py")
            )
        if point:
            schema["implementation"]["contact_point_actor"] = digest(
                Path(__file__).with_name("contact_point_actor.py")
            )
        if args.sim_lidar:
            schema["perception"] = "simulated_head_lidar"
            schema["implementation"]["contact_lidar"] = digest(
                Path(__file__).with_name("contact_lidar.py")
            )
        if "model_state_dict" in weights:
            previous = weights["infos"]["contract"]
            if any(previous.get(k) != schema[k] for k in ("task", "reference_sha256")):
                raise ValueError("Incompatible single-tracker checkpoint")
            changed = {
                key: value
                for key, value in schema["implementation"].items()
                if previous.get("implementation", {}).get(key) != value
            }
            if changed:
                write_json(
                    out / "implementation_changes.json",
                    {"source": previous.get("implementation", {}), "current": changed},
                )
            runner.alg.policy.load_state_dict(weights["model_state_dict"])
            runner.alg.optimizer.load_state_dict(weights["optimizer_state_dict"])
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = args.learning_rate
            runner.current_learning_iteration = weights["iter"]
        else:
            actor.load_state_dict(weights)
        write_json(out / "contract.json", {**schema, "input_weights_sha256": digest(args.weights)})
        start = runner.current_learning_iteration
        stop = start + args.iterations
        best = None
        demos = (
            DemonstrationReplay(args.examples, env.device, args.seed, edge=edge, point=point)
            if args.iterations and args.examples
            else None
        )
        while True:
            it = runner.current_learning_iteration
            report = evaluate(
                env, actor, args.eval_seed, out / f"ground_{it:05d}.json", args.record,
                view_env=args.view_env, play_speed=args.play_speed,
            )
            if args.knee_diagnostic:
                env.load_demonstration_starts([args.knee_diagnostic], initial_knee=True)
                evaluate(
                    env,
                    actor,
                    args.eval_seed,
                    out / f"knee_seed_{it:05d}.json",
                    args.record,
                    ground=False,
                )
                env.diagnostic_start = None
            if args.iterations:
                candidate = out / f"checkpoint_{it:05d}.pt"
                save_checkpoint_atomically(
                    runner, candidate, infos={"contract": schema, "ground": report["counts"]}
                )
                score = (
                    report["counts"]["success"],
                    report["after_walk"]["knee_touch_after_takeoff"],
                    report["after_walk"]["takeoff"],
                    report["after_walk"]["push"],
                    report["counts"]["walked_to_edge"],
                    report["with_alternating_step"],
                )
                if best is None or score > best:
                    best = score
                    temp = out / ".best.pt"
                    temp.symlink_to(candidate.name)
                    os.replace(temp, out / "best.pt")
            if it == stop:
                break
            env.stage_training = not args.ground_only
            with torch.inference_mode():
                runner.env.obs, _ = env.reset(seed=args.seed + it)
            count = min(args.eval_interval, stop - it)
            print(f"PPO {it + 1}..{it + count} ({args.num_envs} lanes)", flush=True)
            for _ in range(count):
                runner.learn(1, checkpoint_callback=lambda _: None)
                if demos is not None:
                    for _ in range(args.demo_updates):
                        demos.update(runner)
                completed = runner.current_learning_iteration
                if completed % 10 == 0 or completed == stop:
                    write_json(
                        out / "progress.json",
                        {
                            "iteration": completed,
                            "target_iteration": stop,
                            "last_evaluated_iteration": it,
                            "last_ground_successes": report["counts"]["success"],
                            "ground_episodes": report["episodes"],
                        },
                    )
        write_json(
            out / "completion.json",
            {
                "status": "COMPLETED",
                "iteration": stop,
                "ground_successes": report["counts"]["success"],
            },
        )
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="BC student state_dict or student PPO checkpoint",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument(
        "--knee-diagnostic",
        type=Path,
        help="Also assess this student from the old teacher's physical start",
    )
    parser.add_argument(
        "--examples",
        type=Path,
        nargs="+",
        help="Rehearse the training split of these physical examples during PPO",
    )
    parser.add_argument(
        "--iterations", type=int, default=0, help="Additional PPO iterations; 0 evaluates only"
    )
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument(
        "--knee-hold-seconds",
        type=float,
        default=0.20,
        help="Required continuous knee support before success and termination",
    )
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=12.0,
        help="Time allowed for each uninterrupted attempt",
    )
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--eval-seed", type=int, default=7241)
    parser.add_argument("--rollout-steps", type=int, default=48)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument(
        "--demo-updates",
        type=int,
        default=8,
        help="Measured-action rehearsal minibatches per PPO iteration",
    )
    parser.add_argument("--learning-rate", type=float, default=0.00005)
    parser.add_argument("--noise", type=float, default=0.035, help="PPO exploration std, radians")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--view-env", type=int, help="watch this zero-based environment in the Isaac Lab window")
    parser.add_argument("--play-speed", type=float, default=.5, help="playback speed when using --view-env")
    parser.add_argument(
        "--ground-only", action="store_true", help="Use only ground resets even during PPO"
    )
    parser.add_argument(
        "--sim-lidar", action="store_true",
        help="Give the point-contact actor a simulated head LiDAR map during rollout",
    )
    parser.add_argument("--task", choices=("knee", "up", "down"), default="knee")
    parser.add_argument("--platform-rise", type=float, default=.60)
    parser.add_argument("--platform-width", type=float, default=1.20)
    parser.add_argument("--curriculum", choices=("rise", "bridge", "ground"), default="rise")
    parser.add_argument("--start-pack", type=Path, help="PhysX knee-dwell states for the rise/bridge curriculum")
    parser.add_argument("--knee-reset-fraction", type=float, default=.80)
    parser.add_argument("--near-reset-fraction", type=float, default=0.,
                        help="Portion of mixed starts from measured knee-support frames with pelvis further inside")
    parser.add_argument("--transition-pack", type=Path, help="Measured low-pose candidate states for a transfer check")
    parser.add_argument("--low-reset-fraction", type=float, default=0.)
    parser.add_argument("--eval-low-each", action="store_true",
                        help="Reassess measured low-pose recovery at each checkpoint")
    parser.add_argument("--brace-reset-fraction", type=float, default=0.,
                        help="Mixed starts sampled from measured ground-to-knee prelaunch examples")
    parser.add_argument("--motion-guidance-scale", type=float, default=0.,
                        help="Replace overlapping traversal progress terms with measured motion guidance")
    parser.add_argument("--motion-stage", choices=("transfer", "rise", "full"), default="full",
                        help="Select physical reward groups without changing the Actor or its action space")
    parser.add_argument("--motion-recovery-weight", type=float, default=.30,
                        help="Weight for terminal-aware recovery potential")
    parser.add_argument("--motion-audit", action="store_true",
                        help="Record the same trajectories under old and new reward calculations")
    parser.add_argument("--lift-origin", choices=("measured", "legacy"), default="measured",
                        help="Use the measured initial sole height or reproduce the older lift reward")
    parser.add_argument("--drive-reward", choices=("product", "weighted", "forward-biased"), default="product",
                        help="Select the launch reward for a Stage 1 controlled comparison")
    parser.add_argument("--lift-criterion", choices=("legacy", "staged"), default="legacy",
                        help="Gate a new deck foothold by measured split-leg or double launch")
    parser.add_argument("--single-lift-min-forward", type=float, default=0.,
                        help="Optional net center-of-mass advance while maintaining single release (m)")
    parser.add_argument("--transfer-rebalance", action="store_true",
                        help="Experimentally shift knee reward toward a verified single release and forward transfer")
    parser.add_argument("--near-impact", action="store_true",
                        help="Use near-deck-specific collision shaping and delay edge-entry credit")
    parser.add_argument("--near-danger-bw", type=float, default=1.6,
                        help="Near-deck hard collision threshold, measured in bodyweights")
    parser.add_argument("--either-knee", action="store_true",
                        help="Allow either knee to earn the up-traversal support milestone")
    parser.add_argument("--eval-starts", nargs="+", choices=("ground", "brace", "knee", "near", "low"),
                        help="Run only these up-traversal assessments with zero training iterations")
    parser.add_argument("--down-reset-distance", type=float, default=.40)
    parser.add_argument("--eval-envs", type=int, default=32)
    parser.add_argument("--collect-envs", type=int, default=32,
                        help="First episodes saved for success rehearsal from a separate seed")
    parser.add_argument("--success-replay", type=Path, nargs="+",
                        help="Previously certified joint-driven successes with the same Actor inputs")
    parser.add_argument("--traversal-reward-scale", type=float, default=1.)
    parser.add_argument("--contact-observation", choices=("estimated", "measured"), default="estimated")
    parser.add_argument("--asymmetric-critic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fresh-actor", action="store_true", help="Down-only comparison with fresh network weights")
    parser.add_argument("--preflight", action="store_true", help="Load and check historical BC without training")
    parser.add_argument("--adapt-perception", action="store_true", help="Start a new run with changed sensor input semantics")
    parser.add_argument("--resume-optimizer", action="store_true",
                        help="Restore Adam from a same-architecture traversal checkpoint")
    parser.add_argument("--geometry-rehearsal-fraction", type=float, default=0.,
                        help="Fraction of training resets with the inherited geometry observation")
    parser.add_argument("--eval-geometry-rehearsal", action="store_true",
                        help="Also use the rehearsal split during diagnostic-only evaluation")
    parser.add_argument("--eval-geometry-estimated-contacts", action="store_true",
                        help="Use estimated contacts with geometry-only maps in a diagnostic replay")
    parser.add_argument("--lidar-distill-weight", type=float, default=0.,
                        help="Paired ground input adaptation to a frozen inherited geometry teacher")
    parser.add_argument("--lidar-teacher-weights", type=Path,
                        help="Keep the same frozen LiDAR teacher during a continuation experiment")
    parser.add_argument("--lidar-distill-starts", choices=("ground", "ground-brace"), default="ground",
                        help="Optionally add measured brace starts to same-state LiDAR pairing")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not math.isfinite(args.episode_seconds) or args.episode_seconds <= 0:
        parser.error("Episode duration must be positive and finite")
    if (
        not math.isfinite(args.knee_hold_seconds)
        or not 0.20 <= args.knee_hold_seconds <= args.episode_seconds
    ):
        parser.error("Knee hold must be at least 0.20 s and within the episode duration")
    if args.iterations < 0 or min(args.num_envs, args.eval_interval, args.rollout_steps) <= 0:
        parser.error("Invalid episode or PPO counts")
    if args.view_env is not None and (args.headless or args.iterations or not 0 <= args.view_env < args.num_envs):
        parser.error("--view-env requires a visible evaluation and an index in [0, --num-envs)")
    if not math.isfinite(args.play_speed) or args.play_speed <= 0:
        parser.error("--play-speed must be finite and positive")
    if args.demo_updates < 0:
        parser.error("Demo updates must be nonnegative")
    if not args.weights.is_file():
        parser.error(f"Missing student weights: {args.weights}")
    if args.eval_starts and (args.task != "up" or args.iterations or len(set(args.eval_starts)) != len(args.eval_starts)):
        parser.error("--eval-starts requires up, zero iterations and distinct assessment starts")
    if args.resume_optimizer and (args.task == "knee" or not args.iterations or args.fresh_actor):
        parser.error("--resume-optimizer requires traversal training with inherited Actor weights")
    if args.lidar_teacher_weights and (not args.lidar_distill_weight or not args.lidar_teacher_weights.is_file()):
        parser.error("--lidar-teacher-weights requires active LiDAR distillation and an existing file")
    if args.either_knee and args.task != "up":
        parser.error("--either-knee applies to up traversal")
    if args.eval_geometry_estimated_contacts and args.task == "knee":
        parser.error("--eval-geometry-estimated-contacts requires a traversal task")
    if args.task != "knee":
        if not all(math.isfinite(x) and x > 0 for x in (args.platform_rise, args.platform_width,
                                                       args.traversal_reward_scale, args.down_reset_distance)):
            parser.error("Traversal geometry, reset distance and reward scale must be positive")
        if min(args.eval_envs, args.collect_envs) < 1 or not 0 <= args.knee_reset_fraction <= 1:
            parser.error("Invalid traversal evaluation count or knee reset fraction")
        if not 0 <= args.low_reset_fraction <= args.knee_reset_fraction:
            parser.error("Low-pose reset fraction must fit within the mixed reset fraction")
        if not 0 <= args.near_reset_fraction <= args.knee_reset_fraction - args.low_reset_fraction + 1e-8:
            parser.error("Near-pelvis and low fractions must fit within the mixed reset fraction")
        if not 0 <= args.brace_reset_fraction <= 1 - args.knee_reset_fraction:
            parser.error("Brace reset fraction must fit outside the knee and low-pose fractions")
        if not all(math.isfinite(x) and x >= 0 for x in (args.motion_guidance_scale, args.motion_recovery_weight)):
            parser.error("Motion guidance weights must be finite and nonnegative")
        if args.drive_reward != "product" and (args.task != "up" or args.motion_stage != "transfer"
                                                or not (args.motion_guidance_scale or args.motion_audit)):
            parser.error("Weighted launch guidance requires up, transfer, and motion guidance or audit")
        if args.lift_criterion == "staged" and (args.task != "up" or not args.motion_guidance_scale):
            parser.error("Staged launch requires up and nonzero motion guidance")
        if (not math.isfinite(args.single_lift_min_forward) or args.single_lift_min_forward < 0
                or (args.single_lift_min_forward and args.lift_criterion != "staged")):
            parser.error("Minimum single release advance must be finite, nonnegative, and used with staged launch")
        if args.transfer_rebalance and (args.lift_criterion != "staged" or args.motion_stage != "transfer"):
            parser.error("Transfer rebalance requires staged launch and the transfer stage")
        if args.near_impact and (args.task != "up" or not args.near_reset_fraction or not args.motion_guidance_scale
                                 or not .60 < args.near_danger_bw <= 1.6):
            parser.error("Near impact shaping needs measured near starts and a limit above .60 and at most 1.6 bodyweights")
        if not math.isfinite(args.lidar_distill_weight) or args.lidar_distill_weight < 0:
            parser.error("LiDAR distillation weight must be finite and nonnegative")
        if args.lidar_distill_weight and (args.task != "up" or not args.sim_lidar or not args.demo_updates
                                           or not 0 < args.geometry_rehearsal_fraction < 1):
            parser.error("Paired LiDAR adaptation requires up, LiDAR, BC, and both perception domains")
        if args.lidar_distill_starts == "ground-brace" and (
                not args.lidar_distill_weight or not args.brace_reset_fraction or args.curriculum == "ground"):
            parser.error("Pairing brace starts requires active LiDAR adaptation and mixed measured brace starts")
        if args.low_reset_fraction and (not args.transition_pack or not args.transition_pack.is_file()):
            parser.error("Low-pose resets require a measured --transition-pack")
        if not 0 <= args.geometry_rehearsal_fraction <= 1 or (args.eval_geometry_rehearsal and args.iterations):
            parser.error("Geometry rehearsal diagnostics require a fraction in [0,1] and zero iterations")
        if args.eval_geometry_estimated_contacts and (
                not args.eval_geometry_rehearsal or args.geometry_rehearsal_fraction != 1
                or args.contact_observation != "estimated"):
            parser.error("Geometry with estimated contacts requires a geometry-only estimated-contact evaluation")
        if args.task == "up" and args.curriculum != "ground" and (not args.start_pack or not args.start_pack.is_file()):
            parser.error("The rise and bridge curricula require --start-pack")
        if args.contact_observation == "estimated" and not args.sim_lidar:
            parser.error("Estimated Actor contacts require --sim-lidar")
        if args.fresh_actor and args.task != "down":
            parser.error("--fresh-actor is only a down-climb comparison")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "request.json", json.loads(json.dumps(vars(args), default=str)))
    app = AppLauncher(args).app
    try:
        run(args, out)
    except BaseException:
        write_json(out / "error.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
