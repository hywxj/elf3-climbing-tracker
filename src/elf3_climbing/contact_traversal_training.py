"""Evaluation and training phases for the Contact Tracker platform extension."""

import copy
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from .contact_runner import DemonstrationReplay, make_runner, write_json
from .reference import digest
from .training_control import save_checkpoint_atomically


@torch.inference_mode()
def evaluate(env, actor, args, seed, start, output, *, collect=False, render=False):
    env.start_kind = start
    env.stage_training = False
    env.verify_stand = bool(env.progress.strict)
    env.training_perception = collect or args.eval_geometry_rehearsal
    env.capture_lidar_pairs = False
    actor.eval()
    obs, _ = env.reset(seed=seed)
    n = min(args.collect_envs if collect else args.eval_envs, env.num_envs)
    geometry_at_start = env.geometry_rehearsal[:n].clone()
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    flags = {k: torch.zeros_like(alive) for k in
             ("walked_to_edge", "bilateral_braced", "push_observed", "takeoff_observed",
              "right_knee_patch_touched", "knee_reached", "success", "terminated", "knee_impact",
              "unsafe_torso", "unsafe_collision", "knee_rebuilt", "early_bilateral_feet", "stand_verified",
              "lift_single", "lift_double", "common_collision", "near_collision_event")}
    if env.either_knee:
        flags["left_knee_patch_touched"] = torch.zeros_like(alive)
    if env.guidance is not None:
        flags.update({k: torch.zeros_like(alive) for k in
                      ("success_first", "success_both", "body_transfer", "stalled", "recovery_attempt",
                       "recovery_success")})
    longest = env.targets.new_zeros(n)
    peak_foot = longest.clone()
    torque_saturation = longest.clone()
    tracking_error = longest.clone()
    discounted_return = longest.clone()
    spans = torch.zeros_like(alive, dtype=torch.long)
    peak_stall = longest.clone()
    physical = {}
    record = args.record or collect or args.motion_audit
    trace = {}
    if render:
        i = args.view_env
        origin = env.scene.env_origins[i].cpu().numpy()
        edge = env.front_approach.edge.cpu().numpy()
        target = origin + np.r_[edge, env.knee_contacts.floor_z + .65]
        env.sim.set_camera_view(target + [-.4, -2.7, 1.0], target)
    for step in range(env.max_episode_length):
        start_wall = time.monotonic()
        inputs = obs["policy"]
        mean, logits, points = actor.action_and_plan(inputs)
        previous = env.targets[:n].clone()
        env.commit_plan(logits, points, yaw_frame=actor.plan_yaw_frame)
        obs, _, terminated, truncated, _ = env.step(mean)
        m = env.last_metrics
        for key, value in flags.items():
            value |= alive & m[key][:n]
        if env.guidance is not None:
            peak_stall = torch.where(alive, torch.maximum(peak_stall, m["peak_stall_s"][:n]), peak_stall)
            for key, value in m["physical_stats"].items():
                physical.setdefault(key, longest.new_zeros(()))
                physical[key] += (alive * value[:n]).sum()
        longest = torch.where(alive, torch.maximum(longest, m["stand_hold_s"][:n]), longest)
        feet_bw = m["target_foot_n"][:n].sum(1) / env.body_weight_N[:n]
        peak_foot = torch.where(alive, torch.maximum(peak_foot, feet_bw), peak_foot)
        torque_saturation += alive * m["drive_saturation"][:n]
        tracking_error += alive * (m["drive_target"][:n] - m["joint_pos"][:n]).abs().mean(1)
        discounted_return += alive * m["reward"][:n] * (.995 ** step)
        spans += alive
        if record:
            row = {k: m[k][:n] for k in ("root_pose", "root_lin_vel_w", "root_ang_vel_w",
                   "joint_pos", "joint_vel", "drive_target", "applied_torque", "deck_foot_n",
                   "ground_foot_n", "right_knee_top_N", "support_aux_n", "com_pos", "stand_hold_s",
                   "inward", "success", "stand_verified", "terminated")}
            row["rewards"] = torch.stack(list(m["reward_terms"].values()), dim=-1)[:n]
            if env.guidance is not None:
                row.update({f"motion_{k}": v[:n] for k, v in zip(m["motion"]._fields, m["motion"])})
                row.update(baseline_reward=m["baseline_reward"][:n], guided_reward=m["guided_reward"][:n],
                           guided_terms=torch.stack(list(m["guided_terms"].values()), dim=-1)[:n],
                           first_foot=m["success_first"][:n], both_feet=m["success_both"][:n])
                row.update({k: m[k][:n] for k in
                            ("walked_to_edge", "bilateral_braced", "takeoff_observed", "knee_hold_s",
                             "body_transfer", "stalled", "peak_stall_s", "lift_single", "lift_double",
                             "foothold_ready")})
                if "arm_forward_impulse_n_s" in m["physical_stats"]:
                    row["arm_forward_impulse_n_s"] = m["physical_stats"]["arm_forward_impulse_n_s"][:n]
                if args.motion_audit:
                    for key in ("arm_support_top_N", "bilateral_push", "foot_ground_load_N", "knee_dwell_reward",
                                "knee_hold_reward", "ground_knee_reward"):
                        row[key] = m[key][:n]
                if env.either_knee:
                    row["knee_contact_by_side"] = m["knee_contact_by_side"][:n]
                    row["knee_top_load_by_side_N"] = m["knee_top_load_by_side_N"][:n]
                if env.near_impact:
                    row["withhold_crossing"] = m["near_start"][:n]
            row.update(observation=inputs[:n], action=mean[:n], previous_target=previous)
            for key, value in row.items():
                trace.setdefault(key, []).append(value.detach().cpu().numpy().copy())
        alive &= ~(terminated[:n] | truncated[:n])
        if render:
            time.sleep(max(0., env.step_dt / args.play_speed - (time.monotonic() - start_wall)))
        if not alive.any():
            break
    contact_source = args.contact_observation
    if env.training_perception and args.geometry_rehearsal_fraction and not args.eval_geometry_estimated_contacts:
        contact_source = "measured" if args.geometry_rehearsal_fraction == 1 or contact_source == "measured" else "mixed"
    result = dict(
        seed=seed, task=args.task, start=start, episodes=n, height_m=args.platform_rise,
        counts={k: int(v.sum()) for k, v in flags.items()}, longest_stand_s=float(longest.max()),
        median_target_load_bodyweight=float(peak_foot.median()),
        mean_seconds=float(spans.float().mean() * env.step_dt),
        drive_torque_saturation=float(torque_saturation.sum() / spans.sum().clamp_min(1)),
        mean_joint_tracking_error_rad=float(tracking_error.sum() / spans.sum().clamp_min(1)),
        mean_discounted_return=float(discounted_return.mean()),
        max_stall_s=float(peak_stall.max()),
        motion_means={k: float(value / spans.sum().clamp_min(1)) for k, value in physical.items()},
        actor_perception=("geometry_diagnostic" if args.eval_geometry_rehearsal and args.geometry_rehearsal_fraction == 1
                          else "mixed_training" if env.training_perception and args.geometry_rehearsal_fraction
                          else "sim_lidar" if args.sim_lidar else "geometry"),
        contact_observation=args.contact_observation,
        actor_contact_source=contact_source,
    )
    write_json(output.with_suffix(".json"), result)
    print(result, flush=True)
    accepted = flags["stand_verified"] if env.verify_stand else flags["success"]
    accepted = accepted & ~flags["terminated"]
    if collect:
        accepted &= ~geometry_at_start
    successes = accepted.nonzero().flatten().tolist()
    if record:
        lane = max(range(n), key=lambda i: (bool(flags["success"][i]), float(longest[i]), float(peak_foot[i])))
        keep = list(range(n)) if args.motion_audit and not collect else successes if successes else [lane]
        raw = {k: np.stack(v)[:, keep] for k, v in trace.items()}
        np.savez_compressed(output.with_suffix(".npz"), **raw,
                            accepted=np.isin(keep, successes), lane_ids=keep, lengths=spans.cpu().numpy()[keep],
                            nominal=env.nominal_absolute.cpu().numpy(), joint_names=env.reference_np["joint_names"],
                            step_dt=env.step_dt, task=args.task, start=start, reward_names=list(m["reward_terms"]),
                            perception=env.traversal_args.contact_observation, lidar=env.contact_lidar is not None,
                            geometry_teacher=geometry_at_start.cpu().numpy()[keep],
                            body_weight=env.body_weight_N[keep].cpu().numpy(),
                            height_m=args.platform_rise,
                            **({"guided_names": list(m["guided_terms"]),
                                "motion_stage": args.motion_stage,
                                "lift_origin": env.guidance.lift_origin,
                                "drive_reward": env.guidance.drive_reward,
                                "stand_pelvis": env.guidance.stand_pelvis[keep].cpu().numpy(),
                                "upright_height": env.guidance.filtered_upright_height[keep].cpu().numpy()}
                               if env.guidance is not None else {}),
                            **{k: env.reference_np[k] for k in ("terrain_box_centers_w", "terrain_box_quat_wxyz",
                                                              "terrain_box_half_sizes")})
        if collect and successes:
            return result, [(raw["observation"][:int(spans[i]), j],
                             raw["drive_target"][:int(spans[i]), j] - env.nominal_absolute.cpu().numpy())
                            for j, i in enumerate(keep) if i in successes]
    return result, []


class SuccessReplay:
    """Rehearse measured reachable targets from successful training probes."""

    def __init__(self, device, seed):
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.obs = self.y = None

    def add(self, episodes):
        if episodes:
            for k, attr in enumerate(("obs", "y")):
                values = torch.as_tensor(np.concatenate([row[k] for row in episodes]), device=self.device)
                previous = getattr(self, attr)
                setattr(self, attr, (values if previous is None else torch.cat((previous, values)))[-32768:])

    def load_certified(self, files, env, args):
        for path in files:
            with np.load(path, allow_pickle=False) as pack:
                if (str(pack["task"]) != args.task or str(pack["perception"]) != args.contact_observation
                        or bool(pack["lidar"]) != args.sim_lidar
                        or tuple(pack["joint_names"]) != tuple(env.reference_np["joint_names"])
                        or not np.isclose(float(pack["height_m"]), args.platform_rise)
                        or not np.isclose(float(pack["step_dt"]), env.step_dt)
                        or not np.allclose(pack["nominal"], env.nominal_absolute.cpu().numpy())):
                    raise ValueError(f"Certified replay contract differs: {path}")
                episodes = []
                for lane in np.flatnonzero(pack["accepted"]):
                    if "geometry_teacher" in pack and pack["geometry_teacher"][lane]:
                        continue
                    end = int(pack["lengths"][lane])
                    hold = 1. if env.progress.strict else .50
                    accepted = (end > 0 and np.max(pack["stand_hold_s"][:end, lane]) >= hold - 1e-6
                                and bool(pack["success"][:end, lane].any())
                                and not pack["terminated"][:end, lane].any())
                    if accepted:
                        obs = pack["observation"][:end, lane]
                        target = pack["drive_target"][:end, lane] - pack["nominal"]
                        if not np.isfinite(obs).all() or not np.isfinite(target).all():
                            raise ValueError(f"Nonfinite certified replay: {path}")
                        episodes.append((obs, target))
                if not episodes:
                    raise ValueError(f"No certified successful rollouts in {path}")
                self.add(episodes)

    def update(self, runner, additional_loss=None):
        if self.obs is None:
            return None
        idx = torch.randint(len(self.obs), (384,), generator=self.generator, device=self.device)
        actor = runner.alg.policy.actor
        loss = F.smooth_l1_loss(actor(self.obs[idx]), self.y[idx], beta=.05)
        runner.alg.optimizer.zero_grad(set_to_none=True)
        (loss if additional_loss is None else loss + additional_loss).backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
        runner.alg.optimizer.step()
        return loss.detach()


def train(env, actor, weights, args, out):
    ckpt = weights["infos"]["contract"]
    base_task = "single_contact_tracker_ground_to_right_knee_v1"
    ref_hash = digest(args.reference)
    if ckpt["reference_sha256"] != ref_hash or ckpt["task"] not in (base_task, "contact_platform_traversal_v1"):
        raise ValueError("A compatible 9500-derived Contact Tracker checkpoint is required")
    original = ckpt["task"] == base_task
    if original and weights["iter"] != 9500:
        raise ValueError("Initialize the traversal line with the original 9500 checkpoint")
    if not original and ckpt["direction"] != args.task:
        raise ValueError("Use a checkpoint trained in the same traversal direction")
    if not original and (ckpt["perception"] != args.contact_observation or ckpt["lidar"] != args.sim_lidar):
        if not args.adapt_perception:
            raise ValueError("Use --adapt-perception to initialize a new sensor adaptation run")
    runner = make_runner(env, args, actor, log_dir=str(out / "tensorboard") if args.iterations else None)
    policy = runner.alg.policy
    source = weights["model_state_dict"]
    if not args.fresh_actor:
        migrated = copy.copy(source)
        critic = policy.critic[0].weight
        if source["critic.0.weight"].shape != critic.shape:
            donor = source["critic.0.weight"]
            if donor.shape[1] > critic.shape[1] or donor.shape[0] != critic.shape[0]:
                raise ValueError("Incompatible critic input migration")
            initial = torch.zeros_like(critic)
            initial[:, :donor.shape[1]] = donor.to(critic.device)
            migrated["critic.0.weight"] = initial
        policy.load_state_dict(migrated)
        matched = {k: torch.equal(v.cpu(), source["actor." + k]) for k, v in actor.state_dict().items()}
        if not all(matched.values()):
            raise ValueError("Actor migration changed inherited weights")
        from .contact_point_actor import PointContactActor

        donor = PointContactActor().to(env.device)
        donor.load_state_dict({k.removeprefix("actor."): v for k, v in source.items() if k.startswith("actor.")})
        with torch.inference_mode():
            sample = runner.env.obs["policy"][:min(32, env.num_envs)]
            actor_delta = float((actor(sample) - donor(sample)).abs().max())
        if actor_delta > 1e-6:
            raise ValueError("9500 action mismatch on identical observations")
        teacher = donor.eval().requires_grad_(False) if args.lidar_distill_weight else None
        if args.lidar_teacher_weights:
            teacher_ckpt = torch.load(args.lidar_teacher_weights, map_location="cpu", weights_only=True)
            if teacher_ckpt["infos"]["contract"]["reference_sha256"] != ref_hash:
                raise ValueError("Frozen LiDAR teacher uses a different robot reference")
            teacher.load_state_dict({k.removeprefix("actor."): v
                                     for k, v in teacher_ckpt["model_state_dict"].items() if k.startswith("actor.")})
    else:
        actor_delta = None
        teacher = None
    optimizer_init = "fresh"
    if args.resume_optimizer:
        if (original or source["critic.0.weight"].shape != policy.critic[0].weight.shape
                or "optimizer_state_dict" not in weights or args.adapt_perception):
            raise ValueError("Adam restore requires a same-architecture traversal checkpoint and perception")
        runner.alg.optimizer.load_state_dict(weights["optimizer_state_dict"])
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = args.learning_rate
        optimizer_init = "checkpoint_adam"
    initial_examples = ckpt.get("replay_examples") or ckpt.get("cloning_examples") or []
    examples = args.examples or initial_examples
    if args.task == "down":
        examples = []
    demo = None
    if (args.iterations or args.preflight) and examples and args.demo_updates:
        demo = DemonstrationReplay(examples, env.device, args.seed, point=True,
                                   stop_after_knee=bool(args.motion_guidance_scale))
        if args.curriculum == "bridge" or args.brace_reset_fraction:
            env.load_demonstration_starts(examples, cloning_split_paths=ckpt.get("cloning_examples"),
                                          holdout_prelaunch=bool(args.brace_reset_fraction))
            if args.brace_reset_fraction and env.prelaunch_starts:
                env.brace_bank = {k: torch.cat([bank[k] for bank in env.prelaunch_starts])
                                  for k in env.prelaunch_starts[0]}
            if args.brace_reset_fraction and env.prelaunch_eval_starts:
                env.brace_eval_bank = {k: torch.cat([bank[k] for bank in env.prelaunch_eval_starts])
                                       for k in env.prelaunch_eval_starts[0]}
    if args.brace_reset_fraction and (args.iterations or args.preflight) and env.brace_bank is None:
        raise ValueError("Brace starts require a verified physical prelaunch bank")
    online = SuccessReplay(env.device, args.seed + 1)
    replay_paths = list(args.success_replay or [])
    collected_paths = []
    if (not original and ckpt["perception"] == args.contact_observation and ckpt["lidar"] == args.sim_lidar
            and np.isclose(ckpt["height_m"], args.platform_rise) and np.isclose(ckpt["width_m"], args.platform_width)):
        collected_paths = [Path(p) for p in ckpt.get("collected_replay_files", []) if Path(p).is_file()]
    replay_paths = list(dict.fromkeys([*replay_paths, *collected_paths]))
    if replay_paths:
        online.load_certified(replay_paths, env, args)
    contract = {
        "task": "contact_platform_traversal_v1", "direction": args.task, "height_m": args.platform_rise,
        "width_m": args.platform_width, "perception": args.contact_observation, "lidar": args.sim_lidar,
        "reference_sha256": ref_hash, "source_sha256": digest(args.weights),
        "replay_examples": [str(p) for p in examples], "cloning_examples": ckpt.get("cloning_examples"),
        "actor_dims": 1026, "critic_dims": int(policy.critic[0].in_features),
        "actor_initial_max_delta_rad": actor_delta,
        "action": "nominal_plus_radian_offset", "step_dt": env.step_dt,
        "reward_scale": args.traversal_reward_scale, "optimizer_init": optimizer_init,
        "geometry_rehearsal_fraction": args.geometry_rehearsal_fraction,
        "motion_guidance_scale": args.motion_guidance_scale,
        "motion_recovery_weight": args.motion_recovery_weight,
        "motion_guidance_budgets": env.guidance.budget if env.guidance is not None else {},
        "motion_stage": args.motion_stage, "lidar_distill_weight": args.lidar_distill_weight,
        "lidar_distill_starts": args.lidar_distill_starts,
        "lidar_teacher_weights": str(args.lidar_teacher_weights or args.weights) if teacher is not None else None,
        "lift_origin": args.lift_origin,
        "drive_reward": args.drive_reward,
        "lift_criterion": args.lift_criterion,
        "single_lift_min_forward": args.single_lift_min_forward,
        "transfer_rebalance": args.transfer_rebalance,
        "near_impact": args.near_impact, "near_danger_bw": args.near_danger_bw,
        "either_knee": args.either_knee,
        "heading_and_drive_budget": 4. * args.motion_guidance_scale if args.drive_reward != "product" else None,
        "brace_reset_fraction_effective": args.brace_reset_fraction if env.brace_bank is not None else 0.,
        "mixed_reset_fractions": {"ground": 1 - args.knee_reset_fraction - args.brace_reset_fraction,
                                  "brace": args.brace_reset_fraction,
                                  "knee": args.knee_reset_fraction - args.low_reset_fraction - args.near_reset_fraction,
                                  "near": args.near_reset_fraction, "low": args.low_reset_fraction},
        "low_reset_fraction_requested": args.low_reset_fraction, "low_reset_fraction_effective": args.low_reset_fraction,
        "init_actor_9500": not args.fresh_actor, "curriculum": args.curriculum,
        "ppo": runner.cfg["algorithm"], "rollout_steps": args.rollout_steps, "bc_updates": args.demo_updates,
        "historical_bc_samples": int(len(demo.weights)) if demo is not None else 0,
        "certified_bc_samples": int(len(online.obs)) if online.obs is not None else 0,
        "certified_replay_files": [str(path) for path in (args.success_replay or [])],
        "collected_replay_files": [str(path) for path in collected_paths],
    }
    write_json(out / "contract.json", contract)
    runner.current_learning_iteration = 9500 if original else int(weights["iter"])
    stop = runner.current_learning_iteration + args.iterations
    best = None
    training_start = ("platform" if args.task == "down" else "ground" if args.curriculum == "ground" else "mixed")
    evaluation_start = "platform" if args.task == "down" else "ground"
    if args.eval_starts:
        cases = {"ground": ("full", True), "brace": ("brace", env.brace_eval_bank),
                 "knee": ("knee_rise", env.knee_bank), "near": ("near", env.near_bank),
                 "low": ("low_rise", env.transition_bank)}
        reports = {}
        for start in args.eval_starts:
            name, bank = cases[start]
            if bank is None:
                raise ValueError(f"Missing measured {start} assessment starts")
            reports[start], _ = evaluate(env, actor, args, args.eval_seed, start,
                                         out / f"{name}_{runner.current_learning_iteration:05d}",
                                         render=args.view_env is not None)
        write_json(out / "completion.json", {"status": "COMPLETED", "iteration": runner.current_learning_iteration,
                                             "evaluations": reports})
        return

    def rehearsal():
        if not args.demo_updates or (demo is None and online.obs is None):
            return {}
        with torch.no_grad():
            sample = runner.env.obs["policy"][:min(64, env.num_envs)]
            mean_before = actor(sample)
            sigma = policy.log_std.exp().clamp_min(1e-6)
        losses = []
        adaptation = []
        brace_pairs = []
        pairs = env.lidar_pairs
        env.lidar_pairs = []
        for i in range(args.demo_updates):
            extra = None
            if teacher is not None and i < len(pairs):
                geom, lidar, brace_fraction = pairs[i]
                with torch.no_grad():
                    target = teacher(geom)
                # Rollout callbacks run outside inference mode. The stored
                # inputs came from inference sampling and need normal tensors.
                loss = F.smooth_l1_loss(actor(lidar.clone()), target, beta=.05)
                extra = args.lidar_distill_weight * loss
                adaptation.append(loss.detach())
                brace_pairs.append(brace_fraction)
            value = online.update(runner, extra) if i % 2 == 0 or demo is None else None
            if value is None and demo is not None:
                value = demo.update(runner, extra)
            if value is not None:
                losses.append(value)
        if not losses:
            return {}
        with torch.no_grad():
            # BC updates Actor means. PPO's log_std is outside this objective.
            kl = .5 * ((actor(sample) - mean_before) / sigma).square().sum(1).mean()
        terms = {"demo_loss": float(torch.stack(losses).mean()), "demo_policy_kl": float(kl)}
        if adaptation:
            terms["lidar_pair_loss"] = float(torch.stack(adaptation).mean())
            terms["lidar_pair_brace_fraction"] = float(torch.stack(brace_pairs).mean())
        return terms

    while True:
        it = runner.current_learning_iteration
        first = it == (9500 if original else weights["iter"])
        path = out / f"checkpoint_{it:05d}.pt"
        if args.iterations and not first:
            save_checkpoint_atomically(runner, path, infos={"contract": contract, "evaluation": "pending"})
        report, _ = evaluate(env, actor, args, args.eval_seed, evaluation_start, out / f"full_{it:05d}",
                             render=args.view_env is not None)
        local = None
        low = None
        near = None
        if args.task == "up" and args.curriculum != "ground":
            local, _ = evaluate(env, actor, args, args.eval_seed, "knee", out / f"knee_rise_{it:05d}")
        brace = None
        if env.brace_eval_bank is not None and (first or args.motion_guidance_scale):
            brace, _ = evaluate(env, actor, args, args.eval_seed, "brace", out / f"brace_{it:05d}")
        if env.near_bank is not None:
            near, _ = evaluate(env, actor, args, args.eval_seed, "near", out / f"near_{it:05d}")
        if args.task == "up" and env.transition_bank is not None and (first or args.eval_low_each):
            low, _ = evaluate(env, actor, args, args.eval_seed, "low", out / f"low_rise_{it:05d}")
            if first and args.iterations and low["counts"]["early_bilateral_feet"] < max(1, low["episodes"] // 2):
                contract["low_reset_fraction_effective"] = 0.
                contract["mixed_reset_fractions"]["knee"] += args.low_reset_fraction
                contract["mixed_reset_fractions"]["low"] = 0.
                args.low_reset_fraction = 0.
                write_json(out / "contract.json", contract)
        if args.iterations:
            save_checkpoint_atomically(runner, path, infos={"contract": contract, "full": report, "local": local,
                                                           "low": low, "brace": brace, "near": near,
                                                           "evaluation": "complete"})
            counts = report["counts"]
            score = (counts["success"], -(counts["unsafe_collision"] + counts["knee_impact"] + counts["unsafe_torso"]),
                     counts["stand_verified"], report["longest_stand_s"],
                     counts.get("success_both", 0), counts["knee_reached"], counts["walked_to_edge"],
                     -report["mean_seconds"])
            tracks = {"best": score}
            if local is not None:
                counts = local["counts"]
                tracks["best_local"] = (counts["success"], counts.get("success_both", 0),
                                        counts.get("success_first", 0), counts.get("body_transfer", 0),
                                        -counts["unsafe_collision"], local["longest_stand_s"],
                                        local["median_target_load_bodyweight"])
            if low is not None:
                counts = low["counts"]
                tracks["best_rise"] = (counts["success"], -counts["knee_impact"], low["longest_stand_s"],
                                       -counts["terminated"])
            if best is None:
                best = {}
            for label, rank in tracks.items():
                if label not in best or rank > best[label]:
                    best[label] = rank
                    temp = out / ("." + label + ".pt")
                    temp.symlink_to(path.name)
                    os.replace(temp, out / (label + ".pt"))
        progress_reports = (report, local, low, brace, near)
        observed_success = any(item and item["counts"]["success"] for item in progress_reports)
        if not first and args.demo_updates and (it < stop or observed_success):
            print(f"Collecting training-seed success traces after checkpoint {it}", flush=True)
            rehearsal_path = out / f"rehearsal_{it:05d}"
            _, episodes = evaluate(env, actor, args, args.seed + it, training_start, rehearsal_path, collect=True)
            online.add(episodes)
            if episodes:
                contract["collected_replay_files"].append(str(rehearsal_path.with_suffix(".npz")))
                write_json(out / "contract.json", contract)
                save_checkpoint_atomically(runner, path, infos={"contract": contract, "full": report, "local": local,
                                                               "low": low, "brace": brace, "near": near,
                                                               "evaluation": "complete"})
        if it == stop:
            write_json(out / "completion.json", {"status": "COMPLETED", "iteration": it, "full": report,
                                                 "local": local, "low": low, "brace": brace, "near": near})
            break
        env.start_kind = training_start
        env.training_perception = True
        env.verify_stand = False
        env.capture_lidar_pairs = teacher is not None
        env.stage_training = args.task == "up" and args.curriculum == "bridge"
        with torch.inference_mode():
            runner.env.obs, _ = env.reset(seed=args.seed + it)
        count = min(args.eval_interval, stop - it)
        runner.learn(count, checkpoint_callback=lambda _: None, update_callback=rehearsal)
    if runner.writer is not None:
        runner.writer.close()
