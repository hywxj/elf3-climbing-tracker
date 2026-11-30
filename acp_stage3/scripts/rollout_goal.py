#!/usr/bin/env python3
"""Run one deterministic ACP Stage 3 goal episode and save qpos/terrain boxes for rendering.

Example:
    python acp_stage3/scripts/rollout_goal.py --ckpt logs/acp_elf3_stage3_ref/last.pt \
        --terrain high_platform --levels 0,9 --out-dir acp_stage3_rollouts
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

import supermimic.acp.networks as networks
from supermimic.acp import robots
from supermimic.acp.env import TrackingSim
from supermimic.acp.goal import LEVELS, TERRAIN_TYPES, GoalCfg, GoalTask, make_terrains
from supermimic.acp.lidar import LidarCfg, LidarPerception
from supermimic.acp.mdp import MDP, OBS_DIM, REF_ORI_DIMS, RewardCfg
from supermimic.acp.motion import CONTROL_DT, MotionLib
from supermimic.acp.networks import Policy
from supermimic.acp.planner import ContactPlanner, PlannerCfg, PlannerScan, plan
from supermimic.acp.task import ContactCfg, ContactTask, PaperReward, PaperRewardCfg
from supermimic.rotations import mat_to_quat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--terrain", default="stairs_17_30", choices=TERRAIN_TYPES)
    ap.add_argument("--levels", default="0,3,6,9", help="comma-separated difficulty levels")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--out-dir", default="acp_stage3_rollouts")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location=dev)
    ia = ck["init_args"]
    robot = robots.resolve(ia.get("robot"))
    motion_dir = ia.get("motion_dir") or robot.MOTION_DIR
    kin = robots.kinematics(robot, dev)
    motion = MotionLib.from_dir(motion_dir, kin, dev, pattern=robot.MOTION_GLOB, joint_names=robot.JOINT_NAMES)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), RewardCfg())
    ctc = ContactTask(ContactCfg(**ck["ctc_cfg"]), mdp, motion_dir, dev, robot=robot)
    ta = dict(ck["terrain_args"])
    terrains = make_terrains(instances=ta["instances"], seed=ta["seed"], stand_height=ta["stand_height"],
                             types=TERRAIN_TYPES)
    motion.attach_terrains(terrains["boxes"])
    goal = GoalTask(GoalCfg(**ck["goal_cfg"]), ctc, PaperReward(PaperRewardCfg(**ck["reward_cfg"]), ctc), terrains)
    pcfg = PlannerCfg(**ck["planner_cfg"])
    scan = PlannerScan(pcfg, dev)
    planner = ContactPlanner(OBS_DIM - REF_ORI_DIMS, pcfg).to(dev)
    planner.load_state_dict(ck["planner"])
    planner.eval()
    networks.AMP_DTYPE = torch.bfloat16 if ck["args"].get("amp", "none") == "bf16" else None
    pi = Policy(OBS_DIM, ctc.cmd_dim, hist=ia["hist"]).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    lc = dict(ck["lidar_cfg"])
    for key in ("fov_v_deg", "mount_pos", "grid_x", "grid_y", "roi_x", "roi_y"):
        lc[key] = tuple(lc[key])
    lidar = LidarPerception(LidarCfg(**lc), kin, 1, dev, robot)
    lidar_every = max(1, int(round(1.0 / (lidar.cfg.frame_hz * CONTROL_DT))))
    env = TrackingSim(1, motion, mdp, dev, eval_mode=True, goal=goal, num_goal_envs=1, robot=robot)
    Hh = ia["hist"]
    ti = TERRAIN_TYPES.index(args.terrain)

    with torch.no_grad():
        for level in [int(v) for v in args.levels.split(",")]:
            idx = (ti * LEVELS + level) * ta["instances"] + args.instance
            env.next_terrains = torch.tensor([idx], device=dev)
            env.done_eval.zero_()  # eval flags latch across resets
            env.failed_eval.zero_()
            env.reset(torch.tensor([0], device=dev))
            lidar.reset_at(env.state(), env.boxes(), torch.tensor([0], device=dev))
            hist, qpos, reached = None, [], False
            done, step = False, 0
            while not done and step < goal.cfg.max_steps:
                S = env.state()
                if step % lidar_every == 0:
                    lidar.update(S, env.boxes())
                qpos.append(torch.cat((S[0], mat_to_quat(S[1]), S[4]), -1)[0].cpu().numpy())
                o = env.observe()
                hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                g = goal.command(S, env.goal_w)
                z = -lidar.height_scan(S, scan.offsets)
                pw, pv = plan(planner, scan, pcfg, ctc, hist, S, env.f, env.v, None, noise=False, goal=g, z=z)
                scan_t = lidar.height_scan(S, ctc.scan_offsets)
                env.step(pi(hist, ctc.command(S, env.f, env.v, None, noise=False, targets_w=pw, valid=pv, goal=g, scan=scan_t)))
                done = bool(env.done_eval[0])
                if not done:
                    reached |= bool(goal.reached(env.state(), env.goal_w)[0])
                step += 1
            fell = bool(env.failed_eval[0])
            out = out_dir / f"stage3_{args.terrain}_L{level}_i{args.instance}.npz"
            np.savez_compressed(out, qpos=np.asarray(qpos, np.float32), fps=np.float64(50.0),
                                boxes=terrains["boxes"][idx].cpu().numpy(), level=level,
                                success=bool(reached and not fell), fell=fell, steps=len(qpos))
            print(f"{args.terrain} L{level}: steps {len(qpos)}, reached {reached}, fell {fell} -> {out}")


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    main()
