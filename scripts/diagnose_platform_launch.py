"""Audit launch timing, physical foot release, and paid knee reward from an evaluation trace."""

import argparse
import json
from pathlib import Path

import numpy as np


def count_streak(mask, steps):
    streak = np.zeros(mask.shape[1:], dtype=int)
    qualified = np.zeros_like(mask, dtype=bool)
    for i, tick in enumerate(mask):
        streak = np.where(tick, streak + 1, 0)
        qualified[i] = streak >= steps
    return qualified


def sustained_split_progress(split, inward, required):
    count = np.zeros(split.shape[1:], dtype=int)
    origin = np.zeros_like(count, dtype=inward.dtype)
    best = np.zeros_like(origin)
    for held, x in zip(split, inward):
        origin = np.where(held & (count == 0), x[:, None], origin)
        count = np.where(held, count + 1, 0)
        best = np.maximum(best, np.where(count >= required, x[:, None] - origin, 0.))
    return best


def report(path):
    with np.load(path, allow_pickle=False) as d:
        dt, rise = float(d["step_dt"]), float(d["height_m"])
        valid = np.arange(len(d["motion_recent_push"]))[:, None] < d["lengths"]
        window = valid & d["motion_recent_push"] & d["bilateral_braced"] & ~d["motion_unsafe"]
        arm = d["motion_arm_load"] / d["body_weight"]
        filtered = np.empty_like(arm)
        filtered[0] = np.clip(arm[0], 0, 1)
        for i in range(1, len(arm)):
            filtered[i] = filtered[i - 1] + min(dt / .08, 1.) * (np.clip(arm[i], 0, 1) - filtered[i - 1])
        components = np.stack((filtered / .20, d["motion_com_forward"] / .25,
                               d["motion_com_upward"] / .25, d["motion_torso_forward"] / .20), -1).clip(0, 1)
        sample = components[window]
        names = ("arm_load", "com_forward", "com_upward", "torso_forward")
        distribution = {
            name: {"p25": float(np.quantile(v, .25)), "median": float(np.median(v)),
                   "p75": float(np.quantile(v, .75)), "zero_fraction": float((v <= 0).mean())}
            for name, v in zip(names, sample.T) if len(v)
        }
        ground = d["foot_ground_load_N"]
        clearance = d["motion_clearance"] + rise
        clean_release = (ground < 3.) & (d["deck_foot_n"] < 3.) & (clearance > .01)
        any_single = clean_release & (ground[..., ::-1] > 8.) & valid[..., None]
        single = any_single & window[..., None]
        required = max(1, int(np.ceil(.05 / dt - 1e-8)))
        sustained = count_streak(single, required)
        frame = np.arange(len(valid))[:, None]
        measured_push = np.maximum.accumulate(np.where(d["bilateral_push"], frame, -1000), axis=0)
        raw_recent = (measured_push >= 0) & ((frame - measured_push) * dt <= .16 + 1e-8)
        arms_supported = (d["arm_support_top_N"] > 3.).all(-1)
        pre_clearance = raw_recent & arms_supported & d["bilateral_braced"] & ~d["motion_unsafe"]
        raw_split = any_single & pre_clearance[..., None]
        raw_sustained = count_streak(raw_split, required)
        raw_advance = sustained_split_progress(raw_split, d["motion_com_inward"], required)
        double = clean_release.all(-1) & window
        any_double = clean_release.all(-1) & valid
        total_knee = d["knee_dwell_reward"] + d["knee_hold_reward"] + d["ground_knee_reward"]
        positive = d["rewards"].clip(min=0).sum(-1)
        paid_knee = float(total_knee[valid].sum())
        paid_positive = float(positive[valid].sum())
        return {
            "trace": str(path), "start": str(d["start"]), "episodes": int(len(d["lengths"])),
            "push_window_frames": int(window.sum()), "push_window_episodes": int(window.any(0).sum()),
            "launch_components": distribution,
            "product_zero_fraction": float((sample.prod(-1) == 0).mean()) if len(sample) else None,
            "all_components_above_half_frames": int((sample > .5).all(-1).sum()),
            "single_release_frames": int(single.any(-1).sum()),
            "single_release_episodes": int(single.any(axis=(0, 2)).sum()),
            "single_release_050s_episodes": int(sustained.any(axis=(0, 2)).sum()),
            "double_release_frames": int(double.sum()),
            "double_release_episodes": int(double.any(0).sum()),
            "all_frames_single_release": int(any_single.any(-1).sum()),
            "all_frames_double_release": int(any_double.sum()),
            "single_release_050s_episodes_before_original_push_validity_filter": int(
                raw_sustained.any(axis=(0, 2)).sum()),
            "max_forward_progress_m_in_those_releases": float(raw_advance.max()),
            "single_release_050s_with_003m_forward_episodes_before_validity_filter": int(
                (raw_advance >= .03).any(1).sum()),
            "legacy_verified_lift_episodes": int((d["takeoff_observed"] & valid).any(0).sum()),
            "paid_knee_dwell_reward": float(d["knee_dwell_reward"][valid].sum()),
            "paid_knee_milestone_reward": float((d["knee_hold_reward"] + d["ground_knee_reward"])[valid].sum()),
            "paid_knee_dwell_and_milestone_share": paid_knee / paid_positive if paid_positive else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps([report(path) for path in args.traces], indent=2) + "\n")


if __name__ == "__main__":
    main()
