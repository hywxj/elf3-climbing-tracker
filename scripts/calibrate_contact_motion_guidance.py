"""Recompute candidate rewards on the same recorded PhysX trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from elf3_climbing.contact_motion_guidance import MotionGuidance, MotionSample


def classify(d, mask):
    def occurred(field):
        return (d[field].astype(bool) & mask).any(0)

    kind = np.full(len(d["lengths"]), "approach", dtype="U30")
    kind[occurred("bilateral_braced")] = "brace"
    if "stalled" in d:
        kind[occurred("stalled")] = "brace_stall"
    kind[occurred("takeoff_observed")] = "liftoff"
    kind[((d["right_knee_top_N"] > 8) & mask).any(0)] = "knee_touch"
    kind[((d["knee_hold_s"] >= .50 - 1e-6) & mask).any(0)] = "knee_held"
    if "body_transfer" in d:
        # A reset already inside must still gain clearance and stay supported.
        pelvis = d["motion_pelvis_inward"]
        inside = (pelvis >= np.maximum(pelvis[:1] + .035, .05)) & (d["motion_com_inward"] >= .05)
        transfer = inside & (d["motion_arm_load"] + d["motion_knee_load"] >= .15 * d["body_weight"])
        kind[(transfer & mask & ~d["motion_unsafe"]).any(0)] = "body_transfer"
    kind[occurred("first_foot")] = "first_foot"
    kind[occurred("both_feet")] = "both_feet"
    kind[((d["stand_hold_s"] >= 1. - 1e-6) & mask).any(0)] = "finished"
    return kind


@torch.no_grad()
def compare(path, scales, recovery, *, lift_origin=None, drive_reward=None):
    with np.load(path, allow_pickle=False) as d:
        components = {k: f"motion_{k}" for k in MotionSample._fields}
        for key, alias in (("braced", "bilateral_braced"), ("takeoff", "takeoff_observed")):
            if components[key] not in d:
                components[key] = alias
        missing = [key for key, field in components.items() if field not in d.files]
        if missing:
            return {"path": str(path), "status": "BLOCKED", "missing_motion_fields": missing}
        raw = MotionSample(*(torch.from_numpy(d[field]) for field in components.values()))
        mask = np.arange(len(raw.clearance))[:, None] < d["lengths"][None]
        kinds = classify(d, mask)
        task = str(d["task"])
        weight = torch.from_numpy(d["body_weight"])
        discount = .995 ** np.arange(len(mask))[:, None]

        def discounted(r):
            return (r * mask * discount).sum(0)

        source = {"full_return": discounted(d["baseline_reward"]),
                  "logged_guided_return": discounted(d["guided_reward"])}
        extras = dict(zip(d["guided_names"], d["guided_terms"].transpose(2, 0, 1)))
        fixed_terms = {"finish", "stability", "time", "safety", "com_crossing", "first_release",
                       "ground_first_release", "near_collision"}
        non_motion = d["guided_reward"] - sum(
            term for k, term in extras.items() if k not in fixed_terms)
        ready = torch.from_numpy(d["foothold_ready"]) if "foothold_ready" in d else None
        blocked = torch.from_numpy(d["withhold_crossing"]) if "withhold_crossing" in d else None
        for scale in scales:
            guide = MotionGuidance(weight, float(d["step_dt"]), float(d["height_m"]), down=task == "down",
                                   scale=scale, recovery_weight=recovery, stage=str(d["motion_stage"]),
                                   lift_origin=lift_origin or str(d.get("lift_origin", "legacy")),
                                   drive_reward=drive_reward or str(d.get("drive_reward", "product")))
            guide.stand_pelvis.copy_(torch.from_numpy(d["stand_pelvis"]))
            guide.filtered_upright_height.copy_(torch.from_numpy(d["upright_height"]))
            rewards, stop = [], []
            for step in range(len(mask)):
                r, _ = guide.step(MotionSample(*(x[step] for x in raw)),
                                  foothold_ready=None if ready is None else ready[step],
                                  withhold_crossing=None if blocked is None else blocked[step])
                rewards.append(sum(r.values()).numpy())
                stop.append(guide.failed.numpy().copy())
            # The transition that first crosses the time limit is paid, then
            # the candidate environment would reset the episode.
            active = ~np.r_[np.zeros_like(stop[0][None]), np.stack(stop[:-1])]
            source[f"guided_scale_{scale:g}"] = discounted((non_motion + np.stack(rewards)) * active)
        result = {"path": str(path), "task": task, "start": str(d["start"]), "trajectories": len(kinds), "groups": {}}
        for category in np.unique(kinds):
            take = kinds == category
            result["groups"][category] = {
                "count": int(take.sum()), "median_seconds": float(np.median(d["lengths"][take]) * d["step_dt"]),
                **{name: float(np.median(values[take])) for name, values in source.items()},
            }
        if "finished" not in result["groups"]:
            result["finished_return_comparison"] = "NOT RUN — no completed physical rollout"
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", type=float, nargs="+", default=[.5, .85, 1.])
    parser.add_argument("--recovery", type=float, default=.30)
    parser.add_argument("--lift-origin", choices=("legacy", "measured"))
    parser.add_argument("--drive-reward", choices=("product", "weighted", "forward-biased"))
    args = parser.parse_args()
    result = [compare(path, args.scale, args.recovery, lift_origin=args.lift_origin, drive_reward=args.drive_reward)
              for path in args.traces]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
