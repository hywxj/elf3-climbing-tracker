"""Extract balanced, nonterminal reset states from training-seed PhysX rollouts."""

import argparse
from pathlib import Path

import numpy as np


from elf3_climbing.contact_point_actor import EDGE_OBS_DIM, HISTORY_DIM, PROPRIO_DIM


FIELDS = ("root_pose", "joint_pos", "joint_vel", "root_lin_vel_w", "root_ang_vel_w")


def pack(paths, output):
    entries = {k: [] for k in (*FIELDS, "prev_target", "source_frame", "source_rollout", "proprio_history")}
    identity = None
    for path in paths:
        if not path.name.startswith("rehearsal_"):
            raise ValueError(f"Use a training-only rehearsal trace: {path}")
        with np.load(path, allow_pickle=False) as d:
            centers, halves = d["terrain_box_centers_w"], d["terrain_box_half_sizes"]
            tops = centers[:, 2] + halves[:, 2]
            upper = int(tops.argmax())
            contract = (tuple(d["joint_names"]), float(tops[upper]), tuple(centers[upper, :2]))
            if identity is None:
                identity = contract
            elif identity != contract:
                raise ValueError(f"Terrain or joint order differs: {path}")
            if str(d["task"]) != "up" or str(d["start"]) != "mixed":
                raise ValueError(f"Expected a mixed-start training rollout: {path}")
            weight = d["body_weight"] if "body_weight" in d else np.full(len(d["lengths"]), 371.5)
            stand_height = .904
            dwell = max(1, round(.10 / float(d["step_dt"])))
            for lane, length in enumerate(d["lengths"]):
                if length < dwell:
                    continue
                frame = np.arange(int(length))
                q = d["root_pose"][frame, lane]
                feet = d["deck_foot_n"][frame, lane]
                ground = d["ground_foot_n"][frame, lane]
                aux = d["support_aux_n"][frame, lane]
                linear = np.linalg.norm(d["root_lin_vel_w"][frame, lane], axis=1)
                upright = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
                w = weight[lane]
                safe = ((feet.min(1) >= .10*w) & (feet.sum(1) >= .50*w)
                        & (ground.sum(1) < .035*w) & (aux.sum(1) < .17*w)
                        & (upright > .83) & (linear < .38) & ~d["terminated"][frame, lane])
                enough = np.convolve(safe.astype(int), np.ones(dwell, int), "same") >= dwell
                # Keep starts with work left to do. A low pose or unfinished upward
                # motion must still earn its own standing time after reconstruction.
                still_rising = ((q[:, 2] - tops[upper]) < stand_height) | (d["stand_hold_s"][frame, lane] == 0)
                selected = frame[enough & still_rising & (d["stand_hold_s"][frame, lane] < .50)][::2]
                if not len(selected):
                    continue
                for key in FIELDS:
                    entries[key].append(d[key][selected, lane])
                entries["prev_target"].append(d["drive_target"][selected, lane])
                obs = d["observation"][selected, lane]
                old = obs[:, EDGE_OBS_DIM:EDGE_OBS_DIM + HISTORY_DIM].reshape(-1, 4, PROPRIO_DIM)
                entries["proprio_history"].append(np.concatenate((old[:, 1:], obs[:, None, :PROPRIO_DIM]), axis=1))
                entries["source_frame"].append(selected)
                entries["source_rollout"].append(np.repeat(str(path), len(selected)))
    if not entries["root_pose"]:
        raise ValueError("No balanced unfinished PhysX states found")
    names, top, center = identity
    data = {k: np.concatenate(v, axis=0) for k, v in entries.items()}
    np.savez_compressed(output, **data, joint_names=names, terrain_top=top, terrain_center_xy=center,
                        source="physx_traversal_rollout")
    print(f"{len(data['root_pose'])} balanced measured candidates from {len(np.unique(data['source_rollout']))} rollouts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pack(args.traces, args.output)


if __name__ == "__main__":
    main()
