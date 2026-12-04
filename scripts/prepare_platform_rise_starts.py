"""Extract measured low-pose starts from the existing motor-driven MuJoCo rollout."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trace = np.load(args.rollout / "pose_trace.npz", allow_pickle=False)
    command = np.load(args.rollout / "trajectory.npz", allow_pickle=False)
    model_path = args.rollout / "model.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    boxes = list(ET.parse(model_path).findall("./worldbody/geom"))
    box = next(item for item in boxes if item.get("name") == "preview_box_0")
    center, half = (np.fromstring(box.get(field), sep=" ") for field in ("pos", "size"))
    names = command["joint_names"]
    indices = [model.jnt_qposadr[model.joint(str(name)).id] for name in names]
    dt = float(trace["dt"])
    pose = trace["qpos"]
    m = dict(zip(trace["columns"], trace["metrics"].T))
    safe = ((m["left_N"] > 35) & (m["right_N"] > 35) & (m["floor_N"] < 3) & (m["other_N"] < 80)
            & (m["torso_up"] > .65) & (m["torso_z"] > .52) & (m["torso_z"] < .90)
            & (m["v"] < .75) & (m["strict"] == 0))
    dwell = round(.03 / dt)
    frames = np.flatnonzero(np.convolve(safe.astype(int), np.ones(dwell), "same") >= dwell)
    frames = frames[(frames > 0) & (frames + 1 < len(pose))][::2]
    if len(frames) < 10:
        raise ValueError("No contiguous source data for low-pose starts")
    omega = (Rotation.from_quat(pose[frames + 1, 3:7], scalar_first=True)
             * Rotation.from_quat(pose[frames - 1, 3:7], scalar_first=True).inv()).as_rotvec() / (2 * dt)
    velocity = (pose[frames + 1] - pose[frames - 1]) / (2 * dt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, joint_names=names, root_pose=pose[frames, :7],
                        joint_pos=pose[frames][:, indices], joint_vel=velocity[:, indices],
                        root_lin_vel_w=velocity[:, :3], root_ang_vel_w=omega,
                        prev_target=command["ctrl"][frames - 1], source_frame=frames,
                        terrain_top=float(center[2] + half[2]), terrain_center_xy=center[:2],
                        origin_source=str(args.rollout), source_dt=dt, source="mujoco_motor_rollout")
    print(f"{len(frames)} low-pose candidates: {args.output}")


if __name__ == "__main__":
    main()
