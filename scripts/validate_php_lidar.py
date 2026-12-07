"""Check consecutive 20 Hz LiDAR packets against the PHP teacher's terrain grid."""
import argparse
import json
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from elf3_climbing.php_lidar_check import compare_packet
from elf3_climbing.php_range_image import RANGE_SHAPE, project_returns
from scipy.spatial.transform import Rotation, Slerp

from replay_head_lidar import build_scene

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / "php_teacher_31000/elf3_course"
PHASES = ("first_approach", "first_bearing", "first_pass", "second_approach", "second_bearing", "ground_landing")
GRID = np.stack(np.meshgrid(np.arange(-8, 9) * .1, np.arange(-8, 9) * .1, indexing="xy"), -1).reshape(-1, 2)


def make_model(hardware):
    # Each surface in the archived OBJ is an axis-aligned solid with eight vertices.
    boxes = []
    vertices = [list(map(float, line.split()[1:])) for line in (COURSE / "route_0_terrain.obj").read_text().splitlines() if line.startswith("v ")]
    world = ET.Element("worldbody")
    for v in np.array(vertices).reshape(-1, 8, 3):
        low, high = v.min(0), v.max(0)
        boxes.append((low, high))
        ET.SubElement(world, "geom", type="box", pos=" ".join(map(str, (low+high)/2)), size=" ".join(map(str, (high-low)/2)))
    scene = ET.Element("mujoco")
    scene.append(world)
    with tempfile.NamedTemporaryFile(suffix=".xml") as f:
        ET.ElementTree(scene).write(f.name)
        model = build_scene(hardware / "elf3.xml", Path(f.name))
    return model, boxes


def render(model, data, times, motion, rotations, joint_addr, start, sequence, rng):
    rays = sequence[np.linalg.norm(sequence[:, :3], axis=1) > .5]
    returns = []
    site = model.site("head_lidar_mount").id
    head = model.body("head_y_link").id
    for j in range(10):
        direction = rays[(rays[:,3] >= j*.005) & (rays[:,3] < (j+1)*.005), :3]
        if not len(direction):
            continue
        t = start + (j + .5) * .005
        row = np.searchsorted(times, t, side="right") - 1
        alpha = (t-times[row]) / (times[row+1]-times[row])
        pose = (1-alpha)*motion[row] + alpha*motion[row+1]
        data.qpos[:3] = pose[:3]
        data.qpos[3:7] = rotations(t).as_quat(scalar_first=True)
        data.qpos[joint_addr] = pose[7:36]
        mujoco.mj_forward(model, data)
        origin = data.site_xpos[site]
        world_rays = np.ascontiguousarray(direction @ data.site_xmat[site].reshape(3, 3).T)
        ids = np.empty(len(direction), np.int32)
        distance = np.empty(len(direction))
        mujoco.mj_multiRay(model, data, origin, world_rays.ravel(), None, True, head, ids, distance, None, len(direction), 70.)
        valid = (ids >= 0) & (distance >= .1)
        measured = distance + rng.normal(0, .02, len(distance))
        valid &= (measured >= .1) & (measured <= 70.)
        returns.append(direction[valid] * measured[valid, None])
    return project_returns(np.concatenate(returns))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hardware", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[61991, 75403, 88093])
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--pattern", type=Path, required=True)
    p.add_argument("--range-frames", type=int, default=RANGE_SHAPE[0], choices=[RANGE_SHAPE[0]])
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    with np.load(a.pattern) as archive:
        pattern = archive["rays"]
    model, boxes = make_model(a.hardware)
    data = mujoco.MjData(model)
    stats = []
    valid_errors = []
    front_cells = []
    for seed in a.seeds:
        folder = COURSE.parent / "evaluation" / str(seed)
        report = json.loads((folder/"report_31000.json").read_text())
        with np.load(folder/"trace_31000_ground.npz") as trace:
            states, alive, dt = trace["states"], trace["alive"], float(trace["dt"])
            joints = [model.jnt_qposadr[model.joint(n).id] for n in trace["joints"]]
        for lane in range(a.lanes):
            s = states[alive[:,lane],lane]
            times = np.arange(len(s))*dt
            rot = Slerp(times, Rotation.from_quat(s[:,3:7], scalar_first=True))
            rng = np.random.default_rng(seed+lane)
            for phase in PHASES:
                # Observe the terrain before reaching the event. No future packets.
                tick = int(round(report["events_s"][lane][phase]/dt)) - 5
                if tick*dt < a.range_frames/20:
                    continue
                end_packet = int(np.floor(tick*dt*20 + 1e-8))
                tag = f"{seed}-{lane}-{phase}"
                frames = [render(model,data,times,s,rot,joints,i*.05,pattern[i % len(pattern)],rng)
                          for i in range(end_packet-a.range_frames,end_packet)]
                for i, frame in enumerate(frames):
                    t = (end_packet-a.range_frames+1+i)*.05
                    anchor = np.array([np.interp(t, times, s[:,k]) for k in range(3)])
                    quat = rot(t).as_quat(scalar_first=True)
                    w,x,y,z = quat
                    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                    c, sn = np.cos(yaw), np.sin(yaw)
                    xy = GRID @ np.array([[c,sn],[-sn,c]]) + anchor[:2]
                    reference = np.full(len(xy), -np.inf)
                    for lo,hi in boxes:
                        inside = ((xy>=lo[:2]) & (xy<=hi[:2])).all(1)
                        reference[inside] = np.maximum(reference[inside], hi[2])
                    errors = compare_packet(frame,anchor,quat,np.column_stack((xy,reference)))
                    valid = np.isfinite(errors)
                    valid_errors.append(errors[valid])
                    front_cells.append(valid.reshape(17,17)[6:11,9:16])
                    stats.append(dict(seed=seed,lane=lane,phase=phase,packet=i,
                                      matched=int(valid.sum()),mean_absolute_m=float(errors[valid].mean()) if valid.any() else None))
        print("finished",seed,flush=True)
    errors = np.concatenate(valid_errors)
    if not errors.size:
        raise RuntimeError("No observed terrain cells across validation windows")
    metrics = dict(packets=a.range_frames, frequency_hz=20, range_shape=[a.range_frames, 32, 128],
                   packet_samples=len(stats), windows=len(stats)//a.range_frames,
                   coverage=errors.size/(len(stats)*len(GRID)), mae_m=float(errors.mean()),
                   p95_m=float(np.percentile(errors, 95)), front_center_coverage=float(np.mean(front_cells)),
                   error_over_10cm=float(np.mean(errors > .1)))
    (a.output/"metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (a.output/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False))

if __name__ == "__main__":
    main()
