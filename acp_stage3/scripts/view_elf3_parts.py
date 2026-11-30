#!/usr/bin/env python3
"""Interactive MuJoCo viewer for an ELF3 motion with the payload parts (GPU OpenGL).

Plays a qpos clip on the fixture course with the gripper/basket geoms, a free camera that follows the
root, and mouse orbit/zoom. Use a desktop session (DISPLAY set); for headless GPU rendering use
MUJOCO_GL=egl with scripts/render_elf3_hands.py or the inline render commands.

    python scripts/view_elf3_parts.py                       # repaired wrist-up reference
    python scripts/view_elf3_parts.py --motion <qpos.npz> --speed 0.5 --show-collision
"""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import mujoco.viewer  # the submodule is not imported by `import mujoco`
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="assets/elf3/elf3_acp_step_06m_parts.xml")
    ap.add_argument("--motion", default="logs/elf3_parts_repair_wristup/elf3_qpos.npz")
    ap.add_argument("--record", default=None,
                    help="ACP eval record (root_p/root_quat/q) of a policy rollout instead of --motion")
    ap.add_argument("--qpos-key", default="qpos")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = motion fps)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1, help="-1: last frame")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--follow", action=argparse.BooleanOptionalAction, default=True, help="camera follows the root")
    ap.add_argument("--show-collision", action="store_true", help="show the green collision geoms (group 3)")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.model)
    d = mujoco.MjData(m)
    with np.load(args.motion if args.record is None else args.record) as f:
        if args.record is None:
            q = np.asarray(f[args.qpos_key], dtype=float)
            fps = float(np.asarray(f["fps"]).reshape(-1)[0]) if "fps" in f else 50.0
        else:  # the scene's joint order equals the contract's (29 joints after the 7-dof free joint)
            q = np.concatenate([f["root_p"][:, 0], f["root_quat"][:, 0], f["q"][:, 0]], axis=1)
            fps = 50.0
    end = len(q) if args.end < 0 else min(args.end, len(q))
    start = max(0, min(args.start, end - 1))

    viewer = mujoco.viewer.launch_passive(m, d)
    viewer.opt.geomgroup[3] = 1 if args.show_collision else 0
    viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 108.0, -18.0, 3.2
    print(f"{args.motion}: {end - start} frames at {fps:g} fps; close the window to stop", flush=True)

    dt = 1.0 / (fps * max(args.speed, 1e-3))
    t = start
    while viewer.is_running():
        t0 = time.perf_counter()
        d.qpos[: q.shape[1]] = q[t]
        mujoco.mj_forward(m, d)
        if args.follow:
            viewer.cam.lookat[:] = q[t, :3] + np.array([0.25, 0.0, 0.40])
        viewer.sync()
        time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
        t += 1
        if t >= end:
            if not args.loop:
                break
            t = start
    viewer.close()
    os._exit(0)  # GLFW/EGL teardown segfaults on this driver after a normal interpreter exit


if __name__ == "__main__":
    main()
