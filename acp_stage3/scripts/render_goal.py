#!/usr/bin/env python3
"""Render a saved ACP goal-terrain rollout with the terrain boxes and a visible gripper.

Example:
    python acp_stage3/scripts/render_goal.py \
        --rollout acp_stage3_rollouts/stage3_high_platform_L9_i0.npz \
        --scene assets/elf3/elf3_acp_step_06m_parts.xml \
        --out acp_stage3_rollouts/high_platform_L9.mp4
"""

from __future__ import annotations

import argparse
import os
from math import atan2, cos, sin
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--scene", required=True, help="MuJoCo XML with the ELF3 robot (and optional fixed course)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--azimuth", type=float, default=90.0)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--distance", type=float, default=4.2)
    ap.add_argument("--look-z", type=float, default=0.55)
    args = ap.parse_args()

    data = np.load(args.rollout)
    q, boxes = data["qpos"], data["boxes"]
    spec = mujoco.MjSpec.from_file(args.scene)
    for name in ("competition_course_entry", "competition_course_high", "competition_course_exit"):
        try:
            spec.delete(spec.geom(name))
        except Exception:
            pass
    xs, ys = [], []
    for b in boxes:
        cx, cy, top, c, s, hx, hy, hz = [float(x) for x in b]
        if hx <= 0:
            continue
        xs += [cx - hx, cx + hx]
        ys += [cy - hy, cy + hy]
        yaw = atan2(s, c)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz],
                                pos=[cx, cy, top - hz], quat=[cos(yaw / 2), 0.0, 0.0, sin(yaw / 2)],
                                rgba=[0.55, 0.45, 0.35, 1.0], contype=0, conaffinity=0, group=2)
    m = spec.compile()
    for name, rgba in (("l_gripper_palm", (0.95, 0.55, 0.15, 1.0)),
                       ("l_gripper_finger0", (0.25, 0.25, 0.28, 1.0)),
                       ("l_gripper_finger1", (0.25, 0.25, 0.28, 1.0))):
        try:
            gid = m.geom(name).id
        except KeyError:
            continue
        m.geom_group[gid] = 2
        m.geom_rgba[gid] = rgba
    m.vis.global_.offwidth, m.vis.global_.offheight = args.width, args.height
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = args.azimuth, args.elevation, args.distance
    cam.lookat[:] = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, args.look_z]
    opt = mujoco.MjvOption()
    r = mujoco.Renderer(m, args.height, args.width)
    step = max(1, int(round(float(data["fps"]) / args.fps)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(out, fps=args.fps, codec="libx264", quality=8)
    for f in range(0, len(q), step):
        d.qpos[:] = q[f]
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam, opt)
        w.append_data(r.render())
    w.close()
    print(f"wrote {out} ({len(range(0, len(q), step))} frames), success {bool(data['success'])}, fell {bool(data['fell'])}")


if __name__ == "__main__":
    main()
