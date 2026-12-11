#!/usr/bin/env python3
"""Closed-loop MuJoCo Sim2Sim verification of an exported ELF3 elevation-map ONNX student.

Runs 500 Hz MuJoCo physics (50 Hz policy control, decimation=10) with:
  - Pure ONNXRuntime inference on the exported student .onnx
  - Exact 5-frame alphabetical actor_obs history matching Holosoma ObservationManager
  - 20 Hz persistent MID-360 rolling elevation map (analytic FOV [-52,+7] deg + 4-pt occlusion + pose reprojection)
  - Starting on the 40 cm entry platform in front of High1 (route_0 and route_2 centerline straight-on)
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ["MUJOCO_GL"] = "egl"
os.environ.pop("LIBGL_ALWAYS_SOFTWARE", None)
os.environ.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = REPO_ROOT.parent
sys.path.insert(0, str(WORKSPACE / "elf3-climbing-tracker/src"))
sys.path.insert(0, str(REPO_ROOT / "php_teacher_31000/evaluation"))

from elf3_climbing.model import model_file
from elf3_climbing.php_course import terrain_arrays

GRID_NX, GRID_NY, GRID_RES = 26, 16, 0.10
X_MIN, Y_MIN = -0.60, -0.80
LIDAR_OFFSET_TORSO_Z = 0.2185
MIN_ELEV_RAD = float(np.deg2rad(-52.0))
MAX_ELEV_RAD = float(np.deg2rad(7.0))


def bake_height_lut(obj_path: Path, res: float = 0.02):
    mesh = trimesh.load(str(obj_path), force="mesh")
    bmin, bmax = mesh.bounds
    x0 = float(np.floor(bmin[0] / res) * res)
    y0 = float(np.floor(bmin[1] / res) * res)
    nx = int(np.ceil((bmax[0] - x0) / res)) + 1
    ny = int(np.ceil((bmax[1] - y0) / res)) + 1
    lut = np.zeros((nx, ny), dtype=np.float32)
    for tri in np.asarray(mesh.triangles, dtype=np.float64):
        ax, ay, az = tri[0]; bx, by, bz = tri[1]; cx, cy, cz = tri[2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-10:
            continue
        ix0 = max(0, int(np.floor((min(ax, bx, cx) - x0) / res)))
        ix1 = min(nx - 1, int(np.ceil((max(ax, bx, cx) - x0) / res)))
        iy0 = max(0, int(np.floor((min(ay, by, cy) - y0) / res)))
        iy1 = min(ny - 1, int(np.ceil((max(ay, by, cy) - y0) / res)))
        if ix0 > ix1 or iy0 > iy1:
            continue
        px = x0 + np.arange(ix0, ix1 + 1, dtype=np.float64)[:, None] * res
        py = y0 + np.arange(iy0, iy1 + 1, dtype=np.float64)[None, :] * res
        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if inside.any():
            z = (w0 * az + w1 * bz + w2 * cz).astype(np.float32)
            sub = lut[ix0:ix1 + 1, iy0:iy1 + 1]
            sub[inside] = np.maximum(sub[inside], z[inside])
    return lut, x0, y0, res


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=np.float32)


class AnalyticRollingMapNP:
    """NumPy replica of RollingElevationMap (analytic 20 Hz MID-360 mode)."""

    def __init__(self, lut, x0, y0, res, mode="analytic"):
        self.lut = lut
        self.x0, self.y0, self.inv_res = float(x0), float(y0), 1.0 / float(res)
        self.nx, self.ny = lut.shape
        self.mode = mode
        lx = X_MIN + (np.arange(GRID_NX, dtype=np.float32) + 0.5) * GRID_RES
        ly = Y_MIN + (np.arange(GRID_NY, dtype=np.float32) + 0.5) * GRID_RES
        gx, gy = np.meshgrid(lx, ly, indexing="ij")
        self.local_x = gx.reshape(-1)
        self.local_y = gy.reshape(-1)
        self.reset()

    def reset(self):
        self.map_z = np.zeros(GRID_NX * GRID_NY, dtype=np.float32)
        self.map_valid = np.zeros(GRID_NX * GRID_NY, dtype=bool)
        self.map_age = np.zeros(GRID_NX * GRID_NY, dtype=np.int32)
        self.prev_pose = None
        self.tick = 0
        self.serial = -1

    def _query(self, wx, wy):
        ix = np.clip(np.round((wx - self.x0) * self.inv_res).astype(np.int32), 0, self.nx - 1)
        iy = np.clip(np.round((wy - self.y0) * self.inv_res).astype(np.int32), 0, self.ny - 1)
        return self.lut[ix, iy]

    def _visible(self, sensor_xyz, rot_torso, wx, wy, tz):
        dx = wx - sensor_xyz[0]
        dy = wy - sensor_xyz[1]
        dz = tz - sensor_xyz[2]
        dist = np.sqrt(dx*dx + dy*dy + dz*dz + 1e-8)
        in_range = (dist >= 0.15) & (dist <= 8.0)
        v_w = np.stack([dx, dy, dz], axis=-1)
        v_t = v_w @ rot_torso  # R^T v
        horiz = np.maximum(np.hypot(v_t[:, 0], v_t[:, 1]), 1e-6)
        elev = np.arctan2(v_t[:, 2], horiz)
        vis = in_range & (elev >= MIN_ELEV_RAD) & (elev <= MAX_ELEV_RAD)
        for frac in (0.30, 0.55, 0.75, 0.90):
            mx = sensor_xyz[0] + frac * dx
            my = sensor_xyz[1] + frac * dy
            mz = sensor_xyz[2] + frac * dz
            vis = vis & (mz >= self._query(mx, my) - 0.03)
        return vis

    def step(self, torso_pos: np.ndarray, torso_quat_wxyz: np.ndarray) -> np.ndarray:
        self.tick += 1
        w, qx, qy, qz = torso_quat_wxyz
        yaw = float(np.arctan2(2*(w*qz + qx*qy), 1 - 2*(qy*qy + qz*qz)))
        cy, sy = np.cos(yaw), np.sin(yaw)
        wx = torso_pos[0] + cy * self.local_x - sy * self.local_y
        wy = torso_pos[1] + sy * self.local_x + cy * self.local_y
        true_z = self._query(wx, wy)

        if self.mode == "oracle":
            rel_z = np.clip(true_z - torso_pos[2], -2.0, 2.0).reshape(GRID_NX, GRID_NY)
            return np.stack([rel_z, np.ones((GRID_NX, GRID_NY), dtype=np.float32)], axis=0)[None]

        serial = (self.tick * 2) // 5
        fresh = self.prev_pose is None
        if serial != self.serial or fresh:
            self.serial = serial
            if not fresh:
                px, py, pc, ps = self.prev_pose
                rx, ry = wx - px, wy - py
                old_lx = pc * rx + ps * ry
                old_ly = -ps * rx + pc * ry
                ix = np.floor((old_lx - X_MIN) / GRID_RES).astype(np.int32)
                iy = np.floor((old_ly - Y_MIN) / GRID_RES).astype(np.int32)
                inside = (ix >= 0) & (ix < GRID_NX) & (iy >= 0) & (iy < GRID_NY)
                fidx = np.clip(ix, 0, GRID_NX - 1) * GRID_NY + np.clip(iy, 0, GRID_NY - 1)
                self.map_z = self.map_z[fidx]
                self.map_age = self.map_age[fidx] + 1
                self.map_valid = self.map_valid[fidx] & inside & (self.map_age <= 100)

            rot_t = quat_wxyz_to_rotmat(torso_quat_wxyz)
            sensor_xyz = torso_pos + rot_t[:, 2] * LIDAR_OFFSET_TORSO_Z
            vis = self._visible(sensor_xyz, rot_t, wx, wy, true_z)
            if fresh and torso_pos[0] > -0.9:
                for back in (0.6, 1.2):
                    psen = sensor_xyz.copy()
                    psen[0] -= back * cy
                    psen[1] -= back * sy
                    vis = vis | self._visible(psen, rot_t, wx, wy, true_z)

            self.map_z = np.where(vis, true_z, self.map_z)
            self.map_valid = self.map_valid | vis
            self.map_age = np.where(vis, 0, self.map_age)
            self.prev_pose = (float(torso_pos[0]), float(torso_pos[1]), float(cy), float(sy))

        rel_z = np.where(self.map_valid, np.clip(self.map_z - torso_pos[2], -2.0, 2.0), 0.0)
        out = np.stack([rel_z.reshape(GRID_NX, GRID_NY), self.map_valid.astype(np.float32).reshape(GRID_NX, GRID_NY)], axis=0)
        return out[None]


def load_meta(onnx_path: Path) -> dict:
    m = onnx.load(str(onnx_path))
    meta = {}
    for p in m.metadata_props:
        try:
            meta[p.key] = json.loads(p.value)
        except Exception:
            meta[p.key] = p.value
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path", type=Path)
    ap.add_argument("--mode", default="analytic", choices=("analytic", "oracle"))
    ap.add_argument("--pd-preset", default="hybrid", choices=("php", "hybrid", "bxi"))
    ap.add_argument("--explicit", action="store_true", help="Use explicit Euler torque instead of MuJoCo IMPLICITFAST")
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=38.0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    meta = load_meta(args.onnx_path)
    dof_names = meta["dof_names"]
    default_q = np.array([meta["default_joint_angles"][n] for n in dof_names], dtype=np.float32)
    kp_php = np.array([meta["stiffness"][n.replace("_joint", "")] for n in dof_names], dtype=np.float32)
    kd_php = np.array([meta["damping"][n.replace("_joint", "")] for n in dof_names], dtype=np.float32)
    effort_lim = np.array([
        100.0, 100.0, 100.0,
        130.0, 120.0, 70.0, 190.0, 70.0, 30.0,
        130.0, 120.0, 70.0, 190.0, 70.0, 30.0,
        60.0, 50.0, 25.0, 60.0, 25.0, 25.0, 25.0,
        60.0, 50.0, 25.0, 60.0, 25.0, 25.0, 25.0,
    ], dtype=np.float32)
    kp_elbow = np.where(effort_lim >= 90, 165.0, np.where(effort_lim >= 45, 85.0, 35.0)).astype(np.float32)
    kd_elbow = np.where(effort_lim >= 90, 6.0, np.where(effort_lim >= 45, 3.0, 1.6)).astype(np.float32)
    if args.pd_preset == "php":
        kp, kd = kp_php, kd_php
    elif args.pd_preset == "hybrid":
        # Winning Sim2Sim PD peak (8/10 high1, 6/10 high2 zero-shot on model_05100.onnx):
        # PHP waist/hips/knees + BXI soft ankles (0.65x = 35.8/19.5) + Elbow strong arms (102/42) + elbow kd (6/3/1.6)
        kp = np.concatenate([kp_php[:15], kp_elbow[15:] * 1.2])
        for i, n in enumerate(dof_names):
            if "ankle" in n:
                kp[i] *= 0.65
        kd = kd_elbow
    else:  # bxi
        bxi_map = {
            "waist_y_joint": (108.448, 6.904), "waist_x_joint": (162.672, 10.356), "waist_z_joint": (176.421, 11.231),
            "l_hip_y_joint": (176.421, 11.231), "l_hip_x_joint": (176.421, 11.231), "l_hip_z_joint": (54.224, 3.452),
            "l_knee_y_joint": (176.421, 11.231), "l_ankle_y_joint": (33.493, 2.132), "l_ankle_x_joint": (21.771, 1.386),
            "r_hip_y_joint": (176.421, 11.231), "r_hip_x_joint": (176.421, 11.231), "r_hip_z_joint": (54.224, 3.452),
            "r_knee_y_joint": (176.421, 11.231), "r_ankle_y_joint": (33.493, 2.132), "r_ankle_x_joint": (21.771, 1.386),
            "l_shoulder_y_joint": (54.224, 3.452), "l_shoulder_x_joint": (54.224, 3.452), "l_shoulder_z_joint": (16.747, 1.066),
            "l_elbow_y_joint": (54.224, 3.452), "l_wrist_x_joint": (16.747, 1.066), "l_wrist_y_joint": (16.747, 1.066), "l_wrist_z_joint": (16.747, 1.066),
            "r_shoulder_y_joint": (54.224, 3.452), "r_shoulder_x_joint": (54.224, 3.452), "r_shoulder_z_joint": (16.747, 1.066),
            "r_elbow_y_joint": (54.224, 3.452), "r_wrist_x_joint": (16.747, 1.066), "r_wrist_y_joint": (16.747, 1.066), "r_wrist_z_joint": (16.747, 1.066),
        }
        kp = np.array([bxi_map[n][0] for n in dof_names], dtype=np.float32)
        kd = np.array([bxi_map[n][1] for n in dof_names], dtype=np.float32)
    action_scale = float(meta.get("action_scale", 1.0))

    sess = ort.InferenceSession(str(args.onnx_path), providers=["CPUExecutionProvider"])

    obj_path = REPO_ROOT / "php_teacher_31000/elf3_course/route_0_terrain.obj"
    lut, x0_lut, y0_lut, res_lut = bake_height_lut(obj_path, res=0.02)

    # Load canonical high1 start frames from route_0 and route_2 motions
    start_templates = []
    for r in (0, 2):
        md = np.load(REPO_ROOT / f"php_teacher_31000/elf3_course/route_{r}_motion.npz", allow_pickle=True)
        rx = md["body_pos_w"][:, 0, 0]
        idx = int(np.flatnonzero(rx >= 1.15)[0])
        jnames_m = [str(x) for x in md["joint_names"]]
        jmap = [jnames_m.index(n) for n in dof_names]
        start_templates.append(dict(
            route=r,
            root_pos=md["body_pos_w"][idx, 0].astype(np.float64),
            root_quat=md["body_quat_w"][idx, 0].astype(np.float64),  # wxyz
            jpos=md["joint_pos"][idx, 7:][jmap].astype(np.float64),
        ))

    with TemporaryDirectory() as tmp:
        mj_model = mujoco.MjModel.from_xml_path(str(model_file(tmp, terrain_arrays(), True, include_gripper=False)))
    # Zero passive XML joint damping so PD matches Isaac Sim's ImplicitActuatorCfg
    mj_model.dof_damping[6:] = 0.0
    mj_data = mujoco.MjData(mj_model)
    qids = [mj_model.jnt_qposadr[mj_model.joint(n).id] for n in dof_names]
    vids = [mj_model.jnt_dofadr[mj_model.joint(n).id] for n in dof_names]
    aids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in dof_names]
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    use_implicit = not args.explicit
    if use_implicit:
        mj_model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for i, aid in enumerate(aids):
            mj_model.actuator_biastype[aid] = mujoco.mjtBias.mjBIAS_AFFINE
            mj_model.actuator_gainprm[aid, 0] = kp[i]
            mj_model.actuator_biasprm[aid, 0] = 0.0
            mj_model.actuator_biasprm[aid, 1] = -kp[i]
            mj_model.actuator_biasprm[aid, 2] = -kd[i]
            mj_model.actuator_forcelimited[aid] = 1
            mj_model.actuator_forcerange[aid] = [-effort_lim[i], effort_lim[i]]

    decimation = int(round(0.02 / mj_model.opt.timestep))
    n_steps = int(round(args.seconds / 0.02))
    rng = np.random.default_rng(42)

    results = []
    for tr in range(args.trials):
        tpl = start_templates[tr % len(start_templates)]
        mujoco.mj_resetData(mj_model, mj_data)
        pos = tpl["root_pos"].copy()
        quat = tpl["root_quat"].copy()
        # Mild realistic handoff jitter on trials >= 2
        dx = 0.0 if tr < 2 else float(rng.uniform(-0.04, 0.04))
        dy = 0.0 if tr < 2 else float(rng.uniform(-0.06, 0.06))
        dyaw = 0.0 if tr < 2 else float(np.deg2rad(rng.uniform(-6.0, 6.0)))
        pos[0] += dx
        pos[1] += dy
        # Rotate quat by dyaw around z (wxyz)
        dq = np.array([np.cos(dyaw/2), 0.0, 0.0, np.sin(dyaw/2)])
        w1, x1, y1, z1 = dq
        w2, x2, y2, z2 = quat
        quat = np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ])
        quat /= np.linalg.norm(quat)

        mj_data.qpos[:3] = pos
        mj_data.qpos[3:7] = quat
        mj_data.qpos[qids] = tpl["jpos"]
        mj_data.qvel[:] = 0.0
        mujoco.mj_forward(mj_model, mj_data)

        elev = AnalyticRollingMapNP(lut, x0_lut, y0_lut, res_lut, mode=args.mode)
        hist = {k: deque(maxlen=5) for k in ("actions", "base_ang_vel", "dof_pos", "dof_vel", "robot_anchor_projected_gravity", "velocity_command")}
        last_act = np.zeros(29, dtype=np.float32)
        vcmd = np.zeros(15, dtype=np.float32); vcmd[1] = 1.0

        reached = {"high1": None, "trough": None, "high2": None, "exit": None}
        xmax = float(pos[0])
        fell = False

        for step in range(n_steps):
            # Gather exact observations
            q_now = mj_data.qpos[qids].astype(np.float32)
            dq_now = mj_data.qvel[vids].astype(np.float32)
            base_ang_vel = mj_data.qvel[3:6].astype(np.float32)  # freejoint angular vel in local frame in MuJoCo!
            torso_p = mj_data.xpos[torso_id].astype(np.float32)
            torso_q = mj_data.xquat[torso_id].astype(np.float32)  # wxyz
            rot_t = quat_wxyz_to_rotmat(torso_q)
            proj_g = (rot_t.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float32)

            cur = {
                "actions": last_act,
                "base_ang_vel": base_ang_vel,
                "dof_pos": q_now - default_q,
                "dof_vel": dq_now,
                "robot_anchor_projected_gravity": proj_g,
                "velocity_command": vcmd,
            }
            for k, v in cur.items():
                hist[k].append(v.copy())
                while len(hist[k]) < 5:
                    hist[k].appendleft(np.zeros_like(v))

            actor_obs = np.concatenate([
                np.concatenate(list(hist[k]), axis=0)
                for k in sorted(hist.keys())
            ], axis=0)[None].astype(np.float32)
            elev_map = elev.step(torso_p, torso_q).astype(np.float32)

            act = sess.run(["actions"], {"actor_obs": actor_obs, "elev_map": elev_map})[0][0]
            act = np.clip(act, -100.0, 100.0)
            last_act = act.astype(np.float32)
            q_target = default_q + action_scale * last_act

            if use_implicit:
                mj_data.ctrl[aids] = q_target
                for _ in range(decimation):
                    mujoco.mj_step(mj_model, mj_data)
            else:
                for _ in range(decimation):
                    q_s = mj_data.qpos[qids]
                    dq_s = mj_data.qvel[vids]
                    tau = np.clip(kp * (q_target - q_s) - kd * dq_s, -effort_lim, effort_lim)
                    mj_data.ctrl[aids] = tau
                    mujoco.mj_step(mj_model, mj_data)

            rx, ry, rz = mj_data.qpos[:3]
            if abs(ry) > 0.70 or rz < 0.35:
                fell = True
                break
            xmax = max(xmax, float(rx))
            sec = round((step + 1) * 0.02, 2)
            if reached["high1"] is None and rx >= 1.75 and rz >= 1.65:
                reached["high1"] = sec
            if reached["high1"] is not None and reached["trough"] is None and 3.00 <= rx <= 3.60 and rz >= 1.15:
                reached["trough"] = sec
            if reached["trough"] is not None and reached["high2"] is None and rx >= 3.85 and rz >= 1.65:
                reached["high2"] = sec
            if reached["high2"] is not None and reached["exit"] is None and rx >= 5.35 and rz >= 1.05:
                reached["exit"] = sec

        rec = dict(trial=tr, route=tpl["route"], dx=round(dx,3), dy=round(dy,3), dyaw_deg=round(float(np.rad2deg(dyaw)),1),
                   xmax=round(xmax,2), fell=fell, reached=reached)
        results.append(rec)
        print(f"Trial {tr:2d} (route={tpl['route']} dx={dx:+.2f} dy={dy:+.2f} dyaw={np.rad2deg(dyaw):+4.1f}°): xmax={xmax:4.2f}m fell={int(fell)} reached={reached}", flush=True)

    n = len(results)
    h1 = sum(r["reached"]["high1"] is not None for r in results)
    tr_ok = sum(r["reached"]["trough"] is not None for r in results)
    h2 = sum(r["reached"]["high2"] is not None for r in results)
    ex = sum(r["reached"]["exit"] is not None for r in results)
    summary = dict(onnx=str(args.onnx_path.name), mode=args.mode, trials=n,
                   high1=h1, trough=tr_ok, high2=h2, exit=ex, results=results)
    print(f"\n=== MUJOCO SIM2SIM SUMMARY ({args.mode}, n={n}) ===")
    print(f"  high1={h1}/{n} ({h1/n*100:.1f}%) | trough={tr_ok}/{n} | high2={h2}/{n} ({h2/n*100:.1f}%) | exit={ex}/{n} ({ex/n*100:.1f}%)")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2))
        print("Saved:", args.out_json)


if __name__ == "__main__":
    main()
