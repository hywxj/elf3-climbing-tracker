"""Persistent rolling local elevation map for fast distillation and MID-360 deployment.

Observation shape: (2, 26, 16) in the torso yaw-aligned frame:
  - x in [-0.6, +2.0) m, resolution 0.10 m (26 rows)
  - y in [-0.8, +0.8) m, resolution 0.10 m (16 cols)
  - channel 0: terrain z relative to torso z, clamped to [-2.0, 2.0] m (0 if unobserved)
  - channel 1: observation validity mask in {0, 1}

Modes (via ELF3_MAP_MODE):
  - "oracle": exact local elevation map from terrain mesh LUT (Stage 0, fastest)
  - "analytic": persistent rolling map updated at 20 Hz using MID-360 FOV visibility,
    step-wall occlusion, height noise, dropout and simulated odometry drift (Stage 1)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import trimesh
from holosoma.managers.observation.base import ObservationTermBase

GRID_NX = 26
GRID_NY = 16
GRID_RES = 0.10
X_MIN = -0.60
Y_MIN = -0.80
MAP_SHAPE = (2, GRID_NX, GRID_NY)

# MID-360 vertical FOV in sensor frame (mounted rolled 180 deg around torso x):
# sensor pitch in [-7, +52] deg corresponds to torso elevation in [-52, +7] deg.
LIDAR_OFFSET_TORSO_Z = 0.2185
MIN_TORSO_ELEV_RAD = float(np.deg2rad(-52.0))
MAX_TORSO_ELEV_RAD = float(np.deg2rad(7.0))


def _bake_height_lut(obj_path: str | Path, res: float = 0.02):
    """Pre-bake a dense 2D height lookup table (z_max) via vectorized triangle rasterization."""
    mesh = trimesh.load(str(obj_path), force="mesh")
    bmin, bmax = mesh.bounds
    x0 = float(np.floor(bmin[0] / res) * res)
    y0 = float(np.floor(bmin[1] / res) * res)
    nx = int(np.ceil((bmax[0] - x0) / res)) + 1
    ny = int(np.ceil((bmax[1] - y0) / res)) + 1
    lut = np.zeros((nx, ny), dtype=np.float32)

    tris = np.asarray(mesh.triangles, dtype=np.float64)  # (T, 3, 3)
    for tri in tris:
        ax, ay, az = tri[0]
        bx, by, bz = tri[1]
        cx, cy, cz = tri[2]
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


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert (N, 4) wxyz quaternions to (N, 3, 3) rotation matrices."""
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


class RollingElevationMap(ObservationTermBase):
    """Fast GPU persistent rolling elevation map with oracle or analytic MID-360 visibility."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.device = env.device
        self.count = env.num_envs
        self.robot = env.simulator._robot
        self.torso = self.robot.find_bodies("torso_link")[0][0]
        self.mode = os.getenv("ELF3_MAP_MODE", "oracle").strip().lower()
        if self.mode not in ("oracle", "analytic"):
            raise ValueError(f"Unsupported ELF3_MAP_MODE={self.mode!r}; expected 'oracle' or 'analytic'")

        obj_path = cfg.params["obj_file_path"]
        lut_np, x0, y0, res = _bake_height_lut(obj_path, res=0.02)
        self.lut = torch.as_tensor(lut_np, dtype=torch.float32, device=self.device)
        self.lut_x0 = float(x0)
        self.lut_y0 = float(y0)
        self.lut_inv_res = 1.0 / float(res)
        self.lut_nx, self.lut_ny = self.lut.shape

        # Local grid cell centers in torso yaw-aligned frame: (NX, NY)
        lx = X_MIN + (torch.arange(GRID_NX, dtype=torch.float32, device=self.device) + 0.5) * GRID_RES
        ly = Y_MIN + (torch.arange(GRID_NY, dtype=torch.float32, device=self.device) + 0.5) * GRID_RES
        gx, gy = torch.meshgrid(lx, ly, indexing="ij")
        self.local_x = gx.reshape(1, -1)  # (1, 416)
        self.local_y = gy.reshape(1, -1)  # (1, 416)
        self.n_cells = GRID_NX * GRID_NY

        # Persistent world-z elevation map stored in torso yaw-aligned frame
        self.map_z = torch.zeros((self.count, self.n_cells), dtype=torch.float32, device=self.device)
        self.map_valid = torch.zeros((self.count, self.n_cells), dtype=torch.bool, device=self.device)
        self.map_age = torch.zeros((self.count, self.n_cells), dtype=torch.int16, device=self.device)
        # Previous torso (x, y, cos_yaw, sin_yaw) for rolling reprojection
        self.prev_pose = torch.zeros((self.count, 4), dtype=torch.float32, device=self.device)
        self.has_prev = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        self.output = torch.zeros((self.count, *MAP_SHAPE), dtype=torch.float32, device=self.device)
        self.tick = 0
        self.serial = -1
        # Mid-360 analytic noise & outdoor clutter parameters (active in analytic training)
        self.noise_std = float(os.getenv("ELF3_MAP_NOISE_STD", "0.02"))
        self.dropout_prob = float(os.getenv("ELF3_MAP_DROPOUT", "0.12"))
        self.odom_xy_std = float(os.getenv("ELF3_MAP_ODOM_XY_STD", "0.004"))
        self.odom_yaw_std = float(os.getenv("ELF3_MAP_ODOM_YAW_STD", "0.003"))
        self.odom_z_std = float(os.getenv("ELF3_MAP_ODOM_Z_STD", "0.002"))
        self.spike_prob = float(os.getenv("ELF3_MAP_SPIKE_PROB", "0.02"))
        self.clutter_prob = float(os.getenv("ELF3_MAP_CLUTTER_PROB", "0.35"))
        self.expire_packets = int(os.getenv("ELF3_MAP_EXPIRE_PACKETS", "100"))  # 100 @ 20 Hz = 5 s
        self.lateral_mask = self.local_y.abs() >= 0.55  # (1, 416), |y| in [0.55, 0.80] m
        print(
            f"RollingElevationMap: mode={self.mode}, grid={MAP_SHAPE}, "
            f"lut={tuple(self.lut.shape)} from {Path(obj_path).name}",
            flush=True,
        )

    def _query_lut(self, x_rel: torch.Tensor, y_rel: torch.Tensor) -> torch.Tensor:
        ix = torch.round((x_rel - self.lut_x0) * self.lut_inv_res).long().clamp(0, self.lut_nx - 1)
        iy = torch.round((y_rel - self.lut_y0) * self.lut_inv_res).long().clamp(0, self.lut_ny - 1)
        return self.lut[ix, iy]

    def _visible_mask(
        self,
        sensor_xyz: torch.Tensor,  # (N, 3) course-relative
        rot_torso: torch.Tensor,  # (N, 3, 3)
        pts_x: torch.Tensor,  # (N, C) course-relative
        pts_y: torch.Tensor,  # (N, C)
        pts_z: torch.Tensor,  # (N, C)
    ) -> torch.Tensor:
        """Check MID-360 FOV and 4-point line-of-sight occlusion against terrain LUT."""
        dx = pts_x - sensor_xyz[:, 0:1]
        dy = pts_y - sensor_xyz[:, 1:2]
        dz = pts_z - sensor_xyz[:, 2:3]
        dist = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-8)
        in_range = (dist >= 0.15) & (dist <= 8.0)

        # Transform ray direction into torso frame: v_t = R^T @ v_w
        v_w = torch.stack([dx, dy, dz], dim=-1)  # (N, C, 3)
        v_t = torch.matmul(v_w, rot_torso)  # (N, C, 3) since (v^T R)^T = R^T v
        horiz = torch.hypot(v_t[..., 0], v_t[..., 1]).clamp_min(1e-6)
        elev = torch.atan2(v_t[..., 2], horiz)
        in_fov = in_range & (elev >= MIN_TORSO_ELEV_RAD) & (elev <= MAX_TORSO_ELEV_RAD)

        # Check line-of-sight occlusion at 4 fractions along each ray
        visible = in_fov
        for frac in (0.30, 0.55, 0.75, 0.90):
            mx = sensor_xyz[:, 0:1] + frac * dx
            my = sensor_xyz[:, 1:2] + frac * dy
            mz = sensor_xyz[:, 2:3] + frac * dz
            terr_z = self._query_lut(mx, my)
            visible = visible & (mz >= terr_z - 0.03)
        return visible

    def _reproject_memory(self, curr_x: torch.Tensor, curr_y: torch.Tensor, cos_y: torch.Tensor, sin_y: torch.Tensor):
        """Shift persistent elevation map from prev_pose into current torso yaw-aligned frame."""
        active = self.has_prev
        if not active.any():
            return
        # Optional small per-packet odometry drift in analytic training mode
        if self.mode == "analytic" and not self.env.is_evaluating and self.odom_xy_std > 0.0:
            px = self.prev_pose[:, 0:1] + torch.randn((self.count, 1), device=self.device) * self.odom_xy_std
            py = self.prev_pose[:, 1:2] + torch.randn((self.count, 1), device=self.device) * self.odom_xy_std
            dyaw = torch.randn((self.count, 1), device=self.device) * self.odom_yaw_std
            pc = self.prev_pose[:, 2:3] * dyaw.cos() - self.prev_pose[:, 3:4] * dyaw.sin()
            ps = self.prev_pose[:, 2:3] * dyaw.sin() + self.prev_pose[:, 3:4] * dyaw.cos()
        else:
            px = self.prev_pose[:, 0:1]
            py = self.prev_pose[:, 1:2]
            pc = self.prev_pose[:, 2:3]
            ps = self.prev_pose[:, 3:4]

        # World coords of current grid cells
        wx = curr_x[:, None] + cos_y[:, None] * self.local_x - sin_y[:, None] * self.local_y
        wy = curr_y[:, None] + sin_y[:, None] * self.local_x + cos_y[:, None] * self.local_y

        # Express current grid cell centers in previous torso yaw-aligned frame
        rx = wx - px
        ry = wy - py
        old_lx = pc * rx + ps * ry
        old_ly = -ps * rx + pc * ry

        ix = torch.floor((old_lx - X_MIN) / GRID_RES).long()
        iy = torch.floor((old_ly - Y_MIN) / GRID_RES).long()
        inside = (ix >= 0) & (ix < GRID_NX) & (iy >= 0) & (iy < GRID_NY)
        flat_idx = ix.clamp(0, GRID_NX - 1) * GRID_NY + iy.clamp(0, GRID_NY - 1)

        reproj_z = torch.gather(self.map_z, 1, flat_idx)
        reproj_v = torch.gather(self.map_valid, 1, flat_idx) & inside
        reproj_age = torch.gather(self.map_age, 1, flat_idx) + 1
        if self.expire_packets > 0:
            reproj_v = reproj_v & (reproj_age <= self.expire_packets)
        if self.mode == "analytic" and not self.env.is_evaluating and self.odom_z_std > 0.0:
            reproj_z = reproj_z + torch.randn((self.count, 1), device=self.device) * self.odom_z_std

        self.map_z = torch.where(active[:, None], reproj_z, self.map_z)
        self.map_valid = torch.where(active[:, None], reproj_v, self.map_valid)
        self.map_age = torch.where(active[:, None], reproj_age, self.map_age)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.map_z[ids] = 0.0
        self.map_valid[ids] = False
        self.map_age[ids] = 0
        self.has_prev[ids] = False

    @torch.no_grad()
    def __call__(self, env, *, modify_history=True, **kwargs):
        if not modify_history:
            return self.output

        self.tick += 1
        origins = env.simulator.scene.env_origins
        torso_pos = self.robot.data.body_pos_w[:, self.torso] - origins  # (N, 3)
        torso_quat = self.robot.data.body_quat_w[:, self.torso]  # (N, 4) wxyz
        w, qx, qy, qz = torso_quat.unbind(dim=-1)
        yaw = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_y, sin_y = yaw.cos(), yaw.sin()

        # Course-relative world coordinates of the 26x16 local grid cells
        wx = torso_pos[:, 0:1] + cos_y[:, None] * self.local_x - sin_y[:, None] * self.local_y
        wy = torso_pos[:, 1:2] + sin_y[:, None] * self.local_x + cos_y[:, None] * self.local_y
        true_z = self._query_lut(wx, wy)

        if self.mode == "oracle":
            rel_z = (true_z - torso_pos[:, 2:3]).clamp(-2.0, 2.0)
            self.output[:, 0] = rel_z.view(self.count, GRID_NX, GRID_NY)
            self.output[:, 1] = 1.0
            return self.output

        # Analytic MID-360 persistent rolling map
        # Update memory on every 20 Hz packet (every 2.5 sim ticks) OR immediately after reset
        serial = (self.tick * 2) // 5
        fresh_reset = ~self.has_prev
        if serial != self.serial or fresh_reset.any():
            self.serial = serial
            self._reproject_memory(torso_pos[:, 0], torso_pos[:, 1], cos_y, sin_y)

            rot_torso = _quat_wxyz_to_rotmat(torso_quat)
            sensor_xyz = torso_pos + rot_torso[:, :, 2] * LIDAR_OFFSET_TORSO_Z
            vis = self._visible_mask(sensor_xyz, rot_torso, wx, wy, true_z)

            # For freshly reset envs mid-course (x > -0.9), pre-seed what the robot
            # would already have scanned while walking up from 0.6 m and 1.2 m behind.
            if fresh_reset.any():
                seed_mask = fresh_reset & (torso_pos[:, 0] > -0.9)
                if seed_mask.any():
                    for back in (0.6, 1.2):
                        past_sensor = sensor_xyz.clone()
                        past_sensor[:, 0] -= back * cos_y
                        past_sensor[:, 1] -= back * sin_y
                        vis = vis | (seed_mask[:, None] & self._visible_mask(past_sensor, rot_torso, wx, wy, true_z))

            if not env.is_evaluating and self.dropout_prob > 0.0:
                keep = torch.rand_like(true_z) > self.dropout_prob
                vis = vis & (keep | fresh_reset[:, None])

            meas_z = true_z
            if not env.is_evaluating:
                if self.noise_std > 0.0:
                    meas_z = meas_z + torch.randn_like(true_z) * self.noise_std
                if self.spike_prob > 0.0:
                    spikes = torch.rand_like(true_z) < self.spike_prob
                    spike_h = 0.15 + 0.35 * torch.rand_like(true_z)
                    meas_z = torch.where(spikes, meas_z + spike_h, meas_z)
                if self.clutter_prob > 0.0:
                    # Random lateral clutter blocks at |y| in [0.55, 0.80] m (walls/railings/bystanders)
                    has_clutter = (torch.rand((self.count, 1), device=self.device) < self.clutter_prob)
                    clutter_cells = has_clutter & self.lateral_mask & (torch.rand_like(true_z) < 0.35)
                    clutter_h = 0.25 + 0.75 * torch.rand_like(true_z)
                    meas_z = torch.where(clutter_cells, meas_z + clutter_h, meas_z)

            self.map_z = torch.where(vis, meas_z, self.map_z)
            self.map_valid = self.map_valid | vis
            self.map_age = torch.where(vis, torch.zeros_like(self.map_age), self.map_age)
            self.prev_pose[:, 0] = torso_pos[:, 0]
            self.prev_pose[:, 1] = torso_pos[:, 1]
            self.prev_pose[:, 2] = cos_y
            self.prev_pose[:, 3] = sin_y
            self.has_prev[:] = True

        rel_z = torch.where(self.map_valid, (self.map_z - torso_pos[:, 2:3]).clamp(-2.0, 2.0), 0.0)
        self.output[:, 0] = rel_z.view(self.count, GRID_NX, GRID_NY)
        self.output[:, 1] = self.map_valid.to(torch.float32).view(self.count, GRID_NX, GRID_NY)
        return self.output
