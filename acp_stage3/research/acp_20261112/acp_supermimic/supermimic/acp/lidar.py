"""Simulated Livox Mid-360 perception for the Stage 3 terrain interface.

The hardware parameters follow the Mid-360 user manual and the stair-scene integration checklist:
horizontal FOV 360 deg, vertical FOV -7..52 deg, range 0.1-40 m (10% reflectivity), 10 Hz frames,
200 k points/s, range noise <=2 cm at 10 m and <=3 cm at 0.2 m, angular noise <=0.15 deg.

The tracker/planner consume a local height map, not a point cloud, so this module raycasts the map
(visibility, FOV, range, noise, dropout) and keeps a world-frame elevation map per environment. Cells
the sensor has not observed yet read as flat ground (z = 0), which is the conservative prior used by
the reference interface. The mount pose below is an assumption: the checklist provides no
``lidar_link -> base_link`` extrinsic, only the LiDAR-to-IMU translation ``[-0.011, -0.02329, 0.04412]``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import torch

from .terrain import box_heights, grid_offsets, yaw_mat


@dataclass
class LidarCfg:
    model: str = "Livox Mid-360"
    mount_link: str = "torso_link"
    mount_pos: tuple[float, float, float] = (0.02, 0.0, 0.40)
    """Head-top mount. This MJCF has no separate base_link: its root body torso_link is the base_link
    equivalent. The head collision sphere is torso_link +0.30 (r 0.065), so +0.40 clears it."""
    mount_pitch_deg: float = 60.0
    """Downward pitch of the sensor frame about +y: 60 deg turns -7..52 deg into -67..-8 deg (stairs ROI)."""
    fov_h_deg: float = 360.0
    fov_v_deg: tuple[float, float] = (-7.0, 52.0)
    range_min: float = 0.1
    range_max: float = 40.0
    frame_hz: float = 10.0
    point_rate: int = 200_000
    range_sigma_near: float = 0.03
    range_sigma_far: float = 0.02
    ang_sigma_deg: float = 0.15
    dropout: float = 0.01
    false_alarm: float = 1e-4
    """Hardware spec (<0.01% at 100 klx); not modeled by the ROI raycast."""
    self_occlusion: bool = True
    """Robot body spheres (torso/head, arms, hips, legs) block rays before the terrain hit."""
    cell: float = 0.05
    """Elevation-map cell (m): finer than the 0.1 m scan grid to limit step-edge quantization."""
    grid_x: tuple[float, float] = (-2.0, 8.0)
    grid_y: tuple[float, float] = (-3.0, 3.0)
    roi_x: tuple[float, float] = (0.2, 2.5)
    roi_y: tuple[float, float] = (-0.8, 0.8)
    """Mapping ROI in the base frame: wider than the planner grid so the map sees the stairs before they arrive."""
    occl_margin: float = 0.01
    """A ray is occluded when a nearer terrain surface is within this distance of the target (m)."""

    @classmethod
    def from_json(cls, path: str | None) -> "LidarCfg":
        if not path:
            return cls()
        with open(path) as f:
            data = json.load(f)
        for key in ("fov_v_deg", "mount_pos", "grid_x", "grid_y", "roi_x", "roi_y"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def as_dict(self) -> dict:
        return asdict(self)


class LidarPerception:
    """Per-environment Mid-360 raycast elevation map and the local height scans derived from it."""

    def __init__(self, cfg: LidarCfg, kin, num_envs: int, device: str, robot):
        self.cfg, self.kin, self.device = cfg, kin, device
        self.num_envs = num_envs
        assert cfg.mount_link in kin.body_names, cfg.mount_link
        self.mount_idx = kin.body_names.index(cfg.mount_link)
        # body-level occluders: one sphere per tracked body plus head and six limb midpoints
        tracked = list(robot.TRACKED_BODIES)
        names = ("torso_link", "l_hip_z_link", "r_hip_z_link", "l_knee_y_link", "r_knee_y_link",
                 "l_ankle_x_link", "r_ankle_x_link", "l_shoulder_z_link", "r_shoulder_z_link",
                 "l_wrist_x_link", "r_wrist_x_link", "l_wrist_y_link", "r_wrist_y_link")  # fmt: skip
        self.self_idx = {n: tracked.index(n) for n in names}
        self.self_radii = torch.tensor(
            [0.16, 0.08, 0.08, 0.08, 0.08, 0.07, 0.07, 0.08, 0.08, 0.06, 0.06, 0.05, 0.05,
             0.06, 0.06, 0.08, 0.08, 0.07, 0.07], device=device)  # fmt: skip
        self.x0, self.x1 = cfg.grid_x
        self.y0, self.y1 = cfg.grid_y
        self.nx = int(round((self.x1 - self.x0) / cfg.cell)) + 1
        self.ny = int(round((self.y1 - self.y0) / cfg.cell)) + 1
        self.z_map = torch.zeros(num_envs * self.nx * self.ny, device=device)
        self.seen = torch.zeros(num_envs * self.nx * self.ny, dtype=torch.bool, device=device)
        self.roi = grid_offsets((cfg.roi_x[0], cfg.roi_x[1], int(round((cfg.roi_x[1] - cfg.roi_x[0]) / cfg.cell)) + 1),
                                (cfg.roi_y[0], cfg.roi_y[1], int(round((cfg.roi_y[1] - cfg.roi_y[0]) / cfg.cell)) + 1),
                                device=device)  # fmt: skip
        self.mount_off = torch.tensor(cfg.mount_pos, device=device)
        th = math.radians(cfg.mount_pitch_deg)
        self.R_mount = torch.tensor([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0],
                                     [-math.sin(th), 0.0, math.cos(th)]], device=device)  # fmt: skip
        self.fov_lo, self.fov_hi = cfg.fov_v_deg
        self.step = 0

    def reset(self, env_ids: torch.Tensor, base_z: torch.Tensor | None = None) -> None:
        if len(env_ids):
            self.z_map.view(self.num_envs, -1)[env_ids] = 0.0 if base_z is None else base_z[:, None]
            self.seen.view(self.num_envs, -1)[env_ids] = False

    def reset_at(self, S, boxes: torch.Tensor, env_ids: torch.Tensor) -> None:
        """Reset the elevation map to the floor under each episode's start (goal terrains start on a landing)."""
        z = box_heights(S[0][env_ids][:, :2].unsqueeze(1), boxes[env_ids])[:, 0]  # (n,)
        self.reset(env_ids, z)

    def _mount_pose(self, S):
        fk = self.kin.forward(*S)
        p_t, R_t = fk[0][:, self.mount_idx], fk[1][:, self.mount_idx]
        p_s = p_t + (R_t @ self.mount_off.unsqueeze(-1)).squeeze(-1)
        return p_s, R_t @ self.R_mount, fk

    def _self_centers(self, fk) -> torch.Tensor:
        """(B, 19, 3) body occluder sphere centers from tracked-body FK (the sensor head housing is excluded)."""
        P = fk[0]
        i = self.self_idx
        c = [P[:, i[n]] for n in ("torso_link", "l_hip_z_link", "r_hip_z_link", "l_knee_y_link", "r_knee_y_link",
                                  "l_ankle_x_link", "r_ankle_x_link", "l_shoulder_z_link", "r_shoulder_z_link",
                                  "l_wrist_x_link", "r_wrist_x_link", "l_wrist_y_link", "r_wrist_y_link")]  # fmt: skip
        for a, b in (("l_shoulder_z_link", "l_wrist_x_link"), ("r_shoulder_z_link", "r_wrist_x_link"),
                     ("l_hip_z_link", "l_knee_y_link"), ("r_hip_z_link", "r_knee_y_link"),
                     ("l_knee_y_link", "l_ankle_x_link"), ("r_knee_y_link", "r_ankle_x_link")):  # fmt: skip
            c.append(0.5 * (P[:, i[a]] + P[:, i[b]]))
        return torch.stack(c, 1)

    def _self_occluded(self, p_s, d, dist, fk) -> torch.Tensor:
        """(B, P) whether a robot body sphere is hit before the target."""
        centers = self._self_centers(fk)  # (B, S, 3)
        blocked = torch.zeros(*d.shape[:2], dtype=torch.bool, device=d.device)
        for sl in range(0, d.shape[1], 256):
            d_c, dist_c = d[:, sl : sl + 256], dist[:, sl : sl + 256]
            oc = centers[:, None, :, :] - p_s[:, None, None, :]
            t = (oc * d_c[:, :, None, :]).sum(-1)
            d2 = (oc * oc).sum(-1) - t * t
            hit = (d2 < self.self_radii**2) & (t > 0.0) & (t < dist_c[..., None] - self.cfg.occl_margin)
            blocked[:, sl : sl + 256] = hit.any(-1)
        return blocked

    def _world_xy(self, S, offsets: torch.Tensor):
        p, R = S[0], S[1]
        H = yaw_mat(R)
        c, s = H[..., 0, 0:1], H[..., 1, 0:1]
        x = p[..., 0:1] + c * offsets[:, 0] - s * offsets[:, 1]
        y = p[..., 1:2] + s * offsets[:, 0] + c * offsets[:, 1]
        return x, y

    def _occluded(self, p_s, d, dist, boxes, fk) -> torch.Tensor:
        """(B, P) whether a terrain surface or a robot body is hit closer than the target along the unit ray ``d``."""
        B, P, _ = d.shape
        blocked = torch.zeros(B, P, dtype=torch.bool, device=d.device)
        eps = 1e-6
        for k in range(boxes.shape[1]):
            cx, cy, top, co, si, hx, hy, hz = boxes[:, k].unbind(-1)  # (B,)
            ox, oy, oz = p_s[:, 0] - cx, p_s[:, 1] - cy, p_s[:, 2] - (top - hz)
            lox, loy, loz = co * ox + si * oy, -si * ox + co * oy, oz
            ldx = co[:, None] * d[..., 0] + si[:, None] * d[..., 1]
            ldy = -si[:, None] * d[..., 0] + co[:, None] * d[..., 1]
            ldz = d[..., 2]
            lo = torch.stack((lox[:, None].expand(-1, P), loy[:, None].expand(-1, P), loz[:, None].expand(-1, P)), -1)
            ld = torch.stack((ldx, ldy, ldz), -1)
            h = torch.stack((hx[:, None], hy[:, None], hz[:, None]), -1).expand(-1, P, -1)
            ld_safe = torch.where(ld.abs() < eps, torch.full_like(ld, eps), ld)
            t1, t2 = (-h - lo) / ld_safe, (h - lo) / ld_safe
            tmin = torch.minimum(t1, t2).max(-1).values
            tmax = torch.maximum(t1, t2).min(-1).values
            hit = (tmax >= torch.clamp(tmin, min=0.0)) & (tmin < dist - self.cfg.occl_margin) & (tmin > 0.0)
            blocked |= hit & (hx[:, None] > 0)

        # the ground plane at z = 0
        down = d[..., 2] < -eps
        dz = d[..., 2].clamp(max=-eps)
        t_ground = torch.where(down, -p_s[:, 2:3] / dz, torch.full_like(dist, 1e9))
        blocked |= down & (t_ground < dist - self.cfg.occl_margin) & (t_ground > 0.0)
        if self.cfg.self_occlusion:
            blocked |= self._self_occluded(p_s, d, dist, fk)
        return blocked

    @torch.no_grad()
    def update(self, S, boxes: torch.Tensor) -> None:
        """One 10 Hz frame: raycast the mapping ROI and merge the returns into the elevation map."""
        B = S[0].shape[0]
        p_s, R_s, fk = self._mount_pose(S)
        wx, wy = self._world_xy(S, self.roi)
        z_surf = box_heights(torch.stack((wx, wy), -1), boxes)
        target = torch.stack((wx, wy, z_surf), -1)
        d = target - p_s[:, None, :]
        dist = d.norm(dim=-1).clamp_min(1e-6)
        d = d / dist.unsqueeze(-1)

        el = torch.asin((R_s.unsqueeze(1).transpose(-1, -2) @ d.unsqueeze(-1)).squeeze(-1)[..., 2].clamp(-1, 1)).rad2deg()
        valid = (el >= self.fov_lo) & (el <= self.fov_hi) & (dist >= self.cfg.range_min) & (dist <= self.cfg.range_max)
        valid &= ~self._occluded(p_s, d, dist, boxes, fk)

        sigma = self.cfg.range_sigma_near + (self.cfg.range_sigma_far - self.cfg.range_sigma_near) * (
            (dist - 0.2) / 9.8).clamp(0.0, 1.0)  # fmt: skip
        z_meas = z_surf + torch.randn_like(z_surf) * sigma
        lat = torch.randn_like(dist) * dist * math.tan(math.radians(self.cfg.ang_sigma_deg))
        theta = torch.rand_like(dist) * (2 * math.pi)
        wx, wy = wx + lat * torch.cos(theta), wy + lat * torch.sin(theta)
        valid &= torch.rand_like(dist) > self.cfg.dropout

        ix = ((wx - self.x0) / self.cfg.cell).round().long().clamp(0, self.nx - 1)
        iy = ((wy - self.y0) / self.cfg.cell).round().long().clamp(0, self.ny - 1)
        envs = torch.arange(B, device=dist.device)[:, None].expand_as(ix)
        idx = (envs * self.nx * self.ny + iy * self.nx + ix)[valid]
        if idx.numel():
            self.z_map.scatter_reduce_(0, idx, z_meas[valid], reduce="amax", include_self=True)
            self.seen[idx] = True

    def _cells(self, S, offsets: torch.Tensor) -> torch.Tensor:
        wx, wy = self._world_xy(S, offsets)
        ix = ((wx - self.x0) / self.cfg.cell).round().long().clamp(0, self.nx - 1)
        iy = ((wy - self.y0) / self.cfg.cell).round().long().clamp(0, self.ny - 1)
        envs = torch.arange(S[0].shape[0], device=wx.device)[:, None].expand_as(ix)
        return envs * self.nx * self.ny + iy * self.nx + ix

    def height_scan(self, S, offsets: torch.Tensor) -> torch.Tensor:
        """(B, P) root height above the mapped terrain at the base-frame offsets (unknown cells: ground)."""
        z = self.z_map[self._cells(S, offsets)]
        return S[0][..., 2:3] - z

    def observed(self, S, offsets: torch.Tensor) -> torch.Tensor:
        """(B, P) whether a LiDAR frame has written each grid cell."""
        return self.seen[self._cells(S, offsets)]
