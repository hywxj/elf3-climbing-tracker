"""Batched approximate head LiDAR for the Isaac single-ledge contact policy."""

import math

import torch

from .contact_edge import scan_axes


CELL = 0.05
FRAME_HZ = 10
NEAR, FAR = 0.10, 4.0
RANGE_NOISE = 0.02
DROPOUT = 0.01
MOUNT = (0.02, 0.0, 0.40)
PITCH_DEG = 60


def _rotate(q, v):
    xyz = q[..., 1:].expand_as(v)
    t = 2 * torch.linalg.cross(xyz, v)
    return v + q[..., :1] * t + torch.linalg.cross(xyz, t)


def _beam_pattern(like):
    # Approximate a MID-360 sweep with a regular angular sampling pattern.
    az = torch.arange(120, device=like.device, dtype=like.dtype) * (2 * math.pi / 120)
    el = torch.linspace(-7, 52, 24, device=like.device, dtype=like.dtype).deg2rad()
    z, a = torch.meshgrid(el, az, indexing="ij")
    directions = torch.stack((z.cos() * a.cos(), z.cos() * a.sin(), z.sin()), -1)
    x, y, z = directions.flatten(0, 1).unbind(-1)
    theta = math.radians(PITCH_DEG)
    return torch.stack(
        (x * math.cos(theta) + z * math.sin(theta), y, -x * math.sin(theta) + z * math.cos(theta)),
        -1,
    )


def _box_distance(origin, direction, center, half, quat):
    """First forward hit against an oriented box, including from its interior."""
    inverse = quat * quat.new_tensor([1, -1, -1, -1])
    local_origin = _rotate(inverse, origin - center)[:, None]
    local_direction = _rotate(inverse.unsqueeze(-2), direction)
    half = half.unsqueeze(-2)
    parallel = local_direction.abs() < 1e-7
    divisor = torch.where(parallel, 1.0, local_direction)
    lo = (-half - local_origin) / divisor
    hi = (half - local_origin) / divisor
    entry = torch.where(parallel, -torch.inf, torch.minimum(lo, hi)).amax(-1)
    exit = torch.where(parallel, torch.inf, torch.maximum(lo, hi)).amin(-1)
    outside = (parallel & (local_origin.abs() > half)).any(-1)
    distance = torch.where(entry >= 0, entry, exit)
    return torch.where(~outside & (exit >= entry.clamp_min(0)), distance, torch.inf)


class ContactLidar:
    """Raycast boxes/floor, retain terrain hits in an episode-local world height grid.

    The full torso pose drives the sensor mount. The controller samples the map in
    its current yaw frame, independently of the sensor frame rate. Reconstruction
    uses first terrain hits and keeps unknown cells masked across both input grids.
    """

    def __init__(self, count, step_dt, centers, halves, quats, root_reference, seed):
        self.centers, self.halves, self.quats = centers, halves, quats
        self.sweep_steps = max(1, round(1 / (FRAME_HZ * step_dt)))
        xy = centers.reshape(-1, 3)[:, :2]
        radius = halves.reshape(-1, 3)[:, :2].norm(dim=-1, keepdim=True)
        self.map_min = (
            torch.minimum((xy - radius).amin(0), root_reference[:, :2].amin(0)) - 2
        )
        upper = torch.maximum((xy + radius).amax(0), root_reference[:, :2].amax(0)) + 2
        self.nx, self.ny = ((upper - self.map_min) / CELL).ceil().long().tolist()
        self.map = centers.new_full((count, self.nx * self.ny), -torch.inf)
        self.last_sweep = torch.full(
            (count,), -self.sweep_steps, device=centers.device, dtype=torch.long
        )
        self.rays = _beam_pattern(centers)
        self.mount = centers.new_tensor(MOUNT)
        self.generator = torch.Generator(device=centers.device).manual_seed(seed)
        x, y = scan_axes(centers)
        x = torch.cat((centers.new_tensor([-0.80, -0.75, -0.70, -0.65, -0.60, -0.55]), x))
        self.local_grid = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1)

    def reset(self, ids):
        self.map[ids] = -torch.inf
        self.last_sweep[ids] = -self.sweep_steps

    def _cells(self, xy):
        x, y = ((xy - self.map_min) / CELL).round().long().unbind(-1)
        inside = (x >= 0) & (x < self.nx) & (y >= 0) & (y < self.ny)
        return x.clamp(0, self.nx - 1) * self.ny + y.clamp(0, self.ny - 1), inside

    def _capture(self, position, quat, sites, ids):
        p, q = position[ids], quat[ids]
        origin = p + _rotate(q, self.mount.expand_as(p))
        beams = self.rays.expand(len(ids), -1, -1)
        directions = _rotate(q[:, None], beams)
        dz = directions[..., 2]
        ground = -origin[:, 2:3] / dz.clamp(max=-1e-7)
        distance = torch.where((dz < -1e-7) & (ground >= 0), ground, torch.inf)
        terrain = (self.centers, self.halves, self.quats)
        if self.centers.ndim == 3:
            terrain = tuple(x[ids].transpose(0, 1) for x in terrain)
        for box in zip(*terrain):
            distance = torch.minimum(distance, _box_distance(origin, directions, *box))

        # Body spheres approximate occlusion. Close self-hits also block terrain.
        occluders = torch.cat((p[:, None], sites[ids]), 1)
        radii = distance.new_tensor([0.15, 0.075, 0.075, 0.065, 0.065, 0.055, 0.055, 0.08, 0.08])
        relative = occluders - origin[:, None]
        projected = directions @ relative.transpose(1, 2)
        perp_sq = relative.square().sum(-1)[:, None] - projected.square()
        intersect = perp_sq < radii.square()
        entry = projected - (radii.square() - perp_sq).clamp_min(0).sqrt()
        self_hit = (intersect & (projected > 0) & (entry < distance[..., None])).any(-1)
        valid = (~self_hit) & (distance >= NEAR) & (distance <= FAR)
        noise = torch.randn(distance.shape, device=p.device, generator=self.generator)
        measured = distance + noise * RANGE_NOISE
        keep = torch.rand(distance.shape, device=p.device, generator=self.generator) >= DROPOUT
        valid &= (measured >= NEAR) & (measured <= FAR) & keep
        hits = origin[:, None] + directions * torch.where(valid, measured, 0.0)[..., None]
        cells, inside = self._cells(hits[..., :2])
        flat_cells = ids[:, None] * self.map.shape[1] + cells
        heights = torch.where(valid & inside, hits[..., 2], -torch.inf)
        self.map.view(-1).scatter_reduce_(0, flat_cells.flatten(), heights.flatten(), reduce="amax")

    @torch.no_grad()
    def observe(self, position, quat, sites, tick):
        scan_now = (tick - self.last_sweep >= self.sweep_steps).nonzero(as_tuple=True)[0]
        for ids in scan_now.split(128):
            if len(ids):
                self._capture(position, quat, sites, ids)
        self.last_sweep[scan_now] = tick

        # Rotate only about yaw to keep both policy grids aligned with gravity.
        w, x, y, z = quat.T
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))[:, None, None]
        dx, dy = self.local_grid.unbind(-1)
        wx = position[:, 0, None, None] + yaw.cos() * dx - yaw.sin() * dy
        wy = position[:, 1, None, None] + yaw.sin() * dx + yaw.cos() * dy
        idx, inside = self._cells(torch.stack((wx, wy), -1))
        heights = self.map.gather(1, idx.flatten(1)).view_as(idx) - position[:, 2, None, None]
        valid = inside & torch.isfinite(heights)
        heights = torch.where(valid, heights, 0.0)
        base_h = heights[:, :41:5, 6:31:4].flatten(1).clamp(-3, 3)
        base_v = valid[:, :41:5, 6:31:4].flatten(1).to(base_h.dtype)
        return heights[:, 6:], valid[:, 6:], torch.cat((base_h, base_v), 1)
