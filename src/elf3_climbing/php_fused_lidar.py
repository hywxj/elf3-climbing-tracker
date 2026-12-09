"""Two policy observations from the same simulated MID-360 returns."""
import numpy as np
import torch
import warp as wp

from .php_lidar_obs import CourseLidar


FRONT_RANGE_SHAPE = (3, 32, 64)
HEIGHT_SHAPE = (2, 10, 8)
RANGE_SIZE = 3 * 32 * 64
HEIGHT_SIZE = 2 * 10 * 8
OBSERVATION_SIZE = RANGE_SIZE + HEIGHT_SIZE


def compact_pattern(rays, forward_angle):
    """Keep dense central coverage, half the peripheral front beams and sparse rear scans."""
    az = np.abs(np.arctan2(rays[..., 1], rays[..., 0]))
    valid = np.sum(rays[..., :3] ** 2, axis=-1) >= 0.5
    indices = np.arange(rays.shape[1])
    sequence = indices + np.arange(len(rays))[:, None]
    keep = valid & ((az <= np.deg2rad(30.0)) | ((az <= forward_angle) & (sequence % 2 == 0)) |
                    ((az > forward_angle) & (sequence % 8 == 0)))
    beam_count = int(keep.sum(axis=1).max())
    packed = np.zeros((len(rays), beam_count, 4), dtype=np.float32)
    ids = np.zeros(packed.shape[:2], dtype=np.int32)
    for packet, mask in enumerate(keep):
        pos = indices[mask]
        packed[packet, :len(pos)] = rays[packet, pos]
        ids[packet, :len(pos)] = pos
    return packed, ids


@wp.kernel
def fuse_height(
    cells: wp.array3d(dtype=wp.int64), frames: wp.array3d(dtype=float),
    current: wp.array2d(dtype=float), newest_slot: int, output: wp.array2d(dtype=wp.int32),
):
    age, env, cell = wp.tid()
    # 20 Hz packets, sampled at 0, 0.2, ..., 1.0 seconds of age.
    slot = (newest_slot + 21 - age * 4) % 21
    code = cells[slot, env, cell] - wp.int64(1)
    if code < wp.int64(0):
        return
    x = float((code >> wp.int64(12)) & wp.int64(4095)) * 0.001 - 0.4
    y = float(code & wp.int64(4095)) * 0.001 - 0.8
    z = (float(code >> wp.int64(24)) - 4096.0) * 0.001
    c = frames[slot, env, 3]
    s = frames[slot, env, 4]
    dx = frames[slot, env, 0] + c * x - s * y - current[env, 0]
    dy = frames[slot, env, 1] + s * x + c * y - current[env, 1]
    z = frames[slot, env, 2] + z - current[env, 2]
    c = current[env, 3]
    s = current[env, 4]
    x = c * dx + s * dy + 0.4
    y = -s * dx + c * dy + 0.8
    if x >= 0.0 and x < 2.0 and y >= 0.0 and y < 1.6:
        value = wp.clamp(int(wp.round(z * 1000.0)), -4094, 4094) + 4096
        target_cell = wp.min(int(x * 5.0), 9) * 8 + wp.min(int(y * 5.0), 7)
        wp.atomic_max(output, env, target_cell, value)


class FusedCourseLidar(CourseLidar):
    """Causal distance history and near-field height/validity in the current torso frame."""

    range_shape = FRONT_RANGE_SHAPE

    def _make_pattern(self, rays):
        self.forward_angle = float(np.deg2rad(85.0))
        self.max_range = 8.0
        packed, ids = compact_pattern(rays, self.forward_angle)
        self.pattern = wp.array(packed, dtype=wp.vec4, device=self.device)
        self.ray_ids = wp.array(ids, dtype=wp.int32, device=self.device)
        self.beams = packed.shape[1]
        self.pose_xyzyaw = torch.zeros((self.count, 5), device=self.device)
        self.packet_heights = torch.zeros((self.count, 80), dtype=torch.int64, device=self.device)
        self.map_pose = wp.from_torch(self.pose_xyzyaw)
        self.map_cells = wp.from_torch(self.packet_heights)
        self.map_history = torch.zeros((21, self.count, 80), dtype=torch.int64, device=self.device)
        self.pose_history = torch.zeros((21, self.count, 5), device=self.device)
        self.history_wp = wp.from_torch(self.map_history)
        self.pose_history_wp = wp.from_torch(self.pose_history)
        self.reprojected = torch.zeros((self.count, 80), dtype=torch.int32, device=self.device)
        self.reprojected_wp = wp.from_torch(self.reprojected)
        self.output = torch.zeros((self.count, OBSERVATION_SIZE), device=self.device)
        valid = int(np.count_nonzero(np.any(packed[..., :3] != 0, axis=-1)))
        print(f"MID-360 fusion: {rays.shape[1]} -> {self.beams} launched beams per packet; "
              f"{valid / len(rays):.0f} valid beams per packet on average", flush=True)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.map_history[:, ids] = 0

    def _prepare_observation(self, xyz, wxyz):
        q = wxyz[:, self.torso]
        w, x, y, z = q.unbind(dim=1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        self.pose_xyzyaw[:, :3].copy_(xyz[:, self.torso])
        self.pose_xyzyaw[:, 3] = yaw.cos()
        self.pose_xyzyaw[:, 4] = yaw.sin()

    def _prepare_packet(self, serial):
        self.packet_heights.zero_()

    def _finish_packet(self, serial):
        slot = serial % 21
        self.map_history[slot].copy_(self.packet_heights)
        self.pose_history[slot].copy_(self.pose_xyzyaw)

    def _observation(self, stream):
        if stream is not None:
            self.reprojected.zero_()
            wp.launch(fuse_height, (6, self.count, 80),
                      [self.history_wp, self.pose_history_wp, self.map_pose,
                       self.serial % 21, self.reprojected_wp], device=self.device, stream=stream)
            visible = self.reprojected > 0
            height = torch.where(visible, (self.reprojected - 4096) * 0.001, 0.0)
            self.output = torch.cat((self.ranges.flatten(1), height, visible.to(height.dtype)), dim=1)
        return self.output
