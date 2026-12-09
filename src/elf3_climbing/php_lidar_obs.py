"""Causal 20 Hz simulated LiDAR for the fixed ELF3 course, using Warp mesh queries."""
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import torch
import trimesh
import warp as wp
from holosoma.managers.observation.base import ObservationTermBase
from .paths import URDF
from .php_lidar_student import RANGE_SHAPE


@wp.kernel
def swept_bounds(poses: wp.array3d(dtype=wp.transform), offsets: wp.array(dtype=wp.vec3),
                 radii: wp.array(dtype=float), bounds: wp.array3d(dtype=wp.vec4)):
    interval, env_id, body = wp.tid()
    p = wp.transform_get_translation(poses[interval,env_id,body])
    q = wp.transform_get_translation(poses[interval+1,env_id,body])
    c = (p+q)*0.5
    # The link origin moves along a segment. Rotation can displace the local
    # mesh center by at most its distance from the origin, for every beam time.
    r = radii[body]+wp.length(offsets[body])+0.5*wp.length(p-q)+0.002
    bounds[interval,env_id,body]=wp.vec4(c[0],c[1],c[2],r)


@wp.kernel
def acquire(bounds: wp.array3d(dtype=wp.vec4), poses: wp.array3d(dtype=wp.transform), offsets: wp.array(dtype=wp.vec3),
            radii: wp.array(dtype=float), meshes: wp.array(dtype=wp.uint64), terrain: wp.uint64,
            torso: int, serial: int, lag: float, origins: wp.array(dtype=wp.vec3),
            image: wp.array2d(dtype=float), pattern: wp.array2d(dtype=wp.vec4),
            inspect: int, top_range: wp.array2d(dtype=float), max_range: float, forward_angle: float,
            ray_ids: wp.array2d(dtype=wp.int32), map_pose: wp.array2d(dtype=float),
            map_cells: wp.array2d(dtype=wp.int64)):
    e, beam = wp.tid()
    packet = (serial + e * 17) % pattern.shape[0]
    sample = pattern[packet, beam]
    if sample[0]*sample[0]+sample[1]*sample[1]+sample[2]*sample[2] < .5:
        return
    az = wp.atan2(sample[1],sample[0])
    el = wp.asin(wp.clamp(sample[2],-1.,1.))
    d = wp.vec3(sample[0],-sample[1],-sample[2])
    t = wp.clamp(3.0 - (lag + .05-sample[3])/.02, 0.0, 3.0)
    i = wp.min(int(t), 2)
    a = t-float(i)
    pose = wp.transform(wp.lerp(wp.transform_get_translation(poses[i,e,torso]),wp.transform_get_translation(poses[i+1,e,torso]),a),
                        wp.quat_slerp(wp.transform_get_rotation(poses[i,e,torso]),wp.transform_get_rotation(poses[i+1,e,torso]),a))
    origin = wp.transform_point(pose, wp.vec3(0.,0.,.2185))
    direction = wp.transform_vector(pose,d)
    hit = wp.mesh_query_ray(terrain,origin-origins[e],direction,max_range)
    nearest = max_range + 0.1
    if hit.result:
        nearest = hit.t
    for b in range(meshes.shape[0]):
        bound = bounds[i,e,b]
        delta = wp.vec3(bound[0],bound[1],bound[2]) - origin
        along = wp.dot(delta, direction)
        radius = bound[3]
        if along + radius < 0.0 or along - radius > nearest or wp.dot(delta,delta) - along * along > radius * radius:
            continue
        q = wp.quat_slerp(wp.transform_get_rotation(poses[i,e,b]),wp.transform_get_rotation(poses[i+1,e,b]),a)
        pos = wp.lerp(wp.transform_get_translation(poses[i,e,b]),wp.transform_get_translation(poses[i+1,e,b]),a)
        local = wp.quat_rotate_inv(q,origin-pos)
        ray = wp.quat_rotate_inv(q,direction)
        relative = offsets[b]-local
        proj = wp.dot(relative,ray)
        rad = radii[b]
        if proj+rad > 0. and proj-rad < nearest and wp.dot(relative,relative)-proj*proj <= rad*rad:
            blocked = wp.mesh_query_ray(meshes[b],local,ray,nearest)
            if blocked.result:
                nearest = wp.min(nearest,blocked.t)
    if nearest < .1 or nearest > max_range:
        return
    original_beam = beam
    if forward_angle > 0.0:
        original_beam = ray_ids[packet, beam]
    rng = wp.rand_init(serial*10001+original_beam, e)
    distance = nearest+.02*wp.randn(rng)
    if distance < .1 or distance > max_range:
        return
    row = wp.clamp(int((el*57.2957795+7.)*(32./59.)),0,31)
    if forward_angle > 0.0:
        if wp.abs(az) <= forward_angle:
            col = wp.clamp(int((az + forward_angle) * 32.0 / forward_angle), 0, 63)
            wp.atomic_min(image, e, row * 64 + col, distance)
        if hit.result and nearest == hit.t and distance <= 3.0:
            point = origin + direction * distance
            dx = point[0] - map_pose[e, 0]
            dy = point[1] - map_pose[e, 1]
            c = map_pose[e, 3]
            s = map_pose[e, 4]
            x = c * dx + s * dy + 0.4
            y = -s * dx + c * dy + 0.8
            if x >= 0.0 and x < 2.0 and y >= 0.0 and y < 1.6:
                z_mm = wp.clamp(int(wp.round((point[2] - map_pose[e, 2]) * 1000.0)), -4094, 4094)
                # Sort by height, retaining the winning return's XY at millimetre precision.
                code = ((wp.int64(z_mm + 4096) << wp.int64(24)) |
                        (wp.int64(int(x * 1000.0)) << wp.int64(12)) |
                        wp.int64(int(y * 1000.0))) + wp.int64(1)
                cell = wp.min(int(x * 5.0), 9) * 8 + wp.min(int(y * 5.0), 7)
                wp.atomic_max(map_cells, e, cell, code)
    else:
        col = wp.clamp(int((az+3.14159265)*20.3718327),0,127)
        wp.atomic_min(image,e,row*128+col,distance)
        if inspect != 0 and hit.result and nearest == hit.t and hit.normal[2] > .95:
            wp.atomic_min(top_range,e,row*128+col,distance)


def warp_mesh(mesh, device):
    return wp.Mesh(wp.array(np.asarray(mesh.vertices),dtype=wp.vec3,device=device),
                   wp.array(np.asarray(mesh.faces).flatten(),dtype=wp.int32,device=device))


class CourseLidar(ObservationTermBase):
    range_shape = RANGE_SHAPE

    def _make_pattern(self, rays):
        self.pattern = wp.array(rays, dtype=wp.vec4, device=self.device)
        self.beams = rays.shape[1]
        self.ray_ids = wp.empty((1, 1), dtype=wp.int32, device=self.device)
        self.forward_angle = 0.0
        self.max_range = 70.0
        self.map_pose = wp.empty((1, 1), dtype=float, device=self.device)
        self.map_cells = wp.empty((1, 1), dtype=wp.int64, device=self.device)

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.device=env.device
        self.robot=env.simulator._robot
        self.count=env.num_envs
        mesh_file=cfg.params["terrain_mesh_vertices"]
        with np.load(mesh_file) as archive:
            self.terrain=warp_mesh(trimesh.Trimesh(archive["vertices"],archive["faces"],process=False),self.device)
        root = Path(os.environ["ELF3_RUNTIME_ROOT"])
        with np.load(root/"mid360.npz") as measured:
            if str(measured["model"]) != "MID-360" or float(measured["frame_period_s"]) != .05:
                raise ValueError("Expected a recorded 20 Hz MID-360 scan trajectory")
            self._make_pattern(measured["rays"])
        ids, meshes, offsets, radii = [], [], [], []
        mesh_dir = root / "lidar_body_meshes"
        if not mesh_dir.is_dir():
            mesh_dir = URDF.parent.parent / "meshes"
        for link in ET.parse(URDF).findall("link"):
            visual=link.find("visual")
            if visual is None or visual.find("geometry/mesh") is None:
                continue
            name=link.get("name")
            filename=Path(visual.find("geometry/mesh").get("filename")).name
            mesh=trimesh.load(mesh_dir/filename, force="mesh")
            origin=visual.find("origin")
            if origin is not None:
                xyz=np.fromstring(origin.get("xyz","0 0 0"),sep=" ")
                rpy=np.fromstring(origin.get("rpy","0 0 0"),sep=" ")
                mesh.apply_transform(trimesh.transformations.euler_matrix(*rpy))
                mesh.apply_translation(xyz)
            ids.append(self.robot.find_bodies(name)[0][0])
            meshes.append(warp_mesh(mesh,self.device))
            center=mesh.bounds.mean(0)
            offsets.append(center)
            radii.append(np.linalg.norm(mesh.vertices-center,axis=1).max()+.001)
            if name=="torso_link":
                self.torso=len(ids)-1
        self.body_ids=ids
        self.meshes=meshes
        self.handles=wp.array([m.id for m in meshes],dtype=wp.uint64,device=self.device)
        self.offsets=wp.array(np.array(offsets),dtype=wp.vec3,device=self.device)
        self.radii=wp.array(np.array(radii),dtype=float,device=self.device)
        self.poses=torch.zeros((4,self.count,len(ids),7),device=self.device)
        self.bounds=wp.empty((3,self.count,len(ids)),dtype=wp.vec4,device=self.device)
        self.pending_reset=torch.ones(self.count,dtype=torch.bool,device=self.device)
        self.ranges=torch.zeros((self.count,*self.range_shape),device=self.device)
        self.image=torch.empty((self.count,self.range_shape[1] * self.range_shape[2]),dtype=torch.float32,device=self.device)
        self.inspect = bool(os.getenv("ELF3_VALIDATE_LIDAR"))
        self.top_range = torch.empty_like(self.image) if self.inspect else torch.empty((1,1), device=self.device)
        self.tick=0
        self.serial=0

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.pending_reset[ids]=True
        self.ranges[ids]=0

    def _prepare_observation(self, xyz, wxyz):
        pass

    def _prepare_packet(self, serial):
        pass

    def _finish_packet(self, serial):
        pass

    def _observation(self, stream):
        return self.ranges

    @torch.no_grad()
    def __call__(self,env,*,modify_history=True,**kwargs):
        if not modify_history:
            return self._observation(None)
        self.tick+=1
        data=self.robot.data
        xyz=data.body_pos_w[:,self.body_ids]
        wxyz=data.body_quat_w[:,self.body_ids]
        self._prepare_observation(xyz, wxyz)
        current=torch.cat((xyz,wxyz[...,1:],wxyz[...,:1]),-1)
        self.poses=torch.roll(self.poses,-1,0)
        self.poses[-1]=current
        self.poses[:,self.pending_reset]=current[self.pending_reset].unsqueeze(0)
        self.pending_reset.zero_()
        origins=wp.from_torch(env.simulator.scene.env_origins.contiguous(),dtype=wp.vec3)
        stream=wp.stream_from_torch(torch.cuda.current_stream(self.device))
        serial=self.tick*2//5
        if serial!=self.serial:
            self.serial=serial
            self._prepare_packet(serial)
            self.image.fill_(100000)
            if self.inspect:
                self.top_range.fill_(100000)
            poses = wp.from_torch(self.poses,dtype=wp.transform)
            wp.launch(swept_bounds,self.bounds.shape,[poses,self.offsets,self.radii,self.bounds],
                      device=self.device,stream=stream)
            wp.launch(acquire,(self.count,self.beams),
                      [self.bounds,poses,self.offsets,self.radii,self.handles,self.terrain.id,
                       self.torso,serial%200000,self.tick*.02-serial*.05,origins,wp.from_torch(self.image),self.pattern,
                       int(self.inspect),wp.from_torch(self.top_range),self.max_range,self.forward_angle,
                       self.ray_ids,self.map_pose,self.map_cells],
                      device=self.device,stream=stream)
            self.ranges=torch.roll(self.ranges,-1,1)
            self.ranges[:,-1]=torch.where(self.image==100000,0,self.image).reshape(-1,*self.range_shape[1:])
            self._finish_packet(serial)
        return self._observation(stream)
