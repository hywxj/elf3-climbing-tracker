"""Independent, first-episode evaluation of an ELF3 range-image student."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from wbt_training.config_values.motion_command import PhpMotionCommand
from wbt_training.utils.student_teacher import PhpDistillationPPO

from .php_lidar_training import configure as training_config

GROUPS = ("ground", "entry", "high1", "high2")
START_X = (None, -.35, 1.15, 3.25)


class StartView:
    """Let the native eval reset select the desired frame as frame zero."""
    def __init__(self, motion, index):
        self.motion = motion
        self.motion_start_idx = index.reshape(1)

    def __getattr__(self, name):
        return getattr(self.motion, name)


class EvaluationCommand(PhpMotionCommand):
    selected_frames = None

    def reset(self, env_ids):
        if self.selected_frames is None:
            return super().reset(env_ids)
        ids = self._ensure_index_tensor(env_ids)
        motion = self.motion
        try:
            for frame in self.selected_frames[ids].unique():
                group = ids[self.selected_frames[ids] == frame]
                self.motion = StartView(motion, frame)
                super().reset(group)
        finally:
            self.motion = motion


def configure(cfg):
    cfg = training_config(cfg)
    terms = dict(cfg.command.setup_terms)
    terms["motion_command"] = replace(terms["motion_command"], func=__name__ + ":EvaluationCommand")
    sim = cfg.simulator.config
    return replace(cfg, command=replace(cfg.command, setup_terms=terms),
                   simulator=replace(cfg.simulator, config=replace(sim, sim=replace(sim.sim, max_episode_length_s=80.))),
                   algo=replace(cfg.algo, _target_=__name__ + ".EvaluateStarts"))


def summarize(trace, dt, group):
    from score_traverse import SURFACES, hit, sole_loads

    load, flat, _ = sole_loads(trace)
    x,y,z = trace[:,:3].T
    up = 1 - 2*(trace[:,4:6]**2).sum(axis=1)
    valid = np.logical_and.accumulate(np.isfinite(trace).all(1) & (abs(y)<=.65)
                                     & ~((x>.35)&(x<6.25)&(abs(y)>.60)) & (z>.22))
    def qualify(surface, after, seconds=.20):
        lo,hi,level = SURFACES[surface]
        on = (valid & (x>=lo) & (x<=hi) & (up>.75) & (z>level+.65)
              & (flat & (load[surface]>.12)).any(1) & (load[surface].sum(1)>=.5))
        return hit(on,after,seconds,dt)

    sequence = {"ground": ("entry","high1","trough","high2","exit","landing"),
                "entry": ("entry","high1","trough","high2","exit","landing"),
                "high1": ("high1","trough","high2","exit","landing"),
                "high2": ("high2","exit","landing")}[group]
    next_surface = sequence[0]
    lip = {"entry":0., "high1":1.5, "high2":3.6}[next_surface]
    when = 0
    events = {}
    for surface in sequence:
        when = qualify(surface,when)
        events[surface] = None if when is None else round(when*dt,2)
    walked_out = False
    if when is not None:
        walked_out = qualify("landing", when) is not None and hit(
            valid & (up>.9) & (load["landing"].sum(1)>.35) & (x>=x[when]+.50),when,.06,dt) is not None
    xmax = float(x[valid].max()) if valid.any() else float(x[0])
    # Count first-foot load independently of torso position or standing height.
    # Both feet may contribute, but one individual foot must meet the threshold.
    bearing = flat & (load[next_surface] >= .5) & valid[:, None]
    first_foot = any(hit(mask, 0, .20, dt) is not None for mask in bearing.T)
    top_load = flat & (load[next_surface] > .12) & valid[:, None]
    return dict(first_foot=first_foot, brief_single_foot=bool(bearing.any()),
                light_foot_contact=bool(top_load.any()),
                x0=float(x[0]), xmax=xmax, advance=xmax-float(x[0]),
                seconds=round((len(trace)-1)*dt,2), crossed=bool(xmax>=lip),
                mounted=events[next_surface] is not None, finished=bool(walked_out), events=events)


class EvaluateStarts(PhpDistillationPPO):
    groups = GROUPS

    def setup(self):
        self._resolve_obs_dims()
        self._build_policy()

    def load(self,path):
        from wbt_training.training_runs.eval_student import _load_student_only
        self.checkpoint = Path(path)
        _load_student_only(self,str(path))

    def start_frames(self, starts, ends, xref):
        frames = np.empty((len(self.groups), len(starts)), np.int64)
        for group, target in enumerate(START_X):
            for route, (left, right) in enumerate(zip(starts, ends)):
                frames[group, route] = left if target is None else left + np.flatnonzero(xref[left:right] >= target)[0]
        return frames

    def summarize_episode(self, sample, dt, group):
        return summarize(sample, dt, group)

    @torch.inference_mode()
    def learn(self):
        from score_traverse import score

        env = self.env
        sim = env.simulator
        robot = sim._robot
        env.set_is_evaluating()
        cmd = env.command_manager.get_state("motion_command")
        total = env.num_envs
        assert total % 16 == 0 and cmd.motion.num_motions == 1
        ends = torch.where(cmd.motion.motion_ends)[0].cpu().numpy() + 1
        starts = np.r_[0,ends[:-1]]
        assert len(starts)==4
        xref = cmd.motion._body_pos_w[:,cmd._root_body_index_in_motion,0].cpu().numpy()
        start_frames = self.start_frames(starts, ends, xref)
        ids = np.arange(total)
        groups, routes = ids % 4, ids // 4 % 4
        frames = start_frames[groups,routes]
        cmd.selected_frames = torch.from_numpy(frames).to(env.device)
        policy = self.get_inference_policy()
        obs = env.reset_all()
        cmd.selected_frames = None
        actual_frames=cmd.time_steps.cpu().numpy().copy()
        assert np.abs(actual_frames-frames).max()<=2, (actual_frames[:16],frames[:16])
        feet = [robot.find_bodies(n)[0][0] for n in ("l_ankle_x_link","r_ankle_x_link")]
        feet_force = [sim.body_names.index(n) for n in ("l_ankle_x_link","r_ankle_x_link")]
        mg = robot.root_physx_view.get_masses().sum(1).to(env.device)*9.81
        dt=float(env.dt)
        trace_file = os.environ.get("ELF3_EVAL_TRACE")
        def state():
            row = torch.zeros((total,59),device=env.device)
            origins = sim.scene.env_origins
            row[:,:3] = robot.data.root_pos_w-origins
            row[:,3:7] = robot.data.root_quat_w
            if trace_file:
                row[:,7:36] = robot.data.joint_pos
            row[:,36:39] = robot.data.root_lin_vel_w
            row[:,42:48] = (robot.data.body_pos_w[:,feet]-origins[:,None]).flatten(1)
            row[:,48:56] = robot.data.body_quat_w[:,feet].flatten(1)
            vertical = sim.contact_forces[:,:,2].clamp(min=0) / mg[:,None]
            row[:,56:58] = vertical[:,feet_force]
            row[:,58] = (vertical.sum(1)-row[:,56:58].sum(1)).clamp(min=0)
            return row.cpu().numpy()
        history=[state()]
        # Some envs defer physical writes until the first env step. Compare the
        # commanded reset state and the first simulator sample separately below.
        baseline=history[0][:,0]
        print("STARTS",[(g,float(np.median(baseline[groups==g]))) for g in range(4)],flush=True)
        lengths=np.ones(total,dtype=int)
        live=np.ones(total,bool)
        outcomes=np.full(total,"time_limit",dtype='<U16')
        last_phases=actual_frames
        for tick in range(round(80./dt)):
            actor,_,_,ranges=self._extract_groups(obs)
            actions=policy({"actor_obs":actor,"depth_obs":ranges})
            obs,_,done,_=env.step({"actions":actions})
            done=done.reshape(-1).bool().cpu().numpy()
            phase=cmd.time_steps.cpu().numpy().copy()
            clip_end=cmd.motion_end_reset.reshape(-1).bool().cpu().numpy()
            wrapped=clip_end | (phase<last_phases)
            outcomes[live & wrapped]="phase_reset"
            outcomes[live & clip_end]="clip_end"
            outcomes[live & done]="env_done"
            live &= ~done & ~wrapped
            history.append(state())
            lengths += live
            last_phases=phase
            if tick%250==0: print("EVAL_STEP",tick,"alive",int(live.sum()),flush=True)
            if not live.any(): break
        history=np.stack(history)
        # Reject an experiment that did not actually place all starts correctly.
        if np.max(np.abs(history[0,:,0]-xref[frames]))>.15:
            raise RuntimeError(f"Physical start mismatch {history[0,:12,0]} vs {xref[frames][:12]}")
        rows=[]
        for i in ids:
            sample=history[:lengths[i],i]
            group=self.groups[groups[i]]
            row=self.summarize_episode(sample,dt,group)
            row.update(group=group,route=int(routes[i]),end=str(outcomes[i]),frame=int(frames[i]))
            if group in ("entry","ground"):
                row["archive_whole"]=score(sample,dt)["whole"] is not None
            rows.append(row)
        summary={}
        for group in self.groups:
            batch=[r for r in rows if r["group"]==group]
            distances=[r["advance"] for r in batch]
            summary[group]=dict(n=len(batch),x0=np.mean([r["x0"] for r in batch]),median_m=np.median(distances),
                p25_m=np.quantile(distances,.25),p75_m=np.quantile(distances,.75),max_m=max(distances),
                median_seconds=np.median([r["seconds"] for r in batch]),
                first_foot=sum(r["first_foot"] for r in batch),
                brief_single_foot=sum(r["brief_single_foot"] for r in batch),
                light_foot_contact=sum(r["light_foot_contact"] for r in batch),
                crossed=sum(r["crossed"] for r in batch),mounted=sum(r["mounted"] for r in batch),
                finished=sum(r["finished"] for r in batch),last_median_x=np.median([r["xmax"] for r in batch]),
                events={surface:sum(r["events"][surface] is not None for r in batch) for surface in batch[0]["events"]})
        payload=dict(checkpoint=str(self.checkpoint), sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
                     iteration=self.current_learning_iteration,seed=61991, cap_s=80.,dt=dt,summary=summary,episodes=rows)
        Path(os.environ["ELF3_EVAL_RESULT"]).write_text(json.dumps(payload,indent=2))
        if trace_file:
            np.savez_compressed(trace_file, states=history, lengths=lengths,
                                joint_names=robot.joint_names, dt=dt)
        print("EVAL_COMPLETE",json.dumps(summary),flush=True)
        os._exit(0)
