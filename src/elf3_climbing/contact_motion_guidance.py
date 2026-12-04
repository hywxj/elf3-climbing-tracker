"""Bounded physical motion guidance for the Contact Tracker traversal task."""

from typing import NamedTuple

import torch


class MotionSample(NamedTuple):
    # Geometry and velocities are expressed in the physical target/ledge frame.
    clearance: torch.Tensor
    inward: torch.Tensor
    landing_margin: torch.Tensor
    landing_gap: torch.Tensor
    foot_xy: torch.Tensor
    foot_speed: torch.Tensor
    foot_load: torch.Tensor
    arm_load: torch.Tensor
    knee_load: torch.Tensor
    arm_slip: torch.Tensor
    com_xy: torch.Tensor
    com_inward: torch.Tensor
    pelvis_inward: torch.Tensor
    pelvis_height: torch.Tensor
    root_height: torch.Tensor
    upright: torch.Tensor
    root_speed: torch.Tensor
    root_vz: torch.Tensor
    source_load: torch.Tensor
    unsafe: torch.Tensor
    done: torch.Tensor
    heading_error: torch.Tensor
    lateral_error: torch.Tensor
    torso_inward: torch.Tensor
    torso_forward: torch.Tensor
    com_forward: torch.Tensor
    com_upward: torch.Tensor
    foot_rel_forward: torch.Tensor
    foot_rel_height: torch.Tensor
    approach: torch.Tensor
    recent_push: torch.Tensor
    angular_speed: torch.Tensor
    action_rate: torch.Tensor
    braced: torch.Tensor
    takeoff: torch.Tensor


UP_GUIDANCE = {
    "heading": 2., "drive": 2., "transfer_inward": 6.,
    "tuck_left": 2., "tuck_right": 2.,
    "lift_left": 2., "lift_right": 2.,
    "place_left": 3., "place_right": 3.,
    "first_foot": 3., "second_foot": 3.,
    "feet_transfer": 4., "safe_unload": 3., "pelvis_rise": 5.,
}
DOWN_GUIDANCE = {
    "heading": 2., "edge": 3., "controlled_lower": 3.,
    "outside_left": 2., "outside_right": 2.,
    "lower_left": 2., "lower_right": 2.,
    "first_foot": 3., "second_foot": 3.,
    "feet_transfer": 4., "release_deck": 3., "recover": 5.,
}


class MotionGuidance:
    def __init__(self, weight, dt, rise, *, down=False, scale=1., recovery_weight=.30,
                 gamma=.995, stage="full", lift_origin="measured", drive_reward="product"):
        self.weight = weight
        self.dt = dt
        self.rise = rise
        self.down = down
        self.scale = scale
        self.gamma = gamma
        self.recovery_weight = recovery_weight
        self.lift_origin = lift_origin
        self.drive_reward = drive_reward
        self.weighted_drive = not down and drive_reward != "product"
        self.budget = dict(DOWN_GUIDANCE if down else UP_GUIDANCE)
        if self.weighted_drive:
            self.budget["drive"] = 3.
            self.budget["drive_bonus"] = 1.
            self.launch_mix = weight.new_tensor((.25, .35, .15, .25) if drive_reward == "forward-biased"
                                                else (.25, .25, .25, .25))
        self.launch_paid = torch.zeros_like(weight)
        if not down and stage == "transfer":
            for key in ("feet_transfer", "safe_unload", "pelvis_rise"):
                self.budget[key] = 0.
        if not down and stage == "rise":
            for key in ("heading", "drive", "transfer_inward", "tuck_left", "tuck_right"):
                self.budget[key] *= .5
        self.coeff = weight.new_tensor(tuple(self.budget.values()))
        self.best = weight.new_zeros((len(weight), len(self.budget)))
        self.last_potential = torch.zeros_like(weight)
        self.filtered = weight.new_zeros((len(weight), 5))
        self.dwell = weight.new_zeros((len(weight), 2), dtype=torch.long)
        self.planted = self.dwell.bool()
        self.seeded_loaded = self.planted.clone()
        self.first = torch.ones_like(weight, dtype=torch.bool)
        self.source_seen = torch.zeros_like(self.first)
        self.initial_clearance = weight.new_zeros((len(weight), 2))
        self.initial_inward = weight.new_zeros((len(weight), 2))
        self.stand_pelvis = weight.new_full(weight.shape, .66)
        self.filtered_upright_height = weight.new_full(weight.shape, .85)
        self.best_progress = torch.zeros_like(weight)
        self.stall_time = torch.zeros_like(weight)
        self.peak_stall = torch.zeros_like(weight)
        self.last_pelvis = torch.zeros_like(weight)
        self.initial_pelvis = torch.zeros_like(weight)
        self.retreat = torch.zeros_like(weight)
        self.retreat_paid = torch.zeros_like(weight)
        self.failed = torch.zeros_like(self.first)
        self.recovered = self.failed.clone()
        self.tried_recovery = self.failed.clone()
        self.body_transferred = self.failed.clone()
        self.left_ground = self.failed.clone()

    def reset(self, ids):
        self.first[ids] = True
        for state in (self.best, self.last_potential, self.filtered, self.dwell, self.planted,
                      self.seeded_loaded, self.source_seen, self.best_progress, self.stall_time,
                      self.peak_stall, self.last_pelvis, self.retreat, self.retreat_paid, self.failed,
                      self.recovered, self.tried_recovery, self.body_transferred, self.initial_pelvis,
                      self.left_ground, self.launch_paid):
            state[ids] = 0

    def step(self, s, foothold_ready=None, withhold_crossing=None):
        w = self.weight
        good = ~s.unsafe
        support = torch.cat((s.foot_load, s.arm_load[:, None], s.knee_load[:, None], s.source_load[:, None]), 1)
        support = (support / w[:, None]).clamp(0, 1)
        # Bootstrap from the first measured sensor sample. No synthetic force on reset.
        self.filtered.copy_(torch.where(self.first[:, None], support, self.filtered.lerp(support, min(1., self.dt / .08))))
        feet = self.filtered[:, :2]
        arms, knee, source = self.filtered[:, 2:].unbind(1)
        legal = ((s.foot_load >= .10 * w[:, None]) & (s.landing_margin >= 0)
                 & (s.foot_speed < .28) & good[:, None])
        self.seeded_loaded |= self.first[:, None] & legal
        if foothold_ready is not None:
            legal &= foothold_ready[:, None] | self.seeded_loaded | self.planted
        self.dwell.copy_(torch.where(legal, self.dwell + 1, 0))
        planted_now = self.dwell >= max(2, round(.10 / self.dt))
        new_support = (planted_now & ~self.planted & ~self.seeded_loaded).any(1)
        self.planted |= planted_now
        self.initial_clearance.copy_(torch.where(self.first[:, None], s.clearance, self.initial_clearance))
        self.initial_inward.copy_(torch.where(self.first[:, None], s.inward, self.initial_inward))

        # A small, load-bearing support segment. Its quality is used near unloading,
        # with no restriction on the airborne center of mass.
        end_a, end_b = s.foot_xy.unbind(1)
        axis = end_b - end_a
        relative = s.com_xy - end_a
        t = ((relative * axis).sum(1) / axis.square().sum(1).clamp_min(.0025)).clamp(0, 1)
        com_distance = (relative - axis * t[:, None]).norm(dim=1)
        support_center = (1 - com_distance / .26).clamp(0, 1)
        bilateral = ((feet.amin(1) - .055) / .22).clamp(0, 1)
        both_weight = (feet.sum(1) / .90).clamp(0, 1) * bilateral
        secure = both_weight * support_center
        active_feet = ~(self.planted | (self.seeded_loaded & legal))
        landmarks = (self.planted | self.seeded_loaded).sum(1)
        quiet = (1 - s.root_speed / .80).clamp(0, 1)
        height = ((s.pelvis_height - .24) / (self.stand_pelvis - .24).clamp_min(.15)).clamp(0, 1)
        upright = ((s.upright - .53) / .42).clamp(0, 1)
        region = (1 - s.landing_gap / .40).clamp(0, 1)
        before_lift = torch.zeros_like(good)
        new_lift = torch.zeros_like(good)
        if self.down:
            self.source_seen |= (source > .20) & good
            supported = (source + feet.sum(1)).clamp(0, 1)
            controlled = ((supported - .12) / .38).clamp(0, 1) * (s.root_vz > -.85)
            gate = self.source_seen * controlled
            edge = ((.82 - s.com_inward) / .64).clamp(0, 1) * ((source - .10) / .40).clamp(0, 1)
            lowered = ((self.filtered_upright_height + self.rise - s.root_height) / self.rise).clamp(0, 1)
            outside = (s.inward / .27).clamp(0, 1) * active_feet * gate[:, None]
            lower = (1 - s.clearance.clamp_min(0) / self.rise).clamp(0, 1) * outside * region
            heading = torch.exp(-((s.heading_error / .262).square() + (s.lateral_error / .25).square())) * edge
            grounded_gate = secure * planted_now.all(1)
            potentials = torch.column_stack((heading, edge, lowered * gate, outside, lower,
                                             landmarks >= 1, landmarks >= 2, both_weight * planted_now.all(1),
                                             grounded_gate * (1 - source), grounded_gate * height * upright * quiet))
            recovery = (lower.mean(1) + secure) / 2
            enabled = good & self.source_seen
            progress = (lower.mean(1) + lowered + both_weight + secure * height) / 4
            active = self.source_seen & (edge > .15) & (~planted_now.all(1) | (height < .97))
        else:
            supported = (arms + knee + feet.sum(1)).clamp(0, 1)
            strength = ((supported - .08) / .30).clamp(0, 1)
            near = ((s.root_height - .08) / .30).clamp(0, 1)
            # Arm and knee traction matter before the feet can take over.
            traction = (1 - s.arm_slip / .45).clamp(0, 1)
            brace_gate = ((arms + knee - .07) / .24).clamp(0, 1)
            transfer_gate = strength * near * brace_gate * traction
            gate = torch.maximum(transfer_gate, strength * near * both_weight)
            co = ((s.com_inward + .26) / .54).clamp(0, 1)
            hip = ((s.pelvis_inward + .26) / .55).clamp(0, 1)
            torso = ((s.torso_inward + .22) / .47).clamp(0, 1)
            transfer = (.20 * torso + .50 * hip + .30 * co) * transfer_gate
            self.initial_pelvis.copy_(torch.where(self.first, s.pelvis_inward, self.initial_pelvis))
            self.body_transferred |= ((s.pelvis_inward >= (self.initial_pelvis + .035).clamp_min(.05))
                                      & (s.com_inward >= .05) & (transfer_gate > .25) & good)
            heading = torch.exp(-((s.heading_error / .262).square() + (s.lateral_error / .25).square()))
            heading *= s.approach.clamp(0, 1)
            drive_components = torch.column_stack((arms / .20, s.com_forward / .25,
                                                    s.com_upward / .25, s.torso_forward / .20)).clamp(0, 1)
            drive = (drive_components @ self.launch_mix if self.weighted_drive
                     else drive_components.prod(1)) * s.recent_push
            # Use the foot position relative to its own pelvis. Hip and knee
            # joints may achieve this clearance by different coordinated motions.
            tuck_error = (s.foot_rel_forward + .12).abs().sub(.13).clamp_min(0) + (
                s.foot_rel_height + .42).abs().sub(.09).clamp_min(0)
            tuck = (1 - tuck_error / .42).clamp(0, 1) * active_feet * gate[:, None]
            # Start at measured shoe height, including feet still near ground
            # below a high platform. Reserve a minimum span for near-deck starts.
            lower = self.initial_clearance.clamp_max(-.045)
            if self.lift_origin == "legacy":
                lower = lower.clamp_min(-.32)
            lift = ((s.clearance - lower) / (.045 - lower)).clamp(0, 1) * active_feet * gate[:, None]
            edge_clear = ((s.clearance + .035) / .075).clamp(0, 1)
            start = self.initial_inward.clamp(-.42, -.07)
            inward = ((s.inward - start) / (.22 - start)).clamp(0, 1)
            place = (.55 * inward + .45 * region) * edge_clear * active_feet * gate[:, None]
            both_on = planted_now.all(1)
            landed_load = ((feet / .4).clamp(0, 1) * planted_now).mean(1)
            supported_feet = ((feet.sum(1) - .40) / .40).clamp(0, 1) * both_on * support_center
            unload = supported_feet * (1 - (arms + knee).clamp(0, 1))
            standing = supported_feet * height * upright
            # Near-deck starts first need a real foothold. Track geometry while
            # credit is blocked so resuming the term does not pay stored progress.
            block = None if withhold_crossing is None else withhold_crossing & (landmarks == 0)
            potentials = torch.column_stack((heading, drive, transfer, tuck, lift, place,
                                             landmarks >= 1, landmarks >= 2, landed_load, unload, standing))
            if self.weighted_drive:
                coordinated = (drive_components > .50).all(1) & s.recent_push
                potentials = torch.column_stack((potentials, coordinated))
            progress = .30 * hip + .15 * co + .25 * (.50 * (region + edge_clear)).mean(1)
            progress = progress + .20 * landed_load + .10 * standing
            recovery_place = place.mean(1)
            if block is not None:
                recovery_place = recovery_place * ~block
            recovery = .25 * (transfer + tuck.mean(1) + recovery_place + standing)
            active = ((arms + knee) > .09) & (near > .20) & ((source < .30) | (knee > .20))
            active &= ~((s.pelvis_height >= .96 * self.stand_pelvis) & both_on & (s.upright > .965))
            new_lift = ~self.left_ground & (s.takeoff | (knee >= .15))
            self.left_ground |= new_lift
            before_lift = s.braced & ~self.left_ground
            active |= before_lift & ((source >= .20) | (arms >= .06))
            enabled = good

        # Use sustained task progress or a genuinely new support to clear the
        # watchdog. Cycling the same foot contact or moving in place cannot do it.
        improving = (progress >= self.best_progress + .02) | new_support
        progress_event = self.first | improving | new_lift
        self.best_progress.copy_(torch.where(progress_event, torch.maximum(self.best_progress, progress),
                                             self.best_progress))
        # The successful 9500 trajectories took up to 3.08 s from brace to lift.
        # The first verified lift starts the shorter post-launch window.
        grace = torch.where(before_lift, 1.45, 1.)
        deadline = torch.where(before_lift, 3.4, 2.5)
        recovering = self.stall_time >= grace
        self.recovered |= recovering & improving & good
        self.stall_time.copy_(torch.where(self.failed, self.stall_time, torch.where(
            progress_event, 0., self.stall_time + self.dt * (active & good))))
        self.peak_stall.copy_(torch.maximum(self.peak_stall, self.stall_time))
        self.tried_recovery |= self.stall_time + 1e-5 >= grace
        newly_failed = (self.stall_time + 1e-5 >= deadline) & ~self.failed & good
        self.failed |= newly_failed
        potentials = potentials.clamp(0, 1) * enabled[:, None]
        delta = (potentials - self.best).clamp_min(0) * (~self.first & enabled)[:, None]
        self.best.copy_(torch.maximum(self.best, potentials))
        rewards = {k: value for k, value in zip(self.budget, (self.scale * delta * self.coeff).T)}
        if not self.down and block is not None:
            rewards["place_left"] = rewards["place_left"] * ~block
            rewards["place_right"] = rewards["place_right"] * ~block
        if self.weighted_drive:
            # Share the original heading + launch budget. From a brace reset
            # the launch can earn all of it, without growing the Stage 1 total.
            for key in ("heading", "drive_bonus", "drive"):
                reward = torch.minimum(rewards[key], (4. * self.scale - self.launch_paid).clamp_min(0))
                self.launch_paid += reward
                rewards[key] = reward
        # State includes the planted latch and filtered support. Set Phi(terminal)=0
        # for failure, success and finite episode time limits.
        potential = torch.where(enabled & ~s.done & ~self.failed, recovery.clamp(0, 1), 0.)
        rewards["recovery_shape"] = self.scale * self.recovery_weight * (
            self.gamma * potential - self.last_potential) * ~self.first
        # Friction feedback is tied to measured supporting arms, not swing joints.
        rewards["loaded_arm_slip"] = (
            -self.dt * .30 * arms.clamp(max=.6) * (s.arm_slip / .35).square().clamp(max=1)
            * (s.root_vz.abs() < .35)
        )
        retreat = (self.last_pelvis - s.pelvis_inward - .001).clamp_min(0)
        backward = active & ~self.first & ~s.recent_push & ~recovering & (source < .20) & (s.root_vz.abs() < .30)
        self.retreat.copy_(torch.where(backward & (s.com_forward < -.035), self.retreat + retreat, 0.))
        regression = torch.minimum(torch.where(self.retreat >= .025, 2. * retreat, 0.),
                                   (3. - self.retreat_paid).clamp_min(0))
        self.retreat_paid += regression
        self.last_pelvis.copy_(s.pelvis_inward)
        rewards["regression"] = -regression * self.scale if not self.down else torch.zeros_like(w)
        rewards["stall"] = -self.dt * .5 * (self.stall_time >= grace) * active * self.scale
        rewards["stall_failure"] = -3. * newly_failed * self.scale
        quiet_stance = planted_now.all(1) & (feet.sum(1) >= .65)
        rewards["phase_stability"] = -self.dt * .15 * (
            quiet_stance * (s.angular_speed / .75).square().clamp(max=1)
            + ~s.recent_push * (s.action_rate / .20).square().clamp(max=1)
        ) * self.scale
        self.last_potential.copy_(potential)
        self.first.zero_()
        return rewards, self.planted.clone()
