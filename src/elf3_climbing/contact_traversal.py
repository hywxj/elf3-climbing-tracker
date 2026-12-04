"""Physical completion and incremental reward for the 9500 platform tasks."""

import math

import torch


UP_WEIGHTS = (3., 2., 3., 3., 4., 3.)
DOWN_WEIGHTS = (3., 3., 3., 3., 4., 3.)
FINISH_REWARD = 20.
TIME_COST = .1


class GroundRelease:
    """Measure split-leg launch without changing the original double release."""

    def __init__(self, weight, dt, min_forward=0.):
        self.required = math.ceil(.05 / dt - 1e-8)
        self.min_forward = min_forward
        self.hold = torch.zeros((len(weight), 2), device=weight.device, dtype=torch.long)
        self.release_origin = weight.new_zeros(self.hold.shape)
        self.observed = torch.zeros_like(weight, dtype=torch.bool)

    def reset(self, ids):
        self.hold[ids] = 0
        self.release_origin[ids] = 0.
        self.observed[ids] = False

    def step(self, clearance, floor_load, deck_load, eligible, inward=None):
        feet_released = (clearance > .01) & (floor_load < 3.) & (deck_load < 3.)
        split_support = feet_released & (floor_load.flip(1) > 8.) & eligible[:, None]
        if self.min_forward:
            self.release_origin.copy_(torch.where(split_support & (self.hold == 0),
                                                   inward[:, None], self.release_origin))
        self.hold.copy_(torch.where(split_support, self.hold + 1, 0))
        qualified = self.hold >= self.required
        if self.min_forward:
            qualified &= inward[:, None] - self.release_origin >= self.min_forward
        reached = qualified.any(1)
        event = reached & ~self.observed
        self.observed |= reached
        return event


class TraversalProgress:
    def __init__(self, body_weight, step_dt, *, down=False, scale=1., strict=False):
        self.weight = body_weight
        self.dt = step_dt
        self.down = down
        self.scale = scale
        self.strict = strict
        self.best = body_weight.new_zeros((len(body_weight), 6))
        self.filtered = body_weight.new_zeros((len(body_weight), 6))  # target feet + four supports
        self.hold = torch.zeros_like(body_weight, dtype=torch.long)
        self.finished = self.hold.bool()
        self.initial = ~self.finished
        self.entered = self.finished.clone()
        self.stand_hip = body_weight.new_full(body_weight.shape, .72)

    def reset(self, ids):
        self.best[ids] = 0
        self.filtered[ids] = 0
        self.hold[ids] = 0
        self.finished[ids] = False
        self.initial[ids] = True
        self.entered[ids] = False

    def step(self, *, target_feet, source_feet, target_aux, source_aux, leg_inside, foot_region,
             inward, near_edge, root_above_target, speed, angular_speed, vz, upright, sole_up,
             nonfoot, unsafe, slip, action_rate, rise, pelvis_ready=None, unsafe_drive=None):
        w = self.weight
        foot = target_feet / w[:, None]
        aux = target_aux / w[:, None]
        support = torch.cat((foot, aux), 1)
        self.filtered.lerp_(support.clamp(0, 1.), min(1., self.dt / .08))
        ff, fa = self.filtered[:, :2], self.filtered[:, 2:]
        bearing = ff.sum(1)
        auxiliary = fa.sum(1)
        grounded = (foot > .08).all(1) & (foot.sum(1) >= .80)
        supported = (bearing + auxiliary).clamp(0, 1.)
        foot_progress = (ff / .40).clamp(0, 1).mean(1)
        pose = ((root_above_target - .45) / (self.stand_hip - .45)).clamp(0, 1)
        aligned = ((upright - .65) / .28).clamp(0, 1)
        quiet = (1 - speed / .40).clamp(0, 1) * (1 - angular_speed / 1.6).clamp(0, 1)
        unloading = (1 - (nonfoot / w) / .24).clamp(0, 1)
        feet_confirmed = (ff > .055).all(1)
        stand = foot_progress * pose * aligned * quiet * unloading * feet_confirmed
        good = ~unsafe
        if self.down:
            source_bearing = (source_feet.sum(1) + source_aux) / w
            self.entered |= (source_bearing > .20) & good
            approach = near_edge * (source_bearing > .20) * good
            controlled = ((source_bearing > .14) | (supported > .18)) & (vz > -.85) & good & self.entered
            lower = ((self.stand_hip + rise - root_above_target) / rise).clamp(0, 1)
            potential = torch.stack((approach, lower * controlled, leg_inside * controlled,
                                     supported, foot_progress, stand), dim=1) * self.entered[:, None]
            names, weights = ("edge", "descend", "legs", "load", "feet", "recover"), DOWN_WEIGHTS
            eligible = self.entered
        else:
            entered = (supported > .10) & (root_above_target > .10) & good
            forward = ((inward + .32) / .55).clamp(0, 1)
            height = ((root_above_target - .15) / .50).clamp(0, 1)
            potential = torch.stack((forward * entered, height * forward * entered,
                                     leg_inside * entered, supported * entered,
                                     foot_progress, stand), dim=1)
            names, weights = ("forward", "lift", "legs", "load", "feet", "stand"), UP_WEIGHTS
            eligible = torch.ones_like(grounded)

        potential *= good[:, None]
        # The first post-reset measurement establishes state instead of paying reset progress.
        gain = (potential - self.best).clamp_min(0) * ~self.initial[:, None]
        self.best.copy_(torch.maximum(self.best, potential))
        self.initial.zero_()
        stable = (grounded & eligible & foot_region & good & (source_feet.sum(1) < .035 * w)
                  & (source_aux < .035 * w) & (nonfoot < .05 * w) & (upright > .93)
                  & (root_above_target >= self.stand_hip - .02) & (speed < .18)
                  & (angular_speed < .45) & (sole_up.amin(1) > math.cos(math.radians(15))))
        if self.strict:
            stable &= ((foot >= .10).all(1) & (ff >= .10).all(1) & (bearing >= .80)
                       & (upright > math.cos(math.radians(15))) & (speed < .15)
                       & (angular_speed < .30) & pelvis_ready & ~unsafe_drive)
        self.hold.copy_(torch.where(stable, self.hold + 1, 0))
        reached = (self.hold >= math.ceil((1. if self.strict else .50) / self.dt - 1e-8)) & ~self.finished
        self.finished |= reached
        stability = torch.where(grounded, -.35 * (speed + angular_speed * .20 + action_rate),
                                -.12 * slip.clamp(max=1))
        result = {k: self.scale * weight * gain[:, i] for i, (k, weight) in enumerate(zip(names, weights))}
        result["finish"] = (1. if self.strict else self.scale) * FINISH_REWARD * reached
        result["stability"] = self.dt * stability
        result["time"] = torch.full_like(speed, -TIME_COST * self.dt)
        result["safety"] = -10. * unsafe
        return result, reached
