"""Offline dynamic traversal metrics for saved first-episode PHP teacher traces."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
hulls = np.load(HERE / "sole_corners.npy", allow_pickle=False)

SURFACES = {
    "ground_start": (-2.4, -0.14, 0.0),
    "entry": (0.03, 1.47, 0.4),
    "high1": (1.52, 2.98, 1.0),
    "trough": (3.0, 3.6, 0.5),
    "high2": (3.62, 5.08, 1.0),
    "exit": (5.12, 6.58, 0.4),
    "landing": (6.63, 8.95, 0.0),
}

def runs(mask):
    change = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1)


def hit(mask, after, seconds, dt):
    """Return the last frame of the first uninterrupted qualifying interval."""
    if after is None:
        return None
    n = int(round(seconds / dt))
    starts, ends = runs(mask[after:])
    valid = starts[ends - starts >= n]
    return after + int(valid[0]) + n - 1 if len(valid) else None


def sole_loads(s):
    feet = s[:, 42:48].reshape(-1, 2, 3)
    rot = Rotation.from_quat(s[:, 48:56].reshape(-1, 4), scalar_first=True)
    mat = rot.as_matrix().reshape(-1, 2, 3, 3)
    corners = feet[:, :, None] + np.einsum("tfij,fkj->tfki", mat, hulls)
    low, high = corners.min(2), corners.max(2)
    lateral = (low[:, :, 1] >= -0.6) & (high[:, :, 1] <= 0.6)
    up = mat[:, :, 2, 2] > np.cos(np.deg2rad(15))
    forces = np.maximum(s[:, 56:58], 0)
    loads = {}
    for name, (left, right, z) in SURFACES.items():
        top = ((low[:, :, 0] >= left) & (high[:, :, 0] <= right)
               & (np.abs(low[:, :, 2] - z) < 0.04) & lateral)
        loads[name] = np.where(top, forces, 0)
    return loads, up, (low[:, :, 0] + high[:, :, 0]) / 2


def score(s, dt):
    load, flat, foot_x = sole_loads(s)
    x, y, z = s[:, :3].T
    up = 1 - 2 * np.square(s[:, 4:6]).sum(1)
    # A side bypass or a falling body during unsupported descent cannot count.
    in_bounds = (np.abs(y) <= 0.65) & ~((x > 0.35) & (x < 6.25) & (np.abs(y) > 0.60))
    unsafe = ~in_bounds | (z < 0.22) | ~np.isfinite(s).all(1)
    suspended = np.maximum(s[:, 56:58], 0).sum(1) + s[:, 58] <= 0.08
    for start, stop in zip(*runs(suspended)):
        elapsed = np.arange(1, stop - start + 1) * dt
        drop = z[max(start - 1, 0)] - z[start:stop]
        unsafe[start:stop] |= ((elapsed >= 0.16) & (drop > 0.22) & (s[start:stop, 38] < -1.9)
                               | (elapsed > 0.36) & (up[start:stop] < 0.65))
    valid = ~np.maximum.accumulate(unsafe)

    def supported(name):
        height = SURFACES[name][2]
        return (valid & (up > 0.75) & (z - height > 0.65)
                & (flat & (load[name] > 0.12)).any(1))

    def deck(name, approach):
        # An upright, load-bearing interval plus supported forward travel on the same deck.
        left, right, _ = SURFACES[name]
        on = supported(name) & (x >= left) & (x <= right)
        bearing = hit(on & (load[name].sum(1) >= 0.50), approach, 0.20, dt)
        if bearing is None:
            return None, None
        travel = hit(on & (x >= x[bearing] + 0.20) & (x >= (left + right) / 2),
                     bearing, 0.06, dt)
        return bearing, travel

    start = hit(supported("ground_start"), 0, 0.12, dt)
    entry_contact = hit(supported("entry"), start, 0.12, dt)
    # A robot can already be leaning into the climb when the pelvis nears the lip.
    # Require entry support and the subsequent approach, not a stance at the lip.
    entry = hit(valid & (x >= 1.20) & (x <= 1.55), entry_contact, dt, dt)
    first_bearing, first_travel = deck("high1", entry)
    trough = valid & (x >= 3.05) & (x <= 3.55) & (z <= 1.68) & (load["trough"].sum(1) >= 0.15)
    first_pass = hit(trough, first_travel, 0.10, dt)

    def second_approach(after):
        trough_contact = hit(trough, after, 0.10, dt)
        return hit(valid & (x >= 3.30) & (x <= 3.65), trough_contact, 0.02, dt)

    def second_sequence(approach):
        bearing, travel = deck("high2", approach)
        exit_contact = hit(supported("exit") & (x >= 5.10), travel, 0.12, dt)
        return bearing, travel, exit_contact

    approach2 = second_approach(start)
    second_bearing, second_travel, second_pass = second_sequence(approach2)
    _, _, ordered_exit = second_sequence(second_approach(first_pass))
    land = hit(supported("landing") & (x >= 6.63), ordered_exit, 0.12, dt)
    finish = gait_finish = None
    if land is not None:
        # The task metric accepts any gait. Also count the project's stricter
        # alternating single-foot support for diagnostics on these same traces.
        walk = valid & (up > 0.90) & (z > 0.85) & (s[:, 58] < 0.05)
        floor = load["landing"]
        forward = walk & (x >= x[land] + 0.50) & (floor.sum(1) > 0.35)
        advanced = [hit(walk & (floor[:, f] > 0.22) & (foot_x[:, f] > foot_x[land, f] + 0.09),
                        land, dt, dt) for f in (0, 1)]
        if all(t is not None for t in advanced):
            finish = hit(forward, max(advanced), 0.06, dt)
        steps = [hit(walk & (floor[:, f] > 0.22) & (floor[:, 1-f] < 0.06)
                     & (foot_x[:, f] > foot_x[land, f] + 0.09), land, 0.06, dt) for f in (0, 1)]
        if all(t is not None for t in steps):
            gait_finish = hit(forward, max(steps), dt, dt)
    events = dict(start=start, first_approach=entry, first_bearing=first_bearing,
                  first_travel=first_travel, first_pass=first_pass, second_approach=approach2,
                  second_bearing=second_bearing, second_travel=second_travel, second_pass=second_pass,
                  ordered_exit=ordered_exit, ground_landing=land, whole=finish, alternating_walkout=gait_finish)
    return {k: None if v is None else round(v * dt, 2) for k, v in events.items()}
