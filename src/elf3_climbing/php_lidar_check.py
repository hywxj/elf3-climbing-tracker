"""Single-packet height check for evaluation only. Never used by the student."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .php_range_image import RANGE_SHAPE, ELEVATION_DEG, AZIMUTH_DEG


def bin_directions():
    _, rows, cols = RANGE_SHAPE
    def centers(limits, count):
        edges = np.linspace(*limits, count + 1)
        return np.deg2rad((edges[:-1] + edges[1:]) / 2)
    az, el = np.meshgrid(centers(AZIMUTH_DEG, cols), centers(ELEVATION_DEG, rows))
    # ELF3 neutral head mount is rolled 180 degrees around the torso x axis.
    return np.stack((np.cos(el)*np.cos(az), -np.cos(el)*np.sin(az), -np.sin(el)), axis=-1)


def compare_packet(image, torso_xyz, torso_wxyz, teacher_hits):
    """Match each teacher query to the nearest measured pixel in horizontal distance."""
    measured = image > 0
    errs = np.full(len(teacher_hits), np.nan)
    if not measured.any():
        return errs
    rotation = Rotation.from_quat(np.roll(torso_wxyz, -1))
    origin = torso_xyz + rotation.apply([0, 0, .2185])
    cloud = origin + rotation.apply(bin_directions()[measured] * image[measured, None])
    finite = np.isfinite(teacher_hits).all(axis=1)
    if finite.any():
        distances, ids = cKDTree(cloud[:, :2]).query(teacher_hits[finite, :2])
        use = distances <= .05
        errs[np.flatnonzero(finite)[use]] = np.abs(cloud[ids[use], 2] - teacher_hits[finite][use, 2])
    return errs
