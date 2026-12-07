"""Fixed-angle projection of one 20 Hz packet in the LiDAR sensor frame."""
import numpy as np

RANGE_SHAPE = (3, 32, 128)
AZIMUTH_DEG = (-180., 180.)
ELEVATION_DEG = (-7., 52.)


def project_returns(xyz):
    """Return metres per angular bin, retaining the nearest return. Empty bins are zero."""
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Expected an N by 3 array of sensor-frame returns in metres")
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    radii = np.linalg.norm(xyz, axis=1)
    pitch = np.rad2deg(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    low, high = ELEVATION_DEG
    use = (radii >= .1) & (radii <= 70.) & (pitch >= low) & (pitch <= high)
    _, rows, cols = RANGE_SHAPE
    az = (np.arctan2(xyz[use, 1], xyz[use, 0]) + np.pi) % (2 * np.pi)
    x = (az * (cols / (2*np.pi))).astype(int).clip(0, cols-1)
    y = ((pitch[use]-low) * (rows/(high-low))).astype(int).clip(0, rows-1)
    image = np.full((rows, cols), np.inf, dtype=np.float32)
    np.minimum.at(image, (y, x), radii[use])
    image[~np.isfinite(image)] = 0.
    return image
