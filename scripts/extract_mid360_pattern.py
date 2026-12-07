"""Extract measured scan directions and packet timing from a single MID-360 LVX2."""
import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np


def extract(source, output):
    data = source.read_bytes()
    if data[:10] != b"livox_tech" or data[16] != 2 or data[28] != 1 or data[66] != 9:
        raise ValueError("Expected a single-device Livox MID-360 LVX2 recording")
    if np.any(struct.unpack_from("<6f", data, 68)):
        raise ValueError("Sensor-frame coordinates required; undo recorded extrinsics first")
    times, points = [], []
    pos = 92
    while pos + 24 <= len(data):
        start, end, _ = struct.unpack_from("<3Q", data, pos)
        if start != pos or end <= pos+24:
            raise ValueError("Invalid LVX2 frame chain")
        if end > len(data):
            break
        pos += 24
        while pos < end:
            _, _, _, _, stamp, _, kind, size, _ = struct.unpack_from("<BIBBQHBIB4x", data, pos)
            if kind not in (1, 2):
                raise ValueError(f"Unsupported LVX2 point type {kind}")
            dtype = np.dtype([("xyz", "<i4" if kind == 1 else "<i2", (3,)), ("attributes", "u1", (2,))])
            records = np.frombuffer(data[pos+27:pos+27+size], dtype)
            times.append(stamp)
            points.append(records["xyz"].astype(np.float64))
            pos += 27 + size
    times = np.asarray(times, dtype=np.int64)
    intervals = np.diff(times)
    if not np.all(intervals > 0):
        raise ValueError("Nonmonotonic packet clock")
    period = np.median(intervals)
    stamp = np.concatenate([t+np.arange(len(pts))*period/len(pts) for t,pts in zip(times,points)])
    xyz = np.concatenate(points)
    norm = np.linalg.norm(xyz, axis=1)
    keep = norm > 0
    secs = (stamp[keep]-times[0])*1e-9
    directions = xyz[keep] / norm[keep,None]
    nframes = int((stamp[-1]-times[0]) // 50_000_000)
    edge = np.searchsorted(secs,np.arange(nframes+1)*.05)
    maximum = int(np.diff(edge).max())
    # Padded slots have zero-length directions and are ignored by the raycaster.
    ray = np.zeros((nframes,maximum,4),dtype="f4")
    for i,(a,b) in enumerate(zip(edge,edge[1:])):
        ray[i,:b-a,:3] = directions[a:b]
        ray[i,:b-a,3] = secs[a:b]-i*.05
    np.savez_compressed(output,rays=ray,sha256=hashlib.sha256(data).hexdigest(),
                        frame_period_s=.05,model="MID-360",valid_counts=np.diff(edge))
    print(nframes, maximum, int(edge[-1]), "measured directions", "source fraction", round(keep.mean(),4))

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    extract(args.source,args.output)
