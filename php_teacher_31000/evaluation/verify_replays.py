"""Rescore the three archived 50 Hz rollouts and check every ground-start event."""
import hashlib
import json
from pathlib import Path

import numpy as np

from score_traverse import score


def main():
    directory = Path(__file__).resolve().parent
    checkpoint = directory.parent / "model" / "model_31000.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    for seed in (61991, 75403, 88093):
        folder = directory / str(seed)
        report = json.loads((folder / "report_31000.json").read_text())
        assert report["sha256"] == digest and report["iteration"] == 31000
        with np.load(folder / "trace_31000_ground.npz", allow_pickle=False) as trace:
            assert int(trace["seed"]) == seed == report["seed"]
            alive, states = trace["alive"], trace["states"]
            ground = np.flatnonzero(~trace["entry"])
            assert alive[0].all() and not (alive[1:] & ~alive[:-1]).any()
            assert len(ground) == 32 and (trace["initial_frame"][ground] == 0).all()
            assert trace["route"][ground].tolist() == report["routes"]
            assert np.isclose(float(trace["dt"]), 0.02)
            events = [score(states[alive[:, i], i], float(trace["dt"])) for i in ground]
        assert events == report["events_s"]
        rates = {k: sum(row[k] is not None for row in events)
                 for k in ("whole", "first_pass", "second_pass")}
        assert all(n == report[k] for k, n in rates.items())
        print(seed, "whole / high1 / high2", *(f"{n}/32" for n in rates.values()))


if __name__ == "__main__":
    main()
