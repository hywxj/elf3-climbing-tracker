#!/usr/bin/env python3
"""Export a trained ELF3 FastElevationStudent checkpoint (.pt) to standalone ONNX.

Inputs:
  - actor_obs: float32 [batch, 540]
      5-frame per-term history (oldest-first: [t-4..t]) concatenated in alphabetical term order:
        1. actions                        (5 x 29 = 145)
        2. base_ang_vel                   (5 x  3 =  15)  pelvis angular vel in pelvis frame
        3. dof_pos                        (5 x 29 = 145)  q - default_dof_pos
        4. dof_vel                        (5 x 29 = 145)  dq
        5. robot_anchor_projected_gravity (5 x  3 =  15)  [0,0,-1] rotated into torso_link frame
        6. velocity_command               (5 x 15 =  75)  constant [0, 1, 0, ..., 0]
  - elev_map: float32 [batch, 2, 26, 16]
      Torso yaw-aligned persistent rolling elevation map (x in [-0.6,+2.0)m, y in [-0.8,+0.8)m, res 0.10m):
        ch0 = clip(z_terr - z_torso, -2.0, +2.0)  (0 if unobserved)
        ch1 = validity mask in {0.0, 1.0}

Output:
  - actions: float32 [batch, 29]
      Joint position deltas around default_dof_pos (action_scale = 1.0 -> q_target = default_dof_pos + actions).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


class StandaloneElevationStudent(nn.Module):
    def __init__(self, actor_obs_dim: int = 540, latent_dim: int = 32, action_dim: int = 29):
        super().__init__()
        self.depth_backbone = nn.Module()
        self.depth_backbone.encoder = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, stride=1, padding=1),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(32 * 7 * 4, latent_dim),
            nn.ELU(),
        )
        self.student = nn.Sequential(
            nn.Linear(actor_obs_dim + latent_dim, 2048),
            nn.ELU(),
            nn.Linear(2048, 1024),
            nn.ELU(),
            nn.Linear(1024, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, actor_obs: torch.Tensor, elev_map: torch.Tensor) -> torch.Tensor:
        latent = self.depth_backbone.encoder(elev_map)
        return self.student(torch.cat([actor_obs, latent], dim=-1))


def export_onnx(ckpt_path: Path, out_path: Path, opset: int = 17) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model_state_dict"]
    latent_dim = int(sd["depth_backbone.encoder.7.weight"].shape[0])
    in_dim = int(sd["student.0.weight"].shape[1])
    actor_obs_dim = in_dim - latent_dim
    action_dim = int(sd["student.10.weight"].shape[0])

    model = StandaloneElevationStudent(actor_obs_dim, latent_dim, action_dim)
    filtered = {
        k: v for k, v in sd.items() if k.startswith(("student.", "depth_backbone."))
    }
    missing, unexpected = model.load_state_dict(filtered, strict=True)
    assert not missing and not unexpected, f"State mismatch: {missing} {unexpected}"
    model.eval()

    dummy_obs = torch.randn(1, actor_obs_dim, dtype=torch.float32)
    dummy_map = torch.randn(1, 2, 26, 16, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_obs, dummy_map),
        str(out_path),
        input_names=["actor_obs", "elev_map"],
        output_names=["actions"],
        dynamic_axes={
            "actor_obs": {0: "batch"},
            "elev_map": {0: "batch"},
            "actions": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )

    # Attach deployment metadata (dof_names, default_dof_pos, kp, kd, obs layout)
    onnx_model = onnx.load(str(out_path))
    rob = ckpt.get("experiment_config", {}).get("robot", {})
    meta = {
        "source_checkpoint": ckpt_path.name,
        "iteration": int(ckpt.get("iter", -1)),
        "actor_obs_dim": actor_obs_dim,
        "elev_map_shape": [2, 26, 16],
        "history_length": 5,
        "obs_terms_alphabetical": [
            "actions",
            "base_ang_vel",
            "dof_pos",
            "dof_vel",
            "robot_anchor_projected_gravity",
            "velocity_command",
        ],
        "dof_names": rob.get("dof_names", []),
        "default_joint_angles": rob.get("init_state", {}).get("default_joint_angles", {}),
        "stiffness": rob.get("control", {}).get("stiffness", {}),
        "damping": rob.get("control", {}).get("damping", {}),
        "action_scale": float(rob.get("control", {}).get("action_scale", 1.0)),
    }
    for k, v in meta.items():
        entry = onnx_model.metadata_props.add()
        entry.key = k
        entry.value = json.dumps(v) if not isinstance(v, str) else v
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(out_path))

    # Verify numerical parity against PyTorch
    with torch.no_grad():
        pt_out = model(dummy_obs, dummy_map).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        ["actions"],
        {"actor_obs": dummy_obs.numpy(), "elev_map": dummy_map.numpy()},
    )[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(
        f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"actor_obs={actor_obs_dim}, elev_map=(2,26,16), actions={action_dim} | "
        f"PyTorch vs ONNX max_abs_diff={max_diff:.2e}",
        flush=True,
    )
    assert max_diff < 1e-4, f"ONNX parity check failed: {max_diff}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    export_onnx(args.checkpoint, args.output, args.opset)


if __name__ == "__main__":
    main()
