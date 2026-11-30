# ACP Stage 3 — ELF3 high-platform / stair goal reaching (LiDAR)

This directory is a self-contained snapshot of the ACP (Attention-based Contacts) Stage 3 work for the
ELF3 29-DoF robot. It is kept separate from the Isaac Lab `elf3-climbing-tracker` package: the two use
different simulators and policy interfaces.

## What is included

- `research/acp_20261112/acp_supermimic/supermimic/` — the ACP package snapshot used by this work
  (MIT; see `LICENSE`). The directory depth is kept so the package resolves `PROJECT = acp_stage3/`.
- `configs/acp_elf3_stage3_mid360.json` — Livox Mid-360 simulation parameters.
- `assets/elf3/php_contract.json` — the joint/actuator contract needed to import the robot model.
- `data/acp_v35_parts_ref{, _contacts}/` — the repaired competition reference motion and contact labels
  (0.6 m high platform, right-hand support on ascent and descent).
- `results/` — Stage 3 training curves and the 10-terrain evaluation JSON.
- `scripts/` — MuJoCo playback and goal-terrain rollout/render helpers.

Not in Git (use a Release asset or external storage): policy checkpoints (`last.pt`, 216 MB), full
`logs/`, and rendered videos. The repository `.gitignore` excludes `*.pt`, `logs/`, and `runs/`.

## Environment

- Python 3.11, PyTorch, [mjlab](https://github.com/mujocolab/mjlab), MuJoCo Warp.
- ELF3 assets are expected at `assets/elf3/elf3_acp_step_06m_parts.xml` under `acp_stage3/` (runtime
  bundle; only the contract is committed). `--model` is available in the viewer/rollout helpers.
- `PYTHONPATH` must include `research/acp_20261112/acp_supermimic` (or install that package).

## Task / terrain specifications

Goal terrains (Stage 3, no reference motion):

| type | course | difficulty |
|---|---|---|
| `stairs_up` | 4–6 steps up to a landing | rise 5→20 cm |
| `stairs_down` | landing, 4–6 steps down | rise 5→20 cm |
| `stairs_17_30` | competition stair, 3–4 steps | 70% at 0.17 m rise / 0.27 m tread, ±8 mm; 30% over 0.14–0.18 m / 0.26–0.34 m; landing 0.50–0.70 m |
| `high_platform` | single high platform | 0.50–0.70 m |
| `platform` | legacy paper platform | 0.10–0.40 m |
| `walled_stairs` | stairs between walls | rise 5→20 cm |
| `climb` | climbable obstacle | 0.40–0.85 m |
| `gap` | gap between platforms | 10→60 cm |
| `stepping_stones` | six stones | stone width 45→25 cm, gaps 5→35 cm |
| `balance_beam` | narrow beam | width 50→20 cm |
| `pallets` | narrow slats | slat 20→10 cm, gaps 5→25 cm |

For future competition-focused runs:

```bash
--terrain_types high_platform stairs_up stairs_down stairs_17_30
```

`stairs_17_30` is the high-platform stair; omit it only if a strict three-type bank is required.

## LiDAR model

The simulator uses a Mid-360-like sensor, not the exact competition extrinsics (the mount was not
provided in the source documents):

- mount `torso_link` + `(0.02, 0, 0.40)` m, pitched down 60°;
- 360° azimuth, −7°…+52° elevation, 0.1–40 m, 10 Hz;
- 2 cm range noise, 0.15° angular noise, 0.5% dropout;
- 5 cm world elevation map, local planner/tracker crops; 19 body-sphere self-occlusion;
- the height map replaces the exact scan for tracker/planner inputs. The world model/critic still use
  the privileged exact scan.

If the real `base_link → lidar_link` TF is available, replace `mount_pos`/`mount_pitch_deg` in the JSON.

## Training

```bash
cd acp_stage3
export PYTHONPATH="$PWD/research/acp_20261112/acp_supermimic:$PYTHONPATH"
PYTORCH_ALLOC_CONF=expandable_segments:True \
python -m supermimic.acp.train_stage3 \
  --init <stage2_or_stage3_checkpoint.pt> \
  --terrain_types high_platform stairs_up stairs_down stairs_17_30 \
  --lidar_config configs/acp_elf3_stage3_mid360.json \
  --num_envs 768 --iterations 30000 --goal_frac 0.5 \
  --buffer_steps 1350 --pi_batch 1024 \
  --wm_batches 4 --wm_batch 2048 \
  --planner_capacity 150000 --planner_updates 1 \
  --terrain_instances 16 --start_level 0 \
  --lr 8e-5 --seed 0 \
  --log_dir logs/acp_elf3_stage3_ref
```

`--init` accepts either a Stage 2 checkpoint or a Stage 3 checkpoint (the Stage 3 branch keeps both
critics). `--resume` reuses the checkpoint's terrain bank; use `--init` when changing `--terrain_types`.

## Evaluation and replay

```bash
python -m supermimic.acp.evaluate_goal \
  --ckpt <checkpoint.pt> --episodes 4 \
  --out acp_stage3/results/eval_goal.json
```

```bash
python acp_stage3/scripts/view_elf3_parts.py \
  --model assets/elf3/elf3_acp_step_06m_parts.xml \
  --record <eval_record.npz> --speed 0.5 --loop --show-collision
```

`scripts/rollout_goal.py` runs one deterministic goal episode and saves qpos/boxes for
`scripts/render_goal.py`.

## Results (10-terrain Stage 3 run, 30k iterations)

- 400 episodes: success **88.5%**, fall **7.8%**.
- `stairs_17_30`: **100%** at all 10 levels, 0 falls; `high_platform` 0.6/0.7 m zero-shot success.
- Reference group retained: `sim_r 0.893`, `term 0.02`.
- Weak spots: `stairs_down` 55%, `gap` 80%, `stepping_stones` 82%.

Known limitations: goal terrains have no hand-support reward, so the policy climbs with feet/legs only;
the reference group still contains the right-hand support. `stairs_down` and negative obstacles are the
current weak spots. See `results/stage3_10terrain_eval_goal.json`.

## License

ACP package: MIT (see `LICENSE`). The ELF3 reference data are team assets; check the competition
data-use agreement before redistributing.
