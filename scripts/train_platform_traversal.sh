#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
runtime="${ELF3_RUNTIME_ROOT:-$HOME/humanoid_datasheet/datasets/elf3_climbing/runtime_v1}"
python_exe="${ELF3_SIM_PYTHON:-$HOME/miniconda3/envs/isaac_sim_env/bin/python}"
weights="$runtime/runs/contact_070_20261123_183429/checkpoint_09500.pt"
reference="$runtime/runs/platform_contacts_20261120_070/isaac_v4_070_surface_reference/reference.npz"
output="$repo/../output/traversal_9500/train_$(date +%Y%m%d_%H%M%S)"
transition="${ELF3_TRANSITION_PACK:-$repo/../output/traversal_9500/mujoco_low_pose_candidates.npz}"
local_resets=()
if [[ -f "$transition" ]]; then
  local_resets=(--transition-pack "$transition" --low-reset-fraction 0.20)
fi
cd "$repo"
export PYTHONPATH="$repo/src:$repo/third_party/rsl_rl:${PYTHONPATH:-}"

exec "$python_exe" -u -m elf3_climbing.contact_runner \
  --headless --device cuda:0 --task up --curriculum rise \
  --weights "$weights" --reference "$reference" \
  --start-pack "$repo/../output/contact_examples/knee2300_varied_success_v1.npz" \
  --platform-rise 0.60 --platform-width 1.20 --contact-observation measured \
  --sim-lidar --geometry-rehearsal-fraction 0.75 --knee-reset-fraction 0.80 \
  --num-envs 2048 --eval-envs 32 --episode-seconds 12 --iterations 250 --rollout-steps 32 \
  --eval-interval 250 --learning-rate 0.000008 --noise 0.025 \
  --knee-hold-seconds 0.50 --demo-updates 8 --record --output "$output" "${local_resets[@]}" "$@"
