#!/usr/bin/env bash
# Run from the populated Colab ELF3 runtime, with its pinned PHP checkout and venv.
set -euo pipefail
cd "${ELF3_RUNTIME_ROOT:-/content/elf3-php-env}"
export ELF3_RUNTIME_ROOT="$PWD"
export PYTHONPATH="$PWD/src:$PWD/php${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LOGURU_LEVEL=INFO
if [[ -f "$PWD/user-vulkan/private-icd.json" ]]; then
    export VK_DRIVER_FILES="$PWD/user-vulkan/private-icd.json" VK_ICD_FILENAMES="$PWD/user-vulkan/private-icd.json"
    export LD_LIBRARY_PATH="$PWD/user-vulkan/libs:${LD_LIBRARY_PATH:-}"
fi
mapfile -t settings < <(venv/bin/python -c '
import json
with open("configs/php_mid360_colab.json") as f:
    config = json.load(f)["training"]
for key in ("environments", "horizon", "minibatches", "iterations", "checkpoint_interval",
            "teacher_warmup_steps", "teacher_checkpoint", "motion_registry", "hook"):
    print(config[key])
')
[[ ${#settings[@]} == 9 ]]
mode=${1:-validate}
hook=${settings[8]}
if [[ "$mode" == validate ]]; then
    hook=elf3_climbing.php_lidar_training:configure
fi
args=(-m wbt_training.train_agent exp:g1-wbt-terrain-warp-distill-finetune simulator:isaacsim
      logger:disabled --logger.video.enabled False --training.headless True
      --training.registry-name "file://$PWD/${settings[7]}"
      --training.preprocess-hook "${ELF3_TRAIN_HOOK:-$hook}"
      --training.preprocess-hook-kwargs '{}'
      --training.teacher-checkpoint "$PWD/${settings[6]}"
      --algo.config.distillation-warmup-steps "${settings[5]}")
if [[ "$mode" == validate ]]; then
    export ELF3_VALIDATE_LIDAR="$PWD/range-height.json"
    exec venv/bin/python -u "${args[@]}" --training.num-envs 64
fi
test -s "$PWD/range-height.json"
if [[ -n "${3:-}" ]]; then
    test -s "$3"
    args+=(--training.checkpoint "$3")
fi
if [[ "$mode" == train ]]; then
    mode=${settings[0]}
fi
horizon=${2:-${settings[1]}}
if [[ "$mode" == "${settings[0]}" && "$horizon" == "${settings[1]}" ]]; then
    args+=(--algo.config.num-mini-batches "${settings[2]}")
fi
exec venv/bin/python -u "${args[@]}" --training.num-envs "$mode" \
    --algo.config.num-steps-per-env "$horizon" --algo.config.num-learning-iterations "${settings[3]}" \
    --algo.config.save-interval "${settings[4]}"
