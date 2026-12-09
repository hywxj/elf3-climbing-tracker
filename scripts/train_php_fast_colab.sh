#!/usr/bin/env bash
# Run Stage 1/2 fast elevation-map distillation on a Colab GPU runtime.
set -euo pipefail
cd "${ELF3_RUNTIME_ROOT:-/content/elf3-php-env}"
export ELF3_RUNTIME_ROOT="$PWD"
export PYTHONPATH="$PWD/src:$PWD/php:$PWD/php/thirdparty/holosoma/src/holosoma${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LOGURU_LEVEL=INFO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -f "$PWD/user-vulkan/private-icd.json" ]]; then
    export VK_DRIVER_FILES="$PWD/user-vulkan/private-icd.json"
    export VK_ICD_FILENAMES="$PWD/user-vulkan/private-icd.json"
    export LD_LIBRARY_PATH="$PWD/user-vulkan/libs:${LD_LIBRARY_PATH:-}"
fi

export ELF3_MAP_MODE="${ELF3_MAP_MODE:-analytic}"
export ELF3_SINGLE_ROUTE="${ELF3_SINGLE_ROUTE:-1}"
export ELF3_PROGRESS_LOCK="${ELF3_PROGRESS_LOCK:-1}"
export ELF3_ACTOR_HISTORY="${ELF3_ACTOR_HISTORY:-5}"

envs=${1:-4096}
last=${2:-15000}
ckpt=${3:-}

args=(-m wbt_training.train_agent exp:g1-wbt-terrain-warp-distill-finetune simulator:isaacsim
      logger:disabled --logger.video.enabled False --training.headless True
      --training.num-envs "$envs"
      --training.registry-name "file://$PWD/php_teacher_31000/elf3_course"
      --training.preprocess-hook elf3_climbing.php_fast_student:configure
      --training.preprocess-hook-kwargs '{}'
      --training.teacher-checkpoint "$PWD/php_teacher_31000/model/model_31000.pt"
      --logger.base-dir "$PWD/logs"
      --algo.config.num-steps-per-env 32
      --algo.config.num-mini-batches 64
      --algo.config.save-interval 100
      --algo.config.num-learning-iterations "$((last + 1))"
      --algo.config.distillation-warmup-steps 100
      --algo.config.ppo-start-epoch 600
      --algo.config.dagger-end-epoch 25000
      --algo.config.dagger-loss-coef 15
      --algo.config.init-noise-std 0.20)

if [[ -n "$ckpt" && -s "$ckpt" ]]; then
    args+=(--training.checkpoint "$ckpt" --algo.config.distillation-warmup-steps 0)
fi

exec venv/bin/python -u "${args[@]}"
