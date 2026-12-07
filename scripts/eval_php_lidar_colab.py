"""Evaluate each configured checkpoint on the same fixed starting states."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile, ZipFile


ROOT = Path(os.environ.get("ELF3_RUNTIME_ROOT", "/content/elf3-php-env")).resolve()


def evaluate(checkpoint, settings):
    iteration = int(checkpoint.stem.removeprefix("model_"))
    out = ROOT / "eval-high2-focus" / str(iteration)
    result = out / "results.json"
    if result.exists():
        return
    with ZipFile(checkpoint) as archive:
        if archive.testzip() is not None:
            raise BadZipFile(str(checkpoint))
    out.mkdir(parents=True, exist_ok=True)
    config = settings["evaluation"]
    driver = ROOT / "user-vulkan"
    icd = str(driver / "private-icd.json")
    env = dict(
        os.environ, ELF3_RUNTIME_ROOT=str(ROOT), OMNI_KIT_ACCEPT_EULA="YES",
        LOGURU_LEVEL="INFO", PYTHONUNBUFFERED="1",
        PYTHONPATH=f"{ROOT}/src:{ROOT}/php:{ROOT}/php_teacher_31000/evaluation",
        VK_DRIVER_FILES=icd, VK_ICD_FILENAMES=icd,
        LD_LIBRARY_PATH=f"{driver}/libs:" + os.getenv("LD_LIBRARY_PATH", ""),
        ELF3_EVAL_RESULT=str(result),
    )
    args = [
        "flock", "-n", str(out / "eval.lock"), str(ROOT / "venv/bin/python"), "-u",
        "-m", "wbt_training.train_agent", "exp:g1-wbt-terrain-warp-distill-finetune",
        "simulator:isaacsim", "logger:disabled", "--logger.video.enabled", "False",
        "--logger.base-dir", str(out / "logs"), "--training.headless", "True",
        "--training.num-envs", str(config["environments"]),
        "--training.seed", str(config["seed"]), "--training.registry-name",
        (ROOT / settings["training"]["motion_registry"]).as_uri(),
        "--training.preprocess-hook", "elf3_climbing.php_student_starts:configure",
        "--training.preprocess-hook-kwargs", "{}", "--training.checkpoint", str(checkpoint),
        "--algo.config.num-steps-per-env", str(settings["training"]["horizon"]),
        "--algo.config.distillation-warmup-steps", str(settings["training"]["teacher_warmup_steps"]),
    ]
    with (out / "eval.log").open("a") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL, timeout=1200, check=True)
    data = json.loads(result.read_text())
    if data["iteration"] != iteration or len(data["episodes"]) != config["environments"]:
        raise ValueError(f"Evaluation metadata mismatch: {result}")
    print(f"Evaluation saved for iteration {iteration}: {result}", flush=True)


def main():
    settings = json.loads((ROOT / "configs/php_mid360_colab.json").read_text())
    if len(sys.argv) == 2:
        evaluate(Path(sys.argv[1]).resolve(), settings)
        return
    interval = settings["evaluation"]["interval"]
    pointer = ROOT / "latest-completed-checkpoint.txt"
    resumed = int((ROOT / "resume-iteration.txt").read_text())
    next_iteration = (resumed // interval + 1) * interval
    while True:
        try:
            if pointer.is_file():
                latest = Path(pointer.read_text().strip())
                if int(latest.stem.removeprefix("model_")) >= next_iteration:
                    evaluate(latest.with_name(f"model_{next_iteration:05}.pt"), settings)
                    next_iteration += interval
                    continue
        except (OSError, ValueError, BadZipFile, subprocess.SubprocessError) as exc:
            print(f"Evaluation {next_iteration} pending: {exc}", flush=True)
        time.sleep(20)


if __name__ == "__main__":
    main()
