"""Pack the project files and user-provided inputs for one Colab training run."""

import argparse
import os
from pathlib import Path
import tarfile


REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "pattern", "height_report", "checkpoint", "output"):
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--lidar-meshes", type=Path, help="Dedicated self-occlusion meshes")
    args = parser.parse_args()
    assert (args.assets / "usd/elf3.usd").is_file(), args.assets
    assert args.pattern.is_file() and args.height_report.is_file() and args.checkpoint.is_file()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".partial")

    def omit_cache(member):
        if "__pycache__" in Path(member.name).parts or member.name.endswith(".pyc"):
            return None
        return member

    with tarfile.open(temp, "w:gz") as archive:
        for path in (
            "src", "configs/php_mid360_colab.json", "php_teacher_31000/model",
            "php_teacher_31000/elf3_course", "php_teacher_31000/evaluation/score_traverse.py",
            "scripts/train_php_lidar_colab.sh", "scripts/train_php_fast_colab.sh",
            "scripts/status_php_lidar_colab.py", "scripts/eval_php_lidar_colab.py",
        ):
            archive.add(REPO / path, arcname=path, filter=omit_cache)
        archive.add(args.assets, arcname="assets/elf3_lite", filter=omit_cache)
        if args.lidar_meshes:
            archive.add(args.lidar_meshes, arcname="lidar_body_meshes", filter=omit_cache)
        archive.add(args.pattern, arcname="mid360.npz")
        archive.add(args.height_report, arcname="range-height.json")
        archive.add(args.checkpoint, arcname="resume-student.pt")
    os.replace(temp, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
