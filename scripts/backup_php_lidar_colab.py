#!/usr/bin/env python3
"""Mirror completed Colab checkpoints to local disk while training runs."""

import argparse
import datetime
import fcntl
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
from zipfile import BadZipFile, ZipFile


REMOTE_ROOT = PurePosixPath("/content/elf3-php-env")
CHECKPOINT_NAME = re.compile(r"model_\d{5}\.pt")
CONFIG = Path(__file__).resolve().parents[1] / "configs/php_mid360_colab.json"


def download(session, remote, target):
    subprocess.run(
        ["colab", "download", "-s", session, str(remote), str(target)],
        timeout=45, check=True, capture_output=True, text=True,
    )


def backup(session, directory, keep):
    index = directory / ".latest-remote"
    download(session, REMOTE_ROOT / "latest-completed-checkpoint.txt", index)
    remote = PurePosixPath(index.read_text().strip())
    if (not remote.is_relative_to(REMOTE_ROOT / "logs" / "WBT-Holosoma")
            or ".." in remote.parts or not CHECKPOINT_NAME.fullmatch(remote.name)):
        raise ValueError(f"Invalid checkpoint path: {remote}")
    run = directory / remote.parent.name
    run.mkdir(exist_ok=True)
    target = run / remote.name
    if target.exists():
        return
    partial = target.with_suffix(".partial")
    try:
        download(session, remote, partial)
        with ZipFile(partial) as checkpoint:
            if checkpoint.testzip() is not None or not any(
                name.endswith("/data.pkl") for name in checkpoint.namelist()
            ):
                raise BadZipFile(f"Incomplete PyTorch checkpoint: {remote.name}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    for older in sorted(run.glob("model_*.pt"))[:-keep]:
        older.unlink()
    print(f"{datetime.datetime.now().astimezone():%F %T %Z} saved {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text())["backup"]
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                backup(args.session, args.directory, settings["keep_checkpoints"])
            except (OSError, ValueError, BadZipFile, subprocess.SubprocessError) as exc:
                print(f"{datetime.datetime.now().astimezone():%F %T %Z} {exc}", flush=True)
                if args.once:
                    raise
            if args.once:
                return
            time.sleep(settings["poll_seconds"])


if __name__ == "__main__":
    main()
