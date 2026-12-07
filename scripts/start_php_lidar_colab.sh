#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
session=${1:?Colab session name}
bundle=${2:?prepared training bundle}
backups=${3:?local checkpoint backup directory}

colab upload -s "$session" "$bundle" /content/elf3-recover-training.tar.gz
mkdir -p "$backups"
nohup python3 -u "$scripts/backup_php_lidar_colab.py" "$session" "$backups" \
    >> "$backups/backup.log" 2>&1 </dev/null &
colab exec -s "$session" -f "$scripts/bootstrap_php_lidar_colab.py"
