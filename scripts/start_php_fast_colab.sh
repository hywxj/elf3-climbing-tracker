#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
session=${1:?Colab session name (e.g. elf3-php-fast)}
bundle=${2:?prepared training bundle tar.gz}
backups=${3:?local checkpoint backup directory}

colab upload -s "$session" "$bundle" /content/elf3-fast-training.tar.gz
mkdir -p "$backups"
nohup python3 -u "$scripts/backup_php_lidar_colab.py" "$session" "$backups" \
    >> "$backups/backup.log" 2>&1 </dev/null &
echo "Local checkpoint backup daemon started (pid=$!, log=$backups/backup.log)"
colab exec -s "$session" -f "$scripts/bootstrap_php_fast_colab.py"
