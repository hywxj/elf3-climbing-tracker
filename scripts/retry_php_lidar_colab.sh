#!/usr/bin/env bash
set -euo pipefail

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bundle=${1:?prepared training bundle}
backups=${2:?local checkpoint backup directory}
test -s "$bundle"
mkdir -p "$backups"
exec 9>"$backups/.allocation.lock"
flock -n 9

mapfile -t options < <(python3 -c '
import json,sys
with open(sys.argv[1]) as f:
    config = json.load(f)["colab"]
print(config["session"], config["retry_seconds"], *config["accelerators"], sep="\n")
' "$scripts/../configs/php_mid360_colab.json")
[[ ${#options[@]} -ge 3 ]]
session=${options[0]}
delay=${options[1]}
accelerators=("${options[@]:2}")
attempt=0

while :; do
    if listing=$(timeout -k 2 30 colab sessions 2>/dev/null); then
        if ! grep -Fq "[$session]" <<< "$listing"; then
            accelerator=${accelerators[attempt % ${#accelerators[@]}]}
            attempt=$((attempt + 1))
            printf '%s requesting %s (attempt %s)\n' "$(date -Is)" "$accelerator" "$attempt"
            if ! timeout -k 3 90 env COLAB_CLI_ASSIGN_RETRIES=0 \
                colab new -s "$session" --gpu "$accelerator"; then
                sleep "$delay"
                continue
            fi
        fi
        if bash "$scripts/start_php_lidar_colab.sh" "$session" "$bundle" "$backups" 9>&-; then
            exit 0
        fi
    fi
    sleep "$delay"
done
