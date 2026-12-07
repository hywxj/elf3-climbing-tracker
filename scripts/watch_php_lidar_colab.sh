#!/usr/bin/env bash
# Poll a small status file without opening a Colab execution connection.
set -u
session=${1:-elf3-php-lidar}
tmpdir=$(mktemp -d)
trap 'rm -rf -- "$tmpdir"' EXIT
trap 'exit 0' INT TERM
remote=/content/elf3-php-env/terminal-status.txt
while :; do
    if [[ -t 1 ]]; then printf '\033[H\033[2J'; fi
    printf '终端 %s  |  正在读取 Colab 训练状态…\n' "$(date '+%T')"
    if [[ -s "$tmpdir/last" ]]; then cat "$tmpdir/last"; fi
    if timeout -k 2 15 colab download -s "$session" "$remote" "$tmpdir/new" >"$tmpdir/query.log" 2>&1 && [[ -s "$tmpdir/new" ]]; then
        mv "$tmpdir/new" "$tmpdir/last"
        if [[ -t 1 ]]; then printf '\033[H\033[2J'; fi
        printf '终端 %s  |  已收到快照\n' "$(date '+%T')"
        cat "$tmpdir/last"
    else
        printf '\n终端 %s  |  本次查询未成功，10 秒后重试\n' "$(date '+%T')"
        tail -n 2 "$tmpdir/query.log"
    fi
    sleep 10
done
