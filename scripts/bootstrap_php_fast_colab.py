"""Run with colab exec to build the pinned PHP runtime and start fast elevation-map Stage 1 training."""

from pathlib import Path
import fcntl
import subprocess

root = Path('/content/elf3-php-env')
root.mkdir(exist_ok=True)
with (root / 'fast-launch.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    marker = root / 'fast.pid'
    if marker.exists() and Path(f'/proc/{int(marker.read_text())}').exists():
        print('Fast elevation worker already started:', marker.read_text(), flush=True)
        raise SystemExit(0)

    (root / 'vk_probe.py').write_text("""
import ctypes as c
from ctypes import c_uint32 as U, c_void_p as P
class Info(c.Structure):
 _fields_=[('sType',U),('pNext',P),('flags',U),('pApp',P),('nLayers',U),('pLayers',P),('nExt',U),('pExt',P)]
v=c.CDLL('libvulkan.so.1')
instance=P()
rc=v.vkCreateInstance(c.byref(Info(sType=1)),None,c.byref(instance))
assert rc==0
n=U()
rc=v.vkEnumeratePhysicalDevices(instance,c.byref(n),None)
assert rc==0 and n.value
print('VK_OK devices=', n.value, flush=True)
""")

    driver_code = r"""
set -euo pipefail
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
mkdir -p user-vulkan
cd user-vulkan
if [[ ! -f private-icd.json ]]; then
    curl -fLsS --retry 3 "https://download.nvidia.com/XFree86/Linux-x86_64/$driver/NVIDIA-Linux-x86_64-$driver.run" -o nvidia.run
    sh nvidia.run --extract-only --target vendor > extract.log 2>&1
    python3 - "$(find "$PWD/vendor" -name 'nvidia_icd.json' -print -quit)" <<'INNER'
from pathlib import Path
import json,sys
root=Path('vendor').resolve()
cfg=json.loads(Path(sys.argv[1]).read_text())
lib=next(x for x in root.glob('libEGL_nvidia.so.*') if not x.is_symlink())
cfg['ICD']['library_path']=str(lib)
Path('private-icd.json').write_text(json.dumps(cfg))
for pattern,alias in [('libEGL_nvidia.so.*','libEGL_nvidia.so.0'),('libnvidia-glcore.so.*','libnvidia-glcore.so.1'),('libnvidia-eglcore.so.*','libnvidia-eglcore.so.1'),('libnvidia-glvkspirv.so.*','libnvidia-glvkspirv.so.1')]:
 choices=[x for x in root.glob(pattern) if not x.is_symlink()]
 if choices and not (root/alias).exists(): (root/alias).symlink_to(choices[0].name)
INNER
    mkdir -p libs
    for f in vendor/libEGL_nvidia.so* vendor/libGLX_nvidia.so* vendor/libnvidia-eglcore.so* vendor/libnvidia-glcore.so* vendor/libnvidia-glvkspirv.so* vendor/libnvidia-vulkan-producer.so* vendor/libnvidia-gpucomp.so* vendor/libnvidia-allocator.so*; do
        test ! -f "$f" || ln -sf "$PWD/$f" "libs/$(basename "$f")"
    done
fi
LD_LIBRARY_PATH="$PWD/libs:${LD_LIBRARY_PATH:-}" VK_DRIVER_FILES="$PWD/private-icd.json" python3 ../vk_probe.py
"""
    (root / 'configure-vulkan.sh').write_text(driver_code)

    program = r"""
#!/usr/bin/env bash
set -euo pipefail
cd /content/elf3-php-env
export DEBIAN_FRONTEND=noninteractive
if [[ ! -x /usr/bin/python3.11 ]]; then
    apt-get update -qq
    apt-get install -y -qq software-properties-common libvulkan1 libglu1-mesa
    add-apt-repository -y ppa:deadsnakes/ppa
    apt-get update -qq
    apt-get install -y -qq python3.11 python3.11-venv python3.11-dev
fi
if [[ ! -x venv/bin/python ]]; then
    python3.11 -m venv venv
    venv/bin/python -m pip install --upgrade pip setuptools wheel
fi
bash configure-vulkan.sh > vulkan.log 2>&1 &
vk_pid=$!
if [[ ! -d php/.git ]]; then
    (
        git clone --filter=blob:none --no-checkout https://github.com/amazon-far/php_parkour.git php
        git -C php checkout c7c9ce3fc75a8754a7e403c58de3b6933254d01b
        git -C php submodule update --init --recursive
    ) > php-clone.log 2>&1 &
    clone_pid=$!
fi
if [[ ! -d isaaclab-source/source/isaaclab ]]; then
    (
        mkdir -p isaaclab-source
        curl -fsSL --retry 3 https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/b4c321024792976150ca55fddb26fa34480d974e | tar -xz -C isaaclab-source --strip-components=1
    ) > isaaclab-source.log 2>&1 &
    lab_pid=$!
fi
if [[ ! -f .isaacsim-installed ]]; then
    venv/bin/python -m pip install --progress-bar off 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com
    touch .isaacsim-installed
fi
if [[ -n "${clone_pid:-}" ]]; then wait "$clone_pid"; fi
if [[ -n "${lab_pid:-}" ]]; then wait "$lab_pid"; fi
if [[ ! -f .php-deps-installed ]]; then
    venv/bin/python -m pip install --progress-bar off -e isaaclab-source/source/isaaclab -e php/thirdparty/holosoma/src/holosoma -e php --extra-index-url https://pypi.nvidia.com
    venv/bin/python -m pip install --progress-bar off h5py 'torch==2.7.0' 'tensordict==0.8.3' 'torchvision==0.22.0'
    touch .php-deps-installed
fi
wait "$vk_pid"
test -s user-vulkan/private-icd.json

echo 'WAITING_FOR_BUNDLE'
for ((attempt=0; attempt<1800; attempt++)); do
    if [[ -f /content/elf3-fast-training.tar.gz ]] && tar -tzf /content/elf3-fast-training.tar.gz >/dev/null 2>&1; then break; fi
    sleep 2
done
tar -xzf /content/elf3-fast-training.tar.gz
mkdir -p logs
python3 -u watch-checkpoints.py > watch-checkpoints.log 2>&1 &

seed_ckpt=""
if [[ -s "$PWD/resume-student.pt" ]]; then
    seed_ckpt="$PWD/resume-student.pt"
fi
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
envs=4096
if grep -qE "A100|H100" <<< "$gpu_name"; then
    envs=8192
fi
echo "FAST_COLAB_READY gpu=$gpu_name envs=$envs ckpt=$seed_ckpt"
exec env ELF3_MAP_MODE="${ELF3_MAP_MODE:-oracle}" bash scripts/train_php_fast_colab.sh "$envs" 10000 "$seed_ckpt" > train-fast-stage0b.log 2>&1
"""
    (root / 'run-fast-training.sh').write_text(program.lstrip())

    (root / 'watch-checkpoints.py').write_text("""
import os, time
from pathlib import Path
root = Path('/content/elf3-php-env')
while True:
    ckpts = list((root / 'logs' / 'WBT-Holosoma').glob('*/model_*.pt'))
    if ckpts:
        latest = max(ckpts, key=lambda p: p.stat().st_mtime)
        if latest.stat().st_mtime < time.time() - 8:
            tmp = root / 'latest-completed-checkpoint.tmp'
            tmp.write_text(str(latest) + '\\n')
            os.replace(tmp, root / 'latest-completed-checkpoint.txt')
    time.sleep(10)
""".lstrip())

    with (root / 'fast-bootstrap.log').open('ab') as log:
        child = subprocess.Popen(
            ['bash', str(root / 'run-fast-training.sh')],
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    marker.write_text(str(child.pid))
    print('Fast elevation worker started:', child.pid, flush=True)
