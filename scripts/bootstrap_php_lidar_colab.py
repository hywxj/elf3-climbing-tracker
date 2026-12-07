"""Run with Colab exec to build the pinned PHP/MID-360 runtime and start training."""

from pathlib import Path
import fcntl
import subprocess

root = Path('/content/elf3-php-env')
root.mkdir(exist_ok=True)
with (root / 'recovery-launch.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    marker = root / 'recovery.pid'
    if marker.exists() and Path(f'/proc/{int(marker.read_text())}').exists():
        print('Recovery worker already started:', marker.read_text(), flush=True)
        raise SystemExit(0)
    (root / 'vk_probe.py').write_text("""
import ctypes as c
from ctypes import c_uint32 as U, c_void_p as P
class Info(c.Structure):
 _fields_=[('sType',U),('pNext',P),('flags',U),('pApp',P),('nLayers',U),('pLayers',P),('nExt',U),('pExt',P)]
v=c.CDLL('libvulkan.so.1')
instance=P()
rc=v.vkCreateInstance(c.byref(Info(sType=1)),None,c.byref(instance))
print('VK_CREATE',rc,flush=True)
assert rc==0
n=U()
rc=v.vkEnumeratePhysicalDevices(instance,c.byref(n),None)
print('VK_DEVICES',rc,n.value,flush=True)
assert rc==0 and n.value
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
    (root / 'migrate-seed.py').write_text("""
import torch
from pathlib import Path
source = Path('resume-student.pt')
checkpoint = torch.load(source, map_location='cpu', weights_only=False)
state = checkpoint['model_state_dict']
key = 'depth_backbone.encoder.0.weight'
old = state[key]
if old.shape == (16, 6, 5, 5) and int(checkpoint['iter']) == 0:
    state[key] = old[:, -3:].contiguous()
    optimizer = checkpoint['optimizer_state_dict']
    parameter = optimizer['param_groups'][2]['params'][0]
    entry = optimizer['state'].get(parameter, {})
    for field, tensor in entry.items():
        if isinstance(tensor, torch.Tensor) and tensor.shape == old.shape:
            entry[field] = tensor[:, -3:].contiguous()
elif old.shape != (16, 3, 5, 5):
    raise ValueError(f'Incompatible MID-360 checkpoint input: {old.shape}')
torch.save(checkpoint, 'student-ready.pt')
Path('resume-iteration.txt').write_text(str(checkpoint['iter']))
print('CHECKPOINT_READY', checkpoint['iter'], tuple(state[key].shape))
""")
    program = r"""
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -Eq 'A100|H100|L4|T4|Blackwell'
if [[ ! -x venv/bin/python ]]; then
    command -v uv >/dev/null || python3 -m pip install uv
    uv venv --python 3.11 --seed venv
fi
bash configure-vulkan.sh > user-vulkan.log 2>&1 &
vk_pid=$!
if [[ ! -f php/thirdparty/holosoma/src/holosoma/pyproject.toml ]]; then
    (
        if [[ ! -d php/.git ]]; then git clone --filter=blob:none https://github.com/amazon-far/php_parkour.git php; fi
        git -C php checkout c7c9ce3fc75a8754a7e403c58de3b6933254d01b
        git -C php submodule update --init --depth 1 thirdparty/holosoma
    ) > php-clone.log 2>&1 &
    clone_pid=$!
fi
if [[ ! -f isaaclab-source/source/isaaclab/pyproject.toml ]]; then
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
echo 'WAITING_FOR_ASSETS'
for ((attempt=0; attempt<1800; attempt++)); do
    if [[ -f /content/elf3-recover-training.tar.gz ]] && tar -tzf /content/elf3-recover-training.tar.gz >/dev/null 2>&1; then break; fi
    sleep 2
done
tar -xzf /content/elf3-recover-training.tar.gz
venv/bin/python migrate-seed.py
venv/bin/python - <<'INNER'
from pathlib import Path
import numpy as np,torch
assert torch.cuda.is_available()
with np.load('mid360.npz') as sample:
    assert str(sample['model'])=='MID-360' and float(sample['frame_period_s'])==.05
for path in ('assets/elf3_lite/usd/elf3.usd','php_teacher_31000/model/model_31000.pt'):
    assert Path(path).stat().st_size > 0
print('RECOVERY_RUNTIME_READY',torch.cuda.get_device_name())
INNER
mkdir -p logs
python3 -u watch-recovery.py > recovery-monitor.log 2>&1 &
if [[ ! -f .range-validated ]]; then
    bash scripts/train_php_lidar_colab.sh validate > range-height.log 2>&1
    touch .range-validated
fi
python3 -u scripts/eval_php_lidar_colab.py > recovery-eval.log 2>&1 &
exec bash scripts/train_php_lidar_colab.sh train "" "$PWD/student-ready.pt" > train-high2-focus.log 2>&1
"""
    (root / 'recover-training.sh').write_text(program)
    (root / 'watch-recovery.py').write_text("""
import datetime,os,subprocess,sys,time
from pathlib import Path
root=Path('/content/elf3-php-env')
while True:
    now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S')
    result=subprocess.run([sys.executable,str(root/'scripts/status_php_lidar_colab.py')],text=True,capture_output=True)
    temp=root/'terminal-status.tmp'
    temp.write_text(f'Colab 状态采样于 {now}（北京时间）\\n'+result.stdout+result.stderr)
    os.replace(temp,root/'terminal-status.txt')
    checkpoints=list((root/'logs'/'WBT-Holosoma').glob('*/model_*.pt'))
    if checkpoints:
        latest=max(checkpoints,key=lambda ckpt:ckpt.stat().st_mtime)
        if latest.stat().st_mtime < time.time()-10:
            pointer=root/'latest-completed-checkpoint.tmp'
            pointer.write_text(str(latest)+'\\n')
            os.replace(pointer,root/'latest-completed-checkpoint.txt')
    time.sleep(8)
""")
    with (root / 'recovery.log').open('ab') as log:
        child=subprocess.Popen(['bash',str(root/'recover-training.sh')],cwd=root,stdin=subprocess.DEVNULL,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    marker.write_text(str(child.pid))
    print('Recovery worker started:',child.pid,flush=True)
