"""Read the running PHP job with colab exec -s elf3-php-lidar -f <this file>."""
import json
from pathlib import Path
import re
import subprocess
import time

RUNTIME = Path("/content/elf3-php-env")
ANSI = re.compile(r"\x1b\[[\d;]*m")
ITERATION = re.compile(r"Learning iteration\s+(\d+)\s*/\s*(\d+)")
FIELD = re.compile(r"^\s*│\s*([^│:]+?):\s*(.*?)\s*│\s*$", re.MULTILINE)


def iterations(tail):
    headers = list(ITERATION.finditer(tail))
    rows = []
    for i, header in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(tail)
        block = tail[header.end():end]
        fields = {key.strip(): value.strip() for key, value in FIELD.findall(block)}
        if "Iteration time" not in fields:
            continue
        speed = re.search(r"Computation:\s*([\d.]+) steps/s", block)
        timing = re.search(r"Collection:\s*([\d.]+)s,\s*[│\s]*Learning\s+([\d.]+)s", block)
        fields["speed"] = speed[1] if speed else "—"
        fields["collection"], fields["learning"] = timing.groups() if timing else ("—", "—")
        fields["iteration"], fields["target"] = header.groups()
        rows.append(fields)
    return rows


def show_training(rows):
    row = rows[-1]
    get = lambda key: row.get(key, "—")
    warmup = row.get("warmup_active")
    phase = "冻结教师带跑" if warmup and float(warmup) else "学生采样" if warmup else "阶段未记录"
    print(f"迭代 {get('iteration')}/{get('target')}  |  {phase}  |  累计环境步 {get('Total timesteps')}")
    print(f"速度 {get('speed')} 步/秒  |  采样 {get('collection')} 秒  |  更新 {get('learning')} 秒")
    print(f"学习率 {get('learning_rate')}  |  PPO 系数 {get('ppo_coef')}  |  KL {get('mean_kl')}")
    print(f"策略损失 {get('surrogate_loss')}  |  价值损失 {get('value_loss')}  |  动作裁剪占比 {get('Env/action_clip_frac')}")
    print("参考动作跟踪误差   根位置 {}  身体位置 {}  关节位置 {}".format(
        get("Env/motion/error_ref_pos"), get("Env/motion/error_body_pos"), get("Env/motion/error_joint_pos")))
    print("最近完成的迭代")
    print("  迭代    总损失   动作模仿   平均奖励   回合步数   耗时(s)")
    for r in rows[-5:]:
        print(f"{r['iteration']:>6}  {r.get('total_loss','—'):>8}  {r.get('behavior','—'):>8}"
              f"  {r.get('Mean reward','—'):>9}  {r.get('Mean episode length','—'):>9}"
              f"  {r['Iteration time'].removesuffix('s'):>8}")


def show_focus(tail):
    samples = re.findall(r"HIGH2_RESETS by_route_outside \[([0-9, ]+)\]", tail)
    if samples:
        counts = [int(value) for value in samples[-1].split(",")]
        total = sum(counts)
        if total:
            print(f"累计实际重置 {total} 次  |  第二高台窗口 {sum(counts[:4])/total:.1%}  |  其余路段 {counts[4]/total:.1%}")
    folder = RUNTIME / "eval-high2-focus"
    reports = sorted(folder.glob("[0-9]*/results.json"), key=lambda path: int(path.parent.name))
    for path in reports[-3:]:
        try:
            group = json.loads(path.read_text())["summary"]["high2"]
        except (OSError, json.JSONDecodeError):
            continue
        print(f"固定台前起步 · 第 {path.parent.name} 轮  |  首脚持续承重 {group['first_foot']}/{group['n']}"
              f"  |  瞬时达到半体重 {group['brief_single_foot']}/{group['n']}")


def main():
    logs = sorted(RUNTIME.glob("train-*.log"), key=lambda f: f.stat().st_mtime)
    active = logs[-1] if logs else RUNTIME / "range-height.log"
    if not active.exists():
        print("等待训练日志")
        return
    with active.open("rb") as stream:
        startup = ANSI.sub("", stream.read(128 * 1024).decode(errors="replace"))
        stream.seek(max(0, active.stat().st_size - 160 * 1024))
        tail = ANSI.sub("", stream.read().decode(errors="replace"))
    envs = re.search(r"Number of environments:\s*(\d+)", startup)
    count = envs[1] if envs and logs else "等待仿真器确认"
    run = re.search(r"Saving config file to ([^\r\n]+)", startup)
    horizon = "待确认"
    if run:
        config = RUNTIME / run[1].strip() / "holosoma_config.yaml"
        if config.is_file():
            steps = re.search(r"^    num_steps_per_env:\s*(\d+)", config.read_text(), re.MULTILINE)
            if steps:
                horizon = steps[1]
    age = max(0, int(time.time() - active.stat().st_mtime))
    depth = re.search(r"depth: \((\d+), (\d+), (\d+)\)", startup)
    frames = f"  |  雷达 {depth[1]} 帧" if depth else ""
    print(f"训练并行环境数 {count}  |  horizon {horizon} 步{frames}  |  {active.name}  |  日志更新于 {age} 秒前")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], text=True, capture_output=True)
    for line in gpu.stdout.splitlines():
        name, load, used, total = line.split(", ")
        print(f"{name}  |  利用率 {load}%  |  显存 {used}/{total} MiB")
    failures = [line.strip() for line in tail.splitlines()
                if "Exception occurred during training" in line or "out of memory" in line.lower()]
    if failures:
        print("训练异常", failures[-1])
    rows = iterations(tail)
    if rows:
        show_training(rows)
        if active.name == "train-high2-focus.log":
            show_focus(tail)
    else:
        print("\n".join(tail.splitlines()[-4:]))
    if logs:
        if run:
            checkpoints = (RUNTIME / run[1].strip()).glob("model_*.pt")
            last = max(checkpoints, key=lambda f: f.stat().st_mtime, default=None)
            if last:
                print("最近检查点", last.name)
    validation = RUNTIME / "range-height.json"
    if validation.exists():
        stats = json.loads(validation.read_text())
        print(f"与教师配对后的高度 MAE（{stats['environments']} 环境）  台面 {stats['deck_mae_m']*100:.2f} cm"
              f"  台阶边缘区域 {stats['edge_mae_m']*100:.2f} cm")


if __name__ == "__main__":
    main()
