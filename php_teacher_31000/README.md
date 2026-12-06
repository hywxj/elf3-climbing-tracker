# ELF3 双高台教师 · 第 31000 轮

主模型是 `model/model_31000.pt`，从 30000 轮教师接续 PHP PPO 微调 1000 轮后得到。它在固定种子上由整程通过率选出，随后在两个独立种子上使用与原教师相同的地面起点复测。[原始微调配置](model/holosoma_config.yaml) · [独立验证报告](evaluation/validation_early_stop.json)

| 种子 | 31000 轮整程 | 第一座高台 | 第二座高台 | 30000 轮整程 |
|---|---:|---:|---:|---:|
| 61991（选择检查点） | 32/32 | 32/32 | 32/32 | 30/32 |
| 75403（独立） | 32/32 | 32/32 | 32/32 | 28/32 |
| 88093（独立） | 32/32 | 32/32 | 32/32 | 29/32 |

赛道从地面依次经过 0.40 米入口台、1.00 米第一高台、0.50 米沟底、1.00 米第二高台、0.40 米出口台，再回到地面。单台通过要求脚在台面承重、身体向前通过台面中部，然后在下一段承重。整程还要求同一回合在落地后向前走出至少 0.50 米。台顶可以连续行走。[逐帧计分实现](evaluation/score_traverse.py)

| 目录 | 内容 |
|---|---|
| `model/` | 训练检查点、ONNX 教师、原始 Holosoma 配置。ONNX 输入为 `obs[1,449]` 和 `time_step[1,1]`，动作输出为 `actions[1,29]`，并带有参考运动输出。 |
| `elf3_course/` | 训练实际读取的 PHP registry，包含四条 50 Hz 示范、各自的 OBJ 赛道及来源记录。 |
| `references/` | 上述四条示范导出前的 ELF3 关节与根姿态、阶段标记及逐段来源清单。 |
| `sources/` | 来源清单引用的 ELF3 和重定向动作，包括 PHP 的 climb_58、台阶动作及其镜像；按清单中的相对路径存放。 |
| `evaluation/` | 三个种子的 31000 轮完整回放和逐回合报告，同起点的 30000 轮对照报告，每 500 轮的统计，以及离线计分代码和足底几何数据。每个种子按 32 个地面起点和 32 个入口起点分为 `trace_31000_ground.npz`、`trace_31000_entry.npz`，两份保留全部采样帧，`lane_ids` 对应原始环境编号。表中分母只含地面起点。 |

## 校验与离线复算

从仓库根目录运行以下命令。复算需要 Python、NumPy 和 SciPy，直接读取保存的真实仿真状态。

```bash
(cd php_teacher_31000 && sha256sum -c SHA256SUMS)
python php_teacher_31000/evaluation/verify_replays.py
```

原始配置中的绝对路径和 `/tmp` 文件名是训练机上的记录。在另一台机器重新加载仿真时，将 `training.registry_name` 设为本包 `elf3_course` 目录的绝对 `file://` 地址，通过 PHP 的 terrain preprocess 重新生成合并的动作文件。将 `course_registry` 指向同一目录，并将机器人资源路径映射到 ELF3 runtime。训练使用 PHP 提交 `c7c9ce3fc75a8754a7e403c58de3b6933254d01b` 和 Holosoma 子模块提交 `4a0bf04cde5930af5ed59da797568d32be972525`。当前分支包含训练时使用的 ELF3 模型绑定和微调命令实现。[PHP 上游版本](https://github.com/amazon-far/php_parkour/tree/c7c9ce3fc75a8754a7e403c58de3b6933254d01b) · [机器人资源](https://github.com/hywxj/elf3-climbing-tracker/releases/tag/runtime-v1) · [ELF3 模型绑定](../src/elf3_climbing/php_upstream_robot.py) · [微调实现](../src/elf3_climbing/php_traversal_finetune.py)
