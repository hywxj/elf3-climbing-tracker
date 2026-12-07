# PHP MID-360 学生训练

训练使用冻结的第 31000 轮教师和四条 ELF3 参考动作。教师使用地形高度观测，学生使用关节、IMU 等本体感受以及最近三帧 20 Hz MID-360 距离图。每帧为 32 × 128 球面角度网格，保留每个角度格的最近回波距离，空格为零。仿真按实测扫描方向和发射时序投射射线，并用机器人几何体模拟自遮挡。高度对齐是独立的开训前检查。

[Colab 配置](../configs/php_mid360_colab.json)设置 4096 个并行环境、32 步 rollout、64 个 minibatch，每 10 轮保存一次检查点。重置时 50% 采第二高台双手撑台到首脚承重的参考窗口，25% 走 PHP 全路线失败自适应采样，25% 走全路线均匀采样。各参考动作的窗口定义在 [php_focus.py](../src/elf3_climbing/php_focus.py)。训练保留 PHP 的 DAgger/PPO 混合与门控。

## 准备训练包

准备 ELF3 机器人资产目录、实测 MID-360 角度轨迹、64 环境高度验证 JSON 和可信的学生检查点。机器人资产可从仓库的 `runtime-v1` Release 获取。可用 [extract_mid360_pattern.py](../scripts/extract_mid360_pattern.py) 从传感器坐标系下的单设备 LVX2 提取扫描模式。自遮挡默认使用 ELF3 资产中的视觉网格，可通过 `--lidar-meshes` 指定专用网格目录。

```bash
python3 scripts/pack_php_lidar_colab.py \
  --assets /path/to/runtime_v1/assets/elf3_lite \
  --pattern /path/to/mid360.npz \
  --height-report /path/to/range-height.json \
  --checkpoint /path/to/model_00000.pt \
  --output /path/to/elf3-recover-training.tar.gz
```

恢复时优先使用最近一份完整的三帧学生检查点。引导程序也支持旧版六帧第 0 轮检查点，取输入卷积和对应 AdamW 状态的后三帧通道。启动后先用当前机器人和扫描模式复核点云到教师高度的对齐，再开始训练。

## 启动与查看

下列命令需要已登录的 Colab CLI。第一条在既有会话上部署训练，第二条按配置轮换申请 GPU，成功后自动部署。任选其一。

```bash
bash scripts/start_php_lidar_colab.sh elf3-php-lidar /path/to/elf3-recover-training.tar.gz /path/to/checkpoint-backups
bash scripts/retry_php_lidar_colab.sh /path/to/elf3-recover-training.tar.gz /path/to/checkpoint-backups
```

每 100 轮从四组固定起点复测，各 64 个回合。第二高台首脚持续承重要求同一只脚完整落在台面、脚掌倾角不超过 15°，并连续至少 0.20 秒承担至少一半体重。复测同时记录第一高台与入口站稳、第二高台越沿及出口。Colab 控制台状态与本地备份日志可分别查看。

```bash
bash scripts/watch_php_lidar_colab.sh elf3-php-lidar
tail -f /path/to/checkpoint-backups/backup.log
```

本地回传每两分钟检查一次。新检查点下载到临时文件，完成 PyTorch ZIP 归档校验后才替换为正式文件。每次训练保留最近两份已校验的学生检查点。主机需要保持在线，才能继续收到 Colab 检查点。
