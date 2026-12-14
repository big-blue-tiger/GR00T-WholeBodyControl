# GRAIL 数据生成与 GR00T 训练

(grail-demo-train)=
## 2. GRAIL 生成示范并训练 GR00T

### 采集、渲染、导出

在[仿真环境](../getting_started/grail_environment.md)的 WholeBodyControl 仓库根目录运行 GRAIL，为 10 个物体各采集 70 条轨迹。

```bash
conda activate gr00t-sim
DEMO_TRACES=outputs/throw_trash_into_bin_10obj_no-3dgs
DEMO_RENDERS=outputs/throw_trash_into_bin_10obj_render_no-3dgs
DEMO_DATASET=outputs/throw_trash_into_bin_10obj_dataset_no-3dgs

python -m gear_sonic.scripts.grail_offline collect \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name throw_trash_into_bin --episodes-per-object 70 \
  --output "$DEMO_TRACES" --num-envs 32 --cpu-workers 32
```

- `--object-asset-dir` 指定资产目录，`--object-format` 选择按 `usd` 或 `obj` 枚举物体。
- `--task-name` 指定释放目标和任务提示词。
- `--num-envs` 和 `--cpu-workers` 分别设置并行环境数和 CPU 工作进程数。

采集时自动标注成功与失败，已有未标注轨迹可按最小目标距离小于 0.2 米的成功条件补标。

```bash
python -m gear_sonic.scripts.grail_offline auto-label --traces "$DEMO_TRACES"
```

将轨迹渲染为 50 fps 第一人称视频。

```bash
python -m gear_sonic.scripts.grail_offline render \
  --traces "$DEMO_TRACES" --output "$DEMO_RENDERS" --render-envs 2 --no-3dgs --resume
```

- `--no-3dgs` 使用带红色方块的网格场景，省略时使用红桶扫描场景。
- `--render-envs` 指定并行渲染环境数，`--resume` 继续未完成的任务。

用 `--labels success` 将成功轨迹和视频导出到新的 LeRobot v2.1 数据集目录。

```bash
python -m gear_sonic.scripts.grail_offline export \
  --traces "$DEMO_TRACES" --renders "$DEMO_RENDERS" \
  --output "$DEMO_DATASET" --labels success
```

### 抓取距离统计

采集时统计成功轨迹中右手拇指根关节到物体原点的平均距离。

```bash
RUN=outputs/throw_trash_into_bin_10obj_grasp
python -m gear_sonic.scripts.grail_offline collect \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name throw_trash_into_bin --episodes-per-object 20 \
  --output "$RUN" --num-envs 12 --cpu-workers 12 --grasp-stats 30
```

`--grasp-stats 30` 选取平均距离最短的 30% 有效轨迹，省略百分数时默认取 50%。

用 `--top-percent` 重算已有轨迹的距离阈值。

```bash
python -m gear_sonic.scripts.grail_offline grasp-stats --traces "$RUN" --top-percent 30 \
  --object-asset-dir gear_sonic/data/grail/10obj
```

指定 `--object-asset-dir` 会更新资产目录中的 `distance_selection/distance_selection.json`，更改比例会替换整张阈值表。

(gr00t-training-env)=
### 从基础模型训练 GR00T

在训练容器中配置阶段 2 和阶段 4 共用的训练环境。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate gr00t-n17
cd /home/Isaac-GR00T

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE=/home/Isaac-GR00T/models/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GROOT_PATCH_MISTRAL=1 GROOT_HF_LOCAL_FIRST=1 NO_ALBUMENTATIONS_UPDATE=1
export CUDA_VISIBLE_DEVICES=0
```

使用示范数据微调 GR00T 基础模型，供[阶段 3 同步采集](gr00t_simulation.md#gr00t-sync-collect)使用。

```bash
USE_WANDB=0 NUM_GPUS=1 GLOBAL_BATCH_SIZE=96 \
DATALOADER_NUM_WORKERS=2 MAX_STEPS=305583 SAVE_STEPS=5000 \
EPISODE_SAMPLING_RATE=1.0 NUM_SHARDS_PER_EPOCH=338 \
bash examples/finetune.sh \
  --base-model-path /home/Isaac-GR00T/models/GR00T-N1.7-3B \
  --dataset-path /home/GR00T-WholeBodyControl/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs \
  --embodiment-tag UNITREE_G1_SONIC \
  --output-dir /home/Isaac-GR00T/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs \
  -- --gradient-accumulation-steps 1 \
  --resume-from-checkpoint
```

- `--dataset-path` 指向导出目录，`--output-dir` 指定模型保存目录。
- `GLOBAL_BATCH_SIZE` 设置全局批大小，`MAX_STEPS` 设置总步数，`SAVE_STEPS` 设置保存间隔。
- `--resume-from-checkpoint` 从已有检查点继续训练。

(gr00t-recovery-train)=
## 4. GRAIL 接管、重渲染与 GR00T 加权训练

### 依据评分接管

在 WholeBodyControl 仓库根目录将 `RUN_DIR` 指向阶段 3 已评分的目录，由 GRAIL 从建议帧接管并写入 `traces_recovery/`。

```bash
conda activate gr00t-sim
RUN_DIR=outputs/gr00t_10obj_recovery_checkpoint80000_seed20261204/sync

python -m gear_sonic.scripts.grail_offline recovery \
  --run-dir "$RUN_DIR" --num-envs 4 --cpu-workers 4 --resume
```

### 依据规则接管

将 `RUN_DIR` 指向阶段 3 采集目录，用 `--takeover-mode rules` 仅处理失败回合并写入 `traces_recovery_rules/`。

```bash
python -m gear_sonic.scripts.grail_offline recovery \
  --run-dir "$RUN_DIR" --takeover-mode rules --num-envs 64 --cpu-workers 64 --resume
```

`--release-mode inherit` 沿用原释放设置，`distance` 按距离释放，切换设置时用 `--output-dir` 指定新目录。

### 重渲染、重评分与导出

重渲染规则接管轨迹，原采集使用 `--no-3dgs` 时在命令末尾加上同一参数。

```bash
RECOVERY_TRACES="$RUN_DIR/traces_recovery_rules"

python -m gear_sonic.scripts.grail_offline render \
  --traces "$RECOVERY_TRACES" \
  --output "${RECOVERY_TRACES}_render" --render-envs 6 --resume
```

评分接管时将 `RECOVERY_TRACES` 改为 `"$RUN_DIR/traces_recovery"`。

重新计算接管轨迹的 TD Advantage。

```bash
python -m gear_sonic.scripts.score_grail_rollouts \
  --traces "$RECOVERY_TRACES" \
  --output "${RECOVERY_TRACES}_scores" --workers 24 --resume
```

用 `--labels recovery-success` 只导出接管后成功的回合，并通过 `--value-scores` 写入逐帧评分。

```bash
python -m gear_sonic.scripts.grail_offline export \
  --traces "$RECOVERY_TRACES" --renders "${RECOVERY_TRACES}_render" \
  --value-scores "${RECOVERY_TRACES}_scores" \
  --output outputs/gr00t_dataset_rule_recovery_td_advantage --labels recovery-success
```

### 混合原始示范与接管数据

合并两个 LeRobot v2.1 数据集，保留接管评分并将示范的 `td_advantage` 设为零。

```bash
DEMO_DATASET=/home/GR00T-WholeBodyControl/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs
RECOVERY_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_rule_recovery_td_advantage
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_mix_rule_recovery_td_advantage

python -m gear_sonic.scripts.grail_offline merge \
  --demo-dataset "$DEMO_DATASET" --recovery-dataset "$RECOVERY_DATASET" \
  --output "$MIXED_DATASET"
```

### 用混合数据做 Advantage-weighted BC

完成[训练环境设置](#gr00t-training-env)后，从 `FULLPASS_DIR` 中步数最大的 checkpoint 开始加权微调。

```bash
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_mix_rule_recovery_td_advantage
FULLPASS_DIR=/home/Isaac-GR00T/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs—success-ckpt
BASE_CHECKPOINT=$(find "$FULLPASS_DIR" -maxdepth 1 -regextype posix-extended \
  -type d -regex '.*/checkpoint-[0-9]+' | sort -V | tail -n 1)
printf '起始模型 %s\n' "${BASE_CHECKPOINT:-未找到 checkpoint}"

test -n "$BASE_CHECKPOINT" &&
USE_WANDB=0 NUM_GPUS=1 GLOBAL_BATCH_SIZE=104 \
DATALOADER_NUM_WORKERS=2 MAX_STEPS=80000 SAVE_STEPS=5000 \
EPISODE_SAMPLING_RATE=1.0 NUM_SHARDS_PER_EPOCH=338 \
bash examples/finetune.sh \
  --base-model-path "$BASE_CHECKPOINT" --dataset-path "$MIXED_DATASET" \
  --embodiment-tag UNITREE_G1_SONIC \
  --output-dir /home/Isaac-GR00T/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs_mix_rule_recovery_td_advantage_success-ckpt \
  -- --gradient-accumulation-steps 1 --advantage-weighted-sft \
  --inherit-checkpoint-normalization --constant-learning-rate 4e-5
```

- `--advantage-weighted-sft` 按动作块的 TD Advantage 加权训练损失。
- `--inherit-checkpoint-normalization` 沿用起始模型的归一化配置和统计量。
- `--constant-learning-rate` 固定学习率。
- `--output-dir` 可用作[阶段 5 异步推理](gr00t_simulation.md#gr00t-async-inference)的 `MODEL_DIR`。
