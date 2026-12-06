# GRAIL 数据生成与 GR00T 训练

示范采集、渲染、评分和接管使用 `gr00t-sim`，从 WholeBodyControl 仓库根目录运行。本例使用 `gear_sonic/data/grail/10obj` 物体资产和 `grail_offline_decoder`。[仿真环境与资产配置](../getting_started/grail_environment.md)

默认渲染使用红桶扫描场景，把 `scene_combined_3dgs.usda`、`splats.nurec` 和 `scene_combined.usda` 放在 `gear_sonic/data/scene/deploy/`。`render --no-3dgs` 使用桌面、地面和一个与扫描红桶对齐的贴地红色长方体，尺寸约 **37 × 25 × 48 厘米**，可以省去这些背景资产。

(grail-demo-train)=
## 2. GRAIL 生成示范并训练 GR00T

### 采集、渲染、导出

`collect` 从初始状态运行 GRAIL。下例从 `10obj` 加载 10 个物体，每个物体采集 70 条轨迹，共 700 条。`render` 为录下的状态生成 50 fps 第一人称视频。`export` 将成功轨迹和对应视频写成 LeRobot v2.1。

| 采集参数 | 用途 |
|---|---|
| `--object-asset-dir` | 物体资产目录，包含 `object_usd/`、贴图和 `bps/`。目录内有 `object_obj/` 时自动使用这套预转换资产。可用 `--cache-dir` 指定其他缓存。 |
| `--object-format` | `usd` 从 `object_usd/` 枚举物体，`obj` 从预转换目录枚举。采集需要对应的 BPS 和预转换 OBJ，后续 Isaac 渲染使用原始 USD。 |
| `--task-name` | 从 `gear_sonic/utils/grail/offline_task.py` 读取命名任务的释放目标和 prompt。`throw_trash_into_bin` 将物体搬到红桶上方释放，prompt 中的物体和转向按回合填充。 |

```bash
conda activate gr00t-sim
DEMO_TRACES=outputs/throw_trash_into_bin_10obj_no-3dgs
DEMO_RENDERS=outputs/throw_trash_into_bin_10obj_render_no-3dgs
DEMO_DATASET=outputs/throw_trash_into_bin_10obj_dataset_no-3dgs

python -m gear_sonic.scripts.grail_offline collect \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name throw_trash_into_bin --episodes-per-object 70 \
  --output "$DEMO_TRACES" --num-envs 32 --cpu-workers 32

python -m gear_sonic.scripts.grail_offline render \
  --traces "$DEMO_TRACES" --output "$DEMO_RENDERS" --render-envs 2 --no-3dgs --resume

python -m gear_sonic.scripts.grail_offline export \
  --traces "$DEMO_TRACES" --renders "$DEMO_RENDERS" \
  --output "$DEMO_DATASET" --labels success
```

物体到释放目标的整条轨迹最小距离小于 0.2 m 时标为成功。采集时自动标注，已有未标注轨迹可用 `python -m gear_sonic.scripts.grail_offline auto-label --traces "$DEMO_TRACES"` 补标。导出目录须为新目录，训练读取其中的 `data/`、`videos/` 和 `meta/`。

已有示范轨迹可以直接用 `render --no-3dgs` 生成 mesh 版本，再导出给训练使用。`collect` 和 `recovery` 只生成轨迹，画面在渲染时选择。

已有示范数据时，可以从下方的训练步骤开始。另开一轮采集时，将这三个输出变量设为新路径，并在训练命令中使用新的数据集路径。

(gr00t-training-env)=
### 从基础模型训练 GR00T

在训练容器中准备 `gr00t-n17`、Isaac-GR00T 和本地模型缓存。在同一容器中可以直接读取 WholeBodyControl 的导出目录。数据存放在其他位置时，改 `--dataset-path` 即可。

以下环境设置用于本阶段和阶段 4。单卡容器也应准备与 PyTorch 匹配的 CUDA Toolkit，供已安装的 DeepSpeed 初始化。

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

使用 `UNITREE_G1_SONIC` 对示范执行普通行为克隆（SFT）。以下步数和批大小是训练示例，输出目录用于后续推理及接管数据微调。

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

训练完成后，用该模型进行[阶段 3 同步采集与评分](gr00t_simulation.md#gr00t-sync-collect)。

(gr00t-recovery-train)=
## 4. GRAIL 接管、重渲染与 GR00T 加权训练

### 依据评分接管

从 WholeBodyControl 仓库根目录运行。将 `RUN_DIR` 指向阶段 3 已评分的运行目录。`recovery` 读取原始 `traces/` 和 `gr00t_reward_value_scores/episodes.jsonl`，保留接管点前的 GR00T 轨迹，并让 GRAIL 续跑至原回合结束。没有接管建议的回合原样复制。

```bash
conda activate gr00t-sim
RUN_DIR=outputs/gr00t_10obj_recovery_checkpoint80000_seed20261204/sync

python -m gear_sonic.scripts.grail_offline recovery \
  --run-dir "$RUN_DIR" --num-envs 4 --cpu-workers 4 --resume
```

输出为 `"$RUN_DIR/traces_recovery"`。新版轨迹直接恢复 MuJoCo 积分状态，旧版轨迹回放已记录的关节命令。GRAIL 在 10 个控制周期内平滑接管，已确认掉落时从当前状态重新抓取。接管需要能读取历史输入的 decoder。更新旧部署后按[环境配置](../getting_started/grail_environment.md)重新编译。

### 依据规则接管

规则模式只处理原始标签为 `failure` 的回合。它根据阶段 3 的逐帧观测，依据物体高度、手指开合和持物状态为这些回合选帧。没有合适接管帧的失败回合沿用原始轨迹。使用新的 `--output-dir` 可获得只含失败来源回合的输出目录，`--resume` 会复用指定目录中已有的轨迹。

```bash
python -m gear_sonic.scripts.grail_offline recovery \
  --run-dir "$RUN_DIR" --takeover-mode rules --num-envs 64 --cpu-workers 64 --resume
```

| 失败表现 | 接管点 | 接管后的任务 |
|---|---|---|
| 抓空、夹持未建立，或抬升不足 2 cm | 抓握失败后手仍闭合的第一帧 | 从当时的手位重新抓取 |
| 碰下桌，或抬起后失去夹持 | 首次接触或开始闭手前约 0.2 秒 | 重新抓取 |
| 持物超时，或搬运后主动张手 | 稳定持物的转身或行走区间中点附近 | 从原进度继续搬运 |

持物超时回合没有走起来时，使用搬运阶段内持续持物的中点。默认输出为 `"$RUN_DIR/traces_recovery_rules"`，回合元数据记录规则、接管时间、任务状态和释放方式。搬运中途接管默认按到位距离释放，重新抓取沿用来源轨迹的释放设置。`--release-mode inherit` 可统一沿用来源设置，`--release-mode distance` 可统一使用距离释放。不同释放设置使用独立的输出目录。

### 重渲染、重评分与导出

沿用同一个 `RUN_DIR`。接管后的轨迹需要自己的录像和 TD Advantage 分数。`--resume` 可继续未完成的渲染和评分。要导出 mesh 画面，在下方 `render` 命令加 `--no-3dgs`。切换模式后，渲染续跑会重新生成旧模式的录像。
下例使用规则接管的输出。`--labels recovery-success` 只导出有接管记录且最终标记为成功的回合。使用评分接管时，将 `RECOVERY_TRACES` 改为 `"$RUN_DIR/traces_recovery"`，也可以用同一标签筛选。

```bash
RECOVERY_TRACES="$RUN_DIR/traces_recovery_rules"

python -m gear_sonic.scripts.grail_offline render \
  --traces "$RECOVERY_TRACES" \
  --output "${RECOVERY_TRACES}_render" --render-envs 4 --resume

python -m gear_sonic.scripts.score_grail_rollouts \
  --traces "$RECOVERY_TRACES" \
  --output "${RECOVERY_TRACES}_scores" --workers 24 --resume

python -m gear_sonic.scripts.grail_offline export \
  --traces "$RECOVERY_TRACES" --renders "${RECOVERY_TRACES}_render" \
  --value-scores "${RECOVERY_TRACES}_scores" \
  --output outputs/gr00t_dataset_recovery_td_advantage --labels recovery-success
```

`td_advantage` 写入 Parquet，按动作执行后的转移对齐。`debug/advantage/` 的 PNG 显示逐帧分数、40 帧加权分数和训练权重。`meta/source_episodes.json` 可用来查找导出编号对应的原始回合。

重新导出时选用新目录，并更新下方的 `RECOVERY_DATASET`。如果同步采集用了 `--no-3dgs`，接管重渲染也加上这个参数，以便和原始示范使用相同的 mesh 场景。

### 混合原始示范与接管数据

在 WholeBodyControl 仓库根目录运行。两个输入都使用阶段 2 和阶段 4 导出的 LeRobot v2.1 数据集目录。

```bash
DEMO_DATASET=/home/GR00T-WholeBodyControl/outputs/throw_trash_into_bin_10obj_dataset_no-3dgs
RECOVERY_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_recovery_td_advantage
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_demo_recovery_td_advantage

python -m gear_sonic.scripts.grail_offline merge \
  --demo-dataset "$DEMO_DATASET" --recovery-dataset "$RECOVERY_DATASET" \
  --output "$MIXED_DATASET"
```

混合数据保留两个输入的全部回合与原始录像，将原始示范每帧的 `td_advantage` 设为 `0`，并保留接管导出的分数。合并会统一回合、帧和任务索引，重算数据集归一化统计。可在 `meta/source_episodes.json` 按输入数据集路径与回合编号追溯来源。

### 用混合数据做 Advantage-weighted BC

先执行[训练环境设置](#gr00t-training-env)。从阶段 2 的 `fullpass` 里选步数最大的 checkpoint，也可以把 `BASE_CHECKPOINT` 直接设为用于同步采集的模型目录。加权 BC 使用 `--advantage-weighted-sft`，把 40 帧动作块内的加权 TD Advantage 均值 `x` 转为 loss 权重 `exp(min(6.578815 * x, 0))`。当示范每帧的 TD Advantage 都为 `0` 时，动作块权重达到上限 `1`。

`--inherit-checkpoint-normalization` 沿用所加载 checkpoint 的状态和动作归一化方式、统计量及对应字段配置。训练结束后，这套统计随新 checkpoint 保存。`--constant-learning-rate` 把每次优化器更新的学习率固定为给定值，跳过 warmup 和余弦衰减。示例的 `1.52e-5` 接近红桶 SFT 80k 最后记录的学习率，可按实际起始模型调整。

```bash
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/gr00t_dataset_demo_recovery_td_advantage
FULLPASS_DIR=/home/Isaac-GR00T/outputs/throw_trash_into_bin_n17_fullpass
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
  --output-dir /home/Isaac-GR00T/outputs/throw_trash_into_bin_n17_recovery_weighted_fixed_lr \
  -- --gradient-accumulation-steps 2 --advantage-weighted-sft \
  --inherit-checkpoint-normalization --constant-learning-rate 1.52e-5
```

将 `MODEL_DIR` 指向本次训练的输出目录或其中的 checkpoint，进入[阶段 5 在线异步推理](gr00t_simulation.md#gr00t-async-inference)。
