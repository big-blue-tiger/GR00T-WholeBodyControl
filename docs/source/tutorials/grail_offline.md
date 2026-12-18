# GRAIL 数据生成与 GR00T 训练

## 10 物体自动训练与同步评测

两个入口都使用[实验室多场景任务](grail_carry.md#grail-lab100)。新实验需重新采集，旧场景轨迹、评测清单和断点不能复用。接管实验使用 `grail_train_loop`。无接管实验使用独立入口，两个实验各自保存配置、训练集、模型、日志和断点。

| 入口 | 每物体示范回合数 | 初训后的训练方式 | 默认实验目录 |
| --- | ---: | --- | --- |
| `grail_train_loop` | 200 | 评分和规则接管，合并数据后续训 AWBC | `outputs/grail_lab100_10obj_100k/` |
| `grail_train_loop_no_recovery` | 300 | 使用固定示范集持续训练 BC | `outputs/grail_lab100_10obj_100k_no_recovery/` |

在同一台机器上准备好[仿真环境](../getting_started/grail_environment.md)和下文的 `gr00t-n17` 训练环境，确保两者都能访问实验目录。更新服务器时同步本仓库的 `gear_sonic/scripts`、`gear_sonic/utils/grail`、`gear_sonic/utils/mujoco_sim`、`gear_sonic/config/grail` 和 `gear_sonic/data/scene/100scene`。训练侧需要支持继承归一化统计的 Isaac-GR00T 版本。接管流程还需要支持 AWBC。

两个入口和独立命令默认开启[域随机化](../../random.md)。基准实验在初始化前设置 `export GRAIL_RANDOMIZE=0`，独立训练终端也使用相同设置。训练循环将开关固定为 `config.yaml` 的 `randomize`，不同模式请使用不同的 `--root`。运行 `unset GRAIL_RANDOMIZE` 恢复新实验默认值。评分、接管、重渲染与导出读取源回合参数，即使切换终端也不会重新抽样。

### 原有接管流程

在仓库根目录执行预览与检查。

```bash
conda activate gr00t-sim
python -m gear_sonic.scripts.grail_train_loop --dry-run
python -m gear_sonic.scripts.grail_train_loop --init
python -m gear_sonic.scripts.grail_train_loop --check
```

`--dry-run` 只读检查资产并列出训练目标。`--init` 在 `outputs/grail_lab100_10obj_100k/` 创建 `config.yaml`。首次运行前可以修改 `train_python`、`gr00t_repo`、`base_model` 和资源配置。`--check` 校验两个环境、显存容量和磁盘余量。

启动和中断后续跑使用同一条命令。

```bash
python -m gear_sonic.scripts.grail_train_loop
```

如果已在其他目录初始化实验，预检、启动和续跑时都要指定同一目录。例如，以下命令读取该目录自己的配置和运行状态。

```bash
python -m gear_sonic.scripts.grail_train_loop \
    --root /home/GR00T-WholeBodyControl/outputs/grail_lab100_10obj_100k
```

### 无接管流程

```bash
conda activate gr00t-sim
python -m gear_sonic.scripts.grail_train_loop_no_recovery --dry-run
python -m gear_sonic.scripts.grail_train_loop_no_recovery --init
python -m gear_sonic.scripts.grail_train_loop_no_recovery --check
python -m gear_sonic.scripts.grail_train_loop_no_recovery
```

最后一条命令用于启动或续跑。该入口全程只使用 `datasets/demo/`。成功和失败轨迹都参与逐帧 TD Advantage 评分，仅用于评测。每轮 JSON 记录整体和分物体成功率、逐帧均值 `mean_td_advantage`。评测轨迹和评分文件在统计后自动清理。

### 通用配置与产物

入口决定 `enable_recovery` 的值。若实验目录与入口不匹配，程序会退出并保留原文件。

所有命令都可以用 `--root PATH` 指定实验目录。首次运行也可通过 `--config FILE` 提供部分 YAML 配置。运行后配置与输入资产固定，改参数请另选实验目录。单卡默认预算 45 GiB，同步推理和渲染均从 2 路起，随后按显存和吞吐调整。仅在允许使用临时显存的预约环境中保留默认的 30 GiB GRAIL 临时分配，设置 `grail_reserve_gib: 0` 可关闭。训练固定梯度累积 1，默认 batch 为 104。

程序优先使用实验目录的 `distance_selection.json` 快照，其次检查 `gear_sonic/data/grail/10obj/` 及其 `distance_selection/` 子目录。无有效阈值时，每物体用 GRAIL 标定 20 回合，取成功且抓取区间有效的轨迹中距离最短的 30%（向上取整），以其中最大值为该物体阈值。随后按各入口的示范回合数独立采集，仅保留成功且抓取期间右手拇指根关节到物体原点的平均距离严格小于阈值的轨迹。将筛选结果渲染为 50 fps 第一人称视频，导出到 LeRobot v2.1 数据集 `datasets/demo/`。

默认初训 20k 步，之后每轮从完整检查点恢复模型、优化器和采样进度，续训 10k 步。20k 至 100k 的 9 个检查点各同步评测一次，每物体 100 回合。`summary.csv` 中的 `input_step` 对应被评测的模型，`output_step` 对应本轮训练目标。最终评测写入 `metrics/final.json`。

两个入口的新实验共用同一条学习率曲线。调度器按累计优化器步数计算，每轮评测后续训和轮内断点恢复均沿用原进度。

| 累计步数 | 学习率 | 配置 |
| --- | --- | --- |
| 0–2,500 | 从 `1e-6` 线性预热至 `1e-4` | `warmup_start_lr`、`warmup_steps`、`bc_lr` |
| 2,500–20,000 | 余弦下降至 `4e-5` | `initial_steps`、`awbc_lr` |
| 20,000–60,000 | 保持 `4e-5` | `awbc_lr`、`decay_start_steps` |
| 60,000–100,000 | 余弦下降至 `1e-5` | `total_steps`、`min_lr` |

两种模式都使用 `awbc_lr` 指定初训结束至最终衰减开始时的学习率。新实验可以从同一配置的断点续跑。旧版断点不兼容，请用新的 `--root` 启动实验。

接管入口在预检中会额外验证两次合并后的评分。每轮从同一批失败轨迹执行评分接管和规则接管，合并成功且距离达标的轨迹，接管首帧起 TD 清零，历史数据保留原分数。空轮沿用已有训练集。初训后续训 AWBC。

查看 `pipeline.log` 和 `state.json` 可跟踪进度。`completed_steps` 是已提交轮次步数，`global_step` 是最近记录的可恢复步数。轮内断点在 `workspace/training`，每 2,500 步保存一次。轮末保留初训、上一轮、最新模型和 `checkpoints/latest`。长期数据在 `datasets/`，逐轮统计、评测清单和 `summary.csv` 在 `metrics/`。程序会清理工作区，请勿在里面放置个人文件。

(grail-demo-train)=
## 2. GRAIL 生成示范并训练 GR00T

### 采集、渲染、导出

在[仿真环境](../getting_started/grail_environment.md)的 WholeBodyControl 仓库根目录运行 GRAIL，为 10 个物体各采集 70 条轨迹。

```bash
conda activate gr00t-sim
DEMO_TRACES=outputs/lab100_10obj_traces
DEMO_RENDERS=outputs/lab100_10obj_render
DEMO_DATASET=outputs/lab100_10obj_dataset

python -m gear_sonic.scripts.grail_offline collect \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name lab_carry --episodes-per-object 70 \
  --output "$DEMO_TRACES" --num-envs 32 --cpu-workers 32
```

- `--object-asset-dir` 指定资产目录，`--object-format` 选择按 `usd` 或 `obj` 枚举物体。
- `--task-name lab_carry` 按回合抽取场景。种子从 `--seed`（默认 42）起逐回合递增。可用 `--task` 自定义包含 `{object}`、`{turn}`、`{target}` 的英文模板。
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

- `--no-3dgs` 和默认模式均加载完整实验室。渲染按每条轨迹的 `reset.layout` 恢复同一布局，`--resume` 校验源轨迹、布局和资源指纹。
- `--render-envs` 指定并行渲染环境数，每个进程常驻一份完整场景。可执行以下命令逐帧核验布局、时间戳和视频帧数。

```bash
python -m gear_sonic.scripts.validate_grail_render \
  --traces "$DEMO_TRACES" --renders "$DEMO_RENDERS" --report "$DEMO_RENDERS/validation.json"
```

- 在共享 Linux 主机上，可设置 `GRAIL_RENDER_CPUS_PER_WORKER=2`，给每个离线渲染进程分配两个互不重叠的逻辑 CPU，并将 Isaac 线程池上限设为 2（已有更低的 `GRAIL_ISAAC_CPU_THREADS` 时保留该值）。14 个进程需要父进程可用的逻辑 CPU 至少有 28 个。默认不绑定 CPU。
- 训练循环可设置 `GRAIL_RENDER_WORKERS=13` 覆盖本次渲染进程数（范围为 1 到 `render_max`），优先于 `GRAIL_FIXED_RENDER_ENVS=1`，无需更改实验配置。设置 `GRAIL_RENDER_STAGGER_SECONDS=15` 可让相邻的 Isaac 进程间隔至少 15 秒启动，默认同时启动。
- `GRAIL_GPU_TARGET_GIB=43` 可收紧训练循环的整卡显存预算。首次采样超限时先释放已有临时分配，若仍超限则停止当前子任务。指定固定并发的渲染任务会减少一个进程并断点重试。采样有延迟，无法保证瞬时显存峰值，请为其他进程和加载峰值预留余量。
- 在首个训练断点生成前可设置 `GRAIL_TRAIN_BATCH_SIZE=88` 降低单卡训练批量，范围为 1 到配置中的 `batch_size`。梯度累积仍为 1，优化步数和学习率计划保持不变，每步样本数会减少。断点会记录实际批量，恢复训练和后续轮次自动沿用。旧断点按原配置批量恢复，禁止中途改动批量以免错位读取训练样本。
- 在使用 `GRAIL_RENDER_USER` 的容器中，可设置 `GRAIL_RENDER_SHADER_CACHE=/tmp/grail-shaders-1000` 复用 Isaac 的 `nv_shadercache` 和 `shadercache`，减少反复冷启动的编译开销。使用该渲染用户拥有的独立目录，或由该用户在已有父目录下自动创建。Kit 日志、配置和其他数据仍使用本次运行的临时目录。

用 `--labels success` 将成功轨迹和视频导出到新的 LeRobot v2.1 数据集目录。

```bash
python -m gear_sonic.scripts.grail_offline export \
  --traces "$DEMO_TRACES" --renders "$DEMO_RENDERS" \
  --output "$DEMO_DATASET" --labels success
```

### 抓取距离统计

采集时统计成功轨迹中右手拇指根关节到物体原点的平均距离。

```bash
RUN=outputs/lab100_10obj_grasp
python -m gear_sonic.scripts.grail_offline collect \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name lab_carry --episodes-per-object 20 \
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

export PYTHONPATH="$PWD:/home/GR00T-WholeBodyControl${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE=/home/Isaac-GR00T/models/hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GROOT_PATCH_MISTRAL=1 GROOT_HF_LOCAL_FIRST=1 NO_ALBUMENTATIONS_UPDATE=1
export CUDA_VISIBLE_DEVICES=0
```

使用示范数据微调 GR00T 基础模型，供[阶段 3 同步采集](gr00t_simulation.md#gr00t-sync-collect)使用。
Gemini 336L 使用 512×320 全幅 RGB。首次训练请使用新输出目录，确认 Isaac-GR00T 的
`from_pretrained()` 支持覆盖短边和裁切比例，并在 `experiment_cfg/final_processor_config.json`
核对 `shortest_image_edge=320`、`crop_fraction=1.0`，避免沿用旧模型的裁切设置。

```bash
python -m gear_sonic.scripts.grail_finetune \
  --num-gpus 1 --global-batch-size 96 --dataloader-num-workers 2 \
  --max-steps 305583 --save-steps 5000 --episode-sampling-rate 1.0 --num-shards-per-epoch 338 \
  --base-model-path /home/Isaac-GR00T/models/GR00T-N1.7-3B \
  --dataset-path /home/GR00T-WholeBodyControl/outputs/lab100_10obj_dataset \
  --embodiment-tag UNITREE_G1_SONIC \
  --shortest-image-edge 320 --crop-fraction 1.0 \
  --output-dir /home/Isaac-GR00T/outputs/lab100_10obj_dataset \
  --gradient-accumulation-steps 1 --random-rotation-angle 0
```

- `--dataset-path` 指向导出目录，`--output-dir` 指定模型保存目录。
- `--global-batch-size` 设置全局批大小，`--max-steps` 设置总步数，`--save-steps` 设置保存间隔。
- 此入口和训练循环共用训练图像增强，直接调用 Isaac-GR00T 的 `examples/finetune.sh` 会使用其自带的颜色增强。
- `--resume-from-checkpoint` 从已有检查点继续训练。

(gr00t-recovery-train)=
## 4. GRAIL 接管、重渲染与 GR00T 加权训练

### 依据评分接管

在 WholeBodyControl 仓库根目录将 `RUN_DIR` 指向阶段 3 已评分的目录，由 GRAIL 从建议帧接管并写入 `traces_recovery/`。

```bash
conda activate gr00t-sim
RUN_DIR=outputs/lab100_10obj_eval/checkpoint-80000/sync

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

评分和规则接管均继承原轨迹的场景、释放点和转向。重渲染时使用采集时的场景资源。

```bash
RECOVERY_TRACES="$RUN_DIR/traces_recovery_rules"

python -m gear_sonic.scripts.grail_offline render \
  --traces "$RECOVERY_TRACES" \
  --output "${RECOVERY_TRACES}_render" --render-envs 2 --resume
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
  --output outputs/lab100_dataset_rule_recovery_td_advantage --labels recovery-success
```

### 混合原始示范与接管数据

合并两个 LeRobot v2.1 数据集，保留接管评分并将示范的 `td_advantage` 设为零。

```bash
DEMO_DATASET=/home/GR00T-WholeBodyControl/outputs/lab100_10obj_dataset
RECOVERY_DATASET=/home/GR00T-WholeBodyControl/outputs/lab100_dataset_rule_recovery_td_advantage
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/lab100_dataset_mix_rule_recovery_td_advantage

python -m gear_sonic.scripts.grail_offline merge \
  --demo-dataset "$DEMO_DATASET" --recovery-dataset "$RECOVERY_DATASET" \
  --output "$MIXED_DATASET"
```

### 用混合数据做 Advantage-weighted BC

完成[训练环境设置](#gr00t-training-env)后，从 `FULLPASS_DIR` 中步数最大的 checkpoint 开始加权微调。

```bash
MIXED_DATASET=/home/GR00T-WholeBodyControl/outputs/lab100_dataset_mix_rule_recovery_td_advantage
FULLPASS_DIR=/home/Isaac-GR00T/outputs/lab100_10obj_dataset
BASE_CHECKPOINT=$(find "$FULLPASS_DIR" -maxdepth 1 -regextype posix-extended \
  -type d -regex '.*/checkpoint-[0-9]+' | sort -V | tail -n 1)
printf '起始模型 %s\n' "${BASE_CHECKPOINT:-未找到 checkpoint}"

test -n "$BASE_CHECKPOINT" &&
python -m gear_sonic.scripts.grail_finetune \
  --num-gpus 1 --global-batch-size 104 --dataloader-num-workers 2 \
  --max-steps 80000 --save-steps 5000 --episode-sampling-rate 1.0 --num-shards-per-epoch 338 \
  --base-model-path "$BASE_CHECKPOINT" --dataset-path "$MIXED_DATASET" \
  --embodiment-tag UNITREE_G1_SONIC \
  --shortest-image-edge 320 --crop-fraction 1.0 \
  --output-dir /home/Isaac-GR00T/outputs/lab100_10obj_recovery_weighted \
  --gradient-accumulation-steps 1 --random-rotation-angle 0 --advantage-weighted-sft \
  --inherit-checkpoint-normalization --constant-learning-rate 4e-5
```

- `--advantage-weighted-sft` 按动作块的 TD Advantage 加权训练损失。
- `--inherit-checkpoint-normalization` 沿用起始模型的归一化配置和统计量。
- `--constant-learning-rate` 固定学习率。
- `--output-dir` 可用作[阶段 5 异步推理](gr00t_simulation.md#gr00t-async-inference)的 `MODEL_DIR`。

