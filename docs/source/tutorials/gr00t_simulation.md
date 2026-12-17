# GR00T 实验室搬运任务采集与在线推理

先准备[实验室布局和物体资产](grail_carry.md#grail-lab100)。同步与异步模式每回合只选一次布局，模型输入、MP4 和实时预览使用相同的 Isaac 画面。推理请求中的 prompt 按抓取物体、转向程度和终点生成，例如 `Pick up the apple from the table, turn sharply back to the left, and release it above the red bin.` GR00T 直接预测动作，抓稳后修正的 sparse command 用于 GRAIL 控制、评分及接管。

(gr00t-sync-collect)=
## 3. GR00T 离线同步推理、采集与评分

(gr00t-policy-server)=
### 启动策略服务

在本机开两个终端，分别登录同一[仿真容器](../getting_started/grail_environment.md)。

```bash
GR00T_CONTAINER=yuguanchao_gr00t_sim1
ssh -t -p 9980 yuguanchao@zz.irmv.top \
  "docker exec -it -w /home/GR00T-WholeBodyControl $GR00T_CONTAINER bash"
```

`GR00T_CONTAINER` 常规采集用 `yuguanchao_gr00t_sim1`，10 物体评测用 `yuguanchao_gr00t_sim0`。

在策略终端启动服务，看到 `Server ready` 后保持运行。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate gr00t-n17
MODEL_DIR=/home/Isaac-GR00T/outputs/lab100_10obj_dataset

python -u -m gear_sonic.scripts.run_gr00t_server \
  --gr00t-repo /home/Isaac-GR00T --model-dir "$MODEL_DIR" --device cuda:0 --port 5550 --compile
```

`MODEL_DIR` 指向训练输出或具体的 `checkpoint-*`，切换模型时用新路径重启服务。

### 同步采集回合

在采集终端用相同的 `MODEL_DIR` 并行采集 500 回合，结束后自动导出到 `$RUN_DIR/dataset/`。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate gr00t-sim
MODEL_DIR=/home/Isaac-GR00T/outputs/lab100_10obj_dataset
RUN_DIR="outputs/gr00t_rollouts/$(date +%Y%m%d_%H%M%S)-$$"

POLICY_BACKEND=gr00t MODEL_DIR="$MODEL_DIR" OUTPUT_DIR="$RUN_DIR" \
  bash gear_sonic/scripts/run_grail_carry.sh --cycle-objects --inference-mode sync --num-envs 4
```

- `--inference-mode sync` 每 10 个控制步暂停仿真，等待新动作。
- `--cycle-objects` 轮换物体，`--num-envs 4` 开启四路并行，去掉两项可试跑单回合。
- `--no-3dgs` 可以省略，默认渲染完整实验室。每回合的 `episode.json` 中 `reset.layout` 与对应的 `render.json` 中 `layout` 应一致。

(gr00t-10obj-eval)=
### 10 个物体的 checkpoint 同步评测

先[预约 GPU0 至少 3 小时](hpc_gpu_reservation.md)，在两个终端设置相同的 checkpoint 并启动策略服务，再在 `gr00t-sim` 中评测 100 回合。

```bash
STEP=10000
MODEL_DIR=/home/Isaac-GR00T/outputs/lab100_10obj_dataset/checkpoint-$STEP
ASSETS=gear_sonic/data/grail/10obj
RUN_DIR="outputs/lab100_10obj_eval/checkpoint-$STEP/sync"

POLICY_BACKEND=gr00t MODEL_DIR="$MODEL_DIR" OUTPUT_DIR="$RUN_DIR" \
  bash gear_sonic/scripts/run_grail_carry.sh \
  --inference-mode sync --num-envs 4 --object-asset-dir "$ASSETS" \
  --all-objects --expected-objects 10 --episodes-per-object 10 --seed 20261202 --no-3dgs
```

- `--all-objects` 遍历资产目录，`--expected-objects 10` 校验数量，`--episodes-per-object 10` 指定每个物体的回合数。
- `--seed` 设置起始种子，跨 checkpoint 比较时保持一致。

#### 按固定清单评测

沿用上方的 `ASSETS`，生成避开示范种子和已记录初始位置的评测清单。

```bash
DEMO_DATASET=outputs/lab100_10obj_dataset
MANIFEST=outputs/lab100_10obj_eval/episodes.json

python -m gear_sonic.scripts.build_gr00t_episode_manifest \
  --dataset "$DEMO_DATASET" --object-asset-dir "$ASSETS" \
  --episodes-per-object 10 --seed 20261202 --output "$MANIFEST"
```

清单会冻结场景编号、布局摘要、初始化位姿、释放点和提示词。首次运行时将 `RUN_DIR` 设为新目录，按同一份清单评测各 checkpoint。

```bash
POLICY_BACKEND=gr00t MODEL_DIR="$MODEL_DIR" OUTPUT_DIR="$RUN_DIR" \
  bash gear_sonic/scripts/run_grail_carry.sh \
  --inference-mode sync --num-envs 4 --object-asset-dir "$ASSETS" \
  --episode-manifest "$MANIFEST" --expected-objects 10 --no-3dgs
```

`--resume` 续跑时须保持清单、checkpoint、运行目录和渲染参数一致。

### 离线评分与处理

对 `RUN_DIR` 中的轨迹逐步评分，将首次接管建议写入 `gr00t_reward_value_scores/episodes.jsonl`，供[阶段 4 接管](grail_offline.md#gr00t-recovery-train)使用。

```bash
python -m gear_sonic.scripts.score_grail_rollouts \
  --traces "$RUN_DIR/traces" \
  --output "$RUN_DIR/gr00t_reward_value_scores" --workers 8 --resume
```

根据评分生成曲线和接管帧截图。

```bash
python -m gear_sonic.scripts.visualize_grail_scores \
  --traces "$RUN_DIR/traces" --value-scores "$RUN_DIR/gr00t_reward_value_scores" \
  --output "$RUN_DIR/gr00t_reward_value_plots"
```

用 `--labels all` 将成功和失败回合补导到新目录。

```bash
python -m gear_sonic.scripts.grail_offline export \
  --traces "$RUN_DIR/traces" --renders "$RUN_DIR/renders" \
  --output "$RUN_DIR/dataset_reexport" --labels all
```

(gr00t-async-inference)=
## 5. GR00T 在线异步推理

### 启动在线仿真

用同一 `MODEL_DIR` [启动策略服务](#gr00t-policy-server)，再在仿真终端运行异步推理并发布实时画面。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate gr00t-sim
MODEL_DIR=/home/Isaac-GR00T/outputs/lab100_10obj_recovery_weighted

POLICY_BACKEND=gr00t MODEL_DIR="$MODEL_DIR" \
  bash gear_sonic/scripts/run_grail_carry.sh --cycle-objects --inference-mode async
```

`--inference-mode async` 在执行当前动作时请求下一批动作，按 **Ctrl+C** 停止并导出已完成回合。

沿用[同步评测](#gr00t-10obj-eval)的 `STEP`、`MODEL_DIR`、`ASSETS` 和种子，在单环境中异步评测 100 回合。

```bash
POLICY_BACKEND=gr00t MODEL_DIR="$MODEL_DIR" \
  OUTPUT_DIR="outputs/lab100_10obj_eval/checkpoint-$STEP/async" \
  bash gear_sonic/scripts/run_grail_carry.sh \
  --inference-mode async --object-asset-dir "$ASSETS" \
  --all-objects --expected-objects 10 --episodes-per-object 10 --seed 20261202 --no-3dgs
```

### 从本机看实时画面

仿真开始监听 `5555` 后，将 `GR00T_CONTAINER` 设为仿真容器，在本机建立并保持 SSH 隧道。

```bash
TARGET=yuguanchao@zz.irmv.top
GR00T_CONTAINER=yuguanchao_gr00t_sim1
CONTAINER_IP=$(ssh -p 9980 "$TARGET" \
  "docker inspect -f '{{(index .NetworkSettings.Networks \"bridge\").IPAddress}}' $GR00T_CONTAINER")
test -n "$CONTAINER_IP" && ssh -p 9980 -N -o ExitOnForwardFailure=yes \
  -L "127.0.0.1:15555:$CONTAINER_IP:5555" "$TARGET"
```

另开本机终端，在仓库根目录启动查看器，按 **Q** 退出。

```bash
conda activate gr00t-sim
python -m gear_sonic.scripts.run_camera_viewer \
  --h264 --camera-host 127.0.0.1 --camera-port 15555
```
