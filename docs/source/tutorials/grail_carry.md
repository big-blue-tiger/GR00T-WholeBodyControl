# GRAIL 与 GR00T 红桶任务流程

| 阶段 | 工作 | 产物 |
| --- | --- | --- |
| 1 | [GRAIL 策略异步推理测试](#grail-async-test) | 实时画面和任务日志 |
| 2 | [GRAIL 生成示范并训练 GR00T](grail_offline.md#grail-demo-train) | LeRobot 示范数据和第一版 GR00T 模型 |
| 3 | [GR00T 离线同步推理、采集与评分](gr00t_simulation.md#gr00t-sync-collect) | 原始轨迹、视频、导出数据和接管建议 |
| 4 | [GRAIL 接管、重渲染与 GR00T 加权训练](grail_offline.md#gr00t-recovery-train) | 带 TD Advantage 的 LeRobot 数据和加权 BC 模型 |
| 5 | [GR00T 在线异步推理](gr00t_simulation.md#gr00t-async-inference) | 实时预览和回合录像 |

(grail-async-test)=
## 1. GRAIL 策略异步推理测试

配置 `gr00t-sim` 和实时 SONIC decoder。在 GNOME 桌面终端进入仓库根目录，加载运行环境后启动。[GRAIL 环境配置](../getting_started/grail_environment.md)

```bash
conda activate gr00t-sim
POLICY_BACKEND=grail DEVICE=cuda:0 bash gear_sonic/scripts/run_grail_carry.sh \
  --object-asset-dir gear_sonic/data/grail/10obj --object-format usd \
  --task-name throw_trash_into_bin --episodes-per-object 70 --no-3dgs
```

仿真和 GRAIL 策略在独立进程中交换观测与动作。Decoder 就绪后，在它的窗口按 **`]`**，再按 **Enter** 开始。Isaac 和 MuJoCo 相机窗口显示执行画面，仿真窗口显示 Reward、Value 和 TD Advantage。

本例从 `10obj` 读取 10 个物体，各完成 70 回合，共 700 回合。每个物体跑满配额后换到下一个，仿真跑完即退出。回合顺序按资产名排序，种子从 42 开始逐回合递增，与[离线采集示例](grail_offline.md#grail-demo-train)一致。跌倒会结束当前回合并计入配额，手动重置会重跑当前配额。用 `OBJECT_KEY` 可选择起始物体，用 `CHECKPOINT` 可指定 GRAIL 权重。

| 参数 | 用途 |
|---|---|
| `--object-asset-dir` | 资产目录。采集自动使用目录内的 `object_obj/` 预转换资产。 |
| `--object-format` | `usd` 从原始 USD 枚举，`obj` 从预转换目录枚举。仿真仍需要该物体的 BPS、预转换 OBJ 和 Isaac 使用的原始 USD。 |
| `--task-name` | 加载与离线采集共用的任务定义。`throw_trash_into_bin` 固定释放目标在红桶上方，并按回合生成包含物体名称和转向的 prompt，写入回合日志。 |
| `--no-3dgs` | Isaac 使用桌面和地面 mesh，并在红桶释放目标正下方显示约 **37 × 25 × 48 厘米**的贴地红色长方体。该模式可以省去 3DGS 背景资产。 |

完成回合的 `episode_end` 记录写入 `outputs/grail-episodes.jsonl`，其中包含任务、种子、结束原因和结果。仿真日志写入 `outputs/grail-simulation.log`。仿真、Policy 和 Decoder 窗口可按 **Ctrl+C** 退出，相机窗口按 **Q**。

直接运行启动脚本时，默认从 `1600obj` 的皂液瓶开始持续轮换。水蜜桃瓶示例可用 `run_grail_carry_peach_bottle.sh` 启动，也支持 `--no-3dgs`。

### 抓握失败恢复测试

```bash
POLICY_BACKEND=grail DEVICE=cuda:0 bash gear_sonic/scripts/run_grail_recovery.sh
```

启动方式相同。该测试在桌上物体附近随机放置手部，每 5 秒仿真时间重置。结果写入 `outputs/grail-recovery-episodes.jsonl`。从 GR00T 轨迹指定步接管的命令见[阶段 4](grail_offline.md#gr00t-recovery-train)。

验证 GRAIL 策略后，进入[阶段 2 生成训练数据](grail_offline.md#grail-demo-train)。

## 同步项目

```bash
rsync -avhP --no-owner --no-group -e 'ssh -p 9980' \
  --include='/gear_sonic_deploy/policy/***' \
  --exclude={'/.git/','/.agents/','/.codex/','/.aws/','/.venv*/','.env','/outputs/'} \
  --exclude={'__pycache__/','*.py[cod]','.cache/','.pytest_cache/','.mypy_cache/','.ruff_cache/','*.log'} \
  --exclude={'/gear_sonic_deploy/target/','/gear_sonic_deploy/build*/'} \
  --exclude='/gear_sonic/data/grail/1600obj/' \
  /home/tide/robot/GR00T-WholeBodyControl/ \
  yuguanchao@zz.irmv.top:/home/yuguanchao/data0/GR00T-WholeBodyControl/

rsync -avhP --no-owner --no-group -e 'ssh -p 9989' \
  --include='/gear_sonic_deploy/policy/***' \
  --exclude={'/.git/','/.agents/','/.codex/','/.aws/','/.venv*/','.env','/outputs/'} \
  --exclude={'__pycache__/','*.py[cod]','.cache/','.pytest_cache/','.mypy_cache/','.ruff_cache/','*.log'} \
  --exclude={'/gear_sonic_deploy/target/','/gear_sonic_deploy/build*/'} \
  --exclude='/gear_sonic/data/grail/1600obj/' \
  /home/tide/robot/GR00T-WholeBodyControl/ \
  cuixinru@202.120.37.249:/home/cuixinru/data0/GR00T-WholeBodyControl/
```
