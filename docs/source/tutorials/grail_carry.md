# GRAIL 与 GR00T 实验室搬运任务

(grail-lab100)=
## 场景与任务

在 `gear_sonic/data/scene/100scene/` 准备 `1203_Lab100.usdz`、`load_scene.py` 和全部 `scene_*.json`。此目录受 Git 忽略，部署时需随项目单独同步。JPG 仅用于预览。可在带 OpenUSD 的环境中运行 `python gear_sonic/data/scene/100scene/load_scene.py 2` 检查场景 002。

每回合按种子从现有 JSON 中等概率抽取一个布局，允许重复。当前为 002～100 共 99 个。默认起始种子为 42，同一物体顺序和种子可复现布局与初始位姿。指定 `GRAIL_SEED` 可更换序列。

示范、训练、接管和同步、异步推理默认启用 [Lab100 域随机化](../../random.md)。在启动终端执行 `export GRAIL_RANDOMIZE=0` 可跑基准，`unset GRAIL_RANDOMIZE` 恢复默认。同种子下布局和初始位姿保持一致。实时仿真会在重置日志中记录回合采样参数。

SONIC 和 GRAIL 使用无噪声的本体观测，只有 GR00T 输入添加关节位置和重力方向噪声。首次安装时安装脚本会编译两个解码器。如需重新编译，在[仿真环境](../getting_started/grail_environment.md)中从仓库根目录执行以下命令。

```bash
cmake --build gear_sonic_deploy/build --target grail_offline_decoder g1_deploy_onnx_ref --parallel 3
```

物体在木桌的蓝色净空区内随机生成，其完整轮廓距机器人侧桌沿 3～8 cm。机器人面向物体，在水平半径 1.85 m、相对桌面外法线 −45°～+45° 的圆弧上均匀采样，只接受满足通道净空的角度。0° 位于物体正前方。

| 目标 | 释放点基准 | 局部偏移 (X, Y, Z)，单位 m | 离地高度 |
| --- | --- | --- | --- |
| 红桶 | 桶口中心 | (0, 0, 0.20) | 0.855 m |
| 椅上灰箱 | 箱口中心 | (0.14, 0, 0.11) | 0.816 m |
| 折叠桌 | 桌面中心 | (0.14, 0, 0.16) | 0.887 m |

局部 +X 朝向来路。初始化时假设机器人正对木桌，以抓取物体中心为起点，计算到释放点的水平最短转角。正角左转，负角右转，正后方固定左转。提示词按估计角度的绝对值分档，分界为 30°、90°、140°、160°、175°，不写角度数字。整回合提示词保持不变。

抓稳后首次进入 `playback` 时，按实时骨盆位置和朝向在预定方向内修正一次 sparse command。目标跨过正后方时按原方向转 180°。重新抓握可再次修正。轨迹中的 `reset.turn_angle` 是预估角，`turns` 记录每次修正的控制步、骨盆位置、朝向和指令角，角度单位为弧度。

Isaac Sim 渲染完整布局。MuJoCo 除机器人外保留地面、抓取木桌面、抓取物体和本回合终点的碰撞。红桶、灰箱保留开口和底面，折叠桌仅加载桌板。机器人和物体均可与终点接触。成功仍按物体到释放点的最小距离小于 0.2 m 判定，最终落点需另行检查。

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
  --task-name lab_carry --episodes-per-object 70 --no-3dgs
```

仿真和 GRAIL 策略在独立进程中交换观测与动作。Decoder 就绪后，在它的窗口按 **`]`**，再按 **Enter** 开始。Isaac 和 MuJoCo 相机窗口显示执行画面，仿真窗口显示 Reward、Value 和 TD Advantage。

本例从 `10obj` 读取 10 个物体，各完成 70 回合，共 700 回合。每个物体跑满配额后换到下一个，仿真跑完即退出。回合顺序按资产名排序，种子从 42 开始逐回合递增，与[离线采集示例](grail_offline.md#grail-demo-train)一致。跌倒会结束当前回合并计入配额，手动重置会重跑当前配额。用 `OBJECT_KEY` 可选择起始物体，用 `CHECKPOINT` 可指定 GRAIL 权重。

| 参数 | 用途 |
|---|---|
| `--object-asset-dir` | 资产目录。采集自动使用目录内的 `object_obj/` 预转换资产。 |
| `--object-format` | `usd` 从原始 USD 枚举，`obj` 从预转换目录枚举。仿真仍需要该物体的 BPS、预转换 OBJ 和 Isaac 使用的原始 USD。 |
| `--task-name` | `lab_carry` 根据物体名称、转向和实际终点生成英文指令。`throw_trash_into_bin` 也是该任务的别名。 |
| `--no-3dgs` | 可省略，两种写法均加载完整 USDZ 与本回合布局。 |

完成回合的 `episode_end` 记录写入 `outputs/grail-episodes.jsonl`，其中包含场景编号、目标、任务、种子、结束原因和结果。仿真日志写入 `outputs/grail-simulation.log`。仿真、Policy 和 Decoder 窗口可按 **Ctrl+C** 退出，相机窗口按 **Q**。

直接运行启动脚本时，默认从 `1600obj` 的皂液瓶开始持续轮换。水蜜桃瓶示例可用 `run_grail_carry_peach_bottle.sh` 启动，也支持 `--no-3dgs`。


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
