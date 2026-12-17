# Gemini 336L 真机部署与验收

G1 红桶任务使用单路 `ego_view`。仿真、训练数据和真机策略都接收 **512×320 全幅 RGB**。图像数组为 `uint8 [320, 512, 3]`，单帧送入策略时为 `[1, 1, 320, 512, 3]`。

| 环节 | 处理方式 |
| --- | --- |
| Isaac / MuJoCo | 直接渲染 512×320，按像素中心做一次横向投影校正，保留 94°×68° 标称视场 |
| 真机 | USB 3 采集 1280×800 MJPEG，60 Hz。解码后用 `INTER_AREA` 一次缩到 512×320，转为 RGB。发布目标为 50 Hz |
| GR00T N1.7 | 短边 320，裁切比例 1.0，关闭补边和旋转。只在训练时使用颜色增强 |
| Qwen | 16×16 像素分块，单帧 `image_grid_thw = [1, 20, 32]`，2×2 合并后为 160 个视觉 token |

### 1. 核对安装和内参

- 默认使用 R34 USB 支架和 MJCF 的 −54 mm 头部基准。光心相对 `torso_link` 约为 `(106.95, 23.78, 415.99) mm`，向下俯视 47.61°。以实际支架为准，避免额外叠加 USD 的 10 mm 高度差。
- 标称针孔内参为 `fx=238.7239, fy=237.2098, cx=255.5, cy=159.5`，坐标原点在左上角像素中心。真机驱动只做等比缩放，未应用出厂畸变校正。仿真的横向校正用于补偿渲染器的方形像素假设，真机无需重复执行。
- 先让机器人静止，在相同关节姿态下对照仿真和实拍的桌边、右手拇指、物体与桶口。若有系统性偏差，核对支架、设备序列号和当前彩色流的出厂 K/D。原始焦距乘 0.4，主点按 `(c + 0.5) × 0.4 − 0.5` 换算。检查设备是否已经去畸变。

### 2. 启动真机相机

在相机主机的仓库根目录执行。首次使用可创建独立环境，已有相机环境可只补装 Orbbec SDK。先按 [Orbbec SDK v2](https://github.com/orbbec/pyorbbecsdk/tree/v2-main) 配好 USB 访问权限。

```bash
python3.11 -m venv .venv_336l
source .venv_336l/bin/activate
python -m pip install pyorbbecsdk2==2.1.3 numpy opencv-python pyzmq msgpack msgpack-numpy tyro
python -m gear_sonic.camera.composed_camera \
  --ego-view-camera gemini336l --fps 50 --queue-size 1 --port 5555
```

多台相机时追加 `--ego-view-device-id 序列号`。驱动要求 1280×800 MJPEG 60 Hz。若启动失败，先检查 USB 带宽、设备占用、权限和可用彩色流规格。相机服务监听所有网卡，只在可信网络使用，避免其他相机服务占用同一端口。

在工作站仓库根目录另开终端预览。跨机时将 `127.0.0.1` 换成相机主机地址，或使用已建立的端口转发。

```bash
conda activate gr00t-sim
python -m gear_sonic.scripts.run_camera_viewer \
  --camera-host 127.0.0.1 --camera-port 5555 --fps 50
```

检查红蓝通道、左右方向和四边视野。真机推理客户端沿用同一组 `--camera-host` 和 `--camera-port`。5555 传相机帧，5550 为默认策略端口。相机端已完成缩放，客户端直接传递 RGB。旧参考包的 `live336.py` 和 `install_n17.py` 针对 640×400，当前流程无需执行。

### 3. 训练与部署同一份处理器

同步本仓库和相邻的 `Isaac-GR00T` 仓库。训练环境实际导入的 `gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py` 必须包含 `from_pretrained()` 对短边和裁切比例的覆盖逻辑。自动训练循环已传入参数，手动微调见[离线教程](source/tutorials/grail_offline.md#gr00t-training-env)。

首次切换分辨率请用新实验目录。原 640×400 全幅 LeRobot 数据集可直接用于新微调，加载时等比缩小。保留旧数据集自身的尺寸元数据。旧版 640×480 数据的视场不同，建议从对应的 336L 模型和轨迹重新渲染。不同分辨率的视频不要直接拼成同一套固定尺寸的数据集。

训练启动后检查 `experiment_cfg/final_processor_config.json`。部署时将权重、处理器和归一化统计一起复制，重启策略服务。在策略主机上将 `MODEL_DIR` 设为实际加载的 checkpoint 目录，执行以下检查。

```bash
python - "$MODEL_DIR" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
path = root / "processor_config.json"
if not path.is_file():
    path = root / "processor" / path.name
p = json.loads(path.read_text())["processor_kwargs"]
expected = dict(shortest_image_edge=320, crop_fraction=1.0, letter_box_transform=False,
                random_rotation_angle=0, use_albumentations=True)
for key, value in expected.items():
    if p.get(key) != value:
        raise SystemExit(f"{path}: {key}={p.get(key)!r}, expected {value!r}")
print("512x320 OK", path)
PY
```

若服务提示旧 checkpoint 存在缩放或裁切，先确认模型目录与训练配置。直接改旧 checkpoint 的 JSON 无法补回训练时丢失的视野。

### 4. 接入控制前

1. 先只看画面，确认输入连续，机器人状态与图像时间戳使用同一时钟基准。跨机先同步时钟。60 Hz 取最新帧发布到 50 Hz 时，真实帧间隔会波动。
2. 在不下发动作的条件下记录图像采集、客户端接收、策略返回时间，检查重复帧、长时间无新帧和高延迟。客户端可能返回缓存画面，需按时间戳判断新鲜度。
3. 检查抓取、转身、释放时手与目标是否在视野内。确认断流和超时处理、急停及现场保护措施后，再按现有真机流程进行受控测试。
