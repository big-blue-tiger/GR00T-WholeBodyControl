# yuguanchao_gr00t_sim0 环境快照

采集于 2026-12-17 00:47 起（北京时间），通过 SSH 读取运行中的 Docker 容器。两套环境均成功导入 PyTorch，`torch.cuda.is_available()` 返回 True，设备数均为 1。未运行完整仿真、渲染或模型推理。

**运行项目时请注意工作目录。** Docker 默认进入 `/home/GR00T-WholeBodyControl`，两个 Python 启动脚本会自动切换到 `/opt/gr00t-workspace` 下的源码副本。修改挂载仓库后，请确认运行入口实际加载的文件。

## 连接与使用

在本地连接服务器，然后在服务器终端运行后续命令。

```bash
ssh -p 9980 yuguanchao@zz.irmv.top
```

以下命令分别验证仿真和 N1.7 环境。启动脚本会加载 Conda 并激活对应环境。

```bash
docker exec yuguanchao_gr00t_sim0 gr00t-sim-python -B -c 'import torch, os; print(os.getcwd(), torch.__version__, torch.cuda.is_available())'
docker exec yuguanchao_gr00t_sim0 gr00t-n17-python -B -c 'import torch, os; print(os.getcwd(), torch.__version__, torch.cuda.is_available())'
```

如需交互式调试仿真，在服务器执行第一行，进入容器后执行其余两行。调试 N1.7 时将目录名改为 `Isaac-GR00T`，环境名改为 `gr00t-n17`。

```bash
docker exec -it -w /opt/gr00t-workspace/GR00T-WholeBodyControl yuguanchao_gr00t_sim0 bash
source /opt/conda/etc/profile.d/conda.sh
conda activate gr00t-sim
```

## 容器与硬件

| 项目 | 实测配置 |
|---|---|
| 容器 | `edda794ae70d`，运行中，root，`/bin/bash` |
| 镜像引用 | `sha256:cf79f1f163c832a54dc18852ba563bece7779f477dd52885ad452bdf3d498670` |
| 系统 | Ubuntu 22.04.5 LTS，Linux 5.19.0-32-generic，x86_64 |
| CPU | Intel Xeon Gold 6330 @ 2.00 GHz，2 路 × 28 核 × 2 线程，共 112 逻辑 CPU |
| 内存 | 容器可见 188 GiB，Swap 63 GiB。当前 cgroup 的 cpu.max 和 memory.max 均未设限 |
| Docker | bridge 网络，private IPC，非特权模式，/dev/shm 64 GiB |
| GPU | Docker DeviceIDs 为 `["0"]`，容器内 cuda:0，NVIDIA GeForce RTX 4090，驱动报告 49140 MiB |
| 驱动 | NVIDIA 570.172.08，nvidia-smi 显示支持 CUDA 12.8 |
| 根文件系统 | overlay 共 3.5 T，采集时可用 418 G，使用率 88% |

**存储提醒**：两个读写挂载共享同一个 15 T 文件系统（/dev/sda1），采集时已使用 99%，剩余 243 G。大规模生成数据前建议重新检查可用量。

| 宿主机目录 | 容器目录 |
|---|---|
| `/home/yuguanchao/data0` | `/home` |
| `/data0/dataset` | `/data` |

## Python 与仿真组件

Conda 25.7.0 安装在 `/opt/conda`，各环境的解释器位于 `/opt/conda/envs/<环境名>/bin/python`。普通非交互式登录 shell 中的默认 PATH 未包含 Conda 和 nvcc。

| 项目 | gr00t-sim | gr00t-n17 |
|---|---|---|
| 启动入口 | `/usr/local/bin/gr00t-sim-python` | `/usr/local/bin/gr00t-n17-python` |
| 启动目录 | `/opt/gr00t-workspace/GR00T-WholeBodyControl` | `/opt/gr00t-workspace/Isaac-GR00T` |
| Python | 3.11.18 | 3.12.16 |
| PyTorch | 2.7.0+cu128 | 2.9.0+cu128 |
| torch.version.cuda | 12.8 | 12.8 |
| cuDNN（PyTorch 返回值） | 90701 | 91002 |
| torchvision | 0.22.0+cu128 | 0.24.0+cu128 |
| torchcodec | 0.3.0 | 0.8.0 |
| NumPy | 1.26.0 | 1.26.4 |
| transformers | 4.57.3 | 4.57.3 |
| 其他组件 | MuJoCo 3.17.0，pin 2.7.0，CycloneDDS 0.10.2，unitree_sdk2py 1.0.1 | gr00t 0.1.0，flash_attn 2.8.3，tensorrt_cu12 10.15.1.29 |

- Isaac Sim 的 `/isaac-sim/VERSION` 为 `5.0.0-rc.45+release.23960.184afb15.gl`。
- 原生库包括 `/opt/cuda/lib64/libcudart.so.12`、`/opt/tensorrt/lib/libnvinfer.so.10` 和 `/opt/onnxruntime/lib/libonnxruntime.so.1.16.3`。
- GCC 11.4.0，CMake 3.22.1。仿真环境的 `CUDA_HOME=/opt/cuda` 下没有 bin/nvcc。单独验证的编译器为 `/home/toolchains/cuda_nvcc-linux-x86_64-12.8.93-archive/bin/nvcc`，版本 V12.8.93。

### 关键环境变量

| 范围 | 变量及取值 |
|---|---|
| 容器 | `NVIDIA_VISIBLE_DEVICES=all`，`NVIDIA_DRIVER_CAPABILITIES=all`，`ACCEPT_EULA=Y` |
| 两个启动入口 | `VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json`，`HF_HOME=/opt/gr00t-cache/huggingface` |
| gr00t-sim | `ISAAC_PATH=/isaac-sim`，`CUDA_HOME=/opt/cuda`，`CYCLONEDDS_HOME=/opt/cyclonedds` |
| gr00t-n17 | `GR00T_N17_ROOT=/opt/gr00t-workspace/Isaac-GR00T` |

## 挂载仓库与安装记录

| 挂载仓库 | 分支 | HEAD |
|---|---|---|
| /home/GR00T-WholeBodyControl | main | `62c0ad6fd089a5d6de7a43ded2c599344592d2c0` |
| /home/GRAIL | sparse_command | `5b06607da4cc2a7b7995fbd866f5142d56f40e2b` |
| /home/Isaac-GR00T | main | `9c7e746b2cd37a810070a98ef41d290a07e806c2` |
| /home/gauss_gym | main | `e3bb869807bf792a12f092381ab8ab8306aeef16` |

上表只记录挂载仓库的 HEAD，未核对未提交改动。两个启动目录均无 .git，无法据此确认副本版本。`/opt/gr00t-workspace/GRAIL` 指向 `/home/GRAIL`。

`/opt/gr00t-setup` 保存安装脚本、历史依赖清单和日志，`/opt/gr00t-validation` 保存历史验证结果。旧 README 标注的是 sim3 和 GPU 3，当前 sim0 的 GPU 配置以 docker inspect 和运行时检测为准。

## 依赖检查

通过两个启动入口运行 `python -m pip check`。gr00t-sim 报告 18 项缺失依赖和 8 项版本冲突，gr00t-n17 报告缺少 DeepSpeed。以下为 Python 包元数据检查结果，具体功能是否受影响需结合运行路径判断。本次未安装或修改依赖。

<details>
<summary>gr00t-sim 的 26 项检查结果</summary>

```text
nvidia-srl-usd-to-urdf 1.0.1 requires usd-core, which is not installed.
nvidia-srl-usd 1.0.0 requires usd-core, which is not installed.
plotly 5.3.1 requires tenacity, which is not installed.
selenium 4.14.0 requires trio, which is not installed.
selenium 4.14.0 requires trio-websocket, which is not installed.
torch 2.7.0+cu128 requires triton, which is not installed.
msal 1.23.0 requires pyjwt, which is not installed.
lerobot 0.1.0 requires cmake, which is not installed.
lerobot 0.1.0 requires diffusers, which is not installed.
lerobot 0.1.0 requires flask, which is not installed.
lerobot 0.1.0 requires gdown, which is not installed.
lerobot 0.1.0 requires gymnasium, which is not installed.
lerobot 0.1.0 requires h5py, which is not installed.
lerobot 0.1.0 requires pymunk, which is not installed.
lerobot 0.1.0 requires pynput, which is not installed.
lerobot 0.1.0 requires rerun-sdk, which is not installed.
lerobot 0.1.0 requires wandb, which is not installed.
lerobot 0.1.0 requires zarr, which is not installed.
nvidia-srl-usd-to-urdf 1.0.1 has requirement lxml<5.0.0,>=4.9.2, but you have lxml 5.4.0.
nvidia-srl-base 1.3.0 has requirement docstring-parser==0.16, but you have docstring-parser 0.18.0.
osqp 0.6.5 has requirement scipy<1.12.0,>=0.13.2, but you have scipy 1.15.3.
msal 1.23.0 has requirement cryptography<44,>=0.6, but you have cryptography 44.0.0.
boto3 1.36.1 has requirement s3transfer<0.12.0,>=0.11.0, but you have s3transfer 0.6.1.
lerobot 0.1.0 has requirement packaging>=24.2, but you have packaging 23.0.
lerobot 0.1.0 has requirement torch<2.7,>=2.2.1, but you have torch 2.7.0+cu128.
lerobot 0.1.0 has requirement torchcodec==0.2.1; sys_platform != "win32" and (sys_platform != "linux" or platform_machine != "aarch64" and platform_machine != "arm64" and platform_machine != "armv7l") and (sys_platform != "darwin" or platform_machine != "x86_64"), but you have torchcodec 0.3.0.
```

</details>

```text
gr00t 0.1.0 requires deepspeed, which is not installed.
```

## 附录 · Python 包版本

通过各启动入口使用 importlib.metadata.distributions() 读取当前可见的包名和版本，按名称与版本组合去重。清单不包含安装来源、构建参数或全部系统库，不能单独用于完整复现容器。

<details>
<summary>gr00t-sim（198 条）</summary>

```text
absl-py==2.5.1
aiodns==3.1.1
aiofiles==23.2.1
aiohappyeyeballs==2.4.4
aiohttp==3.11.11
aioitertools==0.11.0
aiosignal==1.3.2
annotated-types==0.7.0
antlr4-python3-runtime==4.9.3
anyio==4.9.0
asteval==1.0.6
async-timeout==5.0.1
attrs==25.1.0
av==14.2.0
azure-core==1.28.0
azure-identity==1.13.0
azure-storage-blob==12.17.0
boto3==1.36.1
botocore==1.36.1
certifi==2025.4.26
cffi==1.17.1
charset-normalizer==3.3.2
click==8.1.7
cloudpickle==3.1.2
cmeel-assimp==5.4.3.1
cmeel-boost==1.83.0
cmeel-console-bridge==1.0.2.3
cmeel-octomap==1.10.0
cmeel-qhull==8.0.2.1
cmeel-tinyxml==2.6.2.3
cmeel-urdfdom==3.1.1.1
cmeel-zlib==1.3.2
cmeel==0.62.0
construct==2.10.68
contourpy==1.3.1
coverage==7.4.4
cryptography==44.0.0
cycler==0.11.0
cyclonedds==0.10.2
datasets==3.6.0
deepdiff==7.0.1
dill==0.3.8
docstring_parser==0.18.0
draccus==0.10.0
easydict==1.13
eigenpy==3.5.1
einops==0.8.1
etils==1.15.0
fastapi==0.115.7
filelock==3.13.1
fonttools==4.55.3
frozenlist==1.5.0
fsspec==2024.6.1
glfw==2.11.0
gunicorn==23.0.0
h11==0.16.0
hf-xet==1.8.0
hpp-fcl==2.4.4
httptools==0.6.1
huggingface-hub==0.36.0
idna-ssl==1.1.0
idna==3.10
imageio==2.37.0
iniconfig==2.3.1
isodate==0.6.1
Jinja2==3.1.4
Jinja2==3.1.6
jmespath==1.0.1
joblib==1.6.0
jsonlines==4.0.0
kiwisolver==1.4.4
lerobot==0.1.0
llvmlite==0.42.0
loguru==0.7.3
lxml==5.4.0
markdown-it-py==4.2.0
MarkupSafe==2.1.3
MarkupSafe==3.0.2
matplotlib==3.10.3
mdurl==0.1.2
mergedeep==1.3.4
mpmath==1.3.0
msal-extensions==1.0.0
msal==1.23.0
msgpack-numpy==0.4.8
msgpack==1.2.4
mujoco==3.17.0
multidict==6.1.0
multiprocess==0.70.16
mypy_extensions==1.2.0
nest-asyncio==1.5.6
networkx==3.3
numba==0.59.1
numpy-quaternion==2023.0.3
numpy==1.26.0
nvidia-cublas-cu12==12.8.3.14
nvidia-cuda-cupti-cu12==12.8.57
nvidia-cuda-nvrtc-cu12==12.8.61
nvidia-cuda-runtime-cu12==12.8.57
nvidia-cudnn-cu12==9.7.1.26
nvidia-cufft-cu12==11.3.3.41
nvidia-cufile-cu12==1.13.0.11
nvidia-curand-cu12==10.3.9.55
nvidia-cusolver-cu12==11.7.2.55
nvidia-cusparse-cu12==12.5.7.53
nvidia-cusparselt-cu12==0.6.3
nvidia-lula-no-cuda==0.10.1
nvidia-nccl-cu12==2.26.2
nvidia-nvjitlink-cu12==12.8.61
nvidia-nvtx-cu12==12.8.55
nvidia-srl-base==1.3.0
nvidia-srl-math==1.0.0
nvidia-srl-usd-to-urdf==1.0.1
nvidia-srl-usd==1.0.0
nvsmi==0.4.2
oauthlib==3.2.2
omegaconf==2.3.0
opencv-python-headless==4.11.0.86
opencv-python==4.11.0.86
ordered-set==4.1.0
osqp==0.6.5
packaging==23.0
packaging==26.3
pandas==2.2.3
pillow==11.2.1
pin==2.7.0
Pint==0.20.1
pip==26.2.2
plotly==5.3.1
pluggy==1.7.0
portalocker==2.7.0
propcache==0.2.1
psutil==5.9.8
pyarrow==19.0.1
pycares==4.8.0
pycparser==2.22
pydantic_core==2.33.2
pydantic==2.11.5
Pygments==2.21.0
PyOpenGL==3.1.10
pyparsing==3.0.9
pyperclip==1.8.0
pypng==0.20220715.0
pytest==9.1.1
python-dateutil==2.9.0.post0
python-multipart==0.0.20
pytz==2024.1
pyyaml-include==1.4.1
PyYAML==6.0.2
pyzmq==27.2.0
qdldl==0.1.7.post1
qrcode==7.4.2
regex==2026.11.7
requests-oauthlib==1.3.1
requests==2.32.3
rich-click==1.9.9
rich==15.0.0
Rtree==1.3.0
s3transfer==0.6.1
safetensors==0.8.0
scipy==1.15.3
selenium==4.14.0
sentry-sdk==2.29.1
setuptools-scm==8.2.0
setuptools==80.10.2
shtab==1.13.0
six==1.17.0
sniffio==1.3.1
starlette==0.45.3
sympy==1.13.3
termcolor==3.3.0
tokenizers==0.22.2
toml==0.10.2
torch==2.7.0+cu128
torchaudio==2.7.0+cu128
torchcodec==0.3.0
torchvision==0.22.0+cu128
tornado==6.5
tqdm==4.70.1
transformers==4.57.3
trimesh==4.5.1
typeguard==4.4.2
typing_extensions==4.10.0
typing_extensions==4.12.2
typing-inspect==0.9.0
typing-inspection==0.4.1
tyro==0.9.13
tzdata==2026.6
unitree_sdk2py==1.0.1
urllib3==2.4.0
uvicorn==0.29.0
watchdog==4.0.0
websockets==17.4
wheel==0.45.1
wrapt==1.16.0
xxhash==4.0.2
yarl==1.18.3
zipp==4.1.2
```

</details>

<details>
<summary>gr00t-n17（141 条）</summary>

```text
absl-py==2.5.1
accelerate==1.15.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
albucore==0.0.17
albumentations==1.4.18
annotated-types==0.8.0
antlr4-python3-runtime==4.9.3
attrs==26.1.0
bitsandbytes==0.50.2
certifi==2026.10.23
cffi==2.1.1
charset-normalizer==3.5.2
click==8.1.8
cloudpickle==3.1.2
contourpy==1.3.3
cryptography==50.0.2
cycler==0.12.1
datasets==3.6.0
diffusers==0.35.1
dill==0.3.8
dm-tree==0.1.10
docstring_parser==0.18.0
einops==0.8.1
eval_type_backport==0.4.0
Farama-Notifications==0.0.6
filelock==4.2.9
flash_attn==2.8.3
fonttools==4.68.0
frozenlist==1.8.0
fsspec==2025.3.0
gitdb==4.0.12
GitPython==3.1.50
gr00t==0.1.0
gymnasium==1.2.2
hf-xet==1.8.0
hjson==3.1.0
huggingface-hub==0.36.0
idna==3.20
ImageIO==2.38.1
importlib_metadata==10.1.0
iniconfig==2.3.1
Jinja2==3.1.6
jsonlines==4.0.0
kiwisolver==1.5.1
lazy-loader==0.6
lmdb==1.7.5
markdown-it-py==4.2.0
MarkupSafe==3.0.4
matplotlib==3.10.1
mdurl==0.1.2
ml_dtypes==0.5.4
mpmath==1.3.0
msgpack-numpy==0.4.8
msgpack==1.1.0
multidict==7.2.1
multiprocess==0.70.16
networkx==3.7
ninja==1.13.2
numpy==1.26.4
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvcc-cu12==12.8.93
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.5
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.3.20
nvidia-nvtx-cu12==12.8.90
omegaconf==2.3.0
onnx-ir==1.1.0
onnx==1.23.2
onnxscript==0.7.2
opencv-python-headless==4.11.0.86
packaging==26.3
pandas==2.2.3
peft==0.17.1
pillow==11.2.1
pip==26.2.2
platformdirs==4.14.5
pluggy==1.7.0
propcache==0.5.4
protobuf==6.33.6
psutil==7.2.2
py-cpuinfo==9.0.0
pyarrow==19.0.1
pycparser==3.12
pydantic_core==2.50.4
pydantic==2.14.3
Pygments==2.21.0
pyparsing==3.3.3
pytest==9.2.0
python-dateutil==4.0.0
pytz==2026.6
PyYAML==6.0.3
pyzmq==27.0.1
regex==2026.11.7
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scikit-image==0.26.0
scipy==1.15.3
sentry-sdk==2.74.0
setuptools==84.2.1
shtab==1.13.0
smmap==5.0.3
sympy==1.14.0
tensorrt_cu12_bindings==10.15.1.29
tensorrt_cu12_libs==10.15.1.29
tensorrt_cu12==10.15.1.29
termcolor==3.2.0
tifffile==2026.3.3
tokenizers==0.22.2
torch==2.9.0+cu128
torchcodec==0.8.0
torchvision==0.24.0+cu128
tqdm==4.70.1
transformers==4.57.3
trimesh==4.5.1
triton==3.5.0
typeguard==4.6.0
typing_extensions==4.16.0
typing-inspection==0.4.5
tyro==0.9.17
tzdata==2026.6
urllib3==2.8.0
usd-core==26.11
wandb==0.23.0
wheel==0.48.0
wrapt==2.5.2
xxhash==4.0.2
yarl==1.25.1
zipp==4.1.2
```

</details>
