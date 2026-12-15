我需要一个完整流程的自动化的训练推理恢复数据采集打分继续训练的程序
采用gear_sonic/data/grail/10obj的资产目录
1检查资产目录中是否存在distance_selection.json文件，如果不存在，运行抓取距离统计程序，每一个物体采集20个回合，统计右手拇指根关节到物体原点的平均距离，并选取平均距离最短的30%有效轨迹，生成distance_selection.json文件。
2运行GRAIL策略的从头开始的推理，每一个物体采集200条数据，并且要经过筛选，只保留成功且右手拇指根关节到物体原点的平均距离小于distance_selection.json对应物体的阈值的轨迹
3将筛选后的轨迹渲染为50fps的第一人称视频，并导出到新的LeRobot v2.1数据集目录
4用生成的数据集微调GR00T基础模型，采用104的batchsize，训练20k步，保存checkpoint
5使用训练好的GR00T模型进行同步推理评测，每个物体采集100回合，并将轨迹逐步评分
6同时采用基于评分接管和基于规则的接管两种方式接管；最后这两种接管的数据汇总到一起，只保留成功且右手拇指根关节到物体原点的平均距离小于distance_selection.json对应物体的阈值的轨迹
7将筛选后的接管数据打分td advantage（打分的具体逻辑为，轨迹在接管点之前的打分直接按照已有的td advantage打分逻辑进行打分，接管点之后的打分全部打为0分（即权重为1）），并将轨迹渲染为50fps的第一人称视频，导出到新的LeRobot v2.1数据集目录
8将本轮接管数据与已有训练数据合并。仅初始示范 D0 的 TD Advantage 全为 0。每轮接管数据 R1、R2、… 都保留步骤 7 的逐帧分段评分，后续合并时不再清零。使用 Advantage Weighted BC 微调 GR00T 模型，采用 104 的 batch size，训练 10k 步，保存 checkpoint。
9继续重复步骤5-8，直到达到总的训练步数要求（例如总共训练100k步），每次迭代都使用最新的GR00T模型进行同步推理评测和接管数据采集。

以上的流程的数据处理都要在同一个指定的目录下进行，保证所有的数据处理和模型的参数保存结构和命名都要清晰明确，及时删除冗余的数据和模型文件，避免占用过多的存储空间，生成一个统一的log日志来记录整个流程的执行情况,具体的目录组织形式为
outputs/grail_10obj_100k_dec14/
├── config.yaml                 # 全流程参数配置
├── state.json                  # 当前轮次、训练步数、执行阶段，支持断点续跑
├── pipeline.log                # 全流程统一日志
├── distance_selection.json     # 本次实验使用的距离阈值快照
│
├── datasets/                   # LeRobot v2.1 数据集
│   ├── demo/                   # 初始 GRAIL 示范数据
│   ├── recovery_01/            # 第1轮两种接管合并后的数据
│   ├── recovery_02/
│   ├── ...
│   └── recovery_08/
│
├── checkpoints/                # 按累计训练步数命名
│   ├── checkpoint-20000/       # 初始微调模型
│   ├── checkpoint-90000/       # 上一轮模型
│   ├── checkpoint-100000/      # 最新模型
│   └── latest -> checkpoint-100000
│
├── metrics/                    # 永久保留每轮统计结果
│   ├── distance.json           # 抓取距离统计
│   ├── demo.json               # 初始采集与筛选统计
│   ├── round_01.json           # 评测成功率、接管率、筛选数量等
│   ├── ...
│   └── summary.csv             # 所有轮次指标汇总
│
└── workspace/                  # 临时工作目录，完成后自动清理
    ├── eval/                   # GR00T 同步推理轨迹及逐步评分
    ├── recovery_score/         # 基于评分的接管轨迹
    ├── recovery_rules/         # 基于规则的接管轨迹
    ├── filtered/               # 合并筛选后的轨迹
    ├── scores/                 # TD Advantage 评分
    ├── renders/                # 50fps 第一人称视频
    └── mixed_dataset/          # 当前轮次汇总训练集


我需要一个完整流程的自动化的训练推理采集打分继续训练的程序
采用gear_sonic/data/grail/10obj的资产目录
1检查资产目录中是否存在distance_selection.json文件，如果不存在，运行抓取距离统计程序，每一个物体采集20个回合，统计右手拇指根关节到物体原点的平均距离，并选取平均距离最短的30%有效轨迹，生成distance_selection.json文件。
2运行GRAIL策略的从头开始的推理，每一个物体采集300条数据，并且要经过筛选，只保留成功且右手拇指根关节到物体原点的平均距离小于distance_selection.json对应物体的阈值的轨迹
3将筛选后的轨迹渲染为50fps的第一人称视频，并导出到新的LeRobot v2.1数据集目录
4用生成的数据集微调GR00T基础模型，采用104的batchsize，训练20k步，保存checkpoint
5使用训练好的GR00T模型进行同步推理评测，每个物体采集100回合
6用已有训练数据 微调 GR00T 模型，采用 104 的 batch size，训练 10k 步，保存 checkpoint。
7继续重复步骤5-7，直到达到总的训练步数要求（例如总共训练100k步），每次迭代都使用最新的GR00T模型进行同步推理评测和接管数据采集。

以上的流程的数据处理都要在同一个指定的目录下进行，保证所有的数据处理和模型的参数保存结构和命名都要清晰明确，及时删除冗余的数据和模型文件，避免占用过多的存储空间，生成一个统一的log日志来记录整个流程的执行情况,具体的目录组织形式为
outputs/grail_10obj_100k_dec14/
├── config.yaml                 # 全流程参数配置
├── state.json                  # 当前轮次、训练步数、执行阶段，支持断点续跑
├── pipeline.log                # 全流程统一日志
├── distance_selection.json     # 本次实验使用的距离阈值快照
│
├── datasets/                   # LeRobot v2.1 数据集
│   ├── demo/                   # 初始 GRAIL 示范数据
│   ├── recovery_01/            # 第1轮两种接管合并后的数据
│   ├── recovery_02/
│   ├── ...
│   └── recovery_08/
│
├── checkpoints/                # 按累计训练步数命名
│   ├── checkpoint-20000/       # 初始微调模型
│   ├── checkpoint-90000/       # 上一轮模型
│   ├── checkpoint-100000/      # 最新模型
│   └── latest -> checkpoint-100000
│
├── metrics/                    # 永久保留每轮统计结果
│   ├── distance.json           # 抓取距离统计
│   ├── demo.json               # 初始采集与筛选统计
│   ├── round_01.json           # 评测成功率、接管率、筛选数量等
│   ├── ...
│   └── summary.csv             # 所有轮次指标汇总
│
└── workspace/                  # 临时工作目录，完成后自动清理
    ├── eval/                   # GR00T 同步推理轨迹及逐步评分
    ├── recovery_score/         # 基于评分的接管轨迹
    ├── recovery_rules/         # 基于规则的接管轨迹
    ├── filtered/               # 合并筛选后的轨迹
    ├── scores/                 # TD Advantage 评分
    ├── renders/                # 50fps 第一人称视频
    └── mixed_dataset/          # 当前轮次汇总训练集
