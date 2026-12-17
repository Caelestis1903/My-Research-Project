# MMoE、PLE、STAR 与 MultiFS 复现说明

训练源码固定于 `912c88a9f94437d816093df8d75fd6384565014b`，复用 EXP088 交付基底 `f2ead52673d5932380d4936764f235858b08fc3d` 的输入、人口与指标实现。四个模型分别在 MovieLens-1M 和 KuaiRand-Pure 上选参，每组使用种子 `2022–2026`。下文的 130 条候选轨迹、40 个 Test 端点和 CSV 行数均为完整矩阵的验收计数。 [共用设计](../../experiments/published_models_20261217/DESIGN.md) · [训练实现](../../experiments/published_models_20261217/runner.py) · [独立审查](../../experiments/published_models_20261217/REVIEW.md) · [EXP088 复现说明](../published_models_20261215/REPRODUCTION.md)

## 模型来源与本地适配

| 模型 | 公开实现与冻结适配 |
| --- | --- |
| MMoE（KDD 2018） | 每域独立训练一个双任务成员。域内两个任务各用独立的 softmax 门混合同一专家池，再经各自的塔输出 logits。公开参考使用带偏置门及 `[512,256]` 专家，本地按论文公式用无偏置门、单层 256 宽 ReLU 专家和 `[128,64]` 塔。输入按 EXP088 字段编码，隐藏层直接使用 ReLU，保留单例尾批。论文的合成、Census-income 和工业实验使用不同的训练及调参口径，目标数据的专家数和学习率由本次 Validation 候选确定。 [原论文](https://doi.org/10.1145/3219819.3220007) · [固定参考实现](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/mmoe.py) · [本地设计](../../experiments/published_models_20261217/MTL_DESIGN.md) |
| PLE（RecSys 2020） | 每域独立训练一个双任务成员。两层抽取保留专属专家、共享专家及第一层共享门。公开参考注册了末层未调用的共享门，本地只构造实际参与计算的门，保留末层共享专家供两任务使用。两层专家宽度为 `256,128`，任务塔宽度为 `64`。目标数据的两个标签在每行均有观测，任务损失初重为 `[0.5,0.5]`，衰减率冻结为 `[1,1]`，两套目标数据的衰减率缺少公开设定。MMoE 与 PLE 均用 logits BCE 及 Validation 选点，公开参考例程以概率 BCE 训练并在每轮读取 Test。 [原论文](https://doi.org/10.1145/3383313.3412236) · [固定参考实现](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/ple.py) · [本地设计](../../experiments/published_models_20261217/MTL_DESIGN.md) |
| STAR（CIKM 2021） | 每任务独立训练一个三域成员。主路各层以共享与私有权重逐元素相乘、偏置相加，包含最终线性层。辅助路接收公共特征和独立的域向量，两路 logits 相加。使用 EXP088 特征匹配目标数据，原论文的工业 DIEN 历史特征和按展示量加权的 AUC 属于原始实验设置。Scenario-Wise-Rec 在训练和推理都计算全批统计量。QunBB 按域使用 BN，但将 PN 的 γ 相加，且末层使用共享投影。本地按论文计算域内矩、组合 affine 并冻结推理缓冲。 [原论文 v5](https://arxiv.org/abs/2101.11427v5) · [Scenario-Wise-Rec](https://github.com/Xiaopengli1/Scenario-Wise-Rec/blob/60e63e596b3adc20a18bf9faddaf30f6f3c038c4/scenario_wise_rec/models/multi_domain/star.py) · [QunBB](https://github.com/QunBB/RecSys/blob/b145ae5e4cf9d4ca2c399fffd19e71885b396a20/recsys/multidomain/star.py) · [本地设计](../../experiments/published_models_20261217/STAR_DESIGN.md) |
| MultiFS（WSDM 2024） | 每任务独立训练一个三域成员，采用作者 AliCCP 三域 DeepFM 的二阶 FM 与域专属 MLP，第一阶独立分支在该实现中缺省。沿用作者 CLI 的关闭 BN 和零 dropout 设置，论文实验节报告使用 BN。三域正则遵循代码按自然批域占比加权的规则，系数对应论文目标函数的项定义和三域 CLI。上游基于分域文件按首行取域并跨轮复用批列表，本地逐轮打乱自然 Train 并逐行路由混合批。公开性能参照为 AliExpress-1、AliExpress-2 和 AliCCP。 [原论文](https://doi.org/10.1145/3616855.3635859) · [全文](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf) · [固定作者实现](https://github.com/dgliu/WSDM24_MultiFS/tree/b9e5c2bd85fa6781afced74f60823f86b62d7969) · [本地设计与公开结果](../../experiments/published_models_20261217/MULTIFS_DESIGN.md) |

STAR 在 Train 分域无放回切批并打乱批顺序，保留所有域的尾批。PN 用当前域批次均值和分母为 `N` 的总体方差，单例方差为 0，缺席域跳过更新。缩放采用 `γ × γ_d`，平移采用 `β + β_d`。含该域的训练前向以 `.99 × 原值 + .01 × 批统计量` 更新该域均值和方差缓冲，训练归一化保留批统计量的梯度。Validation 和 Test 可混域分批，逐行读取所属域的冻结缓冲。移动统计衰减 `.99`、`epsilon=1e-6`、辅助路宽度 64 为本地固定选择，原论文未给出对应数值。 [STAR PN 源码](../../experiments/published_models_20261217/STAR/model.py) · [STAR 原论文 §3.3–3.5](https://arxiv.org/pdf/2101.11427v5#page=5)

MultiFS 先用 5 或 10 轮完整搜索训练共享门、三域私有门和阈值，温度从 1 升至 100。目标含域 BCE、三倍共享 BCE、稀疏和重叠正则。将搜索末轮门权重按 `>0` 二值化，按作者阈值规则合成硬掩码，记录与论文并集的差异。只将共享 embedding 和三个 MLP 回绕到搜索第一轮结束，保留搜索末轮的门、阈值和硬掩码，从空状态 Adam 开始固定掩码的 final 训练。槽位统计按编码值计算共享保留、各域实际保留和成对集合差。另在首轮 final 按实际访问的域掩码计数，以各域 Train 行数乘字段数为分母，OOV 槽位和连续值为零的年龄字段均计入。掩码覆盖与槽位保留对应两种分母。 [MultiFS 源码](../../experiments/published_models_20261217/MultiFS/model.py) · [硬掩码与回绕设计](../../experiments/published_models_20261217/MULTIFS_DESIGN.md)

## 数据、选参和读出

`FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1` 按原始行序划分 Train、Validation、Test，保留原行键、自然人口与尾批。词表及 MovieLens 年龄 MinMax 均由 Train 拟合，普通类别的 OOV 为 0，域 `0` 是有效域。MovieLens 的 8 个字段为 `user_id,movie_id,gender,age,occupation,zip,cate_id,domain_indicator`，`cate_id` 取首个类型，年龄为唯一连续字段。KuaiRand 的 34 个字段均按类别编码，包括用户活跃和关系、`onehot_feat0` 至 `onehot_feat17`、视频属性及由 `tab` 映射的 `domain_indicator`。四个模型沿用自然行与任务标签，使用各自在线参数和原生训练阶段。 [EXP088 数据接口](../../experiments/published_models_20261215/data.py) · [冻结字段和加载器](../../experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py)

| `--dataset` | d0 / d1 / d2 | t0 / t1 | Train / Validation / Test 行数 | 各域 Train 行数 |
| --- | --- | --- | --- | --- |
| `movielens` | 年龄 `{1,18}` / `{25}` / `{35,45,50,56}` | `rating>3` / `rating>4` | 800,167 / 100,021 / 100,021 | 155,949 / 318,599 / 325,619 |
| `kuairand` | `tab=0` / `tab=1` / `tab=4` | `is_click` / `long_view` | 2,006,132 / 250,767 / 250,767 | 172,782 / 1,743,898 / 89,452 |

| `--data` 原始输入 | SHA-256 |
| --- | --- |
| `/home_new/xzf/datasets/ml-1m/ml-1m.csv` | `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4` |
| `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv` | `a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f` |

`--config` 指向对应的原样 JSON。程序按顺序将每项 `candidates` 浅合并到 `base`。每候选完整训练五个种子，成员按 `seed + 100000 × route_id` 分离随机流，独立持有参数和 Adam。MTL 的 `route_id` 按域编号，MDR 按任务编号。 [候选与路由实现](../../experiments/published_models_20261217/runner.py)

| `--model` / `--config` | Batch | 有序候选 |
| --- | ---: | --- |
| `MMoE` · [MMoE/config.json](../../experiments/published_models_20261217/MMoE/config.json) | 2048 | `(lr,num_experts)` 为 `(.001,8),(.0003,8),(.001,4),(.0003,4)` |
| `PLE` · [PLE/config.json](../../experiments/published_models_20261217/PLE/config.json) | 2048 | `(lr,experts_per_group)` 为 `(.001,4),(.0003,4),(.001,2),(.0003,2)` |
| `STAR` · [STAR/config.json](../../experiments/published_models_20261217/STAR/config.json) | 2000 | `lr` 为 `.001,.0005` |
| `MultiFS` · [MultiFS/config.json](../../experiments/published_models_20261217/MultiFS/config.json) | 4096 | `(lr,search_epochs)` 为 `(.0003,5),(.001,5),(.001,10)` |

每轮完成全部成员训练后，按原行位置和任务列回填 logits，经一次 FP32 sigmoid 计算六格 AUC 和 LogLoss。两项 Macro 分别对六格等权平均。每个种子选未舍入 Validation Macro AUC 严格最高的 final 轮，精确并列取最早。每个候选用五个种子各自峰值的均值排名，精确并列取配置中靠前的候选。MultiFS 的 search Validation 留作诊断。final 最少 20 轮，距上次严格刷新达到 10 轮后早停。第 50 轮严格刷新时沿用原参数、Adam 和随机流继续，最迟于第 75 轮停止。如果任一候选有至少两个种子选中第 75 轮，整组进入 Validation-only 预算复核。 [训练、选点及预算](../../experiments/published_models_20261217/runner.py#L303)

进入正式 Test 前，训练器冻结胜出配置、五个种子的同轮成员状态及相关指纹。批准的正式命令带 `--authorize-test`，通过预算、冻结文件及 RAM 状态校验后生成唯一组级授权，随后打开一次 Test 数组，逐 seed 恢复该 seed 选中轮的全部成员并各完成一次预测。AUC 与 LogLoss 来自同次预测。权重、PN 缓冲和硬掩码驻留内存，归档提供标量、状态摘要和收据。 [冻结与 Test 门](../../experiments/published_models_20261217/runner.py#L490)

EXP088 历史模型只以 seed 2022 比较初始学习率，其余四种子沿用胜出配置并逐 seed 走 Test 授权。本次每候选以完整五个种子选参，整组冻结后统一授权。M3oE 表 1 的三域总行数与 EXP088 相同。其公开 MovieLens 入口在划分前拟合编码和年龄缩放，单域模式在划分前筛域，论文未公布各基线完整的选点细节。`paper_deltas.csv` 以本地六格等权 Macro 对照论文 Overall，将原表数值除以 100 后取本地减论文。原表的六格只提供 AUC。MultiFS 使用其原论文单任务数据的公开参照。 [EXP088 复现说明](../published_models_20261215/REPRODUCTION.md#数据路由与选点) · [M3oE 固定示例](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py) · [M3oE v3 表 1–2](https://arxiv.org/pdf/2404.18465v3) · [MultiFS 公开参照](../../experiments/published_models_20261217/MULTIFS_DESIGN.md#8-必要比较与公开参考)

## 训练入口与运行环境

正式运行使用隔离环境 `/home_new/xzf/envs/published_models_20261217/phase0-3-env`。版本为 Python `3.13.5`、PyTorch `2.9.0+cu126`、CUDA `12.6`、NumPy `2.1.3`、pandas `2.2.3`、scikit-learn `1.6.1`。FP32 训练禁用 AMP 和 TF32，线程数为 1。各组通过 `CUDA_VISIBLE_DEVICES` 绑定一张物理卡的 UUID，在进程内传 `--device cuda:0`。正式八组中，PLE 两组、STAR/KuaiRand 与 MultiFS/KuaiRand 使用物理 GPU 1（`GPU-2a59fb49-6bef-5320-74ab-ffb24d056908`），其余组使用物理 GPU 0（`GPU-4ac4b341-3045-1093-fec3-492516863e5a`）。首轮 MultiFS/KuaiRand 使用物理 GPU 0。两份映射及各组启动收据记录 UUID 和 PID。 [环境锁](../../requirements-phase0-3.lock) · [首轮八组](raw/resources/groups-initial.tsv) · [正式八组](raw/resources/groups.tsv)

开跑前确认 NVIDIA 与 PyTorch 能识别目标 CUDA 设备。逐卡准入时检查该卡当前显存与测得功耗各低于上限的 85%，主机 RAM 低于 90%，同一会话在该卡上的训练进程完整显存合计以 8 GiB 为上限。启动并完成显存分配后重测，按实测决定后续准入。出现 OOM 时保留原 batch 及尝试记录，先核对物理可用容量。 [本批运行设计](../../experiments/published_models_20261217/DESIGN.md#7-实现合同)

北京时间 2026-12-18 00:23–00:25 首轮监督通信中断，KuaiRand 的 MMoE 与 MultiFS 两组在配置冻结前终止，退出回执缺失，Test 访问计数各为 0。中断根因尚未确认。进程终止后 RAM 状态丢失，两组于 00:27 用同一冻结提交、同一有序候选和全部五个种子从头重跑。正式矩阵的 130 条候选种子轨迹只计入完整组。首轮日志单独归档在 `interrupted/attempt_1/`。MMoE 完成 17 次 fit，C4 seed 2024 记到 final 第 5 轮，共 403 轮。MultiFS 完成 8 次 fit，C2 seed 2025 记到 final 第 16 轮，共 224 轮，其中 search 45 轮。这 627 轮只记在中断尝试中。 [首轮 19:57 pmon](raw/resources/pmon-1956.txt) · [重跑 00:28 pmon](raw/resources/pmon-retry-0028.txt) · [中断归档](interrupted/attempt_1/)

从交付仓库根运行下列 Bash。它先建立独立的冻结工作副本，仅取出源码清单和运行入口所需路径，再校验该副本的 `HEAD` 并复跑 Train 和 Validation。新缓存按 EXP088 协议准备各切分的人口，正式 Test 端点见归档。按本机位置和目标组调整 `data`、`gpu_uuid`、`CONDA_ENVS_PATH`、`model` 和 `dataset`，`--config` 随模型选择。输出和缓存都写入新目录。复跑时以 `SOURCE.json` 的 `files` 对照逐文件指纹，新收据另记本机配置绝对路径。 [训练入口](../../experiments/published_models_20261217/examples/train.py) · [源码清单示例](raw/MMoE/movielens/SOURCE.json)

```bash
(
  set -e
  frozen_commit=912c88a9f94437d816093df8d75fd6384565014b
  run_dir=$(mktemp -d /tmp/published_models_20261217_validation.XXXXXX)
  run_repo="$run_dir/source"
  git worktree add --no-checkout --detach "$run_repo" "$frozen_commit"
  git -C "$run_repo" checkout "$frozen_commit" -- \
    experiments/published_models_20261217 \
    experiments/published_models_20261215 \
    experiments/mdmt_history_information_20261103/__init__.py \
    experiments/mdmt_history_information_20261103/protocol.py \
    experiments/mdmt_history_information_20261103/vendor \
    requirements-phase0-3.lock \
    research_plans/26-11-03/experiment_queue.yaml
  test "$(git -C "$run_repo" rev-parse HEAD)" = "$frozen_commit"
  model=MMoE
  dataset=movielens
  data=/home_new/xzf/datasets/ml-1m/ml-1m.csv
  gpu_uuid=GPU-4ac4b341-3045-1093-fec3-492516863e5a
  exp_dir="$run_repo/experiments/published_models_20261217"
  cd "$exp_dir/examples"
  CONDA_ENVS_PATH=/home_new/xzf/envs/published_models_20261217 \
  CUDA_VISIBLE_DEVICES="$gpu_uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID \
  PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  conda run --no-capture-output -n phase0-3-env python train.py \
    --model "$model" --dataset "$dataset" --data "$data" \
    --config "$exp_dir/$model/config.json" --seeds 2022 2023 2024 2025 2026 \
    --device cuda:0 --threads 1 --output "$run_dir/output" --cache-dir "$run_dir/cache"
)
```

## 离线重建与核对

在包含完整 Git 历史和归档的交付仓库根运行下列命令。交付版本包含 `tables.py`、`raw/` 中八组标量收据及 EXP088 的两份历史导出。`tables.py` 用 `git show` 从历史中的冻结训练提交读取原始源码和配置字节。重建只读取归档、历史表和 Git 对象，核对源码、数据身份、候选顺序、预算、冻结、授权及 40 个端点后写出八表。归档可校验状态摘要在各收据间的一致性。 [制表设计](TABLES_DESIGN.md) · [制表脚本](tables.py) · [历史正式导出](../published_models_20261215/final/test_seed_metrics.csv) · [历史核验导出](../published_models_20261215/tables/seed_metrics.csv)

```bash
tables_out=$(mktemp -d /tmp/published_models_20261217_tables.XXXXXX)
CONDA_ENVS_PATH=/home_new/xzf/envs/published_models_20261217 \
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
conda run --no-capture-output -n phase0-3-env python -B \
  research_report/published_models_20261217/tables.py --output-dir "$tables_out" &&
  printf '%s\n' "$tables_out"
```

| CSV | 预期行数 | 读法 |
| --- | ---: | --- |
| `test_seed_metrics.csv` | 40 | 查单 seed 的六格、域和任务均值、Macro、选中轮、配置、支持量与端点路径。 |
| `test_performance.csv` | 96 | `region=macro` 为论文主表口径，其余行用于逐格、逐域或逐任务核对。五 seed 标准差为样本 SD。 |
| `test_paired_seed.csv` | 11040 | 按相同数据集、seed、region 和指标配对，查两端与 `delta=value-reference_value`。 |
| `test_paired_summary.csv` | 2208 | 查配对均差、样本 SD、胜平负及描述性 95% t 区间。AUC 差为正计胜，LogLoss 差为负计胜。 |
| `paper_deltas.csv` | 48 | 查三种同名基线的本地五 seed 均值与 M3oE 同名表项。 |
| `candidate_seed_cost.csv` | 130 | 查全部候选的配置、峰轮与末轮、预算判定、更新步及分阶段成本。 |
| `group_cost.csv` | 8 | 查设备、精度、人口、预处理、含落选候选的调参与 Test 读出成本。 |
| `multifs_masks.csv` | 60 | 查两任务的阈值、共享与各域保留槽位计数、与论文并集的差异、域对私有槽位重叠与对称差计数、硬掩码 SHA-256、首轮 final Train 覆盖及选中候选标记。逐槽成员仅随运行时掩码驻留内存。 |

`raw/<model>/<dataset>/` 下的 `SOURCE.json` 与 `POPULATION.json` 分别记录源码和人口指纹。`events.jsonl` 提供 Validation 曲线、掩码和成本，`CONFIGURATION_FROZEN.json` 与 `TEST_AUTHORIZED.json` 衔接五个 `seed_<seed>.json` 和组汇总。成本列的 `process_peak_rss_bytes` 是自进程启动至采样时的累计 RSS 高水位，阶段内存峰值需要该阶段时窗的 RSS 采样。GPU 计时、已分配峰值及已预留峰值分别列出。 [人口收据示例](raw/PLE/movielens/POPULATION.json) · [RSS 实现与审查](../../experiments/published_models_20261217/REVIEW.md#3-发现的问题)

以下命令运行冻结训练实现的 CPU 小张量测试和制表器的标量夹具。独立审查分别记录 49 项和 11 项通过。 [训练审查](../../experiments/published_models_20261217/REVIEW.md) · [制表复审](TABLES_REREVIEW.md)

```bash
CONDA_ENVS_PATH=/home_new/xzf/envs/published_models_20261217 \
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q \
  experiments/published_models_20261217/tests \
  research_report/published_models_20261217/test_tables.py
```
