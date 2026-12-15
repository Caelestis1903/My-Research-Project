# EXP088 公开推荐模型复现说明

## 论文、公开实现与本地适配

四个模型以固定提交的公开实现为准，论文用于核对机制并补足公开代码缺口。本地沿用 EXP068 的数据划分和评价协议。模型和共用训练器固定于 `2e26a15c0895242f993776ecfd99acc7ed4be07f`。MMFI 全文复审见 `1c608033f`，CPU 恢复入口固定于 `186546c68916e9590f5fc0bd8f2b741121b98f9a`。从交付分支 `26-12-15` 可同时取得代码、配置和标量记录。

| 模型 | 论文与固定源码 | 保留机制与适配 |
| --- | --- | --- |
| MGOE | [KDD 2026 论文](https://doi.org/10.1145/3770854.3783958) · [arXiv v5](https://arxiv.org/abs/2506.10520v5) · [公开提交 `5766bc4`](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28) | 复用 Taobao 实现的双侧两跳宏图、宏专家和融合门、Dice 塔、级联与频数校正。用论文式 (7) 补上公开 `graph_data.pkl` 缺失的生成步骤，对两任务正标签并集编码为 `b0 + 2*b1`。公开实现沿长度为 1 的 key 轴归一化且未注册 Q/K/V 和级联系数，本地沿邻居轴归一化并注册这些参数。由项目 Validation 六格选点替换公开实现每 50 步读取 `test_set` 的末任务 AUC 选点。 [设计](../../experiments/published_models_20261215/MGOE/DESIGN.md) · [实现](../../experiments/published_models_20261215/MGOE/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/MGOE/REVIEW.md) |
| MMFI | [TKDD 2024 论文](https://doi.org/10.1145/3651312) · [公开提交 `1bfaf54`](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b) | 保留场景–任务条件、独立一阶和成对特征流、共享及分支专家、门控和硬稀疏选择。采用公开实现的一阶向量、场景–任务向量偏置、成对权重投影与 BatchNorm/ReLU 塔。论文式 (11)–(12) 写作标量和直接加权求和，实验节另外报告 dropout 及不同数据集的学习率和 batch。公开实现按 pooled Test AUC 选点，本地统一使用 Validation 六格。 [设计](../../experiments/published_models_20261215/MMFI/DESIGN.md) · [实现](../../experiments/published_models_20261215/MMFI/CODER_IMPLEMENTATION_REPORT.md) · [全文复审](../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15) |
| MPT-Rec | [TOIS 2025 论文](https://doi.org/10.1145/3736403) · [公开全文](https://arxiv.org/abs/2408.17214) · [公开提交 `77f7a1c`](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57) | 采用 `two_task` 的双任务流程与 Byte-Rec 默认架构。保留共享及任务特有专家、任务提示、共享和融合预测 BCE、梯度反转与潜在任务分类。每两个 epoch 在域内 Train 上按逐行融合 BCE 重新分配潜在任务，平分取任务 0。论文 §3.3 的冻结预训练参数后引入第三任务属于另一实验。 [设计](../../experiments/published_models_20261215/MPT-Rec/DESIGN.md) · [实现](../../experiments/published_models_20261215/MPT-Rec/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/MPT-Rec/REVIEW.md) |
| STEM | [AAAI 2024 论文](https://ojs.aaai.org/index.php/AAAI/article/view/28749) · [公开提交 `769e2af`](https://github.com/LiangcaiSu/STEM/tree/769e2af0d0d1a0be9f58b475b95e05f502a20df5) | 复用项目十月适配的 `baselines/stem.py`、`baselines/common.py` 层结构和字段编码方式，按公开源码核对参数初始化及单层计算。保留共享和任务特有 embedding、两类专家与共享门。对另一任务专家的输出停止梯度，其输出仍参与预测，任务门对应权重仍可学习。将先前六头适配替换为每域独立的双任务 STEM。 [源文件校验和](../../experiments/published_models_20261215/STEM/config.json) · [设计](../../experiments/published_models_20261215/DESIGN.md) · [实现](../../experiments/published_models_20261215/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/REVIEW.md#independent-follow-up-review) |

MMFI 的后续审查读取用户提供的 20 页 ACM 全文 `3651312.pdf`，SHA-256 为 `f6cabe5db895536cac48210773e82be6c584ef67c700fd3303f22bc0f396ab5e`。复审按式 (2)–(13) 核对逐元素交互、专家混合、注意力、稀疏读出与目标函数。训练目标沿用公开代码的双任务平均 BCE 与耦合 Adam 权重衰减 `1e-6`。 [全文复审](../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15)

本地模型源码均位于 `experiments/published_models_20261215/` 下。 [MGOE 模型](../../experiments/published_models_20261215/MGOE/model.py) · [MMFI 模型](../../experiments/published_models_20261215/MMFI/model.py) · [MPT-Rec 模型](../../experiments/published_models_20261215/MPT-Rec/model.py) · [STEM 模型](../../experiments/published_models_20261215/STEM/model.py)

## 数据、路由与选点

固定协议为 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。同一份原始行序按 80/10/10 划分，保留原始行键、全部样本及自然尾批。编码词表和 MovieLens 年龄 MinMax 缩放来自 Train，未知类别用 ID `0`。缓存读出时重新验证对应分割的有序特征、标签及原始行键指纹。 [数据加载](../../experiments/published_models_20261215/data.py) · [EXP068 协议实现](../../experiments/mdmt_history_information_20261103/protocol.py) · [冻结身份](../../experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/resolved_protocol.json)

| 数据集 | d0 / d1 / d2 | t0 / t1 | Train / Validation / Test 行数 | 各域 Train 行数 |
| --- | --- | --- | --- | --- |
| MovieLens-1M | 年龄 `{1,18}` / `{25}` / `{35,45,50,56}` | `rating > 3` / `rating > 4` | 800,167 / 100,021 / 100,021 | 155,949 / 318,599 / 325,619 |
| KuaiRand-Pure | `tab=0` / `tab=1` / `tab=4` | `is_click` / `long_view` | 2,006,132 / 250,767 / 250,767 | 172,782 / 1,743,898 / 89,452 |

- **MMFI (`mdmt`)** 用一个三域双任务成员。MovieLens 的六个类别字段和年龄组成 7 字段、21 对，KuaiRand 的 33 个类别字段组成 528 对。域指标进入条件与路由。训练中的六个分支先对整批计算再按域取出，评估使用冻结的 BatchNorm 统计量。
- **MGOE、MPT-Rec、STEM (`mtl`)** 每个域分别训练一个双任务成员。按原行键回填该域的两列分数，三个成员组成一个同 epoch 的选点。路由随机流以正式 seed 加 `100000 × route_id` 派生。打乱时每域每 epoch 生成一个无放回排列，MPT-Rec 保留原行序。
- **MGOE 图输入** 从同域 Train 的有效实体、正事件边和历史建图。固定 20 个宏簇槽位，时间排序后在域内 Train 的 10%、30%、60% 处切分此前缀，同时间行使用同一先前快照。Train 查询本行之前的快照，Validation 与获准的 Test 查询完整 Train 快照。第一任务的历史取正事件，第二任务取曝光，均保留重复事件。MovieLens 直接读取原始 `user_id,movie_id,timestamp`。KuaiRand 按 P3 还原 `user_id,video_id,time_ms`，逐角色核对全部 36 个投影字段和值的行序。用 `--graph-source` 指定包含三个日志 `log_standard_4_08_to_4_21_pure.csv`、`log_standard_4_22_to_5_08_pure.csv`、`log_random_4_22_to_5_08_pure.csv` 和 `user_features_pure.csv`、`video_features_basic_pure.csv`、`video_features_statistic_pure.csv` 的目录。 [图构建](../../experiments/published_models_20261215/MGOE/graph.py) · [图身份键](../../experiments/published_models_20261215/MGOE/graph_keys.py) · [P3 脚本](../../experiments/history_exp/first/p3_prepare.py)

| 模型 | 初始 Adam 学习率，依搜索顺序 | Batch | 最少 / 最多 epoch | 早停 patience |
| --- | --- | ---: | ---: | ---: |
| MGOE | `5e-3`、`1e-3` | 1024 | 4 / 10 | 5 |
| MMFI | `1e-3`、`3e-4` | 2048 | 4 / 25 | 5 |
| MPT-Rec | `1e-4`、`1e-3` | 4000 | 5 / 10 | 3 |
| STEM | `1e-3`、`5e-4` | 4096 | 4 / 20 | 3 |

1. 每个模型和数据集的 seed 2022 依次完成两条候选轨迹。每个 epoch 完成各路由及原生训练回调后，计算 Validation 六格 AUC 和 LogLoss。概率读出采用 FP32 sigmoid 和 EXP068 的 LogLoss 对数下限 `−100`，Macro 等权汇总六格。选点只看 `math.fsum(六格 AUC) / 6`，并列保留最早 epoch。早停按最高分连续未更新的验证次数计数。STEM 另有独立的 plateau 学习率衰减。
2. 比较两个候选各自的最高 Validation Macro AUC，严格并列取第一个公开默认学习率。保留获胜的原有 2022 轨迹，写入 `LR_SEARCH.json` 和 `CONFIGURATION_FROZEN.json`。其余 seeds 2023–2026 各从自身随机初始化训练一次，沿用该初始学习率。
3. 每个 seed 先在 `SELECTION_FROZEN.json` 封存选中 epoch、各路由状态哈希及数据、配置和来源身份。验证通过并写入 `TEST_AUTHORIZED.json` 后，评估入口才读取 Test 数组并以恢复的同一组成员评分。模型前向仅接收特征与必要的图键，评估器接收标签。正式目录保留标量日志、冻结与授权凭证，权重留在 RAM。 [训练及 Test 门](../../experiments/published_models_20261215/runner.py)

## 新建复现运行

以下训练命令供获准建立独立复现实验及其 Test 时使用。`train.py` 完成选点后自动进入 Test 门。查看已完成的官方 seed 请直接使用 `raw/<模型>/<数据集>/seed_<seed>.json` 或重建下节的表。正式目录中已有 `TEST_AUTHORIZED.json` 且没有完成端点的 seed，保留原凭证并按 Test 状态待定处理，禁止通过任一入口重复开启官方 Test。

在交付分支仓库根目录执行以下 Bash 设置。记录环境为 Linux x86_64、Python 3.13.5、PyTorch `2.9.0+cu126`，正式命令使用 `cpu` 和 FP32。原机已安装专用环境。新建环境时执行 `conda create -n exp088 python=3.13.5 pip` 和 `conda run -n exp088 python -m pip install -r requirements-phase0-3.lock PyYAML==6.0.2 pyarrow==19.0.1`，然后以 `conda run -n exp088 python -c 'import sys; print(sys.executable)'` 取得 `PUB_PYTHON` 的路径。 [依赖锁定文件](../../requirements-phase0-3.lock)

```bash
PUB_REPO=$(git rev-parse --show-toplevel)
PUB_PYTHON=${PUB_PYTHON:-/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python}
PUB_ML=/home_new/xzf/datasets/ml-1m/ml-1m.csv
PUB_KR=/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv
PUB_GRAPH=/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data
PUB_OUTPUT=$(mktemp -d "${TMPDIR:-/tmp}/exp088-replay.XXXXXXXX")
PUB_CACHE=$(mktemp -d "${TMPDIR:-/tmp}/exp088-cache.XXXXXXXX")
cd "$PUB_REPO/experiments/published_models_20261215/examples" || exit

run_exp088() {
  local entry=$1 model=$2 dataset=$3 seed=$4 threads=$5
  local data=$PUB_ML
  local flags=(--model "$model")
  if [[ $dataset == kuairand ]]; then
    data=$PUB_KR
    if [[ $model == MGOE ]]; then
      flags+=(--graph-source "$PUB_GRAPH")
    fi
  fi
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
    "$PUB_PYTHON" -B -u "$entry" "${flags[@]}" --dataset "$dataset" --data "$data" \
    --config "$PUB_REPO/research_report/published_models_20261215/raw/configs/$model.json" \
    --seed "$seed" --device cpu --threads "$threads" --output "$PUB_OUTPUT" --cache-dir "$PUB_CACHE"
}
```

在其他机器上替换三个数据目录为对应的绝对路径。MovieLens 原 CSV 的 SHA-256 为 `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4`，KuaiRand 正式处理表为 `a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f`。结果目录保存新轨迹收据，独立的临时缓存目录供同一次复现中的 seeds 共享处理数组、图身份键和 Train 图。

以下为各组合的首次正式命令参数。逐组合启动其 2022 份额，等该组合的 2022 完成后，沿用相同输出和缓存目录，并将同一行的 `2022` 依次替换为 `2023`、`2024`、`2025`、`2026`。历史原入口后续队列曾将 MGOE KuaiRand 调到 2 线程、MMFI KuaiRand 调到 2 线程。各次调用精确参数见 `raw/console/` 和相应 `events.jsonl` 首条 `start` 记录。

```bash
run_exp088 train.py MGOE    movielens 2022 1
run_exp088 train.py MMFI    movielens 2022 1
run_exp088 train.py MPT-Rec movielens 2022 1
run_exp088 train.py STEM    movielens 2022 1
run_exp088 train.py MGOE    kuairand  2022 1
run_exp088 train.py MMFI    kuairand  2022 4
run_exp088 train.py MPT-Rec kuairand  2022 1
run_exp088 train.py STEM    kuairand  2022 1
```

也可分别将函数调用第一项改为 [MGOE `../MGOE/run.py`](../../experiments/published_models_20261215/MGOE/run.py)、[MMFI `../MMFI/examples/train.py`](../../experiments/published_models_20261215/MMFI/examples/train.py)、[MPT-Rec `../MPT-Rec/examples/train.py`](../../experiments/published_models_20261215/MPT-Rec/examples/train.py) 或 [STEM `../STEM/run.py`](../../experiments/published_models_20261215/STEM/run.py)。`"$PUB_PYTHON" -B train.py --model STEM --print-config` 等价地输出该模型的批准配置，`--config` 会校验传入内容与批准配置一致。通用入口还支持 CUDA。使用它之前检查 `nvidia-smi` 和 `torch.cuda.is_available()`，固定同样的配置、FP32 和 batch，并把设备条件标入新记录。 [通用入口](../../experiments/published_models_20261215/examples/train.py) · [正式配置](raw/configs/) · [资源原始记录](raw/resources/)

**CPU RAM 恢复。** 在新轨迹开始时选择 `run_exp088 train_recovery.py <模型> <数据集> <seed> <线程数>`。正式恢复命令使用 MGOE MovieLens / KuaiRand 分别 1 / 2 线程、MMFI KuaiRand 4 线程、STEM KuaiRand 1 线程。独立 CPU 工程验证还覆盖 MMFI 的 2 线程和 MPT-Rec 的 1 线程。工人中断且尚无 Test 授权时，保留相同输出目录、配置、设备、线程和环境，重发同一命令从最后已提交边界恢复。旧 `train.py` 进程内的状态无法转交给恢复入口。恢复依赖本机 `/dev/shm` 的私有 tmpfs 状态，重启或丢失该状态会中断续跑。`RECOVERY.json` 保存各次进程命令、游标和计时，`RECOVERY_SOURCE.json` 保存恢复代码哈希。 [恢复入口](../../experiments/published_models_20261215/examples/train_recovery.py) · [恢复实现](../../experiments/published_models_20261215/recovery.py) · [实施说明](RAM_RECOVERY_IMPLEMENTATION.md) · [独立审查](RAM_RECOVERY_REVIEW.md)

## 从官方标量记录重建表格

以下命令从仓库根目录执行。它从 EXP068 固定 Git blob 提取端点 CSV，结合交付分支的 `raw/` 凭证重建表格。若本地没有历史提交，命令会从同仓库的 EXP068 历史分支取回 Git 对象。此过程只读取标量文件。

```bash
PUB_REPO=$(git rev-parse --show-toplevel)
PUB_PYTHON=${PUB_PYTHON:-/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python}
PUB_TABLE_WORK=$(mktemp -d "${TMPDIR:-/tmp}/exp088-tables.XXXXXXXX")
PUB_EXP068=c8675ae2923c15b6965884b140b5b646690cd95e
if ! git -C "$PUB_REPO" cat-file -e "$PUB_EXP068^{commit}"; then
  git -C "$PUB_REPO" fetch origin research/26-11-04-gaussian-domain-coverage || exit
fi
git -C "$PUB_REPO" show "$PUB_EXP068:research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv" \
  > "$PUB_TABLE_WORK/ENDPOINTS.csv" || exit
test "$(git -C "$PUB_REPO" hash-object "$PUB_TABLE_WORK/ENDPOINTS.csv")" = \
  a3d7aa3e2035f0b7ff55406e260fc59c880ba254 || exit
"$PUB_PYTHON" -B "$PUB_REPO/research_report/published_models_20261215/tables.py" \
  --exp068-endpoints "$PUB_TABLE_WORK/ENDPOINTS.csv" \
  --raw-dir "$PUB_REPO/research_report/published_models_20261215/raw" \
  --output-dir "$PUB_TABLE_WORK/tables"
```

新模型的组合在五个 seed 均通过核验后进入汇总表，覆盖记录在 `cohorts.csv`。`seed_metrics.csv` 给出逐 seed 的端点及凭证位置，`metric_summary.csv` 和 `paired_summary.csv` 分别提供均值、样本标准差及同数据集、同分割、同 seed 的配对汇总。主口径含 2022–2026，另列 2023–2026，供核对搜索用 seed 的影响。EXP068 固定端点提供 M3oE、HyperGate、AutoIFS 和同口径自研变体。 [表格](tables/) · [生成脚本](tables.py) · [表格审查](TABLES_REVIEW.md)

## 计算成本口径

- `seed_wall_seconds` 记录普通入口自启动计时至端点写入前的墙钟时间。恢复入口累计同一逻辑轨迹各进程已观测的墙钟时间。未监测到的中断末段、排队等待及被放弃尝试的时间不计入正式轨迹成本，中断尝试见单独台账。 [中断台账](raw/resources/interrupted_attempts.tsv)
- `fit_seconds` 覆盖最终保留轨迹从初始化至停止的预算，含成员构建、训练、原生回调与 Validation。`extra_search_seconds` 为 seed 2022 落选候选的成本，`all_fit_seconds` 把两者各计一次。预处理、Test 和各路由参数量另列，MPT-Rec 的全域潜在任务重分配计为 `refresh`。表中预训练为零，正式 CPU 记录的加速器时间和显存为零。主机峰值 RSS 为进程累计高水位，同进程后续图构建的收据可能继承先前峰值。CPU 计时含共享主机在运行时的实际负载。
- `graph_access.csv` 区分 P3 等图身份键的预处理和每域 Train 图。实测构建时间只对缓存未命中收费；冷启动按每个缓存键构建一次，五 seed 摊销将这项共享成本除以五。已存在的缓存可携带早先构建耗时，其原始尝试无法由缓存收据定位。阶段墙钟已包含该阶段的图访问，图表用来解释耗时构成。资源比较表使用本次新模型凭证，EXP068 在此提供历史性能端点。 [逐 seed 成本](tables/seed_cost.csv) · [图成本](tables/graph_cost_summary.csv) · [成本实现](TABLES_IMPLEMENTATION.md)
