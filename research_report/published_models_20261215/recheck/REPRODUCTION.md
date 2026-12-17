# EXP088 三模型复查复现指南

在同一 EXP068 离线协议下复查 MPT-Rec、MMFI 和 MGOE，每个模型在 MovieLens-1M 和 KuaiRand-Pure 各运行五个正式种子。历史参照固定到 `f2ead52673d5932380d4936764f235858b08fc3d` 的 EXP088 CUDA 归档。复查使用 `f5cb5bb8fd47f9c6306f2ff7e4e592b92fdc7af3` 的配置、训练入口和启动器。启动台账记录每次运行的实际 Git HEAD、入口与配置摘要，逐组源码摘要与训练凭证对应。 [配置](../../../experiments/published_models_20261215/recheck/configs.json) · [训练入口](../../../experiments/published_models_20261215/recheck/examples/train.py) · [启动器](launch.py) · [历史复现指南](../REPRODUCTION.md) · [公共设计](../../../experiments/published_models_20261215/recheck/DESIGN.md) · [实现](../../../experiments/published_models_20261215/recheck/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../../experiments/published_models_20261215/recheck/REVIEW.md)

## 数据与选点

沿用 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。按原始行序切分 80/10/10，保留原行键、自然样本和尾批。类别编码和 MovieLens 年龄缩放仅在 Train 拟合，未知类别用 ID `0`。每次拟合复核分割、行键及数据指纹。 [数据加载](../../../experiments/published_models_20261215/data.py) · [历史数据协议](../REPRODUCTION.md#数据路由与选点)

| 数据集 | d0 / d1 / d2 | t0 / t1 | Train / Validation / Test 行数 |
| --- | --- | --- | --- |
| MovieLens-1M | 年龄 `{1,18}` / `{25}` / `{35,45,50,56}` | `rating > 3` / `rating > 4` | 800,167 / 100,021 / 100,021 |
| KuaiRand-Pure | `tab=0` / `tab=1` / `tab=4` | `is_click` / `long_view` | 2,006,132 / 250,767 / 250,767 |

MMFI 用一个三域双任务成员。MPT-Rec 和 MGOE 每域独立训练一个双任务成员，在同一 epoch 合并三个成员的六格结果。路由随机种子为 `seed + 100000 × route_id`。每个 epoch 记录六格 AUC、LogLoss、正负样本数，以及按域、任务与六格宏平均的指标。宏平均对各格等权。

1. 每组 seed 2022 依配置顺序从配对初值分别训练三个候选。每条轨迹选择全精度 Validation Macro AUC 最高的 epoch，严格并列保留最早 epoch。候选最高分严格并列时取表列第一项。历史轨迹用于对照。
2. 冻结获选候选的完整配置、五种子矩阵及 seed 2022 实际选中的内存状态。seed 2022 直接晋升该状态。seeds 2023–2026 各从自身初值训练一次获选配置，并按同一 Validation 规则独立选点。
3. 每个正式 seed 在配置、人口、源码、图和选中状态验收后写入 `TEST_AUTHORIZED.json`，随后 Test 仅评估该状态一次。候选筛选、epoch 选择和推荐决策均以 Validation 为依据。
4. 对每个完整组，用历史同人口、同 seed 的选点凭证计算 `Δs = 新 Validation Macro AUC − 历史 Validation Macro AUC`。五个差值的均值严格大于 0 且至少四个严格大于 0 时，推荐整组新结果，否则推荐整组历史结果。保留两组端点，并复核 2023–2026 的均差和方向，因为 2022 同时用于筛选和正式比较。 [训练与冻结](../../../experiments/published_models_20261215/recheck/run.py) · [Test 授权与读出](../../../experiments/published_models_20261215/runner.py#L520)

## 历史配置与复查矩阵

### MPT-Rec

采用上游 `two_task` 和 Byte-Rec 的网络与优化机制，在三个域分别训练。论文 §4.2 的两个已知任务使用 Census-income、Ali-CCP、Byte-Rec，论文 §3.3 另设冻结后引入第三任务的实验。本地对照使用上表人口和两个预测目标，保留共享及任务专家、提示门控、共享与融合 BCE、梯度反转（GRL）及潜在分类。每偶数轮末在各域 Train 上按原行键重新分配潜在任务。 [TOIS 2025 论文](https://doi.org/10.1145/3736403) · [公开全文](https://arxiv.org/abs/2408.17214) · [固定上游源码 `77f7a1c`](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57) · [原适配](../../../experiments/published_models_20261215/MPT-Rec/DESIGN.md)

历史 batch 为 4000，最少/最多 5/10 轮、patience 3，依次搜索 Adam LR `1e-4`、`1e-3`。两个复查数据集采用相同矩阵，最少/最多 15/60 轮、patience 8，固定 LR、原顺序与尾批，GRL 的进度标尺固定为历史 10 轮。

| 候选（按顺序） | Batch | LR | 对照 |
| --- | ---: | ---: | --- |
| `long-b4000-lr001` | 4000 | 0.001 | 同一轨迹前 10 轮最佳点对完整轨迹最佳点，检验延长预算 |
| `long-b2000-lr001` | 2000 | 0.001 | 对照首项，batch 同时改变每轮更新数、梯度噪声和累计正则更新次数 |
| `long-b4000-lr003` | 4000 | 0.003 | 对照首项，提高 LR |

首项与历史 `0.001` 轨迹核对前 10 轮。另两项以首项前 10 轮最佳 AUC 为阈值，核对首次达到的 epoch、累计阶段耗时及各域更新步数。第 50 轮为诊断位置，未满足早停时继续至最多第 60 轮。同轨迹预算对照在 seed 2022 执行，首项获选时扩展至全部五种子。 [预算设计](../../../experiments/published_models_20261215/recheck/DESIGN.md#8-必需消融) · [GRL 适配](../../../experiments/published_models_20261215/recheck/mpt_rec.py)

### MMFI

论文用 AliExpress 四域及 TenRec 两域的 CTR/CTCVR，其中 TenRec 采样 QK-video 并加入用户历史点击。本地按真实域路由保留场景–任务条件、一阶和成对特征流、共享及分支专家。沿用源码中的向量偏置、成对投影及 BatchNorm/ReLU 塔，按本地六格 Validation 选点。论文实验配置报告 `0.2` dropout，固定上游任务塔实际为 `0`。 [TKDD 2024 论文](https://doi.org/10.1145/3651312) · [固定上游源码 `1bfaf54`](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b) · [全文复审](../../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15)

历史 batch 为 2048，依次搜索 LR `1e-3`、`3e-4`。历史配对参照为硬稀疏、`1e-3`、dropout 0。复查沿用最少/最多 4/25 轮、patience 5，以及 Train 整批混域 BN 和评估冻结 BN。正 dropout 在每座任务塔的三个隐藏 ReLU 后加入，评估时为恒等。

| 候选（按顺序） | 成对读出 / dropout | MovieLens LR / batch | KuaiRand LR / batch |
| --- | --- | --- | --- |
| `tower_dropout` | 硬 / 0.2 | `1e-3` / 2048 | `1e-3` / 2048 |
| `soft_pair` | 软，温度 1 / 0 | `1e-3` / 2048 | `1e-3` / 2048 |
| `paper_recipe` | 硬 / 0.2 | `5e-4` / 2048 | `1e-4` / 512 |

前两项各对照历史硬模型。`soft_pair` 切换完整的官方软读出，同时改变分数梯度、归一化和读出尺度，并移除六组硬分支约简权重。`paper_recipe` 对 `tower_dropout` 在 MovieLens 只改 LR，在 KuaiRand 联合改 LR 和 batch。复查候选间共享保留张量的初始化，涉及历史的比较以同人口、同 seed 的归档为参照。 [专项设计](../../../experiments/published_models_20261215/recheck/MMFI/DESIGN.md) · [适配实现](../../../experiments/published_models_20261215/recheck/MMFI/model.py) · [专项审查](../../../experiments/published_models_20261215/recheck/MMFI/REVIEW.md)

### MGOE

论文使用 Taobao、QB-video、QK-article 的四行为预测。公开 Taobao 预处理用时间窗口筛选具有用户和物品历史的行，本地沿用 EXP068 完整人口并适配三域双任务。保留双侧两跳宏图、宏专家与融合门、Dice 塔、级联及频数校正；图、簇、频数和历史由同域 Train 构建。Train 查询严格早于目标行时间的前缀快照，同时间行使用同一先前快照。离线 Validation 和获准的 Test 查询完整 Train 图。Dice 推理使用批内统计，因此沿用固定原行序、batch 1024 和尾批。 [KDD 2026 论文](https://doi.org/10.1145/3770854.3783958) · [公开全文 v5](https://arxiv.org/abs/2506.10520v5) · [固定上游源码 `5766bc4`](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28) · [图构建](../../../experiments/published_models_20261215/MGOE/graph.py)

历史 LR 顺序为 `0.005`、`0.001`，配对参照为 `0.005`、`normalized/entity/1e-5`。复查全部用 `0.005`、batch 1024、最少/最多 4/10 轮、patience 5，Adam 衰减固定为 `1e-5`。

| 数据集 | 候选（组内按顺序） | 邻居尺度 | 当前用户嵌入 | 显式 L2 |
| --- | --- | --- | --- | ---: |
| MovieLens | `source_scale` | `source_count` | `entity` | `1e-5` |
| MovieLens | `source_scale_cold` | `source_count` | `snapshot_oov` | `1e-5` |
| MovieLens | `cold_only` | `normalized` | `snapshot_oov` | `1e-5` |
| KuaiRand | `source_scale` | `source_count` | `entity` | `1e-5` |
| KuaiRand | `source_scale_l2` | `source_count` | `entity` | `5e-5` |
| KuaiRand | `l2_only` | `normalized` | `entity` | `5e-5` |

历史适配已将上游长度为 1 的 softmax 轴改为沿邻居归一化，并注册 Q/K/V 和级联系数。`source_count` 保留该注意力权重，将输出乘以有效邻居数，在均匀权重下恢复上游求和尺度。`snapshot_oov` 只切换当前冷用户的微观嵌入及由其生成的注意力键，图和历史仍查询真实身份。L2 候选只改显式系数。尺度效应用 `source_scale` 对比历史，并在 MovieLens 对比 `source_scale_cold` 与 `cold_only`，在 KuaiRand 对比 `source_scale_l2` 与 `l2_only`。冷用户和较强 L2 的效应分别限于各自数据集，由两种尺度下的成对候选估计。seed 2022 每候选的额外 Validation 读出记录冷用户、任务 1 零频组、未校正概率及 Train 正率常数参照，正式选点使用频数校正后的概率。 [专项设计](../../../experiments/published_models_20261215/recheck/MGOE/DESIGN.md) · [适配实现](../../../experiments/published_models_20261215/recheck/MGOE/model.py) · [专项审查](../../../experiments/published_models_20261215/recheck/MGOE/REVIEW.md)

## 从新环境和空目录运行

在已发布代码的 Git 工作树根目录运行以下 Bash 命令。原运行使用 Linux x86_64、Python 3.13.5、PyTorch `2.9.0+cu126`、CUDA 12.6、驱动 570.144 和 RTX 3090，单卡 PyTorch 可用容量为 24,135 MiB。启动器核对解释器前缀及运行时版本。使用发布的完整 pip 快照，以 FP32 CUDA 训练，关闭 TF32 和 cuDNN benchmark。 [预检记录](resources/preflight.txt) · [依赖快照](resources/packages.txt) · [项目依赖与索引](../../../requirements-phase0-3.lock)

```bash
REPORT="$PWD/research_report/published_models_20261215/recheck"
ENV_PREFIX=/home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env
conda create -p "$ENV_PREFIX" python=3.13.5 pip
P="$ENV_PREFIX/bin/python"
"$P" -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple -r "$REPORT/resources/packages.txt"
"$P" -m pip check
```

将对应原始文件放在启动器的固定路径，或在这些位置链接到经校验的相同文件。预检记录保存两份正式 CSV 的 SHA-256。

```text
/home_new/xzf/datasets/ml-1m/ml-1m.csv
/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv
/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data/
```

MGOE KuaiRand 依赖最后一个目录中的 `log_standard_4_08_to_4_21_pure.csv`、`log_standard_4_22_to_5_08_pure.csv`、`log_random_4_22_to_5_08_pure.csv`、`user_features_pure.csv`、`video_features_basic_pure.csv` 和 `video_features_statistic_pure.csv`。P3 稳定重建 `user_id/video_id/time_ms`，对对应角色逐行核对 36 列投影。MovieLens 直接使用 CSV 的 `user_id/movie_id/timestamp`。 [P3 预处理](../../../experiments/history_exp/first/p3_prepare.py) · [图键校验](../../../experiments/published_models_20261215/MGOE/graph_keys.py)

```bash
set -o pipefail
TOOL="$REPORT/launch.py"
STAGE=$(mktemp -d /tmp/exp088-recheck-fresh.XXXXXXXX)
mkdir -p "$STAGE/console"
nvidia-smi --query-gpu=index,uuid,driver_version,name,memory.total --format=csv
# GPU0、GPU1 取自上行输出的完整物理卡 UUID。单卡串行时可填同一个 UUID。
: "${GPU0:?请设置 CUDA 物理卡 UUID}" "${GPU1:?请设置 CUDA 物理卡 UUID}"
usable_mib() {
  CUDA_VISIBLE_DEVICES="$1" "$P" -B -c '
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
print(torch.cuda.get_device_properties(0).total_memory // 1024**2)
'
}
USABLE0_MIB=$(usable_mib "$GPU0")
USABLE1_MIB=$(usable_mib "$GPU1")
```

下表给出默认档位和正式矩阵使用的其他档位。`allocator / reserve` 分别表示 PyTorch 分配器上限和完整进程预留，单位为 MiB。启动器接受 `--allocator-mib` 和 `--reserve-mib`，完整进程预留至少比 allocator 多 1024 MiB。容量调整沿用同一训练 batch、模型和 FP32 设置。 [启动器实施](LAUNCH_IMPLEMENTATION.md) · [启动台账](resources/launches.jsonl)

| 模型 | Dataset 参数 | 默认 allocator / reserve | 正式矩阵使用的其他档位 | 线程 |
| --- | --- | ---: | ---: | ---: |
| MPT-Rec | `movielens` | 256 / 1280 | — | 1 |
| MPT-Rec | `kuairand` | 512 / 1536 | — | 1 |
| MMFI | `movielens` | 512 / 1536 | 256 / 1280 | 1 |
| MMFI | `kuairand` | 2304 / 3328 | 2048 / 3072、1664 / 2688 | 2 |
| MGOE | `movielens` | 512 / 1536 | 384 / 1408 | 1 |
| MGOE | `kuairand` | 1024 / 2048 | — | 2 |

MMFI KuaiRand 的 seed 2022 在 GPU1 以 `2048 / 3072` 两次启动，均在 Test 授权前中断。正式 2022 在 GPU0 以 `2304 / 3328` 完成。seed 2026 的 `1664 / 2688` 以历史五个 CUDA seed 的拟合和 Test 记录及两次完整的 `tower_dropout` 候选拟合校准。PyTorch reserved 观测峰值均为 1528 MiB，另留 136 MiB allocator 余量和 1024 MiB allocator 外预留。 [历史五种子成本](../tables/seed_cost.csv) · [运行控制台](console/) · [MMFI 单步诊断](mmfi_repeat/README.md)

以下命令按台账中的 GPU 分配和显存档位串行重跑正式矩阵，共六组 30 个 seed。每组先完成 seed 2022 的三候选搜索及正式端点，再运行该组其余四个 seed。`launch.py run --dry-run` 可用同样的模型、数据、GPU 和档位参数查看启动命令。启动器进入 `examples/`，设置 UUID 到 `cuda:0` 的映射、线程、数据、配置、共享缓存及日志路径。

```bash
run_seed() {
  local model=$1 dataset=$2 seed=$3 card=$4 allocator=$5 reserve=$6
  local gpu=$GPU0 usable=$USABLE0_MIB
  if [[ "$card" == 1 ]]; then
    gpu=$GPU1
    usable=$USABLE1_MIB
  fi
  local common=(--stage "$STAGE" --usable-mib "$usable" --model "$model" --dataset "$dataset"
                --allocator-mib "$allocator" --reserve-mib "$reserve")
  "$P" -B "$TOOL" sample "${common[@]}" --log || return
  local log
  log=$(mktemp "$STAGE/console/$model-$dataset-$seed.XXXXXXXX.log") || return
  "$P" -B "$TOOL" run "${common[@]}" --gpu "$gpu" --seed "$seed" 2>&1 | tee "$log"
}

run_profile() {
  local model=$1 dataset=$2 card=$3 allocator=$4 reserve=$5 seed
  shift 5
  for seed; do
    run_seed "$model" "$dataset" "$seed" "$card" "$allocator" "$reserve" || return
  done
}

run_matrix() {
  # model dataset GPU-index allocator-MiB reserve-MiB seeds
  run_profile MPT-Rec movielens 1  256 1280 2022 2023 2025 || return
  run_profile MPT-Rec movielens 0  256 1280 2024 2026      || return
  run_profile MPT-Rec kuairand  0  512 1536 2022 2023 2024 2025 2026 || return
  run_profile MMFI    movielens 0  512 1536 2022 2023      || return
  run_profile MMFI    movielens 1  256 1280 2024 2025 2026 || return
  run_profile MMFI    kuairand  0 2304 3328 2022           || return
  run_profile MMFI    kuairand  0 2048 3072 2023           || return
  run_profile MMFI    kuairand  1 2304 3328 2024 2025      || return
  run_profile MMFI    kuairand  0 1664 2688 2026           || return
  run_profile MGOE    movielens 0  512 1536 2022 2023 2026 || return
  run_profile MGOE    movielens 0  384 1408 2024 2025      || return
  run_profile MGOE    kuairand  0 1024 2048 2022 2023 2024 2025 2026
}
run_matrix
```

原运行在同一 staging 根前台监督并发。并行复现时，共用 `STAGE`，在各前台单独调用 `run_seed`，并按卡独立准入。准入要求本会话当前完整进程驻留低于每卡 8 GiB 硬上限的 85%（6,963.2 MiB）、主机 RAM 低于 90%。现有驻留、未分配预留和新预留的合计须在 8192 MiB 内，且整卡须有足够的 CUDA 实测可用空间。其他会话的显存只计入物理空间，功耗和进程数只用于遥测。`run` 返回 75 时重新采样，再单独调用 `run_seed` 运行待完成的条目。OOM 或资源终止后保留原尝试，核对完整进程驻留，使用同配置和适用显存档位重试。 [资源样本](resources/samples.jsonl) · [启动与恢复细节](LAUNCH_IMPLEMENTATION.md)

## 原始记录、恢复与验收

| 路径 | 核对内容 |
| --- | --- |
| [console/](console/)、[resources/launches.jsonl](resources/launches.jsonl)、[resources/samples.jsonl](resources/samples.jsonl) | 标准输出、命令、解释器、GPU UUID、allocator、整进程预留、PID、资源及退出状态 |
| `$STAGE/raw/<model>/<dataset>/CONFIGURATION_FROZEN.json` | 基于排序候选、真实 2022 状态及五个 seed 条目冻结的组身份 |
| `seed_<seed>_attempts/run_*/{events.jsonl,POPULATION.json,SOURCE.json,RECHECK_SOURCE.json,CANDIDATE_SEARCH.json}` | 尝试事件、数据、源码与候选身份。后四个 seed 引用同组 2022 的搜索 |
| `seed_<seed>_attempts/run_*/candidates/<id>/{events.jsonl,TRAJECTORY.json}` | 每轮六格、有效配置、更新步数、预算和成本。MGOE seed 2022 同目录另有 `VALIDATION_DIAGNOSTICS.json` |
| `seed_<seed>_attempts/run_*/{SELECTION_FROZEN.json,TEST_AUTHORIZED.json}`、`seed_<seed>.json` | 选中 epoch、状态及矩阵摘要、一次 Test 授权、最终六格 AUC/LogLoss 和成本 |

恢复使用同一 staging 根，按失败或待运行 seed 单独调用。seed 2022 若在组冻结后、Test 授权前退出，先确认失败进程已结束、整组无任何 Test 授权或正式结果、无后续 seed 在运行，再把 `CONFIGURATION_FROZEN.json` 移到该次失败目录，命名为 `CONFIGURATION_FROZEN.orphaned.json`，随后重新运行 seed 2022。选中状态只在内存中保留。已授权的尝试应核验原凭证和端点状态，授权后未留下可核验端点时登记技术阻塞。

验收时先从逐轮 `TRAJECTORY.json` 重算各轨迹的最早最大点，结合配置顺序核对候选胜者和 2022 晋升。再核对每个 `SELECTION_FROZEN.json` 的矩阵条目、状态摘要、人口与图身份。将选点文件和组冻结文件的 SHA-256 对照 `TEST_AUTHORIZED.json`，再将授权文件的 SHA-256 对照最终 JSON 的 `test.test_receipt_sha256`。确认五个端点各有唯一授权。归档中的尝试目录可用原绝对路径的 `seed_<seed>_attempts/run_*` 后缀定位。最后核对历史选点的分割、人口与路由，逐 seed 重算配对 Validation 门。Test 六格指标和成本按已授权端点汇总。 [历史原始记录](../raw/) · [复查实现与凭证](../../../experiments/published_models_20261215/recheck/CODER_IMPLEMENTATION_REPORT.md)

## 从归档重建标量表

在 `26-12-15` 分支的非浅克隆工作树根目录运行，沿用上文的解释器 `$P`。导出器从该分支历史中的 `f2ead52673d5932380d4936764f235858b08fc3d` 读取 EXP088 的历史人口、模型配置、已冻结凭证及 Test 表。EXP068 端点来自提交 `c8675ae2923c15b6965884b140b5b646690cd95e` 的 `research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv`。只克隆 `26-12-15` 时，若本地缺少该 CSV 的固定 blob，命令会获取历史分支并再次校验。 [EXP088 复现说明](../REPRODUCTION.md)

当前工作树的源码和配置须匹配复查凭证。发布目录或已完整的 staging 根须包含 30 个正式端点对应的 `raw/`、启动与资源账本，以及用于匹配缺少退出回执的中断尝试的 `console/` 日志。命令使用已归档的标量和凭证，无需 GPU、原始 CSV 或模型权重。 [正式导出器](export.py) · [中断导出器](interrupted.py) · [控制台归档](console/)

```bash
EXP068_BLOB=a3d7aa3e2035f0b7ff55406e260fc59c880ba254
if ! git cat-file -e "${EXP068_BLOB}^{blob}"; then
  git fetch origin refs/heads/research/26-11-04-gaussian-domain-coverage || exit 1
fi
git cat-file -e "${EXP068_BLOB}^{blob}" || exit 1

REPORT="$PWD/research_report/published_models_20261215/recheck"
# 也可将 REPORT 设为已完成的 staging 根目录。
"$P" -B -m research_report.published_models_20261215.recheck.export --stage "$REPORT" &&
  "$P" -B -m research_report.published_models_20261215.recheck.interrupted --stage "$REPORT"
```

导出会覆盖 `$REPORT/final/` 和 `$REPORT/tables/` 下对应的 CSV。前者汇总获授权的 Test AUC、LogLoss 和配对结果，`test_recommendation.csv` 按 Validation 决策标记推荐来源。后者含获选状态的 Validation 配对、决策、候选拟合和正式运行的成本，以及训练预算诊断。中断导出仅将 Test 授权前的尝试进度与成本写入 `tables/interrupted_attempts.csv`。MMFI 单步诊断在独立目录归档，排除在正式配对和成本汇总之外。 [Test 表](final/) · [Validation 与成本表](tables/) · [MMFI 单步诊断](mmfi_repeat/README.md)
