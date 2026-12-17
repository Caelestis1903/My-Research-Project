# EXP088 公开推荐模型复现说明

## 论文、公开实现与本地适配

七个模型以固定提交的公开实现为准，论文用于核对机制并补足公开代码缺口。本地沿用 EXP068 的数据划分和评价协议。四个优先模型与共用训练器固定于 `2e26a15c0895242f993776ecfd99acc7ed4be07f`。MMFI 全文复审见 `1c608033f`，CPU 恢复入口固定于 `186546c68916e9590f5fc0bd8f2b741121b98f9a`。三项扩展适配各使用通过独立审查的本地提交。每次正式尝试的 `SOURCE.json` 记录实际执行的文件及摘要，`CONFIGURATION_FROZEN.json` 和选点凭证引用该来源身份。交付分支 `26-12-15` 同时提供代码、配置和标量记录。 [优先模型与训练器](https://github.com/Caelestis1903/My-Research-Project/tree/2e26a15c0895242f993776ecfd99acc7ed4be07f/experiments/published_models_20261215) · [HiNet `47dfacc18`](https://github.com/Caelestis1903/My-Research-Project/commit/47dfacc1880aedacb5a5923919462d7400a393dc) · [SDSP `3c688429f`](https://github.com/Caelestis1903/My-Research-Project/commit/3c688429fe9870d2cd755f13569d0262bf20a420) · [AREAD `386642115`](https://github.com/Caelestis1903/My-Research-Project/commit/386642115eb95ce7f794141b58a7b297448c580a)

| 模型 | 论文与固定源码 | 保留机制与适配 |
| --- | --- | --- |
| MGOE | [KDD 2026 论文](https://doi.org/10.1145/3770854.3783958) · [arXiv v5](https://arxiv.org/abs/2506.10520v5) · [公开提交 `5766bc4`](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28) | 复用 Taobao 实现的双侧两跳宏图、宏专家和融合门、Dice 塔、级联与频数校正。用论文式 (7) 补上公开 `graph_data.pkl` 缺失的生成步骤，对两任务正标签并集编码为 `b0 + 2*b1`。公开实现沿长度为 1 的 key 轴归一化且未注册 Q/K/V 和级联系数，本地沿邻居轴归一化并注册这些参数。由项目 Validation 六格选点替换公开实现每 50 步读取 `test_set` 的末任务 AUC 选点。 [设计](../../experiments/published_models_20261215/MGOE/DESIGN.md) · [实现](../../experiments/published_models_20261215/MGOE/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/MGOE/REVIEW.md) |
| MMFI | [TKDD 2024 论文](https://doi.org/10.1145/3651312) · [公开提交 `1bfaf54`](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b) | 保留场景–任务条件、独立一阶和成对特征流、共享及分支专家、门控和硬稀疏选择。采用公开实现的一阶向量、场景–任务向量偏置、成对权重投影与 BatchNorm/ReLU 塔。论文式 (11)–(12) 写作标量和直接加权求和，实验节另外报告 dropout 及不同数据集的学习率和 batch。公开实现按 pooled Test AUC 选点，本地统一使用 Validation 六格。 [设计](../../experiments/published_models_20261215/MMFI/DESIGN.md) · [实现](../../experiments/published_models_20261215/MMFI/CODER_IMPLEMENTATION_REPORT.md) · [全文复审](../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15) |
| MPT-Rec | [TOIS 2025 论文](https://doi.org/10.1145/3736403) · [公开全文](https://arxiv.org/abs/2408.17214) · [公开提交 `77f7a1c`](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57) | 采用 `two_task` 的双任务流程与 Byte-Rec 默认架构。保留共享及任务特有专家、任务提示、共享和融合预测 BCE、梯度反转与潜在任务分类。每两个 epoch 在域内 Train 上按逐行融合 BCE 重新分配潜在任务，平分取任务 0。论文 §3.3 的冻结预训练参数后引入第三任务属于另一实验。 [设计](../../experiments/published_models_20261215/MPT-Rec/DESIGN.md) · [实现](../../experiments/published_models_20261215/MPT-Rec/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/MPT-Rec/REVIEW.md) |
| STEM | [AAAI 2024 论文](https://ojs.aaai.org/index.php/AAAI/article/view/28749) · [公开提交 `769e2af`](https://github.com/LiangcaiSu/STEM/tree/769e2af0d0d1a0be9f58b475b95e05f502a20df5) | 复用项目十月适配的 `baselines/stem.py`、`baselines/common.py` 层结构和字段编码方式，按公开源码核对参数初始化及单层计算。保留共享和任务特有 embedding、两类专家与共享门。对另一任务专家的输出停止梯度，其输出仍参与预测，任务门对应权重仍可学习。将先前六头适配替换为每域独立的双任务 STEM。 [源文件校验和](../../experiments/published_models_20261215/STEM/config.json) · [设计](../../experiments/published_models_20261215/DESIGN.md) · [实现](../../experiments/published_models_20261215/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/REVIEW.md#independent-follow-up-review) |
| HiNet | [HiNet 论文](https://arxiv.org/abs/2303.06095) · [公开提交 `17f0728`](https://github.com/mrchor/HiNet/tree/17f07286e10dc2432f21278c66abf3dc2321affe) | 保留共享和场景专有 SEI、SAN、CGC 和六个预测塔。SAN 沿用源码的全域 softmax 后屏蔽当前域，按迁移、当前域、共享的顺序拼接。CGC 沿用源码的两个全局共享专家，并把 softmax 从长度为 1 的轴改到四专家轴，使门控可学习。用项目的观测域标签训练，目标为两个任务 batch-mean BCE 之和。 [设计](../../experiments/published_models_20261215/HiNet/DESIGN.md) · [实现](../../experiments/published_models_20261215/HiNet/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/HiNet/REVIEW.md) |
| SDSP | [KDD 2025 论文](https://doi.org/10.1145/3711896.3737043) · [公开全文](https://arxiv.org/abs/2505.20227) · [公开提交 `1e0cf3b`](https://github.com/wenyiwy99/SDSP/tree/1e0cf3b186382c6a595750cec101c010b249307e) | 按源码实现单层 PLE、选择性共享、原型重建和逐任务域选择。训练目标为概率 BCE 加 `1e-4` 倍的重建误差。重建时对输入表征停止梯度，并用重建残差的未平方 Frobenius 范数训练原型编码器和解码器。完整批次沿用源码配额，增加真实尾批以覆盖全部 Train 行，方向距离仍取最后完整批次更新前的原型。保留 5 epoch 全域 warm-up、每两轮的 ε-greedy 域选择及各任务自己的域 AUC 奖励。 [设计](../../experiments/published_models_20261215/SDSP/DESIGN.md) · [实现](../../experiments/published_models_20261215/SDSP/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/SDSP/REVIEW.md) |
| AREAD | [AAAI 2025 论文](https://ojs.aaai.org/index.php/AAAI/article/view/33340) · [审阅全文 v2](https://arxiv.org/abs/2412.11905v2) · [公开提交 `eb0a5aa`](https://github.com/Chrissie-Law/AREAD-Multi-Domain-Recommendation/tree/eb0a5aa5becb2e75d71a7aa4e8b3967f8f1b2f7d) | 保留活跃的 MMoE、HEI、HEMP、Train 反事实增强和掩码评估。warm-up 和候选打分用末端概率平均值的 BCE，掩码训练与候选更新用各活跃末端 BCE 的平均值，均加源码的显式 L2。适配将刷新索引改为跨 epoch 的全局步数，恢复每个候选的完整初始状态，分离自然训练与候选采样流，并修正掩码路径和外层批次的域索引。 [设计](../../experiments/published_models_20261215/AREAD/DESIGN.md) · [实现](../../experiments/published_models_20261215/AREAD/CODER_IMPLEMENTATION_REPORT.md) · [审查](../../experiments/published_models_20261215/AREAD/REVIEW.md) |

MMFI 的后续审查读取用户提供的 20 页 ACM 全文 `3651312.pdf`，SHA-256 为 `f6cabe5db895536cac48210773e82be6c584ef67c700fd3303f22bc0f396ab5e`。复审按式 (2)–(13) 核对逐元素交互、专家混合、注意力、稀疏读出与目标函数。训练目标沿用公开代码的双任务平均 BCE 与耦合 Adam 权重衰减 `1e-6`。 [全文复审](../../experiments/published_models_20261215/MMFI/REVIEW.md#full-paper-re-review--2026-12-15)

本地模型源码均位于 `experiments/published_models_20261215/` 下。 [MGOE](../../experiments/published_models_20261215/MGOE/model.py) · [MMFI](../../experiments/published_models_20261215/MMFI/model.py) · [MPT-Rec](../../experiments/published_models_20261215/MPT-Rec/model.py) · [STEM](../../experiments/published_models_20261215/STEM/model.py) · [HiNet](../../experiments/published_models_20261215/HiNet/model.py) · [SDSP](../../experiments/published_models_20261215/SDSP/model.py) · [AREAD](../../experiments/published_models_20261215/AREAD/model.py)

HiNet 审查发现，MovieLens seeds 2023–2026 和 KuaiRand seeds 2022–2023 的 SAN 末层 ReLU 在初始化时将三个域的分数全部置零。此时 softmax 权重固定为 `1/3`，SAN 打分器和其场景 embedding 无梯度，跨域迁移仍使用可学习的 SEI 表征。这个行为来自固定的源码架构和初始化。 [SAN 审查](../../experiments/published_models_20261215/HiNet/REVIEW.md#5-remaining-risks)

SDSP 按审查过的公开公式本地实现，固定的上游树缺少软件许可文件。KuaiRand 学习率从公开 Douban、Amazon 设置迁移。 [SDSP 源码身份](../../experiments/published_models_20261215/SDSP/UPSTREAM.json) · [SDSP 预设](../../experiments/published_models_20261215/SDSP/presets.json)

AREAD 根据自然 Train 频数确定增强的接收域与供给域，再用已核验的实际物品 ID 选择供给样本。MovieLens 的接收域为 d0、供给域为 d1 和 d2，KuaiRand 的接收域为 d2 和 d0、供给域为 d1。反事实行只进入候选适配，候选打分及正式训练沿用各自的自然 Train 流。AREAD 的全局掩码刷新、完整回滚和独立采样是本地适配的一部分，结果对应这套三域实现。中断发生在某个 epoch 的 Validation 事件之前时，其已执行的部分掩码训练可能只在尝试墙钟时间中体现。 [AREAD 增强](../../experiments/published_models_20261215/AREAD/augmentation.py) · [AREAD 审查](../../experiments/published_models_20261215/AREAD/REVIEW.md)

## 数据、路由与选点

固定协议为 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。同一份原始行序按 80/10/10 划分，保留原始行键、全部样本及自然尾批。编码词表和 MovieLens 年龄 MinMax 缩放来自 Train，未知类别用 ID `0`。缓存读出时重新验证对应分割的有序特征、标签及原始行键指纹。 [数据加载](../../experiments/published_models_20261215/data.py) · [EXP068 协议实现](../../experiments/mdmt_history_information_20261103/protocol.py) · [冻结身份](../../experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/resolved_protocol.json)

| 数据集 | d0 / d1 / d2 | t0 / t1 | Train / Validation / Test 行数 | 各域 Train 行数 |
| --- | --- | --- | --- | --- |
| MovieLens-1M | 年龄 `{1,18}` / `{25}` / `{35,45,50,56}` | `rating > 3` / `rating > 4` | 800,167 / 100,021 / 100,021 | 155,949 / 318,599 / 325,619 |
| KuaiRand-Pure | `tab=0` / `tab=1` / `tab=4` | `is_click` / `long_view` | 2,006,132 / 250,767 / 250,767 | 172,782 / 1,743,898 / 89,452 |

- **MMFI (`mdmt`)** 用一个三域双任务成员。MovieLens 的六个类别字段和年龄组成 7 字段、21 对，KuaiRand 的 33 个类别字段组成 528 对。域指标进入条件与路由。训练中的六个分支先对整批计算再按域取出，评估使用冻结的 BatchNorm 统计量。
- **HiNet (`mdmt`)** 用一个三域双任务成员。从六个头中取每行所属域的两个分数，完整按原行序训练。
- **MGOE、MPT-Rec、STEM (`mtl`)** 每个域分别训练一个双任务成员。按原行键回填该域的两列分数，三个成员组成一个同 epoch 的选点。路由随机流以正式 seed 加 `100000 × route_id` 派生。打乱时每域每 epoch 生成一个无放回排列，MPT-Rec 保留原行序。
- **SDSP、AREAD (`mdr`)** 每个任务独立训练一个三域单任务成员。两个任务在同一 epoch 的状态共同选点，分别保留实际评分的掩码。SDSP 的提议掩码从下个 epoch 起生效。AREAD 每个成员先跑 100 个自然 warm-up 批次，首次搜索在掩码训练前执行，其后在全局掩码步 2,000、4,000 等位置刷新。每个候选用 5 批增强 Train 样本更新与剪枝，再用 5 批自然 Train 样本打分。参数量与训练成本合计两个任务成员。
- **MGOE 图输入** 从同域 Train 的有效实体、正事件边和历史建图。固定 20 个宏簇槽位，时间排序后在域内 Train 的 10%、30%、60% 处切分此前缀，同时间行使用同一先前快照。Train 查询本行之前的快照，Validation 与获准的 Test 查询完整 Train 快照。第一任务的历史取正事件，第二任务取曝光，均保留重复事件。MovieLens 直接读取原始 `user_id,movie_id,timestamp`。KuaiRand 按 P3 还原 `user_id,video_id,time_ms`，逐角色核对全部 36 个投影字段和值的行序。用 `--graph-source` 指定包含三个日志 `log_standard_4_08_to_4_21_pure.csv`、`log_standard_4_22_to_5_08_pure.csv`、`log_random_4_22_to_5_08_pure.csv` 和 `user_features_pure.csv`、`video_features_basic_pure.csv`、`video_features_statistic_pure.csv` 的目录。 [图构建](../../experiments/published_models_20261215/MGOE/graph.py) · [图身份键](../../experiments/published_models_20261215/MGOE/graph_keys.py) · [P3 脚本](../../experiments/history_exp/first/p3_prepare.py)

| 模型 | 固定配置 | 初始 Adam 学习率，依搜索顺序 | Batch | 最少 / 最多 epoch | 早停 patience |
| --- | --- | --- | ---: | ---: | ---: |
| MGOE | [MGOE.json](raw/configs/MGOE.json) | `5e-3`、`1e-3` | 1024 | 4 / 10 | 5 |
| MMFI | [MMFI.json](raw/configs/MMFI.json) | `1e-3`、`3e-4` | 2048 | 4 / 25 | 5 |
| MPT-Rec | [MPT-Rec.json](raw/configs/MPT-Rec.json) | `1e-4`、`1e-3` | 4000 | 5 / 10 | 3 |
| STEM | [STEM.json](raw/configs/STEM.json) | `1e-3`、`5e-4` | 4096 | 4 / 20 | 3 |
| HiNet | [HiNet.json](raw/configs/HiNet.json) | `1e-4`、`3e-4` | 4096 | 4 / 20 | 3 |
| SDSP MovieLens | [SDSP-movielens.json](raw/configs/SDSP-movielens.json) | `1e-2`、`1e-3` | 4096 | 7 / 20 | 4 |
| SDSP KuaiRand | [SDSP-kuairand.json](raw/configs/SDSP-kuairand.json) | `1e-3`、`1e-4` | 4096 | 7 / 20 | 4 |
| AREAD | [AREAD.json](raw/configs/AREAD.json) | `1e-3`、`5e-4` | 1024 | 4 / 20 | 3 |

1. 每个模型和数据集的 seed 2022 依次完成两条候选轨迹。每个 epoch 完成各路由及原生训练回调后，计算 Validation 六格 AUC 和 LogLoss。概率读出采用 FP32 sigmoid 和 EXP068 的 LogLoss 对数下限 `−100`，Macro 等权汇总六格。选点只看 `math.fsum(六格 AUC) / 6`，并列保留最早 epoch。早停按最高分连续未更新的验证次数计数。STEM 另有独立的 plateau 学习率衰减。
2. 比较两个候选各自的最高 Validation Macro AUC，严格并列取配置中列在第一位的学习率。保留获胜的 2022 轨迹，写入 `LR_SEARCH.json` 和 `CONFIGURATION_FROZEN.json`。其余 seeds 2023–2026 各从自身随机初始化训练一次，沿用该初始学习率。
3. 每个 seed 先在 `SELECTION_FROZEN.json` 封存选中 epoch、各路由状态哈希及数据、配置和来源身份。验证通过并写入 `TEST_AUTHORIZED.json` 后，评估入口才读取 Test 数组并以恢复的同一组成员评分。模型前向仅接收特征与必要的图键，评估器接收标签。正式目录保留标量日志、冻结与授权凭证，权重留在 RAM。 [训练及 Test 门](../../experiments/published_models_20261215/runner.py)

## 新建复现运行

EXP088 的 70 个正式 seed 均已完成，每个 seed 有一次选中 checkpoint 的 Test 读出。正式记录位于 `raw/<模型>/<数据集>/seed_<seed>.json`。以下命令用于已获 Test 授权的独立复现，写入新建的结果和缓存目录。训练入口在选点冻结后自动进入 Test 门。 [最终逐 seed 表](final/test_seed_metrics.csv)

在交付分支仓库根目录执行以下 Bash 设置。记录环境为 Linux x86_64、Python 3.13.5、PyTorch `2.9.0+cu126`，CPU 和 CUDA 均使用 FP32。新建环境时执行 `conda create -n exp088 python=3.13.5 pip` 和 `conda run -n exp088 python -m pip install -r requirements-phase0-3.lock PyYAML==6.0.2 pyarrow==19.0.1`，然后以 `conda run -n exp088 python -c 'import sys; print(sys.executable)'` 取得 `PUB_PYTHON` 的路径。 [依赖锁定文件](../../requirements-phase0-3.lock)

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
  local entry=$1 model=$2 dataset=$3 seed=$4 threads=$5 device=$6
  local data=$PUB_ML config="$model.json" visible=''
  local allocator_fraction='' allocator_mib=''
  local entry_kind=path entry_args=("$entry") flags=()
  case "$model" in
    SDSP)
      entry_kind=module
      entry_args=(-m "$entry")
      config="SDSP-$dataset.json"
      ;;
    HiNet|AREAD) ;;
    *) flags=(--model "$model") ;;
  esac
  if [[ $dataset == kuairand ]]; then
    data=$PUB_KR
    if [[ $model == MGOE || $model == AREAD ]]; then
      flags+=(--graph-source "$PUB_GRAPH")
    fi
  fi
  if [[ $device == cuda:0 ]]; then
    visible=${PUB_GPU:?set PUB_GPU to the admitted physical GPU UUID or index}
    case "$model" in
      MGOE) allocator_fraction=0.29 ;;
      MMFI) allocator_fraction=0.08333333333333333 ;;
      HiNet|AREAD) allocator_mib=1024 ;;
      SDSP) allocator_mib=768 ;;
    esac
    entry_args=(-c '
import runpy
import sys
import torch

kind, entry, fraction, cap_mib = sys.argv[1:5]
sys.argv = [entry, *sys.argv[5:]]
device = torch.device("cuda:0")
if cap_mib:
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    fraction = int(cap_mib) * 1024**2 / total_bytes
torch.cuda.set_per_process_memory_fraction(float(fraction), device)
if kind == "module":
    runpy.run_module(entry, run_name="__main__", alter_sys=True)
else:
    runpy.run_path(entry, run_name="__main__")
' "$entry_kind" "$entry" "$allocator_fraction" "$allocator_mib")
  fi
  CUDA_VISIBLE_DEVICES="$visible" PYTHONPATH="$PUB_REPO${PYTHONPATH:+:$PYTHONPATH}" \
    OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
    OPENBLAS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads" \
    "$PUB_PYTHON" -B -u "${entry_args[@]}" "${flags[@]}" --dataset "$dataset" --data "$data" \
    --config "$PUB_REPO/research_report/published_models_20261215/raw/configs/$config" \
    --seed "$seed" --device "$device" --threads "$threads" --output "$PUB_OUTPUT" --cache-dir "$PUB_CACHE"
}
```

在其他机器上替换三个数据目录为对应的绝对路径。MovieLens 原 CSV 的 SHA-256 为 `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4`，KuaiRand 正式处理表为 `a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f`。结果目录保存新轨迹收据，独立的临时缓存目录供同一次复现中的 seeds 共享处理数组、图身份键和 Train 图。

以下命令按正式端点记录的入口、后端和线程数设置。先完成各模型和数据集的 seed 2022，再沿用同一输出和缓存目录运行 seeds 2023–2026。MGOE KuaiRand 的 2023–2025 沿用 CPU 恢复入口，2026 使用单列的 CUDA 命令。每次 CUDA 启动前将 `PUB_GPU` 设为满足下节准入条件的物理卡 UUID 或索引。正式环境的精确命令、环境变量和包装见控制台日志及 `events.jsonl` 的首条 `start` 记录。 [控制台日志](raw/console/) · [30 项扩展运行凭证](raw/resources/EXP088_supplement_execution_20261216.json)

```bash
run_exp088 train_recovery.py MGOE movielens 2022 1 cpu
run_exp088 train.py MMFI movielens 2022 1 cpu
run_exp088 train.py MPT-Rec movielens 2022 1 cpu
run_exp088 train.py STEM movielens 2022 1 cpu
run_exp088 ../HiNet/run.py HiNet movielens 2022 2 cuda:0
run_exp088 experiments.published_models_20261215.SDSP.train SDSP movielens 2022 2 cuda:0
run_exp088 ../AREAD/run.py AREAD movielens 2022 2 cuda:0

run_exp088 train_recovery.py MGOE kuairand 2022 2 cpu
run_exp088 train.py MMFI kuairand 2022 2 cuda:0
run_exp088 train.py MPT-Rec kuairand 2022 1 cpu
run_exp088 train_recovery.py STEM kuairand 2022 1 cpu
run_exp088 ../HiNet/run.py HiNet kuairand 2022 2 cuda:0
run_exp088 experiments.published_models_20261215.SDSP.train SDSP kuairand 2022 2 cuda:0
run_exp088 ../AREAD/run.py AREAD kuairand 2022 2 cuda:0
```

```bash
run_exp088 train.py MGOE kuairand 2026 2 cuda:0
```

`train.py` 也可换成四个优先模型各自的独立入口。HiNet 和 AREAD 用各自的 `run.py`，SDSP 从 `examples/` 以模块方式启动，`PYTHONPATH` 包含仓库根目录。AREAD KuaiRand 的 `--graph-source` 用于核验 Train 物品身份。 [MGOE](../../experiments/published_models_20261215/MGOE/run.py) · [MMFI](../../experiments/published_models_20261215/MMFI/examples/train.py) · [MPT-Rec](../../experiments/published_models_20261215/MPT-Rec/examples/train.py) · [STEM](../../experiments/published_models_20261215/STEM/run.py) · [HiNet](../../experiments/published_models_20261215/HiNet/run.py) · [SDSP](../../experiments/published_models_20261215/SDSP/train.py) · [AREAD](../../experiments/published_models_20261215/AREAD/run.py)

入口用 `--config` 校验配置。以下只打印配置，SDSP 按数据集分别打印。

```bash
"$PUB_PYTHON" -B train.py --model STEM --print-config
"$PUB_PYTHON" -B ../HiNet/run.py --print-config
PYTHONPATH="$PUB_REPO" "$PUB_PYTHON" -B -m experiments.published_models_20261215.SDSP.train \
  --print-config --dataset movielens
PYTHONPATH="$PUB_REPO" "$PUB_PYTHON" -B -m experiments.published_models_20261215.SDSP.train \
  --print-config --dataset kuairand
"$PUB_PYTHON" -B ../AREAD/run.py --print-config
```

**CPU RAM 恢复。** 在新轨迹开始时选择 `run_exp088 train_recovery.py <模型> <数据集> <seed> <线程数> cpu`。进程在 Test 授权前中断且 `/dev/shm` 私有 tmpfs 状态仍可用时，以相同输出目录、配置、设备、线程和环境重发同一命令，从最后已提交边界恢复。`RECOVERY.json` 保存各次进程命令、游标和计时，`RECOVERY_SOURCE.json` 保存恢复代码哈希。 [恢复入口](../../experiments/published_models_20261215/examples/train_recovery.py) · [恢复实现](../../experiments/published_models_20261215/recovery.py) · [实施说明](RAM_RECOVERY_IMPLEMENTATION.md) · [独立审查](RAM_RECOVERY_REVIEW.md)

## CPU 与 CUDA 调度

正式端点中 34 个使用 CPU，36 个使用 CUDA。CUDA 包括 MGOE KuaiRand seed 2026、MMFI KuaiRand 五个 seed，以及 HiNet、SDSP、AREAD 在两个数据集的全部 30 个 seed。 [逐 seed 成本和后端](tables/seed_cost.csv)

启动前检查主机 RAM 使用率低于 90%，CUDA 运行另查 `nvidia-smi`、`torch.cuda.is_available()` 和可见设备映射。每张物理 GPU 独立准入，要求当前整卡显存和功耗分别低于各自上限的 85%，进程可放入 CUDA 可用物理容量，且本会话进程在该卡的实际显存合计不超过 8192 MiB。显存按 NVML 的 PID 记录核算，包含上下文和分配器之外的开销。进程数由实测资源决定，启动与分配后重测。PyTorch 分配器额度用于限制单进程的分配器。以上为 2026-12-16 21:12（北京时间）确认的准入口径。 [会话准入记录](raw/resources/session_admission_20261216.jsonl)

早期 KuaiRand Train 工程探针按当时的整卡 8192 MiB 口径记录。HiNet、SDSP、AREAD 的 NVML 进程显存峰值分别为 712、394、512 MiB，相应的 PyTorch 分配器预留峰值为 398、80、196 MiB。MMFI 的 2048 行完整 batch 更新及 RAM 恢复检查观测到进程峰值 1768 MiB 和分配器预留峰值 1452 MiB。 [扩展 CUDA 探针](raw/resources/EXP088_supplement_cuda_20261216_receipt.json) · [MMFI CUDA 探针](raw/resources/mmfi_kuairand_cuda_fixture_20261216T203942_receipt.json)

HiNet、SDSP、AREAD 的正式运行均从 `examples/` 启动，每进程 2 线程，分配器额度依次为 1024、768、1024 MiB。正式执行凭证记录各次运行使用的命令、准入记录、控制台日志和端点摘要。2026-12-16 23:50:41 至 12-17 03:58:30（北京时间）的扩展运行共有 3948 次资源采样，最高同时运行 13 个扩展进程，物理卡 0 和 1 分别为 6 和 7 个。该采样段内两卡的本会话显存峰值分别为 3112 和 3624 MiB，主机 RAM 峰值为 50.73%，报警数为 0。较早的 MMFI KuaiRand 正式采样记录两卡各 3688 MiB 的本会话显存占用。 [扩展正式执行凭证](raw/resources/EXP088_supplement_execution_20261216.json) · [扩展资源采样](raw/resources/EXP088_supplement_resources_20261216.jsonl) · [MMFI 正式监督记录](raw/resources/supervision_20261216T2010.log#L1188)

MGOE KuaiRand seed 2026 在物理卡 1 完成，进程内指定 `--device cuda:0 --threads 2`，分配器比例为 `0.29`。早先使用无索引 `cuda` 的尝试在设备初始化时结束。 [MGOE 正式启动日志](raw/console/MGOE-kuairand-2026-cuda1-RUyQHH.log)

MMFI KuaiRand 的五个 seed 均使用 `--device cuda:0 --threads 2`，分配器比例为 `0.08333333333333333`。seed 2022 的正式尝试 `run_4sfyl3bt` 在同一 CUDA 后端从随机初始化完成 `1e-3` 与 `3e-4` 两条候选，冻结 `1e-3` 和第 5 个 epoch。先前 CPU 尝试停在 Test 授权前。CUDA 端点核验后，CPU 状态记为 `SUPERSEDED`，私有 RAM 状态已清除。共保留 15 条在 Test 授权前中断或退出的尝试记录及已生成的日志前缀。 [MMFI 配置冻结](raw/MMFI/kuairand/CONFIGURATION_FROZEN.json) · [MMFI 选点凭证](raw/MMFI/kuairand/seed_2022_attempts/run_4sfyl3bt/SELECTION_FROZEN.json) · [CPU 替换及清理凭证](raw/resources/mmfi_kuairand_2022_cpu_handoff.json) · [中断台账](raw/resources/interrupted_attempts.tsv)

## 从官方标量记录重建表格

以下命令从仓库根目录执行。它从 EXP068 固定 Git blob 提取端点 CSV，结合交付分支 `raw/` 的标量记录和凭证重建表格。若本地缺少历史提交，命令会从同仓库的 EXP068 历史分支取回 Git 对象。`--final-dir` 导出 70 个 EXP088 正式端点与 110 个 EXP068 读出，均为选中 checkpoint 的 Test 结果。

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
PUB_TABLE_ARGS=(
  --exp068-endpoints "$PUB_TABLE_WORK/ENDPOINTS.csv"
  --raw-dir "$PUB_REPO/research_report/published_models_20261215/raw"
  --include-extra HiNet --include-extra SDSP --include-extra AREAD
)
"$PUB_PYTHON" -B "$PUB_REPO/research_report/published_models_20261215/tables.py" \
  "${PUB_TABLE_ARGS[@]}" --final-dir "$PUB_TABLE_WORK/final"
"$PUB_PYTHON" -B "$PUB_REPO/research_report/published_models_20261215/tables.py" \
  "${PUB_TABLE_ARGS[@]}" --output-dir "$PUB_TABLE_WORK/tables"
```

为重建完整名单，命令分别用 `--include-extra` 加入 HiNet、SDSP、AREAD。最终导出核对正式端点、冻结与授权凭证，生成性能主表、逐 seed 指标、主参照逐 seed 配对、主参照配对汇总和 MGOE 对 EXP068 八个自研变体的配对。CSV 依次包含 252、180、2940、588、1120 行数据。 [最终 Test 表](final/) · [固定 EXP068 端点](https://github.com/Caelestis1903/My-Research-Project/blob/c8675ae2923c15b6965884b140b5b646690cd95e/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv) · [扩展表设计](EXTENDED_TABLES_DESIGN.md) · [扩展表审查](EXTENDED_TABLES_REVIEW.md)

`--output-dir` 生成审计表，保留 Validation 与 Test 标量、逐组覆盖、逐 seed 成本、图成本，以及 2023–2026 敏感性汇总。正式性能数据取 `--final-dir` 的选中 Test 表。 [表格脚本](tables.py) · [审计表](tables/)

## 计算成本口径

- `seed_wall_seconds` 记录普通入口自启动计时至端点写入前的墙钟时间。恢复入口累计同一逻辑轨迹各进程已观测的墙钟时间。未监测到的中断末段、排队等待及被放弃尝试的时间不计入正式轨迹成本，中断尝试见单独台账。 [中断台账](raw/resources/interrupted_attempts.tsv)
- `fit_seconds` 覆盖最终保留轨迹从初始化至停止的预算，含成员构建、训练、原生回调与 Validation。`extra_search_seconds` 为 seed 2022 落选候选的成本，`all_fit_seconds` 把两者各计一次。预处理、Test 和各路由参数量另列。MPT-Rec 的潜在任务重分配、SDSP 的距离计算与域选择记入 `refresh`。AREAD 的阶段账目包括物品身份投影、增强构建、warm-up、掩码刷新、候选适配和打分，物品身份投影在每 seed 首条 fit 计一次。掩码主训练和原生阶段的优化步数各自对账，再相加。正式 CPU 记录的加速器时间及显存为零，CUDA 记录分别保留加速器时间与显存峰值。主机峰值 RSS 为进程累计高水位，计时反映运行期间共享机器的实际负载。 [扩展成本实现](EXTENDED_TABLES_IMPLEMENTATION.md)
- `graph_access.csv` 区分 P3 图身份键预处理和每域 Train 图。实测构建时间只对缓存未命中计费。冷启动按每个缓存键构建一次，五 seed 摊销将共享成本除以五。已存在的缓存可携带早先构建耗时，其原始尝试无法由缓存收据定位。阶段墙钟已包含当阶段的图访问。 [逐 seed 成本](tables/seed_cost.csv) · [图成本](tables/graph_cost_summary.csv) · [成本实现](TABLES_IMPLEMENTATION.md)
- EXP068 的参数和资源开销使用固定提交 `c8675ae2923c15b6965884b140b5b646690cd95e` 的成本文件、归档回执和原始架构，单独保存在 `exp068_costs.csv`。同一历史轨迹的两个估计器共用一份成本，累加时间及更新数、取内存峰值，并保留原始时间字段的计量边界。CSV 空值对应原始记录缺失或字段不适用。 [EXP068 成本](raw/resources/exp068_costs.csv) · [提取和校验凭证](raw/resources/exp068_costs_receipt.txt)
