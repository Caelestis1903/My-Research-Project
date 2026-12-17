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

## 正式 CUDA 端点

七个模型在两个数据集上各提供 seeds 2022–2026 的正式端点，共 70 个，训练与选点均使用 CUDA。七个模型–数据集组从头重训了原先使用 CPU 的 34 个端点，连同各组 seed 2022 的落选候选共 41 条新 fit。MMFI KuaiRand 和 HiNet、SDSP、AREAD 两个数据集的 35 个独立 CUDA 端点原样保留。MGOE KuaiRand 2026 经沿用判定保留原 CUDA 端点。 [最终逐 seed 表](final/test_seed_metrics.csv) · [发布凭证](raw/resources/gpu_replay_publication.json) · [原 CPU/CUDA 混合版复现说明](https://github.com/Caelestis1903/My-Research-Project/blob/ab874036811669f5aac74d7270394a726f735d23/research_report/published_models_20261215/REPRODUCTION.md)

MGOE KuaiRand 的新、旧冻结所选初始学习率均为 `0.005`，两份冻结的 2026 矩阵条目逐字段相等。已执行的 `decide` 返回 `REUSE`。官方端点保留原 `seed_2026_attempts/run_y6f0mg_g` 的选点和唯一 Test 授权，原冻结以 `CONFIGURATION_FROZEN_2026_ORIGINAL.json` 单独保存。同组 2022–2025 使用新冻结。 [沿用判定](raw/resources/gpu_replay_mgoe_kuairand_2026_decision.json) · [原冻结](raw/MGOE/kuairand/CONFIGURATION_FROZEN_2026_ORIGINAL.json)

在交付分支 `26-12-15` 的仓库根目录运行后续 Bash 命令。表格重建只使用 Git 中的标量凭证。两条训练路径须先获得相应复现的 Test 授权，使用新的输出与缓存根。每组从 seed 2022 开始，两个候选都在 CUDA 上训练并按 Validation 六格宏平均 AUC 选择。每个正式 seed 的入口冻结唯一选中状态后生成一次 `TEST_AUTHORIZED.json`，随即执行一次 Test 读出。落选候选只使用 Train 和 Validation。

```bash
set -o pipefail
PUB_REPO=$(git rev-parse --show-toplevel)
PUB_REPORT="$PUB_REPO/research_report/published_models_20261215"
PUB_EXAMPLES="$PUB_REPO/experiments/published_models_20261215/examples"
PUB_PYTHON=${PUB_PYTHON:-/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python}
```

运行环境为 Linux x86_64、Python 3.13.5、PyTorch `2.9.0+cu126`、CUDA 12.6。训练使用 FP32，关闭 TF32 和 cuDNN benchmark。新建同版本环境可执行 `conda create -n exp088 python=3.13.5 pip` 和 `conda run -n exp088 python -m pip install -r requirements-phase0-3.lock PyYAML==6.0.2 pyarrow==19.0.1`，然后用 `conda run -n exp088 python -c 'import sys; print(sys.executable)'` 取得 `PUB_PYTHON` 的路径。 [依赖锁定文件](../../requirements-phase0-3.lock)

## 从官方标量记录重建表格

从当前交付提交的 `raw/` 直接重建选点 Test 表和成本表。唯一的历史输入是 EXP068 固定 Git blob 中的比较端点 CSV。命令在临时目录解出已提交的标量，并保留 `raw/`、`final/`、`tables/` 的相对布局。

```bash
pub_exp068() {
  local csv=$1 commit=c8675ae2923c15b6965884b140b5b646690cd95e
  if ! git -C "$PUB_REPO" cat-file -e "$commit^{commit}"; then
    git -C "$PUB_REPO" fetch origin research/26-11-04-gaussian-domain-coverage || return
  fi
  git -C "$PUB_REPO" show "$commit:research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv" \
    > "$csv" || return
  test "$(git -C "$PUB_REPO" hash-object "$csv")" = a3d7aa3e2035f0b7ff55406e260fc59c880ba254
}

pub_tables() {
  local raw=$1 out=$2
  local args=(--raw-dir "$raw" --exp068-endpoints "$out/ENDPOINTS.csv" --require-cuda
              --include-extra HiNet --include-extra SDSP --include-extra AREAD)
  pub_exp068 "$out/ENDPOINTS.csv" || return
  "$PUB_PYTHON" -B "$PUB_REPORT/tables.py" "${args[@]}" --final-dir "$out/final" || return
  "$PUB_PYTHON" -B "$PUB_REPORT/tables.py" "${args[@]}" --output-dir "$out/tables"
}
```

```bash
PUB_TABLE_WORK=$(mktemp -d "${TMPDIR:-/tmp}/exp088-tables.XXXXXXXX")
PUB_REPORT_REL=research_report/published_models_20261215
git -C "$PUB_REPO" archive HEAD -- "$PUB_REPORT_REL/raw" | tar -x -C "$PUB_TABLE_WORK" || exit
pub_tables "$PUB_TABLE_WORK/$PUB_REPORT_REL/raw" "$PUB_TABLE_WORK/$PUB_REPORT_REL" || exit
```

`--final-dir` 导出 70 个 EXP088 正式 CUDA 端点与 110 个 EXP068 选中 Test 读出。五份 CSV 为性能主表、逐 seed 指标、主参照逐 seed 配对、主参照配对汇总和 MGOE 对 EXP068 八个变体的配对，数据行数依次为 252、180、2940、588、1120。`--output-dir` 导出十份审计 CSV，提供 Validation 与 Test 标量、逐组覆盖、逐 seed 与汇总成本、建图成本，以及 2023–2026 敏感性汇总。 [最终 Test 表](final/) · [审计及成本表](tables/) · [固定 EXP068 端点](https://github.com/Caelestis1903/My-Research-Project/blob/c8675ae2923c15b6965884b140b5b646690cd95e/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv)

## CUDA 数据与资源

训练入口从 `experiments/published_models_20261215/examples/` 运行，显式传入绝对数据路径、配置、seed、线程、`--device cuda:0`、输出根与缓存根。`CUDA_VISIBLE_DEVICES` 将选中的物理卡 UUID 映射为进程内的 `cuda:0`。34 项替换启动器内置下列数据路径。全新重放可在其他机器上为同一份数据设置绝对路径。缓存供同次重放各 seed 共享处理数组、图键和 Train 图。

```bash
PUB_ML=/home_new/xzf/datasets/ml-1m/ml-1m.csv
PUB_KR=/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv
PUB_GRAPH=/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv
# 将 PUB_GPU 设为选定物理卡的 UUID，再测量该卡的 PyTorch 可用容量。
: "${PUB_GPU:?set PUB_GPU to the selected physical GPU UUID}"
PUB_USABLE_MIB=$(CUDA_VISIBLE_DEVICES="$PUB_GPU" "$PUB_PYTHON" -B -c '
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible CUDA device")
print(torch.cuda.get_device_properties(0).total_memory // 1024**2)
') || exit
```

MovieLens 原 CSV 的 SHA-256 为 `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4`，KuaiRand 正式处理 CSV 为 `a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f`。MGOE KuaiRand 用图源重建和核验图身份键，AREAD KuaiRand 用同一图源核验 Train 物品身份。 [数据、路由与选点](#数据路由与选点)

每张物理卡独立准入。当前整卡显存使用率须低于 85%，当前主机 RAM 须低于 90%，新进程须能放入 CUDA 可用物理容量。按 NVML 汇总本会话在该物理卡上各 PID 的完整显存占用，含 CUDA 上下文和分配器外显存，合计上限为 8192 MiB。启动器为新进程和在跑进程尚未分配的额度预留实际空间，整卡 85% 按当前实测值判定。每卡并发进程数由这些资源条件决定。用户于 2026-12-17 05:32:47 UTC 下达取消功耗准入的指令。第 4 次启动（MGOE MovieLens seed 2022，05:33:51.843 UTC）仍由旧版启动器 `223a5d87c` 执行，实测功耗 249.41 W、功率上限 350 W，功耗和其余条件均通过原准入判定。首条 `power_gate: false` 采样记录于 05:34:10.472 UTC，后续 30 次启动均由新版执行，功耗与功率上限只记录为遥测。启动后和首次显存分配后重采样，PID 尚未出现在 NVML 时等待该卡重采样。 [启动及采样实现](GPU_REPLAY_LAUNCH_IMPLEMENTATION.md) · [启动台账](raw/resources/gpu_replay/launches.jsonl) · [资源采样](raw/resources/gpu_replay/samples.jsonl)

下面的函数给出实际替换批次的「线程数、分配器额度 MiB、完整进程预留 MiB」。MGOE KuaiRand 2026 的预留配置也可在新冻结下确需重训时使用。正式沿用的原 2026 运行是 `--device cuda:0 --threads 2`、分配器比例 `0.29`。 [替换显存校准](raw/resources/gpu_replay/memory_calibration.tsv) · [MGOE 原 2026 启动日志](https://github.com/Caelestis1903/My-Research-Project/blob/ab874036811669f5aac74d7270394a726f735d23/research_report/published_models_20261215/raw/console/MGOE-kuairand-2026-cuda1-RUyQHH.log)

```bash
pub_cuda_profile() {
  case "$1/$2/$3" in
    MGOE/kuairand/202[2-6])    printf '2 1024 2048\n' ;;
    MGOE/movielens/202[2-4])   printf '1 1024 2048\n' ;;
    MGOE/movielens/202[56])    printf '1 512 1536\n' ;;
    MMFI/movielens/2022)       printf '1 2048 3072\n' ;;
    MMFI/movielens/2023)       printf '1 512 1536\n' ;;
    MMFI/movielens/202[4-6])   printf '1 256 1280\n' ;;
    MPT-Rec/kuairand/2022)     printf '1 2048 6144\n' ;;
    MPT-Rec/kuairand/202[3-6]) printf '1 512 1536\n' ;;
    MPT-Rec/movielens/202[23]) printf '1 512 1536\n' ;;
    MPT-Rec/movielens/202[4-6]) printf '1 256 1280\n' ;;
    STEM/kuairand/2022)        printf '1 2048 6144\n' ;;
    STEM/kuairand/202[34])     printf '1 768 1792\n' ;;
    STEM/kuairand/202[56])     printf '1 512 1536\n' ;;
    STEM/movielens/2022)       printf '1 1024 2048\n' ;;
    STEM/movielens/202[3-6])   printf '1 512 1536\n' ;;
    *) return 2 ;;
  esac
}
```

## 从固定历史提交重放 34 个替换端点

本路径依赖历史提交 `ab874036811669f5aac74d7270394a726f735d23`。启动器核验配置和批准源码身份。装配器读取该历史提交的标量凭证，组合 34 个新端点、35 个独立保留端点和按条件处理的 MGOE KuaiRand 2026。配置与选点在新 staging 内由 CUDA seed 2022 生成。 [重放设计](GPU_REPLAY_DESIGN.md) · [装配器](gpu_replay_publish.py)

```bash
PUB_BASE=ab874036811669f5aac74d7270394a726f735d23
if ! git -C "$PUB_REPO" cat-file -e "$PUB_BASE^{commit}"; then
  git -C "$PUB_REPO" fetch origin 26-12-15 || exit
  git -C "$PUB_REPO" cat-file -e "$PUB_BASE^{commit}" || exit
fi
PUB_STAGE=$(mktemp -d "${TMPDIR:-/tmp}/exp088-cuda.XXXXXXXX")
mkdir -p "$PUB_STAGE"/{raw,cache,console,resources}

pub_replace() {
  local model=$1 dataset=$2 seed=$3
  local threads allocator reserve log profile
  shift 3
  profile=$(pub_cuda_profile "$model" "$dataset" "$seed") || return
  read -r threads allocator reserve <<< "$profile"
  log=$(mktemp "$PUB_STAGE/console/$model-$dataset-$seed.XXXXXXXX.log") || return
  "$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_launch.py" run --stage "$PUB_STAGE" \
    --usable-mib "$PUB_USABLE_MIB" --allocator-mib "$allocator" --reserve-mib "$reserve" \
    --gpu "$PUB_GPU" --model "$model" --dataset "$dataset" --seed "$seed" "$@" 2>&1 | tee "$log"
}
```

`pub_replace MPT-Rec movielens 2022 --dry-run` 可核对启动参数。各任务在前台共用同一个 `PUB_STAGE`，下列循环依序跑完 34 条。并发运行时等同组 2022 正式完成后再派发后续 seed，并在启动及分配后用 `"$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_launch.py" sample --stage "$PUB_STAGE" --usable-mib "$PUB_USABLE_MIB" --reserve-mib "$RESERVE" --log` 记录采样。`RESERVE` 是待启动任务的完整进程预留 MiB，启动器也会独立核对该卡准入。 [完整参数与监督方法](GPU_REPLAY_LAUNCH_IMPLEMENTATION.md)

```bash
while read -r model dataset final_seed; do
  for ((seed=2022; seed<=final_seed; seed++)); do
    pub_replace "$model" "$dataset" "$seed" || exit
  done
done <<'MATRIX'
MGOE movielens 2026
MGOE kuairand 2025
MMFI movielens 2026
MPT-Rec movielens 2026
MPT-Rec kuairand 2026
STEM movielens 2026
STEM kuairand 2026
MATRIX
```

MGOE KuaiRand seed 2022 完成后即可运行判定。历史冻结与 2026 原凭证校验通过、两次 Validation 学习率赢家均为 `0.005` 且 2026 矩阵条目相等时，沿用原授权和原冻结。判定要求重训时，使用本次 CUDA 胜出的学习率新跑 2026。

```bash
"$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_publish.py" decide \
  --replay-raw "$PUB_STAGE/raw" > "$PUB_STAGE/mgoe_2026_decision.json" || exit
cat "$PUB_STAGE/mgoe_2026_decision.json"
PUB_DECISION=$("$PUB_PYTHON" -B -c 'import json,sys; print(json.load(sys.stdin)["action"])' \
  < "$PUB_STAGE/mgoe_2026_decision.json") || exit
case "$PUB_DECISION" in
  REUSE) ;;
  RERUN) pub_replace MGOE kuairand 2026 --rerun-mgoe-kuairand-2026 || exit ;;
  *) exit 1 ;;
esac
```

全部任务完成后装配正式标量目录、审计和成本表及选点 Test 表。

```bash
pub_exp068 "$PUB_STAGE/ENDPOINTS.csv" || exit
"$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_publish.py" assemble \
  --replay-raw "$PUB_STAGE/raw" --staging-dir "$PUB_STAGE/publication" \
  --exp068-endpoints "$PUB_STAGE/ENDPOINTS.csv" || exit
PUB_PUBLISHED_RAW="$PUB_STAGE/publication/raw"
mkdir -p "$PUB_PUBLISHED_RAW"/{resources,console}/gpu_replay
cp "$PUB_STAGE"/resources/{launches,samples}.jsonl "$PUB_PUBLISHED_RAW/resources/gpu_replay/"
cp "$PUB_STAGE"/console/*.log "$PUB_PUBLISHED_RAW/console/gpu_replay/"
```

实际交付的重放日志位于 `raw/console/gpu_replay/`，资源采样、启动台账与标定在 `raw/resources/gpu_replay/`。台账首条标记为 `power_gate: false` 的样本记录于 05:34:10 UTC。MMFI MovieLens seed 2026 的启动样本记录了待分配 PID，进程在下一次采样前完成，该条的 NVML 分配后完整进程显存观测缺失。分配器记录、退出及唯一授权凭证可核对。 [执行摘要](raw/resources/gpu_replay/execution_summary.json) · [控制台日志](raw/console/gpu_replay/) · [启动台账](raw/resources/gpu_replay/launches.jsonl) · [NVML 采样](raw/resources/gpu_replay/samples.jsonl) · [观测缺口](raw/resources/gpu_replay/nvml_observation_gap.json) · [装配与校验](GPU_REPLAY_TABLES_IMPLEMENTATION.md)

## 从空目录全新 CUDA 重放七个模型

新目录中的十四个模型–数据集组各自搜索并冻结，七十个正式 seed 均从初值训练，包括 MGOE KuaiRand 2026。它使用本次新冻结，并生成本次唯一的选点和授权。此路径使用当前版本源码和锁定配置。下面的串行命令在同一物理卡上为每次启动独立采样。MMFI KuaiRand 沿用 2 线程和分配器比例 `0.08333333333333333`，MMFI MovieLens 沿用上节 1 线程和按 seed 的分配器 MiB。HiNet、SDSP、AREAD 均用 2 线程，分配器分别为 1024、768、1024 MiB。分配器比例按该卡 CUDA 可用内存换算预留，另计至少 1024 MiB 的进程开销。 [原扩展启动参数](raw/resources/EXP088_supplement_execution_20261216.json)

```bash
PUB_FRESH=$(mktemp -d "${TMPDIR:-/tmp}/exp088-fresh.XXXXXXXX")
mkdir -p "$PUB_FRESH"/{raw,cache,console,resources}

pub_fresh() (
  local model=$1 dataset=$2 seed=$3
  local threads allocator reserve profile data=$PUB_ML config="$model.json"
  local kind=path entry=train.py flags=()
  case "$model" in
    HiNet) threads=2; allocator=1024; reserve=2048; entry=../HiNet/run.py ;;
    SDSP) threads=2; allocator=768; reserve=1792; kind=module
          entry=experiments.published_models_20261215.SDSP.train; config="SDSP-$dataset.json" ;;
    AREAD) threads=2; allocator=1024; reserve=2048; entry=../AREAD/run.py ;;
    *)
      flags=(--model "$model")
      if [[ "$model/$dataset" == MMFI/kuairand ]]; then
        threads=2
        allocator=0.08333333333333333
        reserve=$("$PUB_PYTHON" -B -c 'import math,sys; print(math.ceil(int(sys.argv[1])*float(sys.argv[2])+1024))' \
          "$PUB_USABLE_MIB" "$allocator") || exit
      else
        profile=$(pub_cuda_profile "$model" "$dataset" "$seed") || exit
        read -r threads allocator reserve <<< "$profile"
      fi
      ;;
  esac
  if [[ $dataset == kuairand ]]; then
    data=$PUB_KR
    if [[ $model == MGOE || $model == AREAD ]]; then
      flags+=(--graph-source "$PUB_GRAPH")
    fi
  fi
  local group="$PUB_FRESH/raw/$model/$dataset"
  if [[ -e "$group/seed_$seed.json" ]] ||
     compgen -G "$group/seed_${seed}_attempts/*/TEST_AUTHORIZED.json" > /dev/null; then
    printf 'Endpoint or Test authorization already exists in %s (seed %s)\n' "$group" "$seed" >&2
    exit 1
  fi
  "$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_launch.py" sample --stage "$PUB_FRESH" \
    --usable-mib "$PUB_USABLE_MIB" --reserve-mib "$reserve" --log |
    "$PUB_PYTHON" -B -c '
import json
import sys

sample = json.load(sys.stdin)
print(json.dumps(sample))
if not any(card["uuid"] == sys.argv[1] and card["admit"] for card in sample["cards"]):
    raise SystemExit("Selected GPU did not meet admission conditions")
' "$PUB_GPU" || exit
  cd "$PUB_EXAMPLES" || exit
  CUDA_VISIBLE_DEVICES="$PUB_GPU" PYTHONPATH="$PUB_REPO${PYTHONPATH:+:$PYTHONPATH}" \
    NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
    OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" \
    OPENBLAS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads" \
    "$PUB_PYTHON" -B -u -c '
import runpy
import sys
import torch

kind, entry, allocator, usable_mib = sys.argv[1:5]
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible CUDA device")
device = torch.device("cuda:0")
total = torch.cuda.get_device_properties(device).total_memory
if total // 1024**2 != int(usable_mib):
    raise SystemExit("CUDA usable capacity differs from admission sample")
fraction = float(allocator) if "." in allocator else int(allocator) * 1024**2 / total
torch.cuda.set_per_process_memory_fraction(fraction, device)
sys.argv = [entry, *sys.argv[5:]]
if kind == "module":
    runpy.run_module(entry, run_name="__main__", alter_sys=True)
else:
    runpy.run_path(entry, run_name="__main__")
' "$kind" "$entry" "$allocator" "$PUB_USABLE_MIB" "${flags[@]}" --dataset "$dataset" --data "$data" \
    --config "$PUB_REPORT/raw/configs/$config" --seed "$seed" --device cuda:0 --threads "$threads" \
    --output "$PUB_FRESH/raw" --cache-dir "$PUB_FRESH/cache" 2>&1 |
    tee "$PUB_FRESH/console/$model-$dataset-$seed.log"
)
```

```bash
for dataset in movielens kuairand; do
  for model in MGOE MMFI MPT-Rec STEM HiNet SDSP AREAD; do
    for seed in 2022 2023 2024 2025 2026; do
      pub_fresh "$model" "$dataset" "$seed" || exit
    done
  done
done
pub_tables "$PUB_FRESH/raw" "$PUB_FRESH" || exit
```

并发复现时，在同一会话按卡跟踪每个训练 PID，启动和分配后重测显存及 RAM，并按上节资源口径准入。授权前异常先保留失败尝试，以原 batch、FP32 和同 seed 初值重试。若 2022 已写冻结，先确认无授权、无后续依赖，再把失败冻结随该次尝试归档。授权后中断应核对原标量凭证，无法核实读出时将该 seed 登记为技术阻塞。 [恢复规则](GPU_REPLAY_LAUNCH_IMPLEMENTATION.md#采样与恢复)

四个优先模型也有独立入口。HiNet 和 AREAD 使用各自的 `run.py`，SDSP 在 `examples/` 用模块入口并在 `PYTHONPATH` 中提供仓库根目录。 [MGOE](../../experiments/published_models_20261215/MGOE/run.py) · [MMFI](../../experiments/published_models_20261215/MMFI/examples/train.py) · [MPT-Rec](../../experiments/published_models_20261215/MPT-Rec/examples/train.py) · [STEM](../../experiments/published_models_20261215/STEM/run.py) · [HiNet](../../experiments/published_models_20261215/HiNet/run.py) · [SDSP](../../experiments/published_models_20261215/SDSP/train.py) · [AREAD](../../experiments/published_models_20261215/AREAD/run.py)

## 计算成本口径

- `seed_wall_seconds` 记录正式轨迹自训练入口开始到端点写入前的墙钟时间。排队和失败尝试另由启动台账记录。 [启动台账](raw/resources/gpu_replay/launches.jsonl)
- `fit_seconds` 覆盖最终保留轨迹从初始化至停止的预算，含成员构建、训练、原生回调与 Validation。`extra_search_seconds` 为 seed 2022 落选候选的成本，`all_fit_seconds` 把两者各计一次。预处理、Test 和各路由参数量另列。MPT-Rec 的潜在任务重分配、SDSP 的距离计算与域选择记入 `refresh`。AREAD 的阶段账目包括物品身份投影、增强构建、warm-up、掩码刷新、候选适配和打分，物品身份投影在每 seed 首条 fit 计一次。掩码主训练和原生阶段的优化步数各自对账，再相加。成本表保留 CUDA 加速器时间和 PyTorch 已分配、已预留显存峰值。主机峰值 RSS 为进程累计高水位，计时反映运行期间共享机器的实际负载。 [扩展成本实现](EXTENDED_TABLES_IMPLEMENTATION.md)
- `graph_access.csv` 区分 P3 图身份键预处理和每域 Train 图。实测构建时间只对缓存未命中计费。冷启动按每个缓存键构建一次，五 seed 摊销将共享成本除以五。已存在的缓存可携带早先构建耗时，其原始尝试无法由缓存收据定位。阶段墙钟已包含当阶段的图访问。 [逐 seed 成本](tables/seed_cost.csv) · [图成本](tables/graph_cost_summary.csv) · [成本实现](TABLES_IMPLEMENTATION.md)
- EXP068 的参数和资源开销使用固定提交 `c8675ae2923c15b6965884b140b5b646690cd95e` 的成本文件、归档回执和原始架构，单独保存在 `exp068_costs.csv`。同一历史轨迹的两个估计器共用一份成本，累加时间及更新数、取内存峰值，并保留原始时间字段的计量边界。CSV 空值对应原始记录缺失或字段不适用。 [EXP068 成本](raw/resources/exp068_costs.csv) · [提取和校验凭证](raw/resources/exp068_costs_receipt.txt)
