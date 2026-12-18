# EXP093 复现指南

作者提供了 KuaiRand 原始 CSV，未提供 PLE 训练脚本。这里复现本项目的 [PLE / MMoE 诊断实验](../../experiments/ple_protocol_20261218/DESIGN.md)。**直接使用作者文件训练 PLE 的组合是 `kuairand A PLE`**。只查数表见第 1 节，重新训练见第 2–4 节，已有日志重新导表见第 5 节。

A 保留文件行序，按 `tab=0/1/4` 分域，每域分别按 80% / 10% / 10% 切分，用该域全量特征拟合编码器。每个种子训练三个独立的双任务模型，任务依次为 `is_click` 和 `long_view`。

## 1. 只查已有结果

以下 Bash 命令只读 [汇总表](analysis/seed_summary.csv) 和 [论文对照表](analysis/paper_summary.csv)，无需 GPU、缓存或原始 CSV。第一条筛出作者数据上 PLE 选中轮的六格等权均值和第 0 域长观看指标。第二条查看本地诊断 Test 均值减去论文 Table 2 的差值。换成 `MMoE` 可查对照。

```bash
repo=/home/xzf/Code/othermodels/baselines_20261217
report="$repo/research_report/ple_protocol_20261218"
awk -F, 'NR==1 || ($1=="kuairand" && $2=="A" && $3=="PLE" &&
  $5=="selected" && $6=="native" && ($8=="macro" || $8=="d0t1") &&
  $10=="2022-2026")' "$report/analysis/seed_summary.csv"
awk -F, 'NR==1 || ($1=="kuairand" && $2=="A" && $3=="PLE" &&
  $5=="macro" && $8=="delta" && $9=="2022-2026")' "$report/analysis/paper_summary.csv"
```

`role=validation` 是本次验证，`diagnostic_test` 是本次受控读出，`formal_archived_test` 是历史正式结果。逐种子查 [seed_metrics.csv](analysis/seed_metrics.csv)，按模型配对查 [contrast_summary.csv](analysis/contrast_summary.csv)。主结果取 `2022-2026`，`2022-2025` 是同批轨迹前四个种子的汇总。

## 2. 选定源码

**本机用当前 HEAD 重建**时，沿用第 1 节的 `repo`，跳过克隆步骤。程序将实际 HEAD、依赖文件、配置绝对路径写进来源记录。只要 HEAD 改变，原准备记录就无法通过主入口校验。每次重建都使用新缓存、新审批和新输出。

**要复现固定训练源并接着做逐域回放**，先在独立克隆中切到 `79bd289f9b27504a4a6aa59caf99ecfe99846f33`。这个版本还没有本次报告，保留第 1 节的报告目录供查阅。以下稀疏检出包含历史模型、EXP068 协议、四个模型与数据集组合的存档配置、事件和逐种子结果。

```bash
source_repo=/home/xzf/Code/othermodels/baselines_20261217
src_root=$(mktemp -d /home_new/xzf/exp093-src.XXXXXXXX)
repo="$src_root/project"
git clone --no-checkout --branch 26-12-17 "$source_repo" "$repo"
git -C "$repo" fetch --no-tags "$source_repo" \
  refs/remotes/origin/main:refs/remotes/upstream/main
git -C "$repo" sparse-checkout set --no-cone \
  '/AGENTS.md' '/requirements-phase0-3.lock' \
  '/research_plans/26-11-03/experiment_queue.yaml' \
  '/experiments/mdmt_history_information_20261103/' \
  '/experiments/published_models_20261215/' '/experiments/published_models_20261217/' \
  '/experiments/ple_recheck_20261218/' '/experiments/ple_protocol_20261218/' \
  '/experiments/ple_domain_stop_20261218/' \
  '/research_report/ple_recheck_20261218/raw/PLE/movielens/' \
  '/research_report/published_models_20261217/raw/PLE/kuairand/' \
  '/research_report/published_models_20261217/raw/MMoE/'
git -C "$repo" switch --detach 79bd289f9b27504a4a6aa59caf99ecfe99846f33
```

上面的本机命令从本地工作库取主分支历史。异机从 [项目仓库](https://github.com/Caelestis1903/My-Research-Project) 克隆时，确认远端 `26-12-17` 已包含两次冻结提交，用仓库 URL 代替 `"$source_repo"` 执行 `git clone`，保留所有分支历史并跳过上面的本地 `fetch`。稀疏检出若还要读取本次报告，需在包含报告的版本上加入 `/research_report/ple_protocol_20261218/`。

两种方式都需要 `main` 的历史对象。`prepare` 从 Git 解析下面两个文件的 blob ID，现场分别以 `eb9b1573`、`b14ab1cc` 开头。只复制 `examples/` 或下载源码压缩包无法执行本流程。

```bash
history_rev=228cd7752754f248072c1793a46312aaaebc27e2
git -C "$repo" rev-parse HEAD \
  "$history_rev:experiments/history_exp/first/p3_prepare.py" \
  "$history_rev:m3oe/examples/run_kuaishou.py"
```

## 3. 准备共享数据

在同一 Bash 会话中依次运行。现场使用 [核验后的环境](raw/resources/verified/versions.txt)，Python 3.13.5、PyTorch 2.9.0+cu126、pandas 2.2.3、scikit-learn 1.6.1，依赖见 [锁文件](../../requirements-phase0-3.lock)。`mktemp` 为本次运行分配独立目录，记下打印的路径，后续审批和导出都用它。

```bash
source /home_new/xzf/envs/miniconda3/etc/profile.d/conda.sh
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218_checked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d /home_new/xzf/exp093-run.XXXXXXXX)
cache="$work/cache"
raw="$work/raw"
approval="$work/POPULATION_APPROVED.json"
printf '%s\n' "$work"
cd "$repo/experiments/ple_protocol_20261218/examples"
shared=(
  --ml-data /home_new/xzf/datasets/ml-1m/ml-1m.csv
  --p3-data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv
  --author-data /home_new/xzf/datasets/kuairand/kuai_rand.csv
  --cache-dir "$cache"
  --config "$repo/experiments/ple_protocol_20261218/matrix.json"
)
conda run --no-capture-output -n phase0-3-env python -B train.py prepare "${shared[@]}"
sha256sum "$cache/AUDIT.json"
```

即使只跑 `A/PLE`，`prepare` 和 `train` 都要求三份 CSV 及相同的绝对路径。`processed/` 下的是本项目 P3 文件。作者文件在上一级目录，SHA-256 为 `1791e29af552ebd21adb4c791136089624cb9d4c8defabf0f39524b4dad69798`。保留原行序、字段和缺失值。准备后至所有组结束，保持源码、HEAD、配置、缓存和输入文件不变，程序还检查文件的设备号、inode、大小和时间戳。

完整复现还需六份 KuaiRand-Pure 文件。程序从 P3 文件向上两级定位 `/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data/`，文件名和哈希见 [对齐回执](raw/resources/verified/alignment.json)。

```text
log_standard_4_08_to_4_21_pure.csv
log_standard_4_22_to_5_08_pure.csv
log_random_4_22_to_5_08_pure.csv
user_features_pure.csv
video_features_basic_pure.csv
video_features_statistic_pure.csv
```

**训练前核验。** 对照 [现场核验记录](raw/resources/verified/aggregate-preflight.json) 检查本次 `PREPARATION.json` 的来源、输入身份和 `audit_sha256`。从 `AUDIT.json` 核对 12 个方案的 `available`、分区计数、拟合范围、各组分区交集及 `kr_alignment`。原始表缺失或对齐失败时，`prepare` 仍可能结束，此时 `E_order` 不可用。完整复现要求 `p3_alignment_available` 和 `author_mapping_available` 均为真，核对 2,507,666 行和重复键处理。作者数据三个域的 Train / Validation / Test 行数依次为 `142469 / 17809 / 17809`、`1789131 / 223641 / 223642`、`74532 / 9316 / 9317`。

历史 G 的预处理会在专用缓存中写出三分区数组，训练器只取 Train 和 Validation。其他方案按各自分区隔离标签，跨方案可能有重叠事件。全域编码会使用留出集特征。缓存留在运行目录内，不随报告发布。

核验通过后，由主会话负责人手工新建 `$work/POPULATION_APPROVED.json`，填写本次审计文件的 SHA-256、实际提交、批准范围和 UTC 时间。主入口检查 `audit_sha256`，逐域回放还检查 `source_commit`。两级审批均不得自动生成或沿用存档批准文件。

```json
{
  "audit_sha256": "<本次 AUDIT.json 的 64 位十六进制摘要>",
  "source_commit": "<本次 git rev-parse HEAD 的完整输出>",
  "scope": "<核准的组和种子，仅 Train 与 Validation>",
  "approved_utc": "<本次批准的 UTC 时间>"
}
```

## 4. 按组训练

[固定矩阵](../../experiments/ple_protocol_20261218/matrix.json) 每次运行一个数据集、方案和模型的组合，按顺序跑完五个种子。全矩阵有 24 组、120 条轨迹。入口只接受有编号的可用 CUDA 设备，示例使用现场 `kuairand/A/PLE` 的 `cuda:1`。该组采用本地 C4 配方，学习率为 0.0003，批大小为 2048，每组专家数为 2。

按项目资源规则逐卡选择 `gpu`，在当前显存占用和功耗均低于 85%、主机内存占用低于 90% 时启动。本次会话在单卡训练显存达到 8 GiB 时停止向该卡新增任务，每次分配后重新测量。

| 数据集 | 可选方案 | 模型 | 可申请诊断 Test 的方案 |
| --- | --- | --- | --- |
| `kuairand` | `G D T E E_order A S` | `PLE`、`MMoE` | `A` |
| `movielens` | `G D T E S` | `PLE`、`MMoE` | `E` |

G 先全局切分再分域。D 先分域再切分，沿用原编码。T 仅用域内 Train 拟合，E 用域内全量特征拟合。KuaiRand 的 E 保留 P3 行序，E_order 按作者事件顺序重排 P3，A 直接读作者文件。S 复用 MovieLens E 或 KuaiRand A 的数据，更改训练配方。

```bash
gpu=cuda:1
exp093_train_group() {
  test -r "$approval" || return 1
  conda run --no-capture-output -n phase0-3-env python -B train.py train "${shared[@]}" \
    --population-approval "$approval" --dataset "$1" --arm "$2" --model "$3" \
    --seeds 2022 2023 2024 2025 2026 --device "$gpu" --threads 1 \
    --output "$raw" --test-approval-timeout "$4"
}
```

每组启动前选定以下一种方式。组目录 `$raw/<dataset>/<arm>/<model>` 必须尚不存在。进程在校验前创建目录，即使失败也保留现场。主入口没有续训或单独 Test 命令，权重只在当前进程的内存里。

### 只做 Train 和 Validation

```bash
exp093_train_group kuairand A PLE 0
# 可选的同数据对照
# exp093_train_group kuairand A MMoE 0
```

最后一个参数是审批等待秒数。程序即使在超时为 0 时也会先检查审批文件，所以请使用新目录且不放置 `APPROVE_TEST.json`。具备资格的组通常在 `VALIDATION_ONLY.json` 中记录 `TEST_APPROVAL_TIMEOUT`，其余组记录 `VALIDATION_ONLY`。出现 `BUDGET_REVIEW` 时先复核预算。

### 同组训练后等待人工审批

若本轮预先获准按受控流程读出，启动时将等待设为现场使用的 7200 秒。下面四组分别执行、分别核验。其余 20 组按矩阵使用上节的 0 秒方式运行。G 的正式 Test 只引用存档。

```bash
exp093_train_group kuairand A PLE 7200
exp093_train_group kuairand A MMoE 7200
exp093_train_group movielens E PLE 7200
exp093_train_group movielens E MMoE 7200
```

1. 保持训练进程前台运行。等本组 `events.jsonl` 出现 `configuration_frozen` 和 `awaiting_test_approval` 后，在另一终端进入本组目录。用 `sha256sum CONFIGURATION_FROZEN.json seed_202{2..6}.json` 核对冻结事件和五个文件摘要。
2. 核对 `SOURCE.json`、`POPULATION.json`、准备记录、五个种子及模型配方。每个种子应选择六格等权 Validation Macro AUC 首次达到最高值的轮次，选中轮和三个域的状态摘要要与冻结记录、峰值事件一致。若至少两个种子选中第 75 轮，`budget_review_required` 为真，程序不进入审批等待。
3. 主会话负责人确认该组获准后，在**当前组目录**手工创建 `APPROVE_TEST.json`，例如 `$raw/kuairand/A/PLE/APPROVE_TEST.json`。`configuration_sha256` 填本组冻结文件摘要，每组独立授权。

```json
{
  "configuration_sha256": "<本组 CONFIGURATION_FROZEN.json 的 64 位十六进制摘要>",
  "scope": "EXP093 kuairand/A/PLE selected five-seed diagnostic Test only",
  "approved_utc": "<本组批准的 UTC 时间>"
}
```

进程复验来源、分区、选点和内存状态，写入 `TEST_AUTHORIZED.json` 后才读该组 Test，每个种子只评估一次。检查五份 `test_seed_*.json` 和 `TEST_SUMMARY.json` 的 `COMPLETE`。超时或退出后，补放审批文件无法恢复内存状态。出现 `FAILED.json` 时先检查授权和已完成种子，保留原记录，避免重复读出。

## 5. 从聚合记录导出表格

在仓库根目录用 `-m` 调用 [导出器](../../experiments/ple_protocol_20261218/tables.py)。它读取各组日志及历史正式端点，无需原始数据、GPU 或训练缓存。`--raw` 指向包含数据集子目录的根目录。

若从第 1 节直接跳到这里，先用下面的命令选取报告日志并分配新目录。若要导出第 4 节的新结果，保留训练时的变量，跳过此代码块。

```bash
source /home_new/xzf/envs/miniconda3/etc/profile.d/conda.sh
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218_checked
raw="$report/raw"
work=$(mktemp -d /home_new/xzf/exp093-export.XXXXXXXX)
printf '%s\n' "$work/analysis"
```

两种情况都执行以下命令。

```bash
cd "$repo"
conda run --no-capture-output -n phase0-3-env python -B -m experiments.ple_protocol_20261218.tables \
  --raw "$raw" --historical-report "$repo/research_report" --output "$work/analysis"
```

即使只跑一组，导出器也会读取全部四组历史端点并按完整矩阵列行。先查 `matrix_status.csv` 的 `validation_present`、`test_present` 和 `group_failure`，缺失值为 `NA`。完整运行的 [执行回执](raw/resources/EXPERIMENT_EXECUTION_REPORT.json) 记录了 120 条验证轨迹、4 份 Test 授权和 20 个诊断 Test 结果。

## 6. 可选的逐域停止回放

[补充实验](../../experiments/ple_domain_stop_20261218/DESIGN.md) 只用 Train 和 Validation。完整扫描需 MovieLens E/S、KuaiRand A/S 各两模型的八组冻结记录，以及同一轮的原始缓存、输入文件和数据审批。仅有报告里的 JSON 与 CSV 无法回放。补充入口强制检查主训练提交为 `79bd289f…`、原文件哈希、文件属性和 `matrix.json` 绝对路径。

所有主训练进程退出后，仅在第 2 节的**独立克隆**中执行 `git -C "$repo" switch --detach 5197f698ff466801e0cc5d55ea8ecfda49a72d0f`，保留同一路径和第 3 节的变量。回放要求专用 Conda 环境，原始记录、补充输出、补充分析目录相互独立。

```bash
cd "$repo/experiments/ple_domain_stop_20261218/examples"
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_domain_stop_20261218
stop_args=(--cache-dir "$cache" --population-approval "$approval"
           --original-raw "$raw" --output "$work/stop-raw")
conda run --no-capture-output -n phase0-3-env python -B run.py scan "${stop_args[@]}"
```

检查 `$work/stop-raw/SCAN.json`。`pending_freeze` 表示原组尚未冻结，`covered` 可直接使用原曲线。只对 `tasks` 列出的 `censored` 域逐个执行 `replay`。以下取自 [现场任务清单](domain_stop/raw/SCAN.json)，本次清单中有相同任务才运行，设备优先匹配原记录。

```bash
conda run --no-capture-output -n phase0-3-env python -B run.py replay "${stop_args[@]}" \
  --dataset movielens --arm E --model MMoE --seed 2023 --domain 0 --device cuda:1 --threads 1
```

回放从第 1 轮开始，须精确复现已有轮次和状态摘要。检查各次 `RESULT.json` 的状态，完成清单后导出。

```bash
conda run --no-capture-output -n phase0-3-env python -B run.py export "${stop_args[@]}" \
  --analysis "$work/stop-analysis"
```
