# EXP092 · PLE-MTL 复核资料

[研究报告](REPORT.md) · [设计](../../experiments/ple_recheck_20261218/DESIGN.md) · [实现说明](../../experiments/ple_recheck_20261218/CODER_IMPLEMENTATION_REPORT.md) · [独立审查](../../experiments/ple_recheck_20261218/REVIEW.md) · [执行记录](raw/resources/EXPERIMENT_EXECUTION_REPORT.json)

本次新增组在两数据集均选 R1，四项均超出 ±1.5%。合并 EXP091 历史候选后，Validation 选出 MovieLens R1、KuaiRand C4。两种选择及历史对照在[四项偏差表](analysis/overall_gaps.csv)中分列。

## 离线复算

在含报告的仓库根目录运行。[check_gaps.py](check_gaps.py) 只依赖 Python 标准库，读取本目录和 [EXP091](../published_models_20261217/raw/PLE/) 的冻结记录、单种子 JSON，核对候选、配置、种子、选点和六格均值。以下命令逐行比对输出与归档 CSV，成功时 `diff` 无输出。无需 GPU、原始样本或权重。

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_recheck_20261218
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
report=research_report/ple_recheck_20261218
conda run --no-capture-output -n phase0-3-env python -B "$report/check_gaps.py" \
  | diff --strip-trailing-cr -u "$report/analysis/overall_gaps.csv" -
conda run --no-capture-output -n phase0-3-env python -B -m pytest \
  -p no:cacheprovider -q "$report/test_check_gaps.py"
```

[三项测试](test_check_gaps.py)覆盖样本标准差、含边界的偏差判断、冻结身份与三种选参范围。加上训练协议的 51 项测试，[联合检查](raw/resources/tests-combined.txt)共通过 54 项。

| 要复核的内容 | 归档 |
| --- | --- |
| Validation 选参、峰值与末轮、更新步数及成本 | [候选](analysis/validation_candidates.csv) · [逐种子](analysis/validation_seeds.csv) |
| Test 两指标、六格、支持量与论文偏差 | [逐种子](analysis/test_seeds.csv) · [五种子汇总](analysis/paper_comparison.csv) · [配对差与区间](analysis/paired_changes.csv) |
| 标签分布、常数参照及汇总方式 | [正例与行数](analysis/train_rate_reference.csv) · [LogLoss 诊断](analysis/logloss_aggregation_diagnostic.csv) |
| 输入文件、行序与特征覆盖 | [来源与摘要](raw/resources/input-origin.json) · [切分](analysis/split_order_composition.csv) · [MovieLens](analysis/movielens_metadata.csv) · [KuaiRand](analysis/video_feature_overlap.csv) |
| 源码、样本指纹、逐轮事件、冻结、授权及评测 | [MovieLens](raw/PLE/movielens/) · [KuaiRand](raw/PLE/kuairand/) |

## 运行环境与新增成本

[训练提交](raw/resources/training-head.txt)为 `e42479d328eace4000962af0c3acf83f2f039a09`。每个数据集各完成两配置 × 五种子 × 三个独立域成员。每条轨迹同步训练三个成员。下表仅计本次 20 条轨迹和 10 个 Test 端点，历史轨迹只读。训练列列出墙钟与 CUDA 事件累计秒数，Validation 和 Test 列为计分秒数，进程 RSS 是截至评测结束的累计峰值。

| 数据集 | RTX 3090 物理卡与 PID | 轮次 | 训练墙钟 / CUDA 秒 | Validation / Test 秒 | 显存分配 / 保留峰值 MiB | RSS 峰值 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens | 1 · 137026 | 218 | 433.42 / 433.42 | 21.91 / 0.50 | 1510 / 2160 | 1508 |
| KuaiRand | 0 · 136581 | 251 | 1651.01 / 1650.96 | 69.68 / 1.49 | 1605 / 2304 | 2671 |

[独立环境](raw/resources/versions.txt)使用 Python 3.13.5、PyTorch 2.9.0+cu126、CUDA 12.6，[依赖锁](../../requirements-phase0-3.lock)的 50 项版本一致。两个进程都以 UUID 限定单卡，逻辑设备为 `cuda:0`。FP32 训练关闭 AMP 和 TF32。PyTorch 对旧版 TF32 设置接口发出弃用提示，见 [MovieLens](raw/resources/movielens-console-warnings.txt) 和 [KuaiRand](raw/resources/kuairand-console-warnings.txt)。两进程均以 0 退出。权重仅保存在运行时内存，归档保留选中状态哈希。[资源采样](raw/resources/resources-progress.log) · [MovieLens 启动记录](raw/resources/movielens-invocation.txt) · [KuaiRand 启动记录](raw/resources/kuairand-invocation.txt)

## 重新训练

下列命令用于在上述训练提交的独立工作区复跑 Validation。先核对 `nvidia-smi` 和 PyTorch CUDA，按[设计第 7 节](../../experiments/ple_recheck_20261218/DESIGN.md)逐卡确认资源，运行期间保持源码与 HEAD 不变。每次使用新的输出路径。**只有另获正式 Test 授权时**，才在相应训练命令启动前追加 `--authorize-test`，由入口在冻结和状态核验完成后读出。复核现有结果用上面的离线命令即可。

```bash
set -eu
repo=/home/xzf/Code/othermodels/baselines_20261217
experiment="$repo/experiments/ple_recheck_20261218"
cd "$experiment/examples"
test "$(git rev-parse HEAD)" = e42479d328eace4000962af0c3acf83f2f039a09
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_recheck_20261218
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$(mktemp -d /home_new/xzf/ple_recheck_20261218_XXXXXXXX)
CUDA_VISIBLE_DEVICES=GPU-4ac4b341-3045-1093-fec3-492516863e5a \
  conda run --no-capture-output -n phase0-3-env python -B train.py \
  --model PLE --dataset kuairand --config "$experiment/config_kuairand.json" \
  --data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv \
  --output "$run/output" --cache-dir "$run/cache" \
  --seeds 2022 2023 2024 2025 2026 --device cuda:0 --threads 1
CUDA_VISIBLE_DEVICES=GPU-2a59fb49-6bef-5320-74ab-ffb24d056908 \
  conda run --no-capture-output -n phase0-3-env python -B train.py \
  --model PLE --dataset movielens --config "$experiment/config_movielens.json" \
  --data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --output "$run/output" --cache-dir "$run/cache" \
  --seeds 2022 2023 2024 2025 2026 --device cuda:0 --threads 1
```
