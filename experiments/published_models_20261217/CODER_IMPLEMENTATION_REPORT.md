# CODER IMPLEMENTATION REPORT

## 共用训练器

[runner.py](runner.py) 复用 EXP088 的人口校验、张量批次、路由与六格读出。MMoE 和 PLE 各构建三个双任务成员，STAR 和 MultiFS 各构建两个三域单任务成员。每成员独立初始化、维护 Adam 与随机流。STAR 使用单域 Train 批及每域尾批。MultiFS 完成 Search、硬掩码固化与回绕后，以空状态 Adam 开始正式训练。首轮正式训练累计实际受掩码影响的字段数。模型代码与检查见 [MMoE、PLE、STAR 实现报告](MTL_STAR_IMPLEMENTATION.md) 和 [MultiFS 实现报告](MULTIFS_IMPLEMENTATION.md)。

每个候选依次覆盖 2022–2026，每种子按完整训练轮次的 Validation 六格等权 Macro AUC 选点。种子和候选比较均取最早的精确并列项。第 50 轮刷新峰值时沿用在线状态继续训练，最多至第 75 轮。任一候选至少两个种子选中第 75 轮时，冻结文件记录该候选和各种子曲线，整组进入 Validation-only 预算复核。

胜者的模型参数、STAR PN 缓冲和 MultiFS ticket 随完整状态驻留 CPU RAM。Test 入口同时校验冻结文件、源码与配置、人口身份、固定五种子及成员状态摘要；通过门控并提供 `--authorize-test` 时，写整组凭证后打开一次 Test 分割。五个端点各用同一次读出计算 AUC 和 LogLoss，并汇总均值与样本标准差。输出包含源代码 SHA-256、上游版本、人口收据、逐轮日志和冻结配置。各阶段记录耗时与 CUDA 内存峰值。主机 RSS 采用进程累计峰值。

## 启动入口

独立审查通过且用户批准后，从 [examples/train.py](examples/train.py) 启动。以下以 MovieLens MMoE 为例。批准范围含正式 Test 时追加 `--authorize-test`。

```bash
root=/home/xzf/Code/othermodels
suite="$root/My-Research-Project/experiments/published_models_20261217"
cd "$suite/examples"
conda run --no-capture-output -n phase0-3-env python train.py \
  --model MMoE --dataset movielens \
  --data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --config "$suite/MMoE/config.json" --seeds 2022 2023 2024 2025 2026 \
  --device cuda:0 --threads 1 \
  --output "$root/published_models_20261217_output" \
  --cache-dir /home_new/xzf/datasets/published_models_20261217_cache
```

PLE、STAR 和 MultiFS 使用各自同名目录下的 `config.json`。KuaiRand 使用 `--dataset kuairand --data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`。每组输出至 `--output/<model>/<dataset>/`，该目录由入口创建。

## 实现检查与待验证项

共用 Python 文件四项语法检查通过。[共用测试](tests/test_runner.py) 共 29 项通过，覆盖四份配置、CLI 参数、原行位置回填与尾批、单次 sigmoid、预算边界、MultiFS 阶段及字段计数、冻结和状态门控，以及一份模拟 Test 分割产生五个种子端点。测试使用小型 CPU 张量和模拟对象。真实数据、CUDA 和正式实验验证留待用户批准的 RUN 阶段。
