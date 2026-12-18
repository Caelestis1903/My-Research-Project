# PLE-MTL 训练协议复核 · CODER IMPLEMENTATION REPORT

## 实现

按本目录 `DESIGN.md` 实现两个数据集的 R1/R2 矩阵。MovieLens 的 LR 为 0.01，KuaiRand 为 0.003，R1 与 R2 的 batch 分别为 2048、40960。每组 K=2，训练预算、Adam 参数、模型结构和其余超参数逐项与 EXP091 冻结获选配置匹配。配置加载以完整 JSON 的规范化哈希核对字段、类型、数值及候选顺序。

新增文件

- `config_movielens.json`、`config_kuairand.json` — 两个固定配置。
- `examples/train.py` — 从本目录 examples 启动的独立入口。
- `runner.py` — 历史身份核验、配置加载、EXP091 训练入口、双重选参、冻结与 Test 评价收据。
- `tests/test_ple_recheck.py` — 合成数据、冻结收据与门控检查。

训练直接调用 EXP091 的 `run_candidates`，其内部 `fit`、三域成员构建、独立随机数生成器、Adam、批迭代、取峰、预算控制、评价和 RAM 状态保存均沿用原实现。每个数据集包含十条新候选轨迹。每轮日志由实际训练循环记录 optimizer 更新次数、行数、标签数、逐任务 BCE 与权重、Validation 六格及资源成本。本次入口在冻结前及授权前复核实际 Adam 参数组、逐域步数、累计步数、尾批覆盖量、Validation 支持量及最早峰值规则。

历史身份来自两份 EXP091 `CONFIGURATION_FROZEN.json` 和对应 `SOURCE.json`。固定 SHA-256、提交 `912c88a9f94437d816093df8d75fd6384565014b`、每项复用源码哈希及实际人口 schema/fingerprint 联合验证。历史原始路径和 inode 属于旧运行环境，人口一致性使用冻结的内容指纹及 schema；本次运行另外冻结当前数据文件路径、文件身份及缓存路径。历史 C1–C4 的冻结 Validation 轨迹纳入六候选选参，历史 Test 收据未参与此流程。

`CONFIGURATION_FROZEN.json` 包含 `paper_lr_winner`、`unified_winner`、`choice_order`、历史四候选、两新候选完整轨迹摘要、每种子三域选中状态的哈希与几何、人口和源收据。两项选择均按原精度五种子峰值平均 AUC，精确并列按预设顺序。历史源文件及配置、此次两份配置、新入口、runner、DESIGN、当前 Git 提交及运行环境由 `SOURCE.json` 记录。

Test 门按纸面 LR 获选配置核对五种子、三域成员几何与全部 RAM 状态哈希，重复核验冻结收据、候选矩阵、预算、历史控制、源码、人口和实际训练日志。显式授权且验证完成后写入 `TEST_AUTHORIZED.json`，随后调用原 EXP088 人口对象的 `_arrays("test")`，各 seed 恢复并校验同一选点状态，调用原 `score_split` 同次取得 AUC 和 LogLoss。每个 seed 保存独立端点，聚合保存五种子均值、样本 SD 及资源成本。历史成本和本次训练成本分别保存在 history、tuning_cost。已有授权收据或端点的输出组拒绝重复评价。

## 运行与复核入口

工作目录 `experiments/ple_recheck_20261218/examples`。由 runner 传入 `--model PLE --dataset {movielens,kuairand} --data <absolute-path> --config <absolute-path> --output <absolute-root> --cache-dir <absolute-path> --seeds 2022 2023 2024 2025 2026 --device cuda:<index> --threads 1 --authorize-test`。实际输出组为 `<absolute-root>/PLE/<dataset>`，创建时要求该组不存在。CUDA 设备 UUID、PID、软件版本、后端设置和成本写入日志。逐卡并发准入测量与 OOM 恢复由当前会话 runner 执行。

供独立 reviewer 检查的核验入口为 `historical_receipt`、`resolved_configs`、`validate_candidate`、`audit_training`、`choose`、`verify_group`、`final_evaluate`。测试命令在代码仓库根目录运行。

```bash
CONDA_ENVS_PATH=/home_new/xzf/envs/ple_recheck_20261218 \
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
conda run --no-capture-output -n phase0-3-env python -B -m pytest \
  -p no:cacheprovider -q \
  experiments/ple_recheck_20261218/tests/test_ple_recheck.py \
  experiments/published_models_20261217/tests/test_runner.py \
  experiments/published_models_20261217/tests/test_mtl.py
```

结果为 **51 passed in 3.03s**。其中 16 项为本次新增检查，覆盖两个真实冻结历史收据与配置、精确并列的两项选择、合成 PLE 的实际 Adam 与尾批更新、五个 Test 端点及重复评价拒绝、未授权、预算待审查、配置/源/人口/冻结/状态/几何不匹配、缺失候选、错误获选配置和实际 optimizer 日志不匹配。35 项原有训练与模型测试一并通过。

## 边界与待处理情况

- EXP088 原人口构造会按统一协议生成三分割数据缓存。训练访问接口 `fit_arrays()` 仅打开 Train 与 Validation，正式 Test 的 `_arrays("test")` 调用位于新授权门之后。
- E75 预算审查沿用 EXP091 行为，记录 `BUDGET_REVIEW` 并停止正式评价。若触发需按 DESIGN 由独立审查确定同条件延长预算，然后执行补足训练与评价。
- 技术中断写入 `FAILED.json`，包含异常、授权状态和已完成的 Test seeds，并保留冻结收据、原日志及端点。授权后补齐须由受监督的恢复步骤核验原冻结配置和完整状态哈希，跳过已有端点。本入口提供正常有限矩阵运行，后续中断恢复需按实际失败情况执行。
- 正式 GPU 训练、数据访问和研究结果分析属于后续 RUN/ANALYZE 阶段。本次检查使用合成数据及已有 Validation 冻结收据。历史目录、旧源码和日志未修改。未产生模型权重、checkpoint 或优化器文件。
