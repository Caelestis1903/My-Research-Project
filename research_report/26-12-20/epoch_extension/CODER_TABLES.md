# CODER IMPLEMENTATION REPORT — EXP094 汇总表

2026-12-21。按批准的 DESIGN.md §8–10 实现补充实验表。设计 SHA256 为 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`。

## 交付

| 文件 | 职责 | SHA256 |
|---|---|---|
| `build_tables.py` | 认证库存和补跑凭证，生成 Validation 与授权后的 Test 表、覆盖、配对统计、成本和阶段记录 | ca9ca96ca9faa8d667d699a0b36091c6636f051f6b4fca408ba087c004289df0 |
| `check_tables.py` | 合成数据检查。覆盖标量、阶段、五种子配对、预算、冻结授权逻辑 | 0752ef11b325e932da04704a8c79281dd223aeb737052644ead85d1990eeabce |

输入采用 A 的 `trigger_manifest.json`、B 的 `FIT_COMPLETE.json` 和域 worker 的 `RESULT.json`，以及 C 的 `runs/extension_path.json`、`VALIDATION_SELECTION_FROZEN.json`、`RAM_READBACK.json` 等收据。读取每条 attempt 的原始事件日志和 prefix parity。按 receipt SHA、epoch 连续覆盖、严格最早最高点、patience/min、实际 cap、选点状态哈希、域回调的 b/H/r 分支复核完整性。根据 supervisor 已审定的 next_cap 检查 +50 路径，同 cap 技术/前缀重试和 RAM 丢失后的合法重放保留独立记录。冻结文件中的路径、receipt、hash、prefix disposition 与 ledger 实际终点逐键核对。最终接受条件 b<H。

## 表定义

| 产物 | 内容 |
|---|---|
| `extension_path.csv`、`attempt_cost.csv` | 24 键的实际全部 attempts，cap / schedule horizon / b / H / r / stop reason、历史及本次成本、重试、进程时长和峰值驻留、prefix 覆盖/判定 |
| `validation_epochs.csv`、`epoch_routes.csv`、`native_stages.csv`、`attempt_events.csv` | 每 attempt 每 epoch 的原标量、train objective/BCE、LR/GRL、state/mask/RNG/order、optimizer updates、原生阶段、成本、支持数及比例；域长曲线复用的资源记录标记历史来源 |
| `historical_validation_epochs.csv` 等四张历史曲线表 | inventory 中 16 个原 EXP088 触发候选的完整历史 Validation 事件及 route/native phase。域原始曲线身份由 inventory 的域覆盖收据和 prefix parity 提供 |
| `prefix_parity.csv` | 各完成 attempt 的原始 parity 内容、最早差异和路径 |
| `validation_selected.csv` | 全 inventory 历史选点、补跑键的历史/prefix/extended、EXP088 正式未触发种子与域未触发种子的原端点引用、域 callback returned 端点。保留 V/F 原语义 |
| `selected_summary.csv` | 按原 source/scope/role/config/readout、split、stage、区域和指标独立汇总；仅完整2022–2026五 seed 生成均值和样本SD |
| `paired_seed.csv`、`paired_summary.csv` | 相同数据集、seed、split 的历史/prefix/extended 有向差值和原登记对照。样本SD、95% t CI（2.776445105197799 × SD/√5）、AUC 正向/LL 负向胜数、平负数 |
| `availability.json` | inventory 覆盖、待补跑键、严格非末轮完成数、冻结状态、各 cohort seed 及指标覆盖 |
| `test_selected.csv` | 仅显式开启授权后生成。原 EXP088 全70正式标量与补充后70端点（含57原未触发），以及固定EXP068的110原端点组成历史及更新两个180端点 panel。保留真实推理数、历史复用、alias、原 receipt 和选点身份 |

宏平均和域/任务等权平均分别保留。Traffic 为原 `sample_weighted_cell_*`，使用样本数加权；Pooled 的 AUC 和 LL 使用原 evaluator 记录的实际 pooled 指标。六格支持、positive/negative 与 positive rate 允许从明确计数导出；稀疏已有结果缺失的指标由 availability 标记。域局部表仅生成对应域的两任务格及域均值。原正式 EXP088 比较沿原表设计，七模型对 EXP068 M3oE、HyperGate、AutoIFS online，MGOE 另对八个注册变体。相同数据集与 split 的原正式 population 支持逐格一致性核验。原冻结 operating point 保留。Validation-only screen 和域诊断只有 Validation 输出。

## Runner 调用

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_epoch_20261221/examples
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_epoch_20261221
export PYTHONPATH=/home/xzf/Code/othermodels/baselines_20261217:/home_new/xzf/va_hat_20261220:/home/xzf/Code/phase0-3
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B ../build_tables.py --require-complete
# 独立冻结、RAM readback、one-shot claim 及所有70正式 Test scalars 完成后
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B ../build_tables.py --include-test --require-complete
```

默认 `--report` 为本补充 ER 路径，默认 manifest 为 ER/trigger_manifest.json。必要时用 `--manifest` 指定实际审定路径。无 `--require-complete` 时可输出已完成的 Validation 和 availability，完整正式注册配对等待全量。表先在 ER 下临时目录完成计算和写入，再替换对应产物。Test 导出校验独占 claim、freeze、manifest、真实 RAM readback 收据、正式 Test 完成计数和每个新推理 one-shot marker。授权后，由 C 生成的70标量与原库存 canonical SHA 连接。固定 EXP068 通过原 tables.py 的 `read_historical` 验证原 Git blob、selected/test identity、协议、六格与种子，再依据该文件精确行号取原 traffic/pooled 标量。原正式表继续作为历史参考。

## 基本检查

使用上述独立 Conda 环境，执行 `python -B ../check_tables.py`。结果：

```
PASS: scalar normalization, paired statistics, complete five-seed roster, +50 retry path, synthetic authorization gate
```

合成检查覆盖六格/域/traffic/pooled、positive rate、paired SD 和 CI、AUC/LL 方向、缺 seed、期望原 cap+50 重复路径及状态哈希、跳过 cap 拒绝、Test freeze 缺失和 RAM readback 篡改拒绝、七模型完整 panel、原注册配对行数（单 stage 主比较2940，MGOE变体1120）。代码 AST 解析通过。实际全 inventory、前缀训练、真实模型及 Test 原始结果的核对与导表等待独立 reviewer 和 runner。本阶段使用源码、表头和合成数据完成实现检查，无真实数据训练或新 Test 读取。实际 ER ledger / freeze / Test 结果尚未生成，集成产物由 runner 根据上述入口完成。
