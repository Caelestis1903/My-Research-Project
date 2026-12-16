# EXP088 扩展基线表 · CODER IMPLEMENTATION REPORT

## 实现

- `tables.py` 的 `--final-dir` 和 `--output-dir` 接受可重复的 `--include-extra`。默认四模型之后按 HiNet、SDSP、AREAD 顺序追加。显式纳入的模型须有两个数据集、每个数据集五个正式 seed 的凭证。最终导出还检查新增模型的启动凭证，发现已开始的模型被省略时返回错误。审计入口保留优先模型的覆盖状态。 [设计](EXTENDED_TABLES_DESIGN.md) · [名单与凭证](tables.py#L685)
- 最终五张 CSV 使用通过冻结、路由、人口、授权、选点和日志核验的选中 Test 端点。`test_mgoe_variant_pairs.csv` 使用历史 `(arm, estimator)` 标识匹配 MGOE 与八组 EXP068 变体的 1,120 个逐 seed 差值。两端 ID 回连 `test_seed_metrics.csv`。发布使用既有暂存流程，README 链接五张 CSV。 [最终导出](tables.py#L828)
- HiNet 使用通用成本字段。SDSP 汇总两个任务路由的 warmup、search 和验证后 refresh。AREAD 按 Validation 路由记录核对六类原生阶段，对账两次 LR fit 与正式完成记录。共享 Train 物品身份成本归首个实际 fit，外层更新、原生更新及两者合计分别入账。阶段时间和计数沿 `fit_`、`extra_search_`、`all_fit_` 三组列输出，五 seed 汇总对可加成本求和并记录内存峰值。 [成本核验](tables.py#L462)

## 基本检查

- 指定 Python 环境的语法检查与 `git diff --check` 均通过。用相同的临时凭证目录运行修改前后的脚本，四张原有最终 CSV 和十张默认审计 CSV 逐字节一致。
- 临时凭证验证默认、仅追加 HiNet、全量三种名单。逐 seed 指标、主表、基准逐 seed 配对、配对汇总的行数分别为 `150 / 210 / 1680 / 336`、`160 / 224 / 2100 / 420`、`180 / 252 / 2940 / 588`。三种名单的 MGOE 补充表均有 1,120 个完整配对键。重算六格等权 Macro、配对差值、参照 ID、样本标准差、95% 区间及胜数。全量名单换参数顺序重复导出后逐字节一致。
- 拒绝检查覆盖已开始却省略、仅齐一个数据集、错误 Test 角色、授权指纹变化、重复授权凭证以及 Validation 晚于 Test 授权。失败后已有临时交付逐字节一致。空 attempt 目录和锁文件不触发启动判定。SDSP 的阶段时间和 AREAD 的原生阶段时间被篡改时，审计在写出前失败。
- 核对 SDSP 两路的 phase 行数、更新数及 refresh 时间。核对 AREAD 首个 LR 候选获胜与被弃用两种情况、2023–2026 的零额外搜索、优化更新三个口径及五 seed 的行数、更新数、forward 数和内存峰值汇总。
- 临时检查脚本为 `/tmp/exp088-extended-tables.QsFEQrUj/check.py`，使用项目 Python 和 `PYTHONDONTWRITEBYTECODE=1` 运行。该脚本使用固定 EXP068 CSV、前次工程夹具及本次构造的标量凭证，导出和拒绝检查的产物均位于 `/tmp`。

## 正式验收进度

本次逐一核验了 110 个固定 EXP068 Test 端点和当时可用的 34 个 EXP088 正式端点。全矩阵导出和新增模型成本核验使用临时标量凭证。正式全量导出及新增模型的原生成本验收依赖两数据集的完整正式凭证。

## SDSP 冻结候选状态修正

SDSP seed 2022 的最终导出和审计均按 runner replay 的候选顺序，逐项比对 `LR_SEARCH.json` 与 `CONFIGURATION_FROZEN.json` 中两个 LR 候选的 `selected_state_sha256`。每项须包含两条任务路由的状态哈希。候选列表或状态缺失、顺序错误、哈希不一致均终止读取，错误指明凭证路径和 seed，单项错误同时指明候选序号。 [导出检查](tables.py#L317) · [runner replay](../../experiments/published_models_20261215/SDSP/train.py#L175) · [审查复现](EXTENDED_TABLES_REVIEW.md#3-实现偏差)

项目 Python 的语法检查与 `git diff --check` 通过。修正前的复现接受替换后的胜出状态，修正后在冻结状态检查处拒绝同一替换。四项 CPU 工程检查通过，覆盖完整 SDSP 和 AREAD runner 凭证、胜出状态替换，以及弃用候选的状态替换、顺序调换与缺项。临时全表检查按 SDSP runner 格式补充两个冻结候选，默认、单模型扩展和全量导出均通过。篡改弃用候选后，最终 CLI 返回非零，已发布的临时文件逐字节一致。

在项目根目录复现本次 CPU 工程检查与临时全表检查。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B -m pytest \
  -q -p no:cacheprovider /tmp/exp088-sdsp-receipt-fix.Ufv1LztA/test_native_receipts.py

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B \
  /tmp/exp088-sdsp-receipt-fix.Ufv1LztA/check.py
```

本轮采用 CPU 工程夹具与临时标量凭证。正式全量发布待独立复审和正式矩阵齐备。
