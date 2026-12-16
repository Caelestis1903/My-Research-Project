# EXP088 最终 Test 表 · DESIGN SPECIFICATION

## 1. 研究问题

如何交付 MovieLens-1M 和 KuaiRand-Pure 的统一性能对比，使主表、逐 seed 明细和配对差值中的每个指标都可追溯到最终选点的 Test 端点？

## 2. 待验证假设

通过现有凭证核验后的正式 EXP088 端点和固定 EXP068 端点，可以生成完整的五 seed Test 表。验收验证数据来源、覆盖和计算一致性。模型性能排序不参与入表决策。

## 3. 改动变量

为现有 `tables.py` 增加显式 `--final-dir` 导出入口。最终交付覆盖 MGOE、MMFI、MPT-Rec、STEM，以及固定 EXP068 中以下 11 个历史 `(arm, estimator)` 组合。历史显示名由现有映射给出，保留 `arm` 与 `estimator` 以区分同名实验。

| arm | estimator |
| --- | --- |
| `A0`（M3oE 家族） | `online`、`fixed_ema` |
| `HYPERGATE`、`AUTOIFS` | `online` |
| `GAUSSIAN_A1` | `fixed_ema` |
| `C_MIX`、`P01`、`C_MIX_P01_SERIAL_V1`（CP） | `online`、`fixed_ema` |

## 4. 固定变量

使用 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`、原始划分和标签、既有模型配置及最终选点。Checkpoint 按 Validation 六格 Macro AUC 最大值选定，严格并列取最早 epoch。正式 seeds 固定为 2022、2023、2024、2025、2026。导出仅消费已有标量凭证，训练、选点和 Test 评估沿用既定流程。

## 5. 算法与统计

- EXP088 重用 `read_matrix`、`read_seed`、`verify_curves` 和 `measures`。每个键只接收 `raw/<model>/<dataset>/seed_<seed>.json` 的 `test.metrics`。核验官方 `COMPLETE`、`test.role == "test"`、冻结配置、选点 epoch、路由状态、Test 人口和 `TEST_AUTHORIZED.json` 哈希。相应 attempt 的 `events.jsonl` 须有一次匹配 seed、epoch 和状态哈希的 `test_authorized`，其后有一次与官方端点 JSON 一致的 `complete`。核验可在现有日志读取中完成。
- EXP068 重用 `read_historical`。从固定提交 `c8675ae2923c15b6965884b140b5b646690cd95e` 的 `research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv` 提取 Git blob `a3d7aa3e2035f0b7ff55406e260fc59c880ba254`。纳入 `checkpoint=selected`、`split=test` 和上述匹配组合的行。以现有检查核对 Test 与选点记录的轨迹、checkpoint 和状态身份，以及相同协议和各格人口。[固定 EXP068 端点](https://github.com/Caelestis1903/My-Research-Project/blob/c8675ae2923c15b6965884b140b5b646690cd95e/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv)
- 以 `(source, model, arm, estimator, dataset, seed, role)` 验证精确键集。预期两数据集各有 4 个 EXP088 组合和 11 个 EXP068 组合，各五 seed，共 150 个 `test` 端点。验证 `d0t0`、`d0t1`、`d1t0`、`d1t1`、`d2t0`、`d2t1` 两指标均完整、有限且范围合法。每个 seed 的 Macro 是六格等权均值，按现有 `1e-14` 容差核对源值并保留其精度。汇总每个数据集、组合、区域的五 seed 算术均值和样本标准差（分母为 4）。
- 配对为四个 EXP088 模型分别对 EXP068 的 M3oE、HyperGate 和 AutoIFS 的 `online` 端点。按同数据集、同 seed、同区域、同指标连接，保留双方端点 ID。每个 seed 的差值为模型值减参照值。复用既有配对统计的均值、样本标准差、95% Student t 区间和胜平负计数。AUC 差值为正和 LogLoss 差值为负分别记为胜。

## 6. 受影响文件

实现限于 [tables.py](tables.py) 和生成的 `final/` 文件。已有 `--output-dir` 和 `tables/` 继续提供 [审计表](tables/)。本地端点和凭证来源见 [复现说明](REPRODUCTION.md)。

## 7. 实现要求

从本次核验后的内存端点生成 `final/`。现成审计 CSV 可用于对照核验。仅在完整矩阵和产物校验通过后发布最终目录。检查失败时返回非零并指出具体键和原因，保留已有交付。Validation 数值只用于既有的选点核验，`final/` 的指标字段和数值均来自 Test。

| 文件 | 内容 |
| --- | --- |
| `final/README.md` | 以「最终选点 Test 性能」为入口，链接四个 CSV，说明数据集名称、六格含义、五 seed 样本 SD、差值方向和凭证解析方法。六格定义沿用 [复现说明](REPRODUCTION.md#数据路由与选点)。 |
| `final/test_performance.csv` | 每个数据集、区域、模型组合一行，含 `dataset, region, source, model, arm, estimator, role, n, seeds, auc_mean, auc_sample_sd, logloss_mean, logloss_sample_sd`。每个数据集先列 `macro`，再按六格顺序列出，按固定模型顺序展示，共 210 行。 |
| `final/test_seed_metrics.csv` | 每个端点一行，共 150 行。包括身份、`role=test`、seed、`selected_epoch`、Macro 与六格的原始 AUC 和 LogLoss、轨迹/选点/端点 ID、配置与状态哈希。EXP088 凭证指向 `../raw/` 下的官方结果、冻结配置、选点、授权和人口文件，保留结果及授权哈希和 Test 行指纹。EXP068 保留提交、blob、CSV 行号和历史结果路径及哈希，并给出固定提交 CSV 的行链接。 |
| `final/test_paired_seed.csv` | 逐 seed、区域和指标的模型值、参照值、差值及双方端点 ID，共 1,680 行。 |
| `final/test_paired_summary.csv` | 与逐 seed 表同一配对键，含 `role=test`、`n=5`、seed 列表和配对统计，共 336 行。 |

保持可复现排序和原始数值精度。四张 CSV 均显式标明 `role=test`。复用 `summary`、`pairs`、`paired_summary` 的五 seed 口径和 CSV 输出逻辑。审计表继续承载四 seed 敏感性、域/任务边际汇总与成本。

## 8. 必要消融或核验

本次是标量导出。使用独立的来源核验替代训练消融。覆盖一个 EXP088 选点后端点和一个 EXP068 选中 Test 端点的 14 个指标，再核对主表五 seed 汇总和一个完整配对的逐 seed 差值及汇总。用缺 seed、异常授权、Validation 替代 Test 的输入验证拒绝行为。历史组合全量保留，包括结果较差的行。

## 9. 日志要求

成功记录仅需包含输出路径和 40 个 EXP088、110 个 EXP068 端点的计数。失败指出来源与相关 `model/arm/estimator/dataset/seed`，以及缺失或不一致的凭证或字段。逐 seed 表保存血缘链接，日志只报告核验状态与计数。

## 10. Reviewer 验收条件

- 独立核对两个来源的完整键集和四张表的行数。逐 seed 差值由对应的两个选中 Test 端点计算，且双方可回连逐 seed 表。性能和配对汇总各使用恰好五个正式 seed。
- 核对 150 个端点均带选中 epoch 和可辨识来源。每个数据集均按本地协议映射六格，Macro 等权，AUC 与 LogLoss 采用各自的胜负方向。
- 缺 seed、重复端点、来源/授权不匹配、角色错误或缺失指标均使最终导出失败。比较已有审计输出及同输入的重复导出，核对旧入口行为和最终输出的确定性。

## 11. 否证条件

若正式矩阵缺失任何键，当前输入即不满足完整发布条件。若任一发布指标无法从指定选中 Test 端点重算，或其 seed、六格、人口与配对关系不符，导出的正确性假设即被否证。缺凭证时沿用原有授权流程的状态，最终导出只等待合格标量端点。
