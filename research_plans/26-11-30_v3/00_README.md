# CCT：精简版实现、实验与算法验证方案

**任务状态：`PLANNED_NOT_EXECUTED`（静态规划校验已通过，尚未启动训练）。** 本目录规划验证 **Contrast-Covariance Transport（CCT）** 的实现与 AUC/LogLoss 表现。原始 CCT 必须完整实现、训练和报告；保留五 seed 和直接关系到公平比较的必要选参，不增加额外机制大网格或高成本防御性诊断。

> **执行代理（Codex/GPT）必读**：执行与修 Bug 前必须遵守 [07_EXECUTION_RUNBOOK.md](07_EXECUTION_RUNBOOK.md) 第 0 节的反过度防御工作流——冒烟通过后直接进入训练；仅针对已复现报错做最小局部修复；严禁复活已删除的防御臂/重型诊断/代码字节硬锁，也严禁在开跑前发起多轮自我加固循环。

研究源码基准：`Caelestis1903/My-Research-Project` 的 `main` 提交 `c438e2153d057f233d04a5ebe236ef861f7a0219`。任务原文和三页算法 PDF 保存在 [sources](sources)。

## 1. 任务入口与文档结构

| 文件 | 必须落实的内容 |
|---|---|
| [01_RESEARCH_CONTEXT.md](01_RESEARCH_CONTEXT.md) | 历史依据、可接受结论、A21/EMA/PAIR/Gaussian 继承关系与核心研究问题 |
| [02_CCT_MATHEMATICAL_SPECIFICATION.md](02_CCT_MATHEMATICAL_SPECIFICATION.md) | 固定输入空间、独立配对、四矩历史、岭模型、signed 损失/梯度及核心对照的数学定义 |
| [03_IMPLEMENTATION_SPECIFICATION.md](03_IMPLEMENTATION_SPECIFICATION.md) | 实际源码接入、模块/张量/伪代码、detach、RNG、历史时序、数值处理、RAM 恢复和测试 |
| [04_EXPERIMENT_MATRIX.md](04_EXPERIMENT_MATRIX.md) | 每个 arm 的身份、31 个核心版本、5 个竞争家族调参、条件扩展和阶段产物 |
| [05_HYPERPARAMETER_PROTOCOL.md](05_HYPERPARAMETER_PROTOCOL.md) | 数值范围、确定搜索顺序、开发/正式/最终 Test 分离与冻结 |
| [06_MECHANISM_ANALYSIS.md](06_MECHANISM_ANALYSIS.md) | 轻量流式标量记录、原生四粒度对比与三因子交互分析 |
| [07_EXECUTION_RUNBOOK.md](07_EXECUTION_RUNBOOK.md) | CLI 合同、六阶段流程、监督调度、资源账本、恢复与 Test 关口 |
| [08_EVALUATION_AND_DECISION.md](08_EVALUATION_AND_DECISION.md) | 独立选点、完整指标、五 seed 配对、阈值、六格保护及算法选择 |
| [09_REPORTING_AND_CONTEXT_UPDATE.md](09_REPORTING_AND_CONTEXT_UPDATE.md) | 结果 schema、主报告与研究上下文只写更新 |
| [10_SOURCE_AUDIT_AND_REVIEW.md](10_SOURCE_AUDIT_AND_REVIEW.md) | 材料阅读覆盖、关键源码事实与发表基线上游锁 |
| [11_PLAN_REVIEW.md](11_PLAN_REVIEW.md) | 方案审阅与去过度防御精简说明 |

机器入口为 [protocol.json](protocol.json)、[experiment_matrix.json](experiment_matrix.json)、[task_checklist.json](task_checklist.json)、[source_manifest.json](source_manifest.json)。运行规划包静态检查：

```bash
python research_plans/26-11-30_v3/validate_plan.py
```

执行 CLI 统一为 `python -m experiments.cct_20261130_v3.cli`（或带每卡三进程限流的 `experiments.cct_20261130_v3.scheduling`），具体命令见 07。静态校验收据见 [PLAN_VALIDATION.json](PLAN_VALIDATION.json)。

## 2. 已冻结的科学与工程选择

1. **保留原始 CCT。** `C05` 采用固定随机投影、格内独立均匀有放回 pair、旧历史四矩、偏差修正、正岭解、当前中心化及原始正号 `+\lambda \operatorname{mean}(a\cdot m)`。不先改符号、裁剪系数或替换 Adam。
2. **严格匹配普通 PAIR。** 既有 PAIR 采样和 CCT 不同，因此 `C02` 单独实现当前自然 batch 的每有效格 `M=256`；`C03/C04` 原样 A21 系列与 `C07` 适配版分开。`C05` 同时面对 Clean EMA 与 Gaussian EMA 等强参照。
3. **保留核心机制对照和公平调参。** 保留原 PDF 对照 `M00–M10`、原生四粒度 `C05/H01–H03`。`C05/C06/M03/M04/M06` 共用相同 CCT 选定形状并各自接受六点单维强度搜索；M02 仅在最多五个固定锚点记录同状态真实梯度对照。删除 `H10–H13/H20`、`P01–P05`、`S06/S07` 和 L2 Adam shadow/JVP/Parquet 诊断系统。
4. **组合视图一致。** 主 Gaussian+CCT 仍用 clean 输入的 pair margin、$q$ 与固定 $\psi$；Gaussian 只替换 D0 点式目标。Online/EMA 是同轨迹独立选点的读出因子。
5. **复用真实 fixed1 与 named RAM。** 保留现行自然 BCE 浮点路径、raw-logits 同次前向、gate detach 和固定 EMA；状态沿用 named shared memory（`track=False`），不落盘模型权重。
6. **按阶段推进并保留完整配对。** 主性能是阶段决策锚点；默认推进到 S2，可显式推进到 S6。已纳入计划的五 seed 阶段依赖顺序完成。候选排序使用完整的两开发 seed 轮次，最终 Test 冻结比较家族并逐数据、逐 seed 完成配对。

## 3. 主实验固定协议

| 设置 | MovieLens-1M | KuaiRand-Pure |
|---|---:|---:|
| 主骨干 | M3oE fixed1 | M3oE fixed1 |
| Train 行数 | 800,167 | 2,006,132 |
| 数据/任务 | 既有自然 80/10/10；rating>3、rating>4 | 既有自然 80/10/10；click、long_view；tab 0/1/4 |
| 正式 seeds | 2022、2023、2024、2025、2026 | 同左 |
| 训练 | 50 epoch；batch 40,960；自然 shuffle、保留尾批 | 同左 |
| Adam | lr .01，betas .9/.999，eps 1e-8，coupled WD 1e-4 | 同左，WD 1e-5 |
| 固定参数 EMA | .9828205985452511 | .995 |
| CCT 开发起点 | K=64，M=256，$\beta_h=.99$，$\rho=.01$，$\alpha=.05$，$\lambda=.2$ | 同左 |
| Gaussian D0 | $\kappa=.05$、mix=.5 | $\kappa=.1$、mix=.5 |
| 主选点 | Online/EMA 各自 Validation 六格 Macro AUC 严格最大，精确并列最早 | 同左 |

LogLoss 绑定各自 AUC 选择点，精确复用现行 `metrics.py` 的两个 log 项 `-100` 截底。新机制候选增量线为 `+.002`、已有效机制改进为 `+.001`、对最强同协议发表模型目标为 `+.003`；逐格五 seed 平均 $\Delta\text{AUC}$ 不得低于 `-.001`。

## 4. 精简后的完整矩阵与预算

| 阶段 | 核心版本 | 数量 | 两数据×五 seed 名义槽位 |
|---|---|---:|---:|
| S2 主性能 | `C00–C07`、`B01/B02` | 10 | 100 |
| S3 机制对照 (matched) | `M00–M10` | 11 | 110 |
| S4 原生 MDMT 粒度 | `H01–H03` | 3 | 30 |
| S5 Gaussian 组合 | `G00/G01` | 2 | 20 |
| S6 核心敏感性 | `S01–S05` | 5 | 50 |
| **合计** | **31 个核心版本** | **31** | **310** |

附加预算：
- 原始 PAIR/CCT 开发（2 dev seeds × 50 epoch）：最多 **84 槽**；
- `C05/C06/M03/M04/M06` 五个竞争家族单维强度扫描开发：最多 **120 槽**；冻参后正式五 seed：最多 **50 槽**；
- 条件正式扩展（`G10/G11`、`S03_PAIR/S04_PAIR`、`F00/F01`、`X00–X07`）：最多 **140 槽**；最终修订基础开发：最多 **32 槽**。
- 基础训练总上限为 **564 槽**（核心310 + 原始HPO84 + 竞争家族开发120 + 竞争正式50），条件正式140槽和精修开发32槽另计；同一物理轨迹仅在完整科学身份完全一致时复用。

## 5. 执行顺序与完成条件

- **S1 正确性验收：** `audit`、单元测试和单轮 Validation 冒烟通过后进入训练。
- **S2 主性能（默认推进终点）：** 分轮完成原始 PAIR/CCT 开发并冻结；完成 `C00–C07` 与 `B01/B02` 五 seed。命令默认推进至 S2。
- **S3/S4 机制与原生粒度：** 完成 `M00–M10` matched、五家族竞争强度搜索与正式选中配置、`H01–H03` 对比；相同配置轨迹可跨逻辑槽复用。
- **S5 组合与修订：** 完成 `G00/G01` 与 Gaussian/EMA 三因子交互，按证据选出最优算法构成。
- **S6 核心敏感性与跨骨干：** 完成 `S01–S05`（$K, M, \beta_h$），按条件门执行 MMoE/HyperGate 迁移并冻结 Validation 清单；最终 Test 仅评估冻结候选及显式冻结的配对家族，且须有用户授权。
