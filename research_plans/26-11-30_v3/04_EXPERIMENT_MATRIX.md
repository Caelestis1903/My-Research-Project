# 04｜完整实验矩阵与匹配关系（精简版）

## 1. 共同定义与计数

本方案研究 Contrast-Covariance Transport（CCT）。`C05` 永远表示 PDF 公式 (1)–(5) 的原始方法，后续更有效的版本另设编号。下表的每个核心训练版本均覆盖 MovieLens-1M、KuaiRand-Pure 与 seeds 2022–2026，完整训练 50 epoch。一个版本对应 10 条轨迹；同轨迹的 Online 与固定 EMA 是两个独立选点读出，不重复计数。

主要骨干为 M3oE fixed1；除发表模型与原样 A21 对照外，当前配对统一为每个有效 `(domain, task)` 在当前自然批内独立均匀有放回抽取 `M=256` 对。每条轨迹从同 seed 的同一初始化开始，随机投影、数据顺序、当前配对与 Gaussian 的随机流跨适用方法逐项匹配。

`\theta^*=(K, M, \beta_h, \rho_{\text{ridge}}, \alpha^*, \lambda^*)` 是 05 中分轮开发训练选出的原始 CCT 配置。主对照（`role=matched`）直接继承同一 `\theta^*`。`role=competitive` 为 `C05/C06/M03/M04/M06` 各提供六点单维强度搜索：前四者搜索 `lambda_cct`，`M06` 搜索 `gamma`；五个家族使用相同的 CCT 选定 $(K,M,\beta_h,\rho,\alpha)$ 形状（`C06` 的 `alpha=0`）。完全相同科学身份的物理轨迹只训练一次，但不同 family/method/config 逻辑槽保留独立记录并映射到该物理轨迹。

机器清单见 [experiment_matrix.json](experiment_matrix.json)。核心包括 **31 个版本、310 个名义完整训练槽位**；五个竞争家族开发上限120槽，正式上限50槽。原始CCT开发最多84槽。加总基础训练上限564槽，条件正式扩展140槽和修订开发32槽另计。已移除不服务性能判定的 `H10–H13/H20`、`P01–P05` 和 `S06/S07`。

## 2. 阶段二：完整算法与强参照（10 个版本，100 槽）

| ID | 训练目标或方法 | 参数与读出 | 主要比较与问题 |
|---|---|---|---|
| `C00` | 自然 BCE + 原生 Adam | $\alpha=\lambda=0$；Online、EMA | 原始 M3oE 与 Clean+EMA 基准 |
| `C01` | Gaussian D0 + 原生 Adam | ML $\kappa=.05$、KR $\kappa=.1$，mix=.5；Online、EMA | 已确认有效的强增强参照（EXP083 G0 噪声键） |
| `C02` | `PAIR_CCT`：BCE + $\alpha^* L_{\text{pair}}$ | $\lambda=0$；Online、EMA | 与 CCT 完全同配对、同 $\alpha$、同有效格等权聚合 |
| `C03` | 原样 A21 | EXP080/083 B1 原 sampler、$\lambda_{\text{pair}}=.05$；Online、EMA | 历史 A21 方法同协议对照 |
| `C04` | 原样 A21 的普通 PAIR Adam 对照 | EXP083 B1-B0 / v3 P00；Online、EMA | `C03-C04` 衡量原样 A21 的历史优化增量 |
| `C05` | **原始完整 CCT** | BCE + $\alpha^* L_{\text{pair}} + \lambda^* L_{\text{CCT}}$；Online、EMA | PDF 核心算法；对比 C00/C01/C02/C03/C07 及发表模型 |
| `C06` | 去掉普通配对项的 CCT | $\alpha=0$，其余同 C05；Online、EMA | CCT 是否独立有效（避开 PAIR 可能掉点） |
| `C07` | `A21-CCTPAIR-MATCH` 适配版 | C02 采样/聚合/$\alpha$ + A21 collapsed 更新；Online、EMA | 同配对条件下比较不同历史表达 |
| `B01` | 已发表 HyperGate | 仓库核验正式配置；Online | 与最强发表模型比较，独立 Validation 六格 AUC 选点 |
| `B02` | 已发表 AutoIFS | 仓库核验正式配置；Online | 同上；保留原方法搜索/复用配置 |

`B00=M3oE` 是 `C00/Online` 别名，不额外训练。若 `C05` 超过 `C02` 而不超过 `C00/EMA`，只能接受“改善了这个 PAIR 配置”，不能将完整方法列为最终候选。S2提供主性能决策锚点；`run --advance` 默认到S2，后续仅按显式 `--through-stage` 推进，不能因为阶段初期AUC自动跳过预注册的对照或候选。

## 3. 阶段三：核心机制对照（11 个版本，110 槽）

默认共同底座为 `C02`，原始 CCT 的历史衰减、岭系数、投影、当前配对及参数 EMA 不变。所有历史臂及当前对照均在 `k_old > 0` 时共同激活，避免首个 batch 差引入混杂。

| ID | 对照定义 | 匹配参照 | 决策用途 |
|---|---|---|---|
| `M00` | `SCALAR_HIST`：$\mu_{q,\text{old}}\cdot\operatorname{mean}(m)$ | C05、C02 | 只保留历史标量残差是否已足够 |
| `M01` | `CURRENT_FIT`：当前配对四矩拟合岭斜率 | C05 | 历史关联相对即时关联的价值 |
| `M02` | `SHUFFLE`：当前有效格内随机置换 $a$ | C05 | 破坏 $a$ 与当前 pair 身份的对应（仅跑 matched） |
| `M03` | `AGE_REPLAY`：按原 CCT 相同事件衰减分布重放旧训练 pair | C05 | 等龄旧样本重放是否足够 |
| `M04` | `SOFT_KD`：同历史均值与斜率解码概率，clip 到 $[0,1]$ 作软目标 BCE | C05 | 相同历史统计用软目标蒸馏是否更好 |
| `M05` | `CURRENT_CONF`：$a=\operatorname{sg}(p_{\text{current}}-\bar p_{\text{current}})$ | C05、M01 | 简单当前置信度调节能否替代历史关联 |
| `M06` | `NONNEG_PAIR`：$w=M\cdot\operatorname{softmax}(-\gamma a/(\text{RMS}(a)+\varepsilon))$ | C02、C05 | 保留历史信息、改用非负配对重加权是否更优 |
| `M07` | `REVERSE`：$-\lambda^*\operatorname{mean}(a m)$ | C05 | 检验原始正号传输方向是否相反 |
| `M08` | `VAR_MARGIN`：$\lambda^*\cdot 0.5\cdot\operatorname{mean}((m-\bar m)^2)$ | C05、M05 | 简单分数方差正则是否足以解释收益 |
| `M09` | `CCT_NAT`：PAIR 与 CCT 均用自然质量 $\omega_c=n_c/\sum n_c$ 聚合 | C05、M10 | 辅助质量由等格改为自然支持的影响 |
| `M10` | `PAIR_NAT`：同 M09 权重，$\lambda=0$ | C02、M09 | 分离聚合权重变化与历史组件增量 |

### 3.1 `matched` 与精简 `competitive` 评价线

零强度只表示对应项在数学上关闭，不自动意味着物理run可合并。`C06` 的 $\lambda=0$ 对应无PAIR/无CCT底座，其他竞争项的零强度通常对应普通PAIR底座；只有训练代码、目标、参数、数据顺序、RNG和更新身份均相同才设置轨迹别名。

1. **`matched`**：所有 `M00–M10` 直接继承原始 CCT 的 $\theta^*$（`M06` 默认 $\gamma=1$），回答受控单因素差异。M02 梯度探针见 06，不改变更新。
2. **`competitive`**：`C05` 原始CCT、`C06` 无PAIR CCT、`M03` 历史重放、`M04` Soft KD、`M06` Nonneg Pair 各有六个强度候选。`C05/C06/M03/M04` 扫 $\lambda\in\{0,.01,.05,.2,1,5\}$；`M06` 扫 $\gamma\in\{0,.1,.25,.5,1,2\}$。每家族、每数据集、每个候选均须以开发 seeds 2022/2023 跑完 50 epoch 后，才按两个 seed 的平均 selected EMA AUC 排名并冻结。总开发上限 `5×6×2 datasets×2 seeds=120` 槽，五个选中候选正式上限 `5×2×5=50` 槽。全族零点可作为 C02 alias；竞争组中的C05零点也可与原始HPO的相同物理轨迹复用，但matched与competitive逻辑槽分开。其余控制只保留 matched 结果。

数学身份测试 `EQ-PQ` 仅作为 S1 单元测试验收，不作为训练臂。

## 4. 重放与软蒸馏的匹配规则

- **`M03` 精确历史年龄**：对当前格 $c$ 过去 $k$ 个有效事件，事件 $e$ 的采样概率为 $(1-\beta_h)\beta_h^{k-e}/(1-\beta_h^k)$（$\beta_h=0$ 时取最近事件）。每步每有效格抽 $M$ 个历史对，保存 `(pos_row_id, neg_row_id)` 并在当前权重下前向计算 pair loss，额外前向开销单独记入 `RESOURCE.csv`。
- **`M04` 软目标蒸馏**：使用同一历史均值与斜率解码概率并截断至 $[0,1]$，detach 后作为当前 margin 的 BCE 目标，复用当前 clean logits。

## 5. 阶段四：原生 MDMT 历史粒度对比（3 个版本，30 槽）

| ID | 原生历史分组 | 状态数 | 事件定义 |
|---|---|---:|---|
| `C05` | `CELL`：域任务格独立 | 6 | 该格有正负支持即更新；各格独立有效事件计数 |
| `H01` | `GLOBAL` | 1 | 将当前所有有效格的四个原始事件矩等权混合，一次更新 |
| `H02` | `DOMAIN` | 3 | 将同域有效任务的原始事件矩等权混合，一次更新 |
| `H03` | `TASK` | 2 | 将同任务有效域的原始事件矩等权混合，一次更新 |

读取时仍在每个目标格内部对当前 $\psi$ 中心化，loss 仍等有效格聚合。直接依据五 seed Validation selected AUC/LogLoss 与成本选择最优且最简单的历史组织方式；若 `GLOBAL/DOMAIN` 更优则直接简化算法，不再运行冗余的 `H10–H13` 路由控制或 `P01–P05` 参数组 mask 训练。

## 6. 阶段五：Gaussian × CCT × EMA 组合与修订（2 个核心版本，20 槽）

新增核心 `G00=Gaussian D0 + CCT 原始` 与 `G01=Gaussian D0 + PAIR_CCT`，各 10 条，继承 clean 选出的参数。Gaussian 只替换 D0 点式监督；主组合的 pair margin/$q$/$\psi$/history 均来自同一 clean forward。构建两张 $2\times 2\times 2$ 交互表：
- **完整套件表**：`C00/C01/C05/G00` × Online/EMA；
- **历史组件表**：`C02/G01/C05/G00` × Online/EMA。

条件扩展 `G10/G11`（增强 margin 视图）仅在 `G00-G01` 相对 clean 历史增量变化绝对均值 $\ge .001$ 且 $\ge 4/5$ 同向时触发。修订候选 `F00/F01` 仅从已验证有效的组织、传输与聚合选项中组合（最多 8 结构，基础开发最多 32 槽）。

## 7. 阶段六：核心敏感性、跨骨干与最终验证（5 个核心版本，50 槽）

以下 5 个核心敏感性版本相对 `C05` 只改一项（若与 $\theta^*$ 相同则直接复用 alias）：

| ID | 修改 | 回答的问题 |
|---|---|---|
| `S01` | $K=32$ | 较小压缩维度是否保留足够历史信号 |
| `S02` | $K=128$ | 提升维度是否带来性能收益或估计方差 |
| `S03` | $M=64$ | 较少 pair 支持下的稳健性 |
| `S04` | $M=1024$ | 更大 pair 支持是否改变性能 |
| `S05` | $\beta_h=0$ | 仅使用最近一个有效历史事件的效果 |

条件扩展：
- `S03_PAIR/S04_PAIR`（最多 20 槽）：仅当需要剥离 $M$ 变化带来的普通 PAIR 监督量变化时触发；
- 跨骨干 `X00–X05`（MMoE & HyperGate 各 BCE/PAIR/最终方法，60 槽；若最终方法含 Gaussian 则加 `X06/X07` 20 槽）：仅当 CCT 家族至少一数据达到候选门且另一数据无明确系统损害，或两数据对强内部参照均有 $\ge 4/5$ 同向积极增量时触发。

最终 Test 清单按 Validation 冻结，取得用户明确授权后一次性执行。

## 8. 各阶段交付概览

| 阶段 | 执行顺序 | 核心输出 |
|---|---|---|
| S1 | 数据/投影审计 → 单元测试与单轮冒烟 | `DATA_AUDIT.json`、`CHECK_RESULTS.json` |
| S2 | 分轮 PAIR/CCT 开发冻参 → 10 版本五 seed | `MAIN_SELECTED.csv`、`MAIN_PAIRED.csv`、`SIX_CELL.csv` |
| S3 | `M00–M10` matched + 五个竞争家族轻量强度扫 | `MECHANISM_SELECTED.csv`、`COMPETITIVE_CONFIG_FREEZE.json`、`PAIRED_SUMMARY.csv` |
| S4 | 原生四粒度 `H01–H03` vs `C05` | `ORGANIZATION.csv` |
| S5 | `G00/G01` 交互 → 条件修订 `F00/F01` | `FACTORIAL_SUMMARY.csv`、`REFINEMENT_FREEZE.json` |
| S6 | `S01–S05` → 条件跨骨干 → 冻结与授权 Test | `SENSITIVITY.csv`、`VALIDATION_FREEZE.json`、`TEST_*.csv` |
