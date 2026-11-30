# CCT 26-11-30_v3 独立规划审核

**终审结论：PASS（规划内容审核通过）。**

审核日期：2026-11-30。审核对象：`research_plans/26-11-30_v3/`，源码依据为 `main@c438e2153d057f233d04a5ebe236ef861f7a0219`。本审核者未撰写核心规划文件，独立检查原法保真、真实源码接口、对照身份、预算、评价和执行边界；发现的问题由相应作者修订后逐项回核。

原始 CCT 得到完整保留，规定的对照、训练版本和研究决策已落实为可执行规范。审核问题均已闭合，当前没有必须修改算法、实验矩阵或执行协议的遗留阻断项。**可以进入 S1 实现及其规定的正确性验收；不需要在进入实现前追加研究实验。** 此结论针对研究规划，不将尚未编写的研究 runner、尚未完成的训练或未运行的 Test 写成已经通过。

本次未运行模型训练、未访问本轮 Test 数据、未提交远程。静态校验在本审核文件入包之前运行，其剩余错误全部来自尚未复制的本文件；具体收据见第 7 节。

## 1. 审核材料与独立覆盖

| 材料 | 本审核者的实际覆盖 |
|---|---|
| 用户任务 | 上传提示词全文，对应归档的 sources/task_prompt.md |
| 原始 CCT | 三页 PDF 的全文提取文本，逐式核对公式 (1)–(6) 和九个步骤；对应归档的 sources/idea.std.en.pdf |
| 项目规则 | AGENTS.md 全文及 start.md 中相关执行、恢复和上下文规则 |
| 历史索引 | 01_AI_EXPERIMENT_INDEX.md 全文 67 行 |
| 历史详情 | 独立阅读 02_AI_EXPERIMENT_DETAILS.md 第 1–207 行协议与 EXP001–083 摘要；关键历史身份与方案引用交叉核对 |
| 最终规划 | 00–10 全部正文及本轮问题修订后的相关段落 |
| 机器合同 | protocol.json、experiment_matrix.json、task_checklist.json、source_manifest.json |
| 静态检查 | validate_plan.py 全文；独立运行带源码快照核验的检查 |
| 针对性源码 | fixed1 reference.py 的专家路由和 gate detach、PairOptimizer 的 collapsed 更新、EXP083 ram_state.py 的共享内存与清理语义、EMA02 评价入口、底层 vendor_ga31/metrics.py 的实际指标计算等 |

完整 4,232 行历史详情由团队按 1–1086、1087–2487、2488–3561、3562–4232 连续分段阅读，source_manifest.json 记录完整覆盖；本报告不把团队覆盖写成本审核者独自通读。36 个项目源文件的 SHA-256 已通过独立运行的快照核验；这与对其中相关源码进行语义阅读分别记录。

官方上游完整 SHA、文件身份和恢复合同按 03、05、10 与 source manifest 交叉核对。上游内容由方案作者实际获取核验，本审核不重复声称独立下载了全部上游仓库。被禁止读取的人类综述文件未读取、未搜索、未列入源文件核验。

审核只登记会改变算法、结果、来源身份或执行的问题，没有引入无决策价值的新实验。

## 2. 原始算法保真结论

02 的原始 C05 与上传原法一致，且在开发、正式训练、修订比较中保持独立身份。

| 原始构成 | 最终规范中的落实 |
|---|---|
| 固定输入坐标 | Train-only schema/scaler；不使用标签或 learned embedding；固定 Rademacher 投影，维数扩展使用确定前缀 |
| 配对分布 | 每个有效 domain-task 格在当前自然 batch 内独立均匀、有放回抽取正例和负例，默认 M=256 |
| 历史统计 | 保存 \(\psi,q,\psi\psi^\top,\psi q\) 四个 raw 矩的 EMA；按各格有效事件计数作偏差修正 |
| 历史关联 | 用旧历史的中心矩建立正岭回归；使用 solve，斜率与交叉协方差符号统一 |
| 当前作用量 | \(a=(\psi-\bar\psi_{\mathrm{current}})^\top\beta_{\mathrm{old}}\)，系数 detach，使用原始正号 \(+\lambda\,\mathrm{mean}(a\,m)\) |
| 总目标 | 自然 BCE + \(\alpha\) 普通 PAIR + 原始 CCT；不加入隐含归一化、裁剪或符号替换 |
| 优化与读出 | 原生 coupled Adam；固定参数 EMA 只作读出，历史 q 来自 online 模型更新前状态 |
| 时序 | 读取旧状态 → 保存更新前统计 → Adam → 参数 EMA → 写入本步更新前统计；无效格不衰减、不计数 |
| 原法保留 | 原始非零 C05 必须完成两数据、五 seed；开发最优退化为 \(\lambda=0\) 不能取消原法训练 |
| 修订身份 | REVERSE、NONNEG、KD、最终 F 等各有独立编号，不覆盖 C05 |

数学推论与原法定义已区分。q/p 协方差等价、raw 矩常数平移、格内 \(\sum a=0\)、非零参数梯度、signed 项导数、辅助方向反转条件和协方差内积均有明确推导。零和只约束当前配对系数之和，不会被错误解释为 \(J^\top a=0\)。真实训练图的 gate detach 与真实前向函数变化也已区分。

工程上保留自然 BCE 的实际计算路径：新 CCT/PAIR_CCT 使用 reduction='none' → mean(1) → mean()，保证零机制快路沿现行 Clean/G0 路径；旧非零 PAIR/A21 保留其源实现的 reduction 顺序。pair/CCT 直接取得同次 clean forward 的 raw logits，不从裁剪概率反算。以上不改变原始数学目标，也不把数学等价误写成浮点位级身份。

## 3. 已发现问题及最终核销

下列为本次审核期间提出、经作者修订后独立回核的问题。

| 编号 | 问题及实质影响 | 已核对的最终处理 | 状态 |
|---|---|---|---|
| R1 | P05 被称为 task/cell-private，最初却漏掉真实参与前向的 task experts，会改变作用范围结论 | 03、04、06 及矩阵统一为 T0+T1+全部 DT，包括两个 task experts 和六格 gate/tower；与 fixed1 exp_t=bal_t=1 路由相符 | 已闭合 |
| R2 | 工程接口与 runbook 使用两套 CLI，执行者可能调用未要求实现的模块 | 统一 experiments.cct_20261130_v3.cli，子命令为 audit/check/roster/run/select-hparams/analyze/evaluate-test；单元检查用 check --unit-only，Test 命令参数合同完整 | 已闭合 |
| R3 | competitive 原先只给替代方法强度搜索，却固定为 CCT 最优历史参数，不能支持同机会竞争结论 | matched 保留 CCT \(\theta^*\)；competitive 搜索本方法相关的强度、历史衰减、岭系数，最多 16 个有意义配置；M05/M08 六点穷尽；752 开发上界与 130 正式上界同步 | 已闭合 |
| R4 | 将 writer 退出等同 RAM 丢失，并可能在 selected-prestep 诊断前清理 full state，导致错误重训或诊断不可执行 | 沿用 named SharedMemory、track=False、generation/attempt/hash 校验；恢复取决于实际 readback。诊断先完成或独立保留所需包，再 complete；Test 读取 selected compact 模型。09 明确无 Test 授权时可完成 Validation 交付 | 已闭合 |
| R5 | LogLoss 被写为 epsilon 概率裁剪，与真实指标实现不一致 | 核对实际 metrics.py；08/protocol 固定 float64 的 log(p) 与 log1p(−p) 分别截底 −100，AUC 使用原概率，极端概率 fixture 按同式验收 | 已闭合 |
| R6 | 06 将 b 同时用作斜率与交叉协方差，并要求每步做完整谱计算，可能记录错指标或改变成本 | 统一 \(\beta/\mathrm{slope}\) 为斜率、b 为交叉协方差；每 solve 记录廉价量，完整谱、condition、effective-df 限固定 L1/L2 采样步 | 已闭合 |
| R7 | NONNEG 的 \(\lambda=0\)，若沿 signed λ 项计算历史梯度，会把其真实历史作用错误记成零 | 统一 \(g_H=\nabla(L_{\mathrm{method}}-L_{\mathrm{matched\ base}})\)；NONNEG 用 \(\alpha\nabla\mathrm{mean}((w-1)\mathrm{softplus}(-m))\)，w detach、OFF 为 w=1；其他控制用各自 loss factory，A21 独立报告 optimizer 通道 | 已闭合 |
| R8 | 跨骨干增加 Gaussian forward 会消耗原生 Dropout RNG，破坏 clean 流匹配 | 03/05/protocol 为增强 forward 固定独立 keyed namespace 和 CPU/CUDA fork_rng，退出恢复 clean RNG；最终臂与 X06/X07 共用增强流；各骨干字段 hook 明确，可能存在的 BN buffers 额外 view 保持/恢复 | 已闭合 |
| R9 | 初版机器 selection_epochs=[1,50] 可被解释为只评两轮，与全文逐轮选点冲突 | 改为显式完整整数 1…50；静态检查断言恰好等于该集合 | 已闭合 |
| R10 | 09 的 role 枚举漏掉机器矩阵实际使用的 conditional，可能导致调度/结果 schema 拒绝有效 run | 09、机器矩阵和 validator 统一支持 conditional，与 H20、G10/G11、M 匹配 PAIR 等条件臂一致 | 已闭合 |

### R11：基线源码缺口的最终补全

主协调者在最终源码恢复回核中发现，固定 HyperGate 上游缺少所需 hypergate.yaml，不能靠默认配置补全所有门和辅助目标参数。本审核随后独立回核 03 §2.2、05 §8、protocol 和 source manifest：明确给出具名 RECONSTRUCTION_NOT_EXACT fallback，完整登记 embedding、augmentation、三类 gate、辅助损失强度、Adam 及任务目标尺度；内部 domain IDs 为 1/2/3，0 专用于 padding。该 fallback 触发既有 16 点基线 HPO，末四点改为 native auxiliary 强度，不增加版本或预算。

AutoIFS 的官方默认项、温度日程、rewind=9 的准确时点、末态主 embedding 到 gate_embedding 的移植及 fresh reuse Adam 均已写清。只移植算法，不运行上游自带的自动 Test、early-stop 或 .pth 路径；search/reuse 全阶段状态进入 named RAM。三个外部骨干的连续 age 按数值乘字段 embedding 接入，不将浮点取整为类别。该补全消除了执行者必须猜配置和阶段语义的问题。**状态：已闭合。**

上述修订没有增加核心版本数量，没有用新目标替换原始 CCT。

## 4. 用户要求覆盖

| 要求 | 证据位置与审核结论 |
|---|---|
| 完整研究背景 | 01、10、source manifest：完整索引与团队连续历史覆盖，历史 Validation/Test 身份清楚。满足。 |
| 忠实实现并完整评价原法 | 02–05：C05 原始正号、非零原始版本、两数据五 seed 全保留。满足。 |
| 原始算法与修订分离 | 04/05/08：原法、控制、修订、条件扩展独立编号并报告。满足。 |
| 数据、模型、优化器复用真实项目 | 03、source manifest：fixed1、自然 split、任务、native Adam/EMA、原 BCE/forward 路径具体化。满足。 |
| 张量、接口、状态可实现 | 02/03：batch、pair、投影、四矩、计数、raw logits、detach、状态 schema、loss factory、参数 registry 与 CLI 合同完整。满足。 |
| 严格 PAIR 匹配 | 02–05：PAIR_CCT 与旧 PAIR 分开；M、α、current batch、pair IDs、loss 聚合相同，随机 key 不含 arm。满足。 |
| A21 历史身份准确 | 01/03/10：EXP080 与 EXP083 B 为同身份复现；C03/C04 原样，C07 为新适配且保留 collapsed operator/S_DENSE。满足。 |
| 历史信息与使用方式控制 | 02/04：scalar、current-fit、shuffle、exact-age replay、same-history KD、current-conf、NONNEG、REVERSE、natural、variance。满足。 |
| 当前控制首次激活匹配 | 02/03：CURRENT_FIT、CONF、VAR 与旧历史 k>0 共同激活，不把当前拟合称为历史。满足。 |
| 自然辅助质量不变 | 02/04：\(\omega_c=n_c/\sum_{\mathrm{valid}}n_c\)，总质量 1；PAIR 与 CCT 同换权重，另有匹配 PAIR_NAT。满足。 |
| 原生 MDMT 组织比较 | 02/04/06：GLOBAL/DOMAIN/TASK/CELL 明确；每 global step 先混合 raw 事件矩，再写一次状态。满足。 |
| 来源支持、容量、时钟匹配 | 04/06：H10–H13 均六预测器、同 K、同公共事件、每来源/目标 252 positions。满足。 |
| 参数作用范围 | 03/04/06：共享、embedding、dense、domain、task/cell-private 由真实 registry 确定；P05 已修正。满足。 |
| Gaussian 身份及 clean 历史 | 01–05：采用 EXP083 G0 batch/step key；D0 点式替换；主组合 pair/m/q/ψ/history 都 clean；增强 pair 另臂。满足。 |
| EMA 与组合交互 | 04/06/08：同轨迹独立 Online/EMA 选点；总套件与匹配 PAIR 历史组件两套因子表；seed 内交互。满足。 |
| 公平 HPO | 05、protocol、矩阵：确定搜索顺序、相关维度、同开发 seeds/50 轮/选点机会、matched/competitive 分离、单独成本与正式确认。满足。 |
| 评价、统计和决策阈值 | 08：六格 Validation Macro AUC，earliest exact maximum，LL 同点，n=5 配对，逐格均值 −.001 保护，阈值参照明确。满足。 |
| Test 冻结与授权 | 03/07/09：Train/Val 专用入口，最终 roster/freeze/授权/实际 selected readback 齐备后才创建 Test loader。满足。 |
| 恢复和 Validation 结项 | 03/06/07/09：named RAM 生命周期、诊断包清理、读回时点及无 Test 授权结项均落实。满足。 |
| 发表基线与跨骨干 | 03/05/10：官方源固定 SHA、恢复身份明确、fallback 和技术不兼容 HPO 具体；最终含 Gaussian 时有同骨干 Gaussian+PAIR 锚。满足。 |
| 资源和完整矩阵 | 04/05/07/09 与机器合同：42 个核心版本，开发/竞争/条件扩展和实际成本分列，别名不重计。满足。 |
| 结果及上下文更新 | 08/09：区分数学、经验、受控更新、机制与泛化；负结果保留、结论对应决策；禁止读取人类综述的限制已落实。满足。 |

## 5. 复杂执行边界的回核

### 5.1 H10–H13 的公共事件、零历史和实际支持

四臂先从每个来源格原 M=256 的 pair positions 中无放回选择 252 个位置，沿同一来源 bank 和 permutation 分配。

| 臂 | 每来源的分配 | 每目标接收 | 预测器数 |
|---|---:|---:|---:|
| H10 | 1×252 | 252 | 6 |
| H11 | 6×42 | 252 | 6 |
| H12 | 2×126 | 252 | 6 |
| H13 | 3×84 | 252 | 6 |

每来源均输出 252，总计 1,512 positions。无放回是对已抽 pair 的位置而言，不意味着底层正负行或 pair identity 唯一；实际 unique support 单独记录。

四臂历史时钟均从 0 开始。第一次六格均有效的公共事件之前，历史项为零、历史有效计数不动，当前 PAIR 仍按有效格正常训练。已有历史后，非公共事件步骤只读取旧历史，四臂均不写入。公共事件才统一写一次。这样既匹配历史年龄，也避免用“全零历史”混入不同数量的有效更新。

H11 的六个预测器不冒充 H01 原生单个 global 状态。条件 H20 在同一来源块和公共时钟下移除来源间均值混合，并报告额外状态存储；没有据此声称总容量完全相等。

### 5.2 Replay 与 KD

Replay 先按有限历史、偏差修正后的精确几何权重抽旧事件，再从该事件原 pair positions 中均匀抽位置。本步事件在使用后才写入 bank。完整历史 bank 不被无声明的滑窗替换；事件年龄、重复行、重复 pair 和有效支持有明确记录。

Replay 保留相同 current PAIR，并另做 M 个 replay pairs 的当前前向。额外 forward、RAM 和实际成本单列，不将同一个 backward 或相同 pair 数写成相同 FLOPs。

KD 使用同一历史均值和斜率重建绝对 target、按定义裁剪并 detach；它与 CCT 的当前中心化相对系数有明确差别。两者既有继承同配置的 matched 比较，也有独立选择相关参数的 competitive 比较。

### 5.3 调参角色与原法保留

原始 PAIR/CCT 开发最多 84 槽。matched 使用冻结 CCT 配置回答受控差异，competitive 使用本方法可调维度回答竞争力，结果不互相替代。

C06、M02、M04、M07、H01、H02、H03 搜索强度、历史衰减和岭系数；M06 搜索 γ、历史衰减和岭系数；M00/M03 搜索强度和衰减；M01 搜索强度和岭系数；M05/M08 穷尽六个强度点。统一开发 seeds、50 轮和逐轮选点机会。未出现的参数不通过重复配置消耗假预算。

即使更简单控制成功或原始 CCT 开发不占优，原始非零 C05 及规定核心仍完成，不由早期 AUC 或机制预测表现取消。

### 5.4 选点、指标与统计单位

每个 arm、seed、readout 分别在 E1…E50 的六格 Validation Macro AUC 中取严格最大值，精确并列取最早轮；EMA 与 Online 不互借选择轮，LogLoss 绑定各自 AUC 选择点。E50 只作附加诊断。

实际 LogLoss 为 float64 下
\[
-\operatorname{mean}\!\left[y\,\max(\log p,-100)+(1-y)\,\max(\log(1-p),-100)\right].
\]
实现使用 log1p(−p)，与实际底层指标源码一致。AUC 使用原概率；pooled 指标按任务分别计算后平均，不将不同任务样本混为一列。

正式推断以五个 seed 为配对单位，pair、epoch、salt 和同轨迹读出不扩充独立样本数。+.002、+.001、+.003 的参照与六格保护分别明确；稳定的小增量不会只因区间跨零而被删除，也不会仅因机制指标改善就替代主性能终点。

### 5.5 RAM、selected-prestep 与未授权 Test

现行 named SharedMemory 的恢复能力不依赖原 writer PID 持续存活。完整恢复验证 generation、attempt、配置身份和 payload hash；“之前写入过”与“本次实际可读”分别记录。

complete() 清理 full epoch state 前，selected-prestep L2 已完成，或所需独立 diagnostic packet 明确保留到 L2_COMPLETE 后释放。最终 Test 只读取选定的 compact 模型，无须保留全套训练状态。若开启 step 恢复，使用明确的 step schema，不将半个 epoch 伪装成完整 epoch commit。

无 Test 授权时，Validation 结果、独立结果审核、冻结清单和当时的 readback 收据可以正式交付；不需要新增常驻 owner/guardian。后来获授权后重新实际读回 selected packet，只有状态缺失、损坏或身份不符时才按冻结协议重建。已授权的正常实现和 Validation 阶段无需反复确认。

### 5.6 发表基线恢复与跨骨干组件锚

main 归档了相关基线报告，并未因此拥有完整历史运行代码和状态。03/07/10 明确先查执行环境中的合法原归档；不能精确恢复时，按固定官方 SHA 重构并标 RECONSTRUCTION_NOT_EXACT，重新做完整训练，旧 Test 数字只作历史背景。

MMoE、HyperGate 条件扩展含 BCE、PAIR、最终方法三个同骨干锚。若最终方法含 Gaussian，X06/X07 增加同骨干 Gaussian+PAIR，以分开完整套件与历史组件的增量。Gaussian 稀疏字段 RMS/hook 和增强 Dropout 流由每骨干 adapter 明确，不借用 M3oE 属性假设。

HyperGate 旧提议参数仍带 UNVERIFIED_PROPOSAL 来源标记；AutoIFS 保留 search、rewind、selector、hard ticket 和 fresh reuse optimizer。技术适配需要 HPO 时，05 已给出具体 16 点备选网格并单列预算。

## 6. 数量、依赖与预算核算

### 6.1 核心正式矩阵

| 阶段 | 版本 | 版本数 | 两数据×五 seed 名义槽 |
|---|---|---:|---:|
| S2 主性能 | C00–C07、B01/B02 | 10 | 100 |
| S3 机制控制 | M00–M10 | 11 | 110 |
| S4 MDMT/参数 | H01–H03、H10–H13、P01–P05 | 12 | 120 |
| S5 组合 | G00/G01 | 2 | 20 |
| S6 敏感性 | S01–S07 | 7 | 70 |
| 合计 | 40 个 M3oE 版本 + 2 个发表基线 | **42** | **420** |

B00 是 C00/Online 别名，不加训练；Online/EMA 不翻倍计数。40 个 M3oE 版本共 690,000 次更新的名义核算与每数据集步数一致。核心 420 个正式槽对应 21,000 个主训练 epoch；AutoIFS 额外 search 共 100 epoch 另计。

### 6.2 附加预算

| 类别 | 已核对的上界或规则 |
|---|---|
| 原始 PAIR/CCT 开发 | 84 槽 |
| 13 个 competitive 开发 | 每数据集 \(11\times16+2\times6=188\) 配置；两数据×两开发 seed = **752 槽** |
| 13 个 competitive 正式 | 两数据×五 seed = **130 槽** |
| 条件正式扩展 | H20、G10/G11、S03_PAIR/S04_PAIR、F00/F01、X00–X07，共 15 版本，最多 **150 槽** |
| 核心 + competitive + 全部条件正式 | **700 槽上界**，精确别名复用后减少 |
| 最终修订基础开发 | 至多 32 槽 |
| 正式基线技术适配 HPO | 按触发条件额外至多 128 开发槽 |

X06/X07 的 20 槽已计入条件 150 槽，不重复增加。所有数值均为规划槽位，不是已执行数量或 GPU 小时承诺。

机器矩阵 ID、matched references、条件触发范围、两数据/五 seed/50 轮、任务清单核心覆盖和无环依赖已核对；未发现漏列核心、重复把读出算作训练、或条件预算混入必做核心的问题。

## 7. 实际静态验收收据与装配步骤

本审核者阅读脚本后，在源码快照上独立执行：

    python research_plans/26-11-30_v3/validate_plan.py --check-source-snapshot

脚本仅检查规划与显式源码清单，不加载模型或数据。**在本审核文件复制为 11_PLAN_REVIEW.md 之前**，实际结果为：

```json
{
  "status": "FAIL",
  "checks": 667,
  "core_variants": 42,
  "core_formal_slots": 420,
  "competitive_dev_max_slots": 752,
  "competitive_formal_max_slots": 130,
  "conditional_formal_max_slots": 150,
  "source_files": 36,
  "training_executed": false,
  "test_accessed": false,
  "errors": [
    "00_README.md: missing local link 11_PLAN_REVIEW.md",
    "10_SOURCE_AUDIT_AND_REVIEW.md: missing local link 11_PLAN_REVIEW.md",
    "Missing normative document: 11_PLAN_REVIEW.md"
  ]
}
```

三个错误均指向同一个尚待入包的审核文件。其余内容、计数、引用、源 hash 与协议检查通过。当前剩余动作是主协调者将本报告原样复制为 11_PLAN_REVIEW.md 后重跑同一命令，保存实际最终收据；不应将上面的入包前结果改写成已发生的 PASS。这是交付装配动作，不是新增算法或实验修订。

源文件快照核验包含 36 个项目源文件和两份上传原件的身份核对。原提示词 SHA-256 为 ee2e8f3943c65d16b3dd3cec72697a0cb7c760aa4e6297345e617954afe92443，原 PDF SHA-256 为 8f8767e1a34fbeab0b347325ba1aaa7a56cca46322fd56e1b9f257bb612a7e87；项目 commit/tree 与 10、source manifest 相符。

## 8. 研究决策与审核边界

**必须修：无遗留项。** 审核问题全部完成，不要求扩展核心矩阵或改变原始公式。

**建议：按既定顺序进入 S1。** 用 03 的数学与时序测试、零机制快路、p/q 等价、连续/恢复一致和真实 batch 检查验收实际代码，独立代码 review 通过后进入规定完整训练。静态规划通过不能替代实现验收，实施阶段也不需要重新设计已经明确的研究问题。

**不增加的工作：** 不另起训练重复证明固定 EMA；不把 p/q 恒等式拆成两套五 seed 算法；不为取得绝对机制证明增加无关正则器、随机盐或无穷验证。signed 目标的数学性质按既定 finite/norm 日志与完整训练判断，不预先把无下界推论写成已观测发散。

性能成立、局部更新作用、机制解释和跨设置泛化各自按相应证据收敛。原法有效则保留，简单替代更好则简化，历史信息有用而 signed 形式较差则选有效使用方式；没有有价值增量时完成负结果报告并结束扩张。现有规划已足以支持这些研究决策。
