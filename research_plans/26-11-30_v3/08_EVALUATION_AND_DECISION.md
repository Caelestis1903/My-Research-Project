# 08｜评价、统计与算法选择

## 1. 主终点与checkpoint选择

每个 `(dataset, training_seed, algorithm_id, config_role, readout)` 独立从epoch1…50的Validation六格Macro AUC选择**严格最高值**，数值完全相同取最早epoch。Online与EMA可选不同epoch；LogLoss、六格性能、模型hash全部绑定各自AUC选择点。若epoch0需要诊断，单列，不能加入主选择集合。

实现形态为 `if current_auc > best_auc: update_best()`；不能用末轮、共享epoch、LogLoss更低、平滑后曲线或EMA的选点替代Online自己的最优点。每轮Validation使用eval模式，结束后恢复train模式；历史状态、RNG和optimizer不变。保存每轮模型/预测身份hash与选点RAM收据。

分析优先级固定为：

1. 独立最高选择点AUC及同点LogLoss，包含五seed原值、配对差、六格保护和最佳epoch。
2. 到达最高选择点前的轨迹：E1/E5/E10、AULC与最佳点之前的变化；每臂自身选点不同需明确截断定义。
3. 同epoch和E50诊断，用来解释阶段性现象，不替代主性能结论。

## 2. 指标的确定定义

对格c=(d,τ)，计算 `AUC_c`（tie计.5）及自然该格样本均值 `LL_c`。正式Validation/Test六格必须各自有正负标签；缺类时AUC不可定义，不能静默丢格后继续称六格macro，标数据/评价异常并检查划分。

| 指标 | 定义 | 解释 |
|---|---|---|
| Six-cell Macro AUC/LL | 六格各等权1/6 | 唯一主选点指标是此AUC |
| Domain Macro | 每个域两任务AUC/LL等权平均，输出3个域值 | 显示每域表现；若再对3域等权平均会回到六格macro |
| Task Macro | 每个任务三域AUC/LL等权平均，输出2个任务值 | 同上；不要把重复算术当新证据 |
| Traffic-weighted AUC/LL | 对每个任务按当前评价split的域样本数权重平均格指标，再对任务等权 | 用流量人口描述格内表现；同时提供固定Train域权重版并标明权重来源 |
| Pooled AUC | 每任务将三域样本合并后计算一个AUC，再对两任务等权平均；保留各任务值 | 包含跨域正负比较，与格AUC加权不同；不把不同任务标签直接混为一个AUC |
| Pooled LL | 每任务所有域样本自然均值，再对任务等权 | 在所有任务样本齐全时与自然entry均值对应 |
| 最差格差 | 六格的五seed配对均值中最小值 | 逐格保护线使用此值；仍保留所有六格 |

LogLoss精确复用现行GA31 `vendor_ga31/metrics.py`：先将原始预测转为NumPy float64，再计算 `−[y·max(log(p),−100)+(1−y)·max(log1p(−p),−100)]`，最后按上述人口聚合。这是两个log项各自以−100截底，不是另设epsilon把概率裁剪到[epsilon,1−epsilon]；因此精确0/1预测也有确定定义。AUC使用原始预测，禁止从裁剪概率反推训练logit。输入概率非有限或超出[0,1]是评价技术错误，不静默修复。新实现须在包含0/1和极端概率的同一fixture上与该函数逐项核对，保留task-first/cell-first索引映射。当前主函数的Pooled已经按任务分开；若另读旧文件中展平混合的指标，仅保留为`legacy_flat_pooled`附表，不能与主Pooled重命名混用。

## 3. 配对统计单位与区间

同seed的两算法各自选点后作 `d_s=AUC_method,s−AUC_reference,s`，s∈{2022,…,2026}。每个冻结比较组必须在两数据集的五个seed上齐全配对；缺任一端点或 seed 时，该组不标记为完成。主报告含五个差值、均值、样本标准差(ddof=1)、改善方向数及描述性配对t区间：

`CI95 = mean(d) ± 2.776445 × sd(d)/sqrt(5)`。

LogLoss独立作同点差，负值代表改善，给相同统计。六格差分别计算五seed均值与区间。epochs、六格、pair、readout、投影salt均不作为额外独立重复；分析salt时每seed先汇总或明确相关层，不以15个seed×salt记录冒充n=15。

主要预注册比较是C05对C02、C00/EMA、C01/EMA、C07，以及发表三模型。无需为了5个seed强求p<.05才允许接受稳定经验信号。若报告显著性，预先按数据集与问题家族定义Holm校正，保留原p与校正p；5对seed双侧精确符号翻转最小p为.0625，不能用不可能达到的双侧.05门机械否决全部候选。CI跨零说明精度，不能直接改写成“已无效”。

HPO seeds 2022/2023参与正式五seed结果时，保留五seed完整统计；同时单列未参加调参的 seeds 2024/2025/2026 三个逐seed差值、均值和方向。此三seed子集是针对选择复用影响的描述性敏感性结果，不替代预注册五seed主结果或伪称新的正式样本数。

## 4. 对照对象与研究门槛

| 决策层 | 比较对象 | 重要增量线 | 必须同时查看 |
|---|---|---:|---|
| 新历史机制候选 | C05−C02；并检查C05−Clean EMA | +.002 AUC | 五seed方向/区间、六格、强内部参照 |
| 已有效机制的改进 | 有效CCT上的粒度/传输改进；A21等已接受局部正机制的改进 | +.001 AUC | 该改进仍需胜过正常强参照，不能只修复退化底座 |
| 强方法目标 | 最终方法相对同协议最强发表模型 | +.003 AUC | 两数据分别报告、全部三发表参照差、六格保护 |
| 逐格保护 | 预注册配对参照的每一格 | 五seed平均ΔAUC≥−.001 | 不是单seed每格都必须≥−.001；不把CI下界规则偷换为均值规则 |
| LogLoss | AUC选择点对应的同一参照 | 单独评价均值、方向和区间 | AUC/LL权衡不自动归零，不宣称“全面改善” |

这些线是研究行动依据，保留稳定但较小的正信号。默认将均值为正、≥4/5seed同向、六格保护通过而低于重要增量线的结果登记为 `STABLE_SMALL_GAIN`；≥4/5是描述性行动规则，不是独立显著性证明。只有少数seed正、区间宽跨正负时登记 `UNSTABLE_OR_SMALL`，需要的下一步只能针对会改变选择的具体不确定性。

新CCT尚未确认有效时，某修订比负向CCT多+.001并不自动获得“有效机制改进”资格：首先看它对C02、Clean EMA和Gaussian EMA。对最强发表模型的目标不由弱内部参照替代。最终主表同时展示全部发表模型，强方法资格等价于超过其中最高的冻结同协议均值，不事后换一个更弱目标。

## 5. 从结果到结论的具体规则

| 完整训练结果 | 当前可接受结论 | 算法选择 |
|---|---|---|
| C05稳定胜C02和Clean EMA，并通过保护 | 原始CCT具有独立且实用的历史增量 | 进入组合/泛化；保留原式为主候选 |
| C05胜C02但不胜Clean EMA | CCT改善了这个PAIR训练方案，完整方法仍弱于强底座 | 继续已规定关键对照，最终不把C05包装为有效总方法 |
| M04或M06超过C05及强底座 | 历史关联可用，soft KD或非负使用更有效 | 选择独立命名修订；原始CCT结果不被覆盖 |
| M05/M08与C05接近且更简单，同λ机会后仍成立 | 当前置信度/分数调节足以达到主要收益，历史必要性不强 | 优先简单方法；若无历史方法仍胜强底座，保留性能价值并收缩历史主张 |
| M03与C05接近，资源或状态更便宜/更贵 | 等龄重放可以解释相关收益，CCT可按压缩历史与成本作判断 | 比较selected性能、RAM与wall-time；不凭“不保存原样本”自动判优 |
| 反向M07稳定更好 | 原始符号使用不是当前最优，历史排序保持方向更有价值 | 独立REVERSE版本继续；不得回写原算法符号 |
| 原生CELL优于GLOBAL/DOMAIN/TASK且通过六格保护 | 域任务条件化历史组织在当前协议下更有实用价值 | 保留格独立历史作为最终构成 |
| GLOBAL/DOMAIN最好，细格不占优 | 共享历史统计更适合当前支持/条件 | 简化为有效粒度；仍以MDMT联合推荐终点验证 |
| 仅早期/E50改善、selected未提高 | 改变学习过程或末期退化，但未提升现行最佳模型 | 终止该版本作为主方法的晋级，不重新更换选点规则 |
| 历史预测更准/梯度更稳，selected无增量 | 中间统计确已改善，尚未提供方法收益 | 完成规定分析后停该改进；不无上限加诊断 |
| 两数据表现不同 | 接受各自可靠经验结论和条件差异 | 比较基率/特征/历史支持/参数作用，不用域规模代替困难度 |

机制叙事先依据受控对照，再结合诊断。系数正负的局部导数方向由数学确定；“困难样本值得强化”“抑制过度置信”“维持历史知识”各需对应同状态真实更新和selected性能证据，不能由命名推导。

## 6. 三因子交互

每个seed以 `Y(g,c,e)` 表示自身合法选点指标，g为Gaussian、c为CCT、e为Online/EMA读出。对历史组件表，c=0的底座已经有PAIR。二阶交互例如：

`I_GC(e)=Y(1,1,e)−Y(1,0,e)−Y(0,1,e)+Y(0,0,e)`。

EMA交互 `I_CE(g)=[Y(g,1,EMA)−Y(g,1,Online)]−[Y(g,0,EMA)−Y(g,0,Online)]`；三阶交互为 `I_GC(EMA)−I_GC(Online)`。先计算每seed交互，再统计均值和区间。它评估整套训练加选点/读出的效应，不等同固定θ的局部因果。固定epoch结果作为辅助解释。

Gaussian+CCT即使互补，最终是否采用仍看相对最强内部/发表模型的实际selected收益与成本；即使交互为负，只要组合净性能最好也可采用，同时明确边际收益递减。

## 7. 最终算法形式与跨骨干门

只从已完成的候选选择history organization、signed/KD/nonnegative/current简单传输、aux aggregation及Gaussian开关。形式默认两数据共用，超参数可按数据集独立开发。选择规则为：先保留六格保护通过且不低于匹配强参照的版本，再比较两个数据集各自相对强参照的宏AUC增量，按两数据等权平均排序；若某数据有明确系统损害，不能让另一数据的大收益将其掩盖。AUC差<.001且方向不稳定时，优先更少状态、更低额外计算的版本；LogLoss作为独立决策维度记录。

若两数据确需不同组织，先完成统一方法比较，再将有明确Train可观测依据的选择规则作为独立算法版本；不根据Test手工给两数据挑不同算法并称统一方法。暂不引入额外专家网络或选择性知识共享结构。

跨骨干门采用04定义，在完整主矩阵后决定。SOTA目标通过或具备稳定强内部收益时，MMoE/HyperGate外推与论文关键消融完成后再冻结Test。不能以CCT方法名保证外推，也不能因单一数据未过+.003就抹掉可靠的组件经验结论。

## 8. Test与最终主张

接口字段固定为 `FINAL_CANDIDATE.final_method={method_id,role,readout}`，`FINAL_CANDIDATE.comparison_families` 是顶层列表，结构为 `{family_id,method:{method_id,role,readout},references:[{method_id,role,readout}]}`。
`FINAL_METHOD` 从冻结候选派生参照端点，并剔除与最终method/role/readout完全相同的self-reference；其余注册强参照保留。

冻结内容包括：全部候选结构、每数据超参数、预处理/代码内容hash、每seed Online/EMA选点epoch与state hash、最终比较家族、LL口径、缺失处理和资源统计。`FINAL_CANDIDATE.comparison_families` 每组明确给出 `{family_id, method:{method_id,role,readout}, references:[{method_id,role,readout}]}`。Test默认冻结 `C05_MAIN`（C05 matched/fixed_ema 对 C00/C01/C02/C03/C07 matched/fixed_ema 与 B00/B01/B02 published/online）、`C05_ONLINE`（同端点使用online读出）和 `FINAL_METHOD`（由冻结的最终方法、角色、读出生成，并配对 C05/C00/C01/C02/C07 matched 与 B00/B01/B02 published 的冻结对应读出）。`B00` 必须标为 `C00/online` 物理别名。`COMPETITIVE_FIXED_SHAPE`（C05 competitive/fixed_ema 对 M03、M04 competitive/fixed_ema）及 `COMPETITIVE_M03_M04`（M03 competitive/fixed_ema 对 M04 competitive/fixed_ema）是Validation的竞争比较输出；仅当冻结前明确将其声明为Test扩展时才加入 `comparison_families`，不默认要求这些额外Test评估。S2止损时仍可冻结主比较和FINAL_METHOD。每个纳入Test的家族必须覆盖 MovieLens、KuaiRand 和五个正式seed，使用冻结端点真实独立选点状态；只有整组所有端点完成后才写配对完成记录。Test只评价冻结家族，不重新训练或从Test结果改候选/家族。

历史Test人口已在旧研究中多次报告，本轮仍保持封存式最终评价，但不能称为全项目从未见过的新测试集。该事实只需在最终实验方法节说明一次，不据此取消本次完整算法比较。

最终报告明确区分：数学恒等式、训练实测现象、受控干预作用、机制解释以及跨骨干/跨数据泛化。每层给出当前可接受判断和算法选择，开放问题只保留会改变后续研究行动的具体条目。
