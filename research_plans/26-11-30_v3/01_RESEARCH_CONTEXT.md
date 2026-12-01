# 01 · 研究依据与 CCT 的研究问题

## 1. 当前结论与本轮决定

**CCT 应进入完整实现、两自然数据集五 seed 训练和同步机制分析。** 现有证据已经确认固定参数 EMA 的排序价值，也已确认普通配对、新鲜度校正和固定历史关系记忆在各自具体协议下的边界。CCT 保存固定输入差异与历史排序置信度之间的关联，再通过当前模型的 margin Jacobian 生成参数梯度；这个信息表达与作用方式需要独立评价。

本轮保留原文完整版本：固定随机投影、每个有效域任务格内独立均匀有放回正负配对、过去有效批次的四类指数矩与偏差修正、岭回归、当前格内中心化有符号系数、自然 BCE＋普通 PAIR＋CCT、原生 coupled Adam、固定参数 EMA。K=64、每有效格 M=256 是首个冻结配置的工程起点；其余参数和有界调参遵循 05。所有修订作为具名实验臂，与原始版本并列保留。[IDEA]

研究判断按以下四层推进：

| 层次 | 当前可以接受的结论 | 本轮需要回答的问题 |
|---|---|---|
| 经验现象 | 固定 EMA 提高 selected AUC；多种辅助目标存在早期、selected、末期方向变化；历史正确排序的翻转确实存在 | 完整 CCT 是否提高自己的独立 selected AUC/LL，以及六格如何变化 |
| 干预效应 | EMA 参数替换定位到共享参数与 Embedding；A21 在 KR 历史 Test 上有相对同 PAIR Adam 的增量；匹配零扰动揭示辅助质量分配能改变性能 | CCT 的历史关联、传输方向、域任务条件化各有什么独立训练增量 |
| 机制解释 | 已有局部更新、时间互补和权重分配证据可直接继承 | 历史关联是否预测后续置信度，如何经过当前 Jacobian 和真实 Adam 影响排序 |
| 泛化与方法资格 | 结论绑定数据人口、模型、选点与读出；正式发表模型和强内部控制均已有参照 | 最终方法是否超过最强发表模型，并在两个数据集和必要的额外骨干上保留收益 |

机制诊断随完整训练产生，不设置“机制先全部成立才允许训练”的科学前置门。算法性能由 selected 端点裁定；机制证据决定解释范围和下一项有价值的修订。

## 2. 来源身份与数值口径

本计划的仓库依据统一为 Caelestis1903/My-Research-Project 的 main 冻结提交 **c438e2153d057f233d04a5ebe236ef861f7a0219**。以下引用均指该提交中已经归档的文件；文内出现的旧实验日期、旧源码身份和历史阶段门保持其来源身份。IDEA 是本次用户提供的三页 CCT 文稿；其公式与实现逐项对照见 02 数学规范。

| 来源 ID | 内容 | 用途 |
|---|---|---|
| [CTX-INDEX] | 01_AI_EXPERIMENT_INDEX.md 全文 | 既有结论、实验编号与研究边界 |
| [CTX-DETAIL] | 02_AI_EXPERIMENT_DETAILS.md | 完整研究历史、EXP063–083、历史证据 E072/E073、H049/H050 等 |
| [CTX-NUM] | 03_EXPERIMENT_RESULTS.md | EXP080/083、EMA、自然质量等精确数表 |
| [R80]、[D80] | 条件历史与共享更新终报、冻结设计 | A21 定义、五 seed、匹配控制与共享更新 |
| [R83-A]、[R83-B] | 三方向 A1/B1 分析 | 普通 PAIR、Gaussian、历史梯度新鲜度 |
| [R83-C0]、[R83-C1] | 三方向 C0/C1 分析 | 翻转现象、正确关系记忆与随机记忆 |
| [CODE-PAIR]、[CODE-MACRO] | 既有条件配对与 Train-global macro6 sampler | 识别旧 PAIR 与 CCT 原文采样差异 |

本文的差值统一为候选减对照：AUC 正值为提高，LL 负值为降低。历史 Test 已经暴露，只作为已有证据；EXP083 的当轮结果是 Validation，Test 访问为 0。本轮开发、正式五 seed Validation 与冻结授权后的 Test 分开，历史 Test 值不用于挑选 CCT 参数或版本。[CTX-NUM]

所有正式自研比较保持每 arm、seed、Online/EMA 分别以 Validation 六格 Macro AUC 的最早最高点选 checkpoint，LL 取同一点；先看 selected，再看到达 selected 之前的轨迹，最后看共同轮次与末期。Online、EMA、E10、E50 和历史复用都不增加独立 seed 数。

## 3. 继承的自然数据与强参照

| 项目 | MovieLens-1M | KuaiRand-Pure |
|---|---|---|
| 训练域行数 d0/d1/d2 | 155,949 / 318,599 / 325,619 | 172,782 / 1,743,898 / 89,452 |
| 任务 t0/t1 | rating > 3 / rating > 4 | click / long_view |
| 主干 | M3oE fixed1 | M3oE fixed1 |
| 主训练预算 | 50 epoch，batch 40,960，保留自然尾批，FP32 | 同左 |
| 原生优化器 | coupled Adam，lr .01，betas (.9,.999)，eps 1e−8，WD 1e−4 | 相同，WD 1e−5 |
| 固定参数 EMA 的 r_ema | .9828205985452511 | .995 |
| 正式 seed | 2022、2023、2024、2025、2026 | 同左 |

人口与预处理沿用原行序自然 80/10/10、train-only 编码/缩放；KR 按正式 loader 先划分再保留 tab 0/1/4。执行前核验源码、行 ID、CSV、编码器和 scaler 身份，具体接口见 03。域规模、标签基率、基线 AUC/LL 分别记录；域规模不充当困难度。[CTX-DETAIL]；[D80]

统一自然人口、Validation Macro AUC 选点的历史发表模型 Test 参照如下。这里记录各模型已完成的仓库适配协议，不把自研 EMA 读出称为发表基线。[CTX-NUM]（EXP068/080）

| 数据 | M3oE fixed1 AUC / LL | HyperGate AUC / LL | AutoIFS AUC / LL | 当时最强发表模型 |
|---|---:|---:|---:|---|
| ML | .775190 / .494891 | .771412 / .498554 | .772425 / .496094 | M3oE |
| KR | .671907 / .437172 | .682113 / .440590 | .678597 / .432992 | HyperGate |

本轮相对于原模型的总收益、相对于 Clean＋EMA 的组件增量、相对于匹配 PAIR 的历史增量、相对于 A21 的信息利用改进、相对于最强发表模型的差值分别汇报。算法超过某个较弱辅助方法，仍须对照正常强参照确认最终用途。

## 4. 固定 EMA：已确立的积极结果与作用位置

### 4.1 Selected 排序收益

EXP063/071 的五 seed、各读出独立选点结果确认固定参数 EMA 的收益。下表为 EMA−Online 的 selected Test 配对均值；EXP063 沿用 EXP071 的人口和 seed 池，属于机制复核，不能叠加为十个独立 seed。[CTX-NUM]（11/10 EMA_CAUSAL_ATTRIBUTION）；[CTX-DETAIL]（EXP063/071）

| 条件 | ΔMacro AUC | ΔMacro LL |
|---|---:|---:|
| ML Clean | +.003848845 | +.001248644 |
| KR Clean | +.004616399 | −.001225342 |
| ML Gaussian D0 | +.003856802 | +.005334282 |
| KR Gaussian D0 | +.007766927 | +.000327687 |

晚期 E31–50 的 Validation 中，EMA 超过同轨迹、年龄匹配 Online 的 AUC 分别为 ML Clean +.002993、ML Gaussian +.003153、KR Clean +.004503、KR Gaussian +.003746，四项配对区间下界均为正。固定 EMA 的收益包含历史组合价值；早期学习滞后和 ML 的概率损失代价同时保留。研究决策是直接继承固定 EMA 作为强内部控制，不重复把其是否有效设为新科学问题。[CTX-DETAIL]（EXP071、11/06 整合）

### 4.2 共享参数、Embedding 与时间互补

EXP063 参数/时间删除实验在晚期 Validation 将主要收益定位到共享 S：删去 S 的 AUC 损失约 .0037572–.0043627，删去非共享 N 的影响约 −.0001632 至 +.0001580；删去 EMBED 的损失 .0018738–.0030311，STAR_SKIP 为 .0005041–.0016471，EXPERT 接近零。删除 recent 损失 .0045636–.0049918，删除 old 损失 .0007898–.0025160，EMBED 的 recent×old 交互四条件均为正。参数部分之间存在组合效应，不能把这些删除量相加当成独立贡献占比。[CTX-NUM]；[CTX-DETAIL]（E072/E073、H049/H050）

这支持在 CCT 中重点测量共享和 Embedding 的实际更新，并同时报告域、任务、格专有参数。原始 CCT 作用于当前目标可达的全部可训练参数；本轮不因 EMA 的读出定位结果而预先将 CCT 限制到共享部分。

同状态 current-preconditioned 单步曾产生约 +.0003183 至 +.0004076 的局部 AUC 效应，但 EXP064 的六轮 A_MATCH 反馈损害固定 EMA。局部方向效应和持续算法收益是不同估计对象。本轮直接以完整 50 轮 5-seed Validation selected AUC/LogLoss 裁定算法收益，不再运行耗时的单步 Adam shadow 反事实诊断。[CTX-NUM]（11/10、11/11）；[CTX-DETAIL]（EXP064）

## 5. A21：保留条件性历史价值，明确 CCT 的实质差别

### 5.1 A21 保存与改变的对象

EXP080 A21 为 PCOLL_STATIC_099：采用旧条件 PAIR 的静态抽样，PAIR 系数 .05，S_DENSE 上保存一份指数辅助梯度历史 Q，衰减 .99；真实 BCE＋WD 通道的首矩衰减 .9，二阶矩来自完整 mixed 梯度。辅助历史在共享 dense 分子中加入，S_DENSE 以外仍用普通 Adam 处理完整目标；Embedding 不在该历史作用域。[D80]（§5.1–5.2）

其旧 PAIR 每步在当前 batch 的联合标签条件中抽一个活动边界 (d,t,a,b)，从对应正负池有放回抽 2,048 对，使用 w/q 校正。最多 24 个条件，ML 的标签嵌套使部分条件缺失。A21 的 Q 保存过去加权梯度，A20 按条件保存梯度再用当前权重组合，二者同时涉及历史组织、权重重组和时钟。

CCT 的历史状态是固定输入坐标中 ψ、p（或 q=p−1）、ψψᵀ 和 ψp 的矩；旧梯度经过网络 Jacobian 聚合后已被压缩的信息，不再以参数梯度形式保存。新步骤先读取旧历史得到关联向量，再通过当前 pair margin 的 Jacobian 作用于参数。CCT 的固定输入坐标避免把不同训练时刻的可学习 embedding 当成同一历史坐标；历史置信度本身仍随旧模型路径而来，其时效性由 prequential 诊断和完整训练对照检验。

### 5.2 五 seed 结果与比较对象

EXP080 冻结 A21 的 selected Test AUC/LL 为 ML .778474/.494491、KR .680766/.435339。完整比较如下。[R80]；[CTX-NUM]（EXP080）

| 数据 | A21 的参照 | ΔAUC | 95% 配对 t 区间 | AUC 正向 seed | ΔLL | 最差格 ΔAUC |
|---|---|---:|---|---:|---:|---|
| ML | 发表 M3oE | +.003284 | [.001842,.004726] | 5/5 | −.000400 | d2t1 +.002577 |
| ML | Clean＋EMA | −.000564 | [−.001801,.000672] | 1/5 | −.001649 | d0t1 −.001040 |
| ML | 同 PAIR＋Adam＋EMA | −.000083 | [−.000705,.000540] | 2/5 | −.001079 | d2t1 −.000337 |
| KR | 发表 HyperGate | −.001347 | [−.005323,.002630] | 2/5 | −.005250 | d0t0 −.014493 |
| KR | Clean＋EMA | +.004243 | [−.004975,.013461] | 4/5 | −.000607 | d1t0 −.003728 |
| KR | 同 PAIR＋Adam＋EMA | +.004062 | [.000469,.007656] | 5/5 | +.000070 | d1t1 −.001113 |

**当前结论：KR 历史 Test 上 A21 对匹配 PAIR 有可靠正向增量，ML 未形成独立 AUC 增量；两数据的完整 A21 均未获得所需的最终方法资格。** KR 的宏收益与最大域格损失同时存在。CCT 必须与 A21 直接比较，也必须保留其各自匹配 PAIR 与 Clean＋EMA 参照。

### 5.3 EXP080 与 EXP083 B 的关系

EXP083 B1−B0 的 selected EMA Validation 在 ML/KR 分别为 **+.000195919 / −.001988511**，与 EXP080 A21−A10 的五个逐 seed AUC/LL 差精确一致；KR 的 E10/E50 差 **+.002022 / −.005104** 也重现。这是同人口、同模型、同监督、同种子协议的复现。KR 的 Validation 负差与历史 Test 正差在两个评价人口中分别成立；不能把它们拼成新的独立十 seed，也不能用不存在的 PAIR 变更解释这一差异。[R83-B]（“历史对照与后续判别”）

EXP083 A 的 Train-global macro6 PAIR、EXP083 B 的旧条件 PAIR、原始 CCT 的当前 batch 内逐格 PAIR 是三种采样定义。它们的差别应落实到独立控制，而不靠名称“PAIR”视为已匹配。

## 6. 普通 PAIR、Gaussian 与选点优先

EXP083 A 在两数据完成四臂×五 seed 的 40 条完整轨迹。P0 为 clean BCE＋Train-global macro6 PAIR，GP0 在 Gaussian D0 BCE 背景对 D0 pair 两端独立加噪；每步抽 2,048 对，系数 .05，温度 1。下表为独立 selected Validation 配对均值。[R83-A]；[CTX-NUM]（EXP083）

| 比较 | ML Online ΔAUC / ΔLL | ML EMA ΔAUC / ΔLL | KR Online ΔAUC / ΔLL | KR EMA ΔAUC / ΔLL |
|---|---:|---:|---:|---:|
| P0−B0 | −.000440 / +.000297 | −.000189 / +.001015 | −.001768 / +.005050 | −.000912 / +.004454 |
| GP0−G0 | −.000173 / +.001460 | −.000158 / +.001389 | −.008414 / +.010783 | −.007549 / +.008466 |

EMA 在 E10 的 P0−B0 为 ML +.001292、KR +.015504，GP0−G0 为 ML +.000910、KR +.014347，四项都 5/5 正向；到了 selected 和 E50 均值转负。KR GP0−G0 的两读出 AUC 五 seed 全降、LL 五 seed 全升。KR P0 的 EMA selected 在 d0 两格提高 +.006638/+.010105，同时 d1 两格下降 −.011217/−.011878，Traffic/Pooled AUC 下降 −.011246/−.011110。[R83-A]

这足以决定：原始 CCT 必须完整训练，并保留 α=0 的 CCT；普通 PAIR 不能被假定为必然有益底座。CCT 超过匹配 PAIR 时，再检查它是否超过 Clean＋EMA，判断历史模块是在修复 PAIR 代价还是提高强参照的排序前沿。

既有 Gaussian D0＋EMA 的历史 Test 总收益同样保留：ML AUC .779357，相对发表 M3oE +.004167且六格过保护；KR D0/D02/D2 AUC 为 .679180/.674604/.677999，D0 宏 AUC 最好、D2 LL 最低，均低于 HyperGate。Gaussian 的组件收益以同协议 Clean＋EMA 为参照，覆盖选择会重新分配各格收益。[CTX-DETAIL]（EXP069）；[CTX-NUM]

本轮 Gaussian 组合默认以干净当前输入定义 ψ、margin 与历史，另设增强 margin 的明确视图对照；采用同一冻结噪声实现和键。EXP080 的 Gaussian 补充曾因 batch-key GA31-R3 与 row-key EMA02 身份不一致而技术暂停，未形成性能阴性。03 的来源核验据此把噪声键、扰动支持和 D0 背景定义纳入复用条件。[R80]（Gaussian 补充表）；[R83-A]

### 6.1 新的匹配 PAIR 为什么是必做项

| 训练方式 | 配对支持与事件 | 聚合方式 |
|---|---|---|
| EXP080 / EXP083 B 条件 PAIR | 当前 batch；每步一个联合标签活动条件；2,048 对 | 自然条件质量 w/q 校正 |
| EXP083 A macro6 PAIR | 全 Train 条件池；每步一个条件；2,048 对 | 六格等权目标的条件重要性校正 |
| 本轮原始 CCT PAIR | 当前 batch；每个有正负标签的格分别抽 M=256 对；最多 1,536 对/步 | 格内均值，再对有效格等权 |
| CCT 匹配 PAIR | 与 CCT 同一初始化、batch、每格 pair IDs、α、随机流和预算，λ=0 | 完全相同 |

旧两类 sampler 的直接源码与目标定义见 [CODE-PAIR]；[CODE-MACRO]；[D80]。新匹配控制不复用旧 PAIR 的数值来替代。

## 7. 历史新鲜度：现成结论如何进入 CCT

EXP083 B2 在 A21 上加同 batch、同 pair 的相邻共享状态梯度校正 γ=.5，B3 只观察该校正。B2−B1 的 selected Validation AUC 在 ML Online/EMA 为 +.000074/+.000073，KR 为 +.000744/+.000264；四项都低于预设 +.001，三项破六格保护。γ=.25 未触发是历史阶段状态。[R83-B]；[CTX-NUM]

校正量确实存在：早期范数比约 .119–.141、后期约 .086–.091，当前与相邻状态梯度余弦提高。KR 的 B2−B1 E50 正差与 selected 小差并存。已有结论是这套相邻梯度校正没有形成有效的 selected 改进；CCT 则保存输入空间关联并使用当前 Jacobian，不复用这套参数梯度外推公式。

本轮因此记录历史模型对下一批当前置信度的预测、关联方向跨阶段稳定性、实际历史年龄，以及 CCT 经当前 Jacobian 的参数更新。只有这些量与受控版本的 selected 差值共同改变算法选择时，才调整 β_h 或传输规则。

## 8. 历史正确关系与随机记忆：继承现象，改变信息表达

EXP083 C0 确认 E10 正确、selected 时反向的 Train 关系。严格翻转率 ML B0/P0 为 2.947%/2.788%，KR 为 11.246%/8.334%；±.001 margin 稳健判定与严格结果接近。历史 margin 越大，后续翻转越少；精确 pair 再次命中稀少，与巨大合法配对空间和有限抽样量相符。与此同时，20 条轨迹 selected Validation AUC 都高于 E10。翻转是可靠经验现象，其是否应该被抑制由训练对照决定。[R83-C0]

C1 的 C2/C3 在 E1–10 与 P0 一致；E11–50 用固定 E10 EMA 教师的历史库软目标替换当前 PAIR。每活动条件最多 2,048 个唯一 pair，每步有放回抽 2,048 对。C2 随机取候选，C3 从严格正确关系取候选；容量、曝光和教师匹配。结果如下。[R83-C1]；[CTX-NUM]

| Selected Validation 比较 | ML Online ΔAUC / ΔLL | ML EMA ΔAUC / ΔLL | KR Online ΔAUC / ΔLL | KR EMA ΔAUC / ΔLL |
|---|---:|---:|---:|---:|
| 正确筛选 C3−随机 C2 | −.000231 / −.000578 | −.000022 / −.000059 | +.000033 / −.000393 | −.000612 / −.000750 |
| 正确筛选 C3−当前 PAIR C1 | +.000844 / −.003819 | +.000139 / −.001661 | +.001229 / −.008436 | +.000241 / −.007338 |
| 随机 C2−当前 PAIR C1 | +.001076 / −.003241 | +.000161 / −.001601 | +.001196 / −.008043 | +.000853 / −.006588 |

E50 两类记忆相对于持续当前 PAIR 在两数据、两读出均 5/5 AUC 上升和 LL 降低，selected 的额外排序收益明显较小。C3 的正确性筛选没有同时超过随机记忆和当前监督的预定门槛；随机历史与软目标的联合作用应保留。

CCT 与这些对照的差别是：连续刷新压缩矩、全置信度范围、对当前样本的特征关联预测、中心化有符号 score-gap 损失；原始 CCT 不保存固定 E10 关系库，也不以“历史正确”作为保留资格。因此，本轮保留等年龄重放与相同历史模型软目标蒸馏，用它们直接检验 CCT 的压缩关联和传输方式；不重新做旧 C3 配置的大规模搜索。

## 9. 辅助权重与自然质量：CCT 必须面对的归因问题

EXP073 的零扰动保持旧辅助支持和权重，已复现主要退化：Z-PAIR 相对 Clean＋EMA 的 selected Validation AUC 为 ML −.001547、KR −.019672；原增强 TGA-Pair 为 −.001353/−.021557。旧总 BCE 质量可达 1.5，KR pair 的 d0t1 正例额外质量约 23.4 倍。恢复自然质量后的 NDP-A 仍未提高 selected EMA，ML/KR 差为 −.000101/−.005775。[CTX-DETAIL]（EXP073）

EXP078 的完成权重 W 在 KR selected EMA 将 AUC 提高 +.002555086、LL 降低 −.003942334，同时 d0t0 AUC 下降 −.003141373，Traffic AUC −.000166779。EXP079 只保留格/task 质量、移除格内 class 异质性的 U，相对 Clean AUC 为 ML −.000221160、KR −.000235705。权重分配能产生真实效果，具体分配与目标决定结果。[CTX-NUM]；[CTX-DETAIL]（EXP078–079）

原始 CCT 的六格等权 PAIR 改变自然 BCE 外的域任务和类别曝光；CCT 的格内系数和为零也不消除其参数梯度或跨格更新差异。本轮比较原始等权辅助聚合与自然质量聚合，报告 PAIR 和 CCT 的名义质量及正负 endpoint 曝光。EXP081 表明损失尺度可能与 coupled Adam 的有效 WD/eps 交互，因此各方法按冻结的优化器和损失配置报告；机制梯度记录限于 06 定义的 M02 稀疏探针。[CTX-DETAIL]（EXP081 独立 SCALE）；02 数学规范；06 诊断

## 10. 共享更新证据与本轮分析范围

EXP080 B 的 40 个真实 Adam 锚点通过虚拟 JOINT 与真实更新身份核验，观察到局部跨格损害；动态选择在 KR Online 的短段脉冲相对 JOINT 仅 +.0000063，相对等预算伪源 −.0000562，ML 相对 JOINT −.0000690。两数据晚期留出面板中动态源均低于固定来源。因此保留“共享更新可被具体来源改变”的经验与局部干预证据，关闭原动态选源规则的推广。[R80]；[D80]

本轮复用同状态原生 Adam 克隆方法，分析 CCT 各格来源在 EMBED、STAR_SKIP、EXPERT、D、T、DT 参数上的作用；这些是只读诊断。CCT 仍训练原 M3oE fixed1，历史组织仅改变历史统计来源，不引入选择性共享网络、额外 expert 或源选择策略。原始 gate 的 embedding.detach 路径保持不变。

## 11. CCT 的六项可执行研究问题

| 问题 | 最关键的比较 | 当前已有依据 | 能改变的算法决策 |
|---|---|---|---|
| 完整算法是否提高排序前沿 | 原始 CCT 对 Clean＋EMA、匹配 PAIR＋EMA、发表模型；同时保留 α=0 | EMA 稳定；PAIR selected 可能负向 | 保留完整 CCT、去掉 PAIR，或保留具体条件性结果 |
| 历史关联是否有独立价值 | 历史拟合对当前拟合、当前置信度、格内 shuffle、标量历史 | 旧梯度/关系记忆未覆盖这种信息表达 | 保留压缩历史，或采用能复制收益的简单形式 |
| 如何使用该历史信息 | 原 signed、反方向、非负 PAIR 权重、同模型软目标 | 原数学符号确定，收益方向由训练决定 | 决定传输规则；原始臂结果继续独立保留 |
| MDMT 条件化是否值得成本 | 全局/域/任务/格；支持与时钟受控四粒度 | 既有域任务差异真实，细粒度必要性未建立 | 选择最有效、成本合理的历史粒度 |
| 是否与 Gaussian/EMA 互补 | Gaussian×CCT 的训练因子和 Online/EMA 读出；必要的视图对照 | EMA 强，Gaussian 有积极收益及人口权衡 | 最终采用有独立增量的组合，或采用较强单法 |
| 是否形成竞争性最终方法 | 冻结候选、五 seed、三发表基线、必要跨骨干、授权 Test | 已有统一发表模型协议 | 根据 +.002/.001/.003 对应比较门和六格保护决定论文方法构成 |

以上问题由 04 的矩阵、05 的调参、06 的同步诊断、08 的 selected 决策共同落实。必须解决的是当前算法资格、来源匹配、目标/剂量、历史传输与条件化的关键对照；新的时间人口、更多数据集和一般性理论解释属于后续外推，不阻塞本轮原始 CCT 的完整评价。

[IDEA]: 02_CCT_MATHEMATICAL_SPECIFICATION.md
[CTX-INDEX]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/mdmt_research_context/01_AI_EXPERIMENT_INDEX.md
[CTX-DETAIL]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md
[CTX-NUM]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/mdmt_research_context/03_EXPERIMENT_RESULTS.md
[R80]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/conditional_history_shared_update_20261122/FINAL_REPORT.md
[D80]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/conditional_history_shared_update_20261122/DESIGN_SPECIFICATION.md
[R83-A]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/three_directions_20261128/A1_ANALYSIS.md
[R83-B]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/three_directions_20261128/B1_ANALYSIS.md
[R83-C0]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/three_directions_20261128/C0_ANALYSIS.md
[R83-C1]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/research_reports/three_directions_20261128/C1_ANALYSIS.md
[CODE-PAIR]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/conditional_information_momentum_20261102_v3/boundary_sampler.py
[CODE-MACRO]: https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/three_directions_20261128/macro_pair_sampler.py
