# VA-HAT 第一阶段实验设计规范 · 2026-12-20

## 1. 研究问题与假设

使用 M3oE fixed1，在自然 MovieLens-1M（ML）与 KuaiRand-Pure（KR）上识别 VA-HAT 的历史信息作用。研究对象是现有 R5/7R/R10 的 HA-VAT 实现。主要性能端点为单模型 Fast EMA 在各 seed 自身 Validation 六格 Macro AUC 最早峰值所对应的冻结 Test。全部实验采用 2022–2026 五个种子，训练 50 轮。

| 假设 | 可观测预测 | 主要匹配比较 |
|---|---|---|
| H1 历史偏差提供有价值的扰动方向 | 相同监督下历史方向产生更高 AUC；纯历史与局部方向具有可区分的效果 | A5−A3，A6−A2，A7−A3，A5−A7 |
| H2 历史方向与历史一致性监督有独立或互补收益 | 2×2 主效应及交互项可区分方向、监督及依赖关系 | A2/A3/A6/A5 |
| H3 跨时间方向比教师自身局部敏感方向有效 | 相同教师监督与扰动预算下 A5 优于匹配 T-VAT | A5−A4 |
| H4 独立训练教师时间尺度有价值 | 相同 Fast 推理时 A5 优于共享 Fast 的 A8 | A5−A8 |
| H5 对抗方向本身有价值 | 历史教师监督相同、尺度匹配时 A5 优于随机方向；A2 相对 A0 获得增量 | A5−A1，A2−A0 |

A5−A0 衡量整个增强训练在统一 Fast 读出上的增量，A1−A0 衡量随机扰动与教师监督组合增量。A0 Online 与 Fast 的同轨迹读出衡量既有 EMA 推理收益。A3−A2、A5−A6 衡量历史监督效应。结合历史发表模型和相同训练协议 A0，判断性能来源、独立创新贡献、是否保留组件及下一阶段研究方向。论文相关工作核对按原任务指定的 VAT、Mean Teacher、APR、CVPR 2022 T-VAT、NeurIPS 2024 对抗协同过滤、M3oE、AutoIFS 原文公式执行，原文核对在研究分析阶段完成。

## 2. 来源、既有证据与参照选择

上下文来源为 main 的冻结提交 `228cd7752754f248072c1793a46312aaaebc27e2`。已核对其 AGENTS.md、01 索引、02 路由及 EXP068/069/080/085/086/089/090 各独立记录，并检查 R1–R10 路线与 R5/7R/R9/R10 实际模型、训练、随机流、数据及评价代码。R1–R4 的一致性、域重权、AdamW、FieldDrop、混合目标涉及多个变量，R6/R8 改变扰动分支或模型机制。EXP068/069 的发表模型、Gaussian 对照，EXP080 的 PAIR 历史更新及 EXP085/086 的 WD/Fast 机制提供背景证据。它们的训练核、损失、扰动空间或协议与当前核心消融存在差异。A0–A4、A6–A8 采用新匹配训练。KR A0 保持 E4 切换到原生 routed logit BCE，所以历史全程 probability BCE 的 WD Fast 仅为背景。ML A0 采用 R10 对应 logit 核，所以历史原生 A00 Online/Fast 同样仅作背景。

R10 的 KR_R5_DEFAULT 与 ML_A00_HAVAT_005 分别作为 KR、ML 主选匹配配置，ML_7R_DEFAULT 为固定补充协议。它们的 A5 Fast/Online/Teacher 选点和冻结 Test 已存在（R10 全局 freeze hash `ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89`）。本轮 A5 默认三协议共 15 条重放，补足同状态方向诊断、逐步实际半径、模型一致性验证。其历史 Test 结果复用要求五 seed 三读出的选点 epoch、模型状态 SHA256、Validation 所有指标与评价 kernel 完全一致，并且历史 Test freeze、数据身份、readout、模型 hash、epoch 和所需指标匹配。每条重放只计一次科学轨迹，历史 Test 引用保存来源路径/原行/哈希/历史 freeze 及本轮重放证据，历史已评价的读出不再次执行 Test。KR_RHO_T_9998、ML_EPS_004、ML_LAM_200 与 ML_HAVAT_COMBO 的其他历史配置继续作为已报告背景，不进入本轮公平搜索；既有配置中有五种子或单种子选择不同协议，历史调参证据保持原身份。所有 A5 默认重放的精确一致性为历史复用前提；若发现差异，先查代码、环境、数据及 RNG，纠正后重放。经独立 review 认定仅存在硬件或运行库可证实的非逐位差异时，标明新轨迹，采用本轮预先保留的 RAM 状态在全局冻结后评价，历史 Test 单列，绝不以指标相近冒充同一轨迹。

## 3. 固定变量、数据及优化协议

三个 profile 名为 KR_R5、ML_A00、ML_7R，均使用同一原始文件行序的自然 80/10/10 切分、Train-only encoder/scaler、原有特征表与标签。每个 profile 内对比保持模型、初始化、原始样本、训练顺序、短尾 batch、损失归约、WD、学习率、Dropout、步数、评价核及 EMA 更新时机一致。固定 M3oE 参数数 KR 1,614,254、ML 773,470；embedding dim=16。KR 非域 embedding 528 维，余下 16 维 domain。ML 非域 96 维，余下 domain 16 维与 dense age 1 维；domain 和 dense age 的扰动严格为 0。无额外架构、OOV 扰动、trunk 扰动或域任务重加权。

| 参数 | KR_R5 | ML_A00 | ML_7R |
|---|---:|---:|---:|
| train rows | 2,006,132 | 800,167 | 800,167 |
| Validation rows | 250,767 | 100,021 | 100,021 |
| batch size | 1024 | 40960 | 1024 |
| steps/epoch | 1960 | 20 | 782 |
| 最后 batch | 116 | 21927 | 423 |
| optimizer steps | 98000 | 1000 | 39100 |
| Adam LR | .001 | .01 | .001 |
| coupled WD | 1e-5 | 1e-4 | 1e-4 |
| Dropout | .3 | 0 | .3 |
| Fast rho | .999 | .9828205985452511 | .999 |
| Teacher rho（A8 例外） | .9995 | .9913731318 | .9995 |
| 默认 eps_rel | .10 | .05 | .10 |
| 默认 lambda_max | 1.0 | 1.0 | 1.0 |

FP32，关闭 AMP 与 TF32，复用 baseline.setup（CPU/CUDA、NumPy、Python seed；threads=1）与 baseline.make_optimizer（Adam betas .9/.999，optimizer eps=1e-8，原生 adam_backend={}），固定 LR；E1–E3 clean，E4–E9 线性 ramp，E9–E50 达最大权重。统一 eval_batch_size=40960。保持 KR E1–E3 的 R5 原生 `binary_cross_entropy(model(x.T),y)`（调用 `r5_worker.train_clean_fixed1` 或逐位相同核），E4–E50 全臂使用 R5 routed logit BCE；A0 亦在 E4 切换，尽管一致性权重为 0。ML 全 50 轮用 R10/7R routed logit BCE。A00 模型由 `views.make_model` 原生无额外 Dropout 构建，7R 与 KR 使用历史小批构建器，原生 gate 输入 detach。评价核 KR E1–E3 原生 probabilities、E4+ R5 logits→sigmoid；ML 始终 R7 logits→sigmoid。保持模型 state digest 计算和指标函数精确一致。

训练顺序 KR 使用 `baseline.epoch_order(seed,N,epoch,None)`（PCG64，SeedSequence([seed,1,1,1,epoch])）；ML_A00 独立 CPU torch.Generator(seed+11000)，每 epoch 恰好一次 randperm；ML_7R `r7.provenance.epoch_order` 原版本 SHA256 派生种子。每 epoch row order hash 和 50-epoch digest 按 R10 plan 的冻结初始化/顺序锁逐项核验。每个 seed 完整保留全部行，尾批不丢弃。全部臂前 3 轮 Online 和 Fast 必须相同（同 profile、同 seed）；Teacher 除 A8 外相同。每步先计算 train loss、一次 backward、一次 optimizer.step，其后一次 EMA update。两个 EMA 从 Online 初始化，冻结参数、eval；复用 baseline.Shadow 的 foreach mul/add、buffer copy 及参数顺序。A8 共享 Fast 为训练 Teacher，单次更新后提供两种角色。A0/A2 的 Teacher 独立更新供辅助读出及诊断，完全不参与其训练 loss。除 A8 外 Fast 无训练反馈。

Phase 1 的输入仅允许 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124/train_validation_inputs/{kuairand,movielens}` 下的显式 Train/Validation x、y、row_ids、features.json 与上层 DATA_MANIFEST 等身份文件。复用 `r7.provenance.load_inputs` 和 pins（实际 INPUT_ROOT 参见其依赖配置），mmap read-only。按 R10 plan 的 data pins 认证缓存 SHA、row ids、fingerprint、train-only 编码、标签计数。实际缓存路径须与已验证输入一致，通过 manifest 认证；不得通过加载 CSV 重建或补齐缓存直至冻结后 Test。KR d0/d1/d2 对应原 tab 0/1/4，ML 对应 age groups {1,18}/{25}/{35,45,50,56}。训练与 Validation、Test 的三域样本数、六格 positives、negatives、prevalence、traffic share 直接记录；困难度以匹配 A0 Fast 的六格 AUC/LL 与训练阶段表征，保留支持量为独立变量。

## 4. 数学定义、实现细节及变更变量

以当前 batch B 行、每行两个二分类任务为单位。S、T、F 为 Online、训练 Teacher、Fast。令 E = E_S(x)，e 为非域片段，c 为受保护片段，z_S(E) 为原生 routed logits（包含原实现 gate stop-gradient）。定义 B(E,z,q) 所用 BCEWithLogits(z,q) 对全部 B×2 元素取均值，符号 CE(z,q) 表示该函数。真实标签监督 z_sup 使用 S train 模式。历史目标 q = sg(sigmoid(z_T(E_T(x))))，Teacher eval 模式。Student 目标 p = sg(sigmoid(z_S(E)))，在 S eval 模式、detached E 中经与 probe 相同的 logits 核计算；保留独立的 train-mode z_sup 用于监督，避免 Dropout 噪声混入 VAT 局部偏差。q 和 p 使用相同 clean 样本的两格预测。所有 target 均 detach。

逐样本原生数值尺度：

```
s_i = max(||e_i||_2, 1e-6)
u_i = randn_i / max(||randn_i||_2, 1e-8)
delta0_i = 0.01 * s_i * u_i
n(g_i) = g_i / max(||g_i||_2, 1e-8)
r_i = eps_rel * s_i * n(g_i)
lambda(Epoch) = lambda_max * min(1,max(0,(Epoch-3)/6))
```

对 A1 直接用 n = u。探测点 `[sg(e)+delta0, sg(c)]`，delta0 单独 requires_grad=True。所有方向 probe 为 eval 模式，由 autograd.grad 仅对 delta 求导；g、s、u 与最终 r detach。定义 z_r = z_S([sg(e)+delta0,sg(c)])，p_r = sigmoid(z_r)，J = 对 delta 的 routed logit autograd Jacobian（包含 gate detach）。下式用行向量 VJP，分母 B×2 对齐历史 BCE mean：

```
g_local = J^T (p_r - p) / (2B) = grad_delta CE(z_r,p)
g_HA    = J^T (p_r - q) / (2B) = grad_delta CE(z_r,q)
g_hist  = J^T (p - q) / (2B)
g_HA    = g_local + g_hist
```

A7 使用 `torch.autograd.grad(z_r, delta, grad_outputs=(p-q)/(2*B))` 的等价 VJP，p 与 q detach。三项必须共享 z_r 的一个图、同一随机 delta0、同一 S 状态、同一 Jacobian（诊断时 retain_graph）。A5 的生产梯度保留 R5/R7 原生 BCEWithLogits autograd 顺序。

A4 教师探测的干净目标为 `q_base=sg(sigmoid(z_T([sg(e),sg(c)])))`。教师以同一个 Student 基础 E 的全部片段（包含保护片段）分别做 clean、probe，上层网络均为 T eval；`g_T=grad_delta CE(z_T([sg(e)+delta0,sg(c)]),q_base)`。一致性目标仍为 Teacher 自身 embedding 上的 q。这样 Teacher 的局部差异来自相同输入空间，T 自身 embedding 与 S embedding 的历史漂移不会混入 g_T。教师 requires_grad_(False) 且 probe 执行 autograd，允许对 delta 反传。A4 是 CVPR 2022 Perturbed and Strict Mean Teachers 中 Teacher-based VAT 的单教师、固定空间与固定剂量匹配机制对照，保留本轮历史教师监督；论文双教师等原设计差异由相关工作分析交代。

| arm | 扰动方向 | 一致性目标 | 唯一指定变更 |
|---|---|---|---|
| A0 | 无 | 无 | lambda=0 |
| A1 | u | q | random unit direction |
| A2 | g_local | p | 标准 VAT |
| A3 | g_local | q | 标准 VAT 方向 + 历史监督 |
| A4 | g_T | q | Teacher-based VAT，匹配版 |
| A5 | g_HA | q | 原生 VA-HAT |
| A6 | g_HA | p | 历史方向 + Student 监督 |
| A7 | g_hist | q | 纯历史方向 |
| A8 | g_HA | q_F | Fast 作为训练 Teacher，rho_T=rho_F，共享同一组参数 |

A1–A8 的 active 总损失 (L=CE(z_{sup},y)+lambda(Epoch) CE(z_{adv},target))。A0 及所有 warmup (L=CE(z_{sup},y))，KR warmup 按上节 probability BCE。z_adv 使用原始仍连入计算图的 Student embedding `[e+r,c]`，原生上层、train 模式与独立 Dropout 流。梯度沿 z_sup、z_adv 同时回传 Online 的 embedding 与上层 trainable 参数；保留 gate 输入的历史 detach。受保护片段扰动为零，正常监督/一致性梯度可更新其 trainable embedding。所有探测不产生参数 .grad 或二阶梯度，不调用 optimizer/EMA 更新。温度固定 1.0；仅联合两任务梯度生成每行一个扰动向量，任务间独立扰动用于诊断而非训练。

RNG 精确控制：KR 采用 R5 `stream_key(seed,epoch,step,"vat_dir"/"vat_dropout")`，ML 两 profile 采用 R7 `stream_key(dataset,seed,epoch,step,"vat_dir"/"vat_dropout")`，derive_seed 保留原函数。每步全 batch 的随机向量使用该 device 私有 torch.Generator；A1 与其他臂共享 u。干净监督 Dropout 走原生 ambient CUDA RNG；probe/clean targets eval；perturbed Dropout 用历史 `isolated_dropout` 或 `_isolated_rng`（只 fork 当前 GPU + CPU RNG，派生种子、退出恢复）；A0 省略额外路径也维持相同 ambient 状态。probe eval 前后恢复原模式，Teacher 保持 eval；A8 Fast 始终 eval。诊断另用固定私有流，不消耗训练流。需验证每次诊断或 probe 前后训练 RNG 状态、S/T 模式、优化器步数与 EMA 状态不变。

A5 默认 KR 直接调用 R5 objective 的准确计算顺序，若为记录 raw gradient、scale/realized radius 需在本轮实现复写最小片段或提供无副作用观察出口，严格保持 `r5.forward_from_embedding`（即 R4 fixed1 logits）的张量运算、BCE reduction 和 RNG，禁止用 R7 的等价公式替换 KR 核。A5 默认 ML 保留 R10 `models.loss_terms` 的原生 `r7.vat_direction(...arm=INCUMBENT)`、原 R7 trunk/logits 调用顺序和 Dropout 流。R9 的通用目标用于参考参数化半径及权重的实现方式；KR A5 的搜索变体仅替换 eps_rel / lambda_max，仍使用 R5 精确核。

**尺度检查**：每行共享原生 epsilon*s 预算与归一化规则。若原始 mean-BCE gradient 范数小于 1e-8，有效半径会缩小（尤其 ML_A00 大 batch 的 self-target VAT）；精确零向量按历史规则为零。A1 随机方向达到名义半径。每个 active epoch、每个臂记录 raw g norm、g=0 比例、0<norm<1e-8 比例、实际 ||r||/(epsilon*s) 的均值、分布（至少 p05/p50/p95 或固定 bins）、绝对 ||r|| 的均值，按域聚合并包含短尾 batch。配对诊断同时提供原生 clamp 下结果，以及全部方向非零共同支持上的严格等半径对照（除以真实非零 norm，浮点高精度 norm 后转回原 dtype，逐行验证 norm）。严格等半径对照不进入训练。若有效半径存在实质差异，训练差值同时受方向和实际剂量影响，归因使用实际尺度表、等半径诊断、轻量 HPO 与 ML_7R 结果共同限定。以原生 A5 的固定训练规则和名义预算为本轮算法身份。

## 5. 实验矩阵与调参预算（正式预登记）

全部表中每个配置均训练 2022、2023、2024、2025、2026；50 epochs，完整 validation 曲线及冻结独立早峰选点。禁止依据单个 seed 或早期性能缩减矩阵。每个主 profile 固定消融 9 组，关键竞争 A1/A2/A4/A5 各增加两个单轴点，统一三点预算。使用如下预注册参数，不做动态追加。选择较大半径和一致性强度作为有限范围敏感性检查，尤其检验 self-target 梯度小和监督信号弱的竞争方法；半径点沿用 R9 已覆盖范围，权重点 2.0 已在 R9 研究。默认点也参与公平排名。结论适用于本预登记网格。

| profile | BASE: epsilon, lambda_max | EPS_UP | LAM_UP | 预登记 arm/config | 轨迹数 |
|---|---|---|---|---|---:|
| KR_R5 | (.10,1) | (.13,1) | (.10,2) | A0–A8 BASE；A1/A2/A4/A5 EPS_UP、LAM_UP | 85 |
| ML_A00 | (.05,1) | (.10,1) | (.05,2) | A0–A8 BASE；A1/A2/A4/A5 EPS_UP、LAM_UP | 85 |
| ML_7R | (.10,1) | — | — | A2/A3/A4/A5/A6 BASE | 25 |
| 合计 | | | | 39 configs | 195 |

A0 的 BASE eps_rel 保持配置字段但权重为 0；A8 的唯一变更为共享 Fast。配置 ID 为二元 `(profile, arm_variant)`，arm_variant=`A0_BASE` 等。ML_7R 的补充五组固定完成，包含 2×2 完整因子和 A5−A4，以检验大/小批训练协议下最重要历史方向与教师监督判断的稳健性；ML 两 profile 的训练协议分别裁定。调参比较严格限定各 profile 内：对 A1/A2/A4/A5 各三点按五 seed Validation Macro AUC 均值选择唯一 arm-specific operating point，严格并列先比较 mean selected LL（小者优先），再按 BASE、EPS_UP、LAM_UP 顺序。四种方法享有同样的搜索空间和预算。四方法的胜出点、相同参数点比较、所有搜索点的五 seed 结果均展示；调参胜者之间的效果同时包含超参选择，核心组件因果归因以 BASE 的严格配对为主。所有预登记配置（每个主 profile 含 8 个未胜调参点）均保留冻结 Test 评价，不根据 Test 重选。当前 195 条包括 15 条 A5 历史重放，预计 180 条新科学轨迹，三 readouts 585 个 Validation 选点；历史复用精确通过时，540 个新 Test 读出，45 个历史 Test 读出。只用单模型 Online、Fast、Teacher，省略额外 Slow 和 logit ensemble；既有 R10 的多模型增益仅供独立背景讨论。

## 6. 最小充分方向诊断

对 23 个 BASE 配置（两个主 profile 各九组、ML_7R 五组）各 seed 在 E3、E4–E50 完成诊断，覆盖各 Fast 最高点附近和前后期；若选点在 E1/E2，也需要其自身诊断，因此实现直接在 E1–E50 每 epoch 结束、EMA 更新完成后执行一次。每次训练与诊断同一状态、同一 S/T、共同随机 probe；使用固定 Validation panel（每数据集从各域按 SHA256("va_hat_20261220|diagnostic_panel|dataset|row_id") 排序选首 128 条，无放回，不依标签选取；若一个域小于 128 用全域），两个 ML profile 共用面板，全部 arm/seed/epoch 固定。面板仅用于诊断，完整自然 Validation 保持原样。面板小使诊断计算量远低于训练；禁止取 Test。保存 panel row-id 列表及 hash、抽取规则，与实际支持。诊断单独 seed 键包含 dataset、训练 seed、epoch、diagnostic_probe（同 profile/arm 使用相同随机源；ML 两 profile 可共用），在 torch.no_grad 下取 p/q/表示，在 eval 且 `enable_grad` probe 求梯度。不可复用 train-mode z_sup。无 optimizer/EMA update；模式与 RNG 状态恢复，证明同状态诊断 on/off 真训练一步完全一致。

同一个 z_probe 图计算 g_local / g_hist / g_HA；同时计算每任务 t 的三分量（grad_outputs 只保留 t 列，另一列为零，统一 2B 分母），因此两任务分量和分别等于 joint 分量。记录原始梯度及分解残差汇总：max_abs residual、relative L2 residual、nonzero counts。diag panel 的均值梯度乘 panel_size 和 2 得到消除 batching 的每行两任务求和梯度表示；报告该尺度的范数，原生半径诊断则使用除以 2*profile.batch_size 的等价 train-batch 规模以匹配历史 clamp，说明实际尾批尺度由训练日志给出。每任务梯度之间记录 cos(t0,t1)、norm0/norm1（分母为零时登记 undefined），对 local/hist/HA 各做一次，按三域聚合。全量可复现方向矩阵同时记录每格：

- 每个域任务对的 clean |p−q|、平方差、Bernoulli KL(q||p)；局部 probe |p_r−p|、KL(p||p_r)；真实标签 clean BCE。诊断 KL 使用稳定 logit BCE 减目标熵，目标熵按 xlogy 或等价稳定公式。
- joint 与 per-task 的 ||g_local||、||g_hist||、||g_HA|| 以及 R_hist=||g_hist||/(||g_local||+||g_hist||+1e-12)，cos(local,hist)、cos(HA,local)、cos(HA,hist)。joint cos 在每个域的两格中共享同一数值；per-task cos 各自计算，明确标记。零范数时 cosine 未定义，单列有效 n、零数与 undefined，禁止将 undefined 人工置为 0 参与均值。
- 五个方向 random / VAT / T-VAT / hist / HA 在同一 S 状态、q、E、u、epsilon 上产生 r。两个剂量口径均执行扰动 S eval，再对每格记录 clean 与 perturbed 的 |p_adv−p|、KL(p||p_adv)、|p_adv−q|、KL(q||p_adv)、q 差值相对 clean 的变化、真实标签 BCE_adv−BCE_clean、实际半径。严格等半径口径在全部五个方向非零的共同 panel 行上汇总，并记录共同支持和各方向排除数；原生口径含全部行。按完整 joint 方向计算两个任务的预测损失变化，另报告方向 cos 的 per-task 诊断。记录方向间实际扰动 cos（五方向两两）与范数比，便于判断局部敏感性和历史偏差互补。
- 汇总均值、标准差、分位值、有效样本数。流程保留逐 epoch 均值及支持量，分析按 seed 自身 Fast 选点 e* 对齐 e*、e*±1（边缘不存在记 NA）、早期 E4–9、中期 E10–25、后期 E26–50、E50，以及 e* 之前/之后的实际阶段；选点相对阶段分析基于完整曲线。诊断样本固定而模型状态随时间改变，性能证据单位仍为独立 seed。R_hist 是强度指标，不能作为性能贡献比例。

诊断原始数表按 profile/arm/seed/epoch/d/t（joint 另标记）、方向名、剂量口径、支持量键控，每个五方向 × 三域 × 两任务 × 两剂量口径齐全；每个分量的两任务梯度关系亦完整。Search 变体保留正常 train/Validation 曲线和实际半径统计，方向诊断集中于上述核心配置。

## 7. 评价、统计与必须输出的数据表

全部 epoch 三读出计算 R10 models.evaluate 的同一校验过的指标，不截取首若干批。每读出、每 seed 独立选取六格 Macro AUC 精确最高值第一次出现的 epoch，保留该 epoch 六格 LL 与所有辅助指标、模型 digest、评价 kernel。比较的主端点为 Fast；Online/Teacher 独立选点属辅助端点，同轨迹读出另比 Fast 选点的 Validation 三读出；E1–E50 common epoch 与相对训练选点的阶段曲线同时记录。A8 Teacher 与 Fast 同一模型、同一选点和同一预测，可共享一次推理结果，保留两个 readout 标签和同一状态身份。

指标沿用 R10 baseline.metrics，六格 AUC/logloss 等权宏平均为主，三域各两个任务平均、两任务各三个域平均分别汇总。Traffic-weighted 指六格指标按各域真实 n/(2N) 加权；pooled AUC 指每任务合并自然域样本先算 ROC AUC 再两任务等权平均，pooled LL 为所有观察 task-label 的均值。记录 task pooled AUC/LL、worst-cell AUC，六格 n/positive/negative/prevalence。全部 split 的完整指标一致，遵循原函数的数值实现。

每个固定匹配对照、每个预登记 HPO 点内部对照和最终 tuned winner 对照按五个相同 seed 计算。报告每种读出的逐 seed 端点、均值、样本 SD（ddof=1）；paired ΔAUC=C−R，paired ΔLL=C−R（负值改善），配对均值、配对样本 SD、95% t CI（mean ± 2.7764451051977987 * sd/sqrt(5)）、严格 AUC 正种子数 / LL 负种子数、反向数与并列数。对 Macro、六格、三域、两任务及 Traffic、Pooled 同样计算，AUC/LL 方向独立。同 seed 2×2 主效应和交互按各自原指标分别计算：

```
E_direction = ((A6-A2) + (A5-A3))/2
E_target    = ((A3-A2) + (A5-A6))/2
E_interaction = A5-A3-A6+A2
```

每指标按 seed 先计算公式再统计，包含 Macro AUC/LL、六格及汇总辅助指标（LL 的负向方向记录相应改善）。三个 profile 分别出具完整 2×2 表。完整方法排名无法代替交互项。主要固定对照清单（ML_7R 仅其已登记可计算的项）：A5−A0、A1−A0、A2−A0、A5−A1、A3−A2、A6−A2、A5−A3、A5−A6、A5−A4、A5−A7、A7−A3、A5−A8。Tuned 另计算 A5−A1、A5−A2、A5−A4 在独立选择参数后及各相同设置的差值。附 A0 Fast/Online 同轨迹、A5 Fast/Online/Teacher、其他臂读出差异；发表模型 M3oE、HyperGate、AutoIFS 已冻结正式端点与 R10 背景（A00、Gaussian、A21/A22、相关已有记录）在分析阶段带历史标签引用，以其匹配程度限制因果解释。

生成 research_report/26-12-20/tables 下的原始长表与派生统计表，列名延续 R10，增加 profile / arm_variant / mechanism / parameter_setting / source / split / seed / endpoint_rule / readout / epoch / model_hash / source_digest / freeze_hash 等身份列。最少包含：

| 文件 | 粒度及必需内容 |
|---|---|
| roster.csv | 195 注册键，显式 config、参考与新/重放标记、状态、attempt |
| validation_epochs.csv | 195×50×3=29,250 行，全部自然 Validation 指标、模型 hash、train 日志链接 |
| validation_selected.csv | 585 行独立选点，与逐 epoch 行精确关联 |
| test_selected.csv | 585 读出行（含精确复用），选点/hash、metrics、cache/历史 freeze、真实 inference 状态 |
| selected_summary.csv | profile/arm/readout/split/metric 的五 seed mean/SD；含全部六格与汇总 |
| hpo_ranking.csv | 每个主 profile/四方法/三点五 seed 的 Validation 优胜规则、冻结排名；补充 Test 结果仅在最终 joined 表中展示 |
| paired_seed.csv、paired_summary.csv | 固定与 tuned 对照、全部指标、独立 seed 差值与配对统计 |
| factorial_seed.csv、factorial_summary.csv | 三 profile 的 2×2 五 seed 主效应与交互，六格和 Macro 等全部指标 |
| epoch_stage.csv | common epoch 和 Fast selected 相对阶段，保留各 seed 原始时间位置 |
| domain_attributes.csv | 两数据集各 split 的三域支持、六格标签率、流量权重、匹配 A0/发表模型六格指标 |
| direction_components.csv | §6 分解、强度、夹角、残差、逐格和 joint 支持 |
| direction_quality.csv | §6 五方向 × 两剂量口径 × 六格预测差、KL、真实 BCE 变化和半径 |
| task_direction.csv | 同样本任务间每种梯度分量的 cosine、范数比、有效 n |
| direction_pairwise.csv | 五方向任意两者 cos/norm 关系与有效 n |
| train_dose.csv | 各 active epoch、全域和各域的尺度、归一化 clamp/zero、半径分布与实际剂量 |
| trajectory_costs.csv | 每轨迹 train/eval/diagnostic/wall/Test 秒数、曝光行数、optimizer/forward/backward/EMA 次数、GPU UUID、峰值 GPU allocated/reserved、进程和 host RAM、attempt/OOM |
| availability.json | 注册/成功/失败数、每读出有效性、重放身份、实际 Test claims、saved_weights=0 |

逐 epoch 日志额外包含 train_supervised_loss、train_consistency_loss、train_total_loss、lambda、probe target、consistency target、非域 embedding norm、train dose、step、order hash、实际 forward 次数。统计各方法额外 probe/teacher/clean student 等 forward 和额外 autograd.grad 次数；保持 training backward/step/EMA 次数相同，compute 代价作为独立评价端点。必要的无定义诊断值以空值及计数保留。原子写入 JSON/CSV，精度保留原始 FP64 标量表示。单表原始 CSV 较大时允许无损 CSV.gz，正文和 manifest 明确 filename、schema、行数、SHA256，确保 GitHub 单文件大小限制内可交付。

## 8. 执行顺序、资源预算及冻结 Test

本轮由当前会话前台专责代理执行 DESIGN→IMPLEMENT→独立 REVIEW→RUN→ANALYZE→研究复核及报告，完成第一阶段后结束。训练前预登记完整 roster 和代码/设计哈希，代码通过 reviewer 检查才派发。当前两张 RTX3090，每张历史容量 24576 MiB，350 W；开跑时重新查询真实资源。R10 的 35 条训练含 10 KR、20 ML_7R、5 ML_A00，共 11,785 秒 wall，轨迹 wall 平均约 KR 2.41h、ML_7R 0.76h、ML_A00 0.16h（该值含同期并发和额外 readout 评价）。按其并发耗时直接求和，195 条约 238 worker-hours，R10 历史实际平均 concurrency 约 12.2。现有两 GPU 启动时空闲，取消前次 8GiB cap 和固定 worker cap，按本轮实际吞吐伸缩。以 20h 的训练预算并预留约 3h 给实现检查、冻结 Test、分析交付为规划目标。实际额外 clean/probe 计算和并发资源竞争可能改变耗时，需用 E4 以后实际 epochs/min、各 profile 完成量和剩余步数及时更新估计。尽早排 KR 长轨迹，两卡独立补位，同时穿插 ML_A00/ML_7R 及不同 seed/臂，避免单一配置等待。A5 replay 优先启动用于历史一致性；其余已审查配置可并发。冻结新完整 Test 仅在所有 195 完成后执行。距截止时间不足时按实际完成状态报告，并保持 Test 屏障，不进行单 seed 裁定。任务截止 UTC 2026-12-21 11:53。

调度：每 GPU 独立判断当前 measured memory.used/memory.total <85% AND 当前 measured power.draw/power.limit <85%，且当前 host RAM <90%；三条件满足则该 GPU 可启动一个待运行进程。每个进程启动、CUDA 初始化与分配后重新采样，再决定下一进程，避免状态未就绪时重复派发。取消 8GiB 会话上限、固定活跃 worker 数和要求双卡同时满足的限制；禁止附加 projected GPU memory 或 projected power <85% 判定。发生实际 CUDA OOM 后，在原实时 85%/90% admission 条件上加物理可用容量检查（使用测量的 CUDA-usable 总量和现有/新同类进程完整驻留占用，覆盖 allocator 与 context；物理能放下即可）。失败时释放失败进程、保留日志并在相同 batch size 和完整 seed 轨迹上安全重试。当前 GPU 监控、实际完整驻留、启动/重试、内存保留及 host RAM 采样均写入 ledger。无模型权重落盘、无 detached agent/driver，训练进程始终由本轮前台 runner supervision 管理。

检查 /home/xzf/Code/phase0-3、/home/xzf/Code/phase0-3_tvg_rm_20261116 和 /home_new/xzf/va_hat_20261220 根及当前实验 artifacts、experiments、research_report 目录下 USER_STOPPED、PAUSE_TRAINING、STOP_AFTER_CURRENT_REPORT；旧周期 cycle_04/attempt1 的 PAUSE_TRAINING 记录有独占历史作用域，保持历史状态。stop 检查在派发、每 epoch、冻结、Test claim 和数据打开前执行，用户明确停止时按当前指令安全完成原子步骤。本轮授权来自 g_start.md 第九节的预登记正式配置一次冻结后 Test 评价，历史其他研究的停止或 Test 封条保持其各自作用域。

RAM custody：随 Validation 更新仅保存各读出最早最高点的 detached、contiguous CPU FP32 state_dict，严格大于旧 AUC 才替换。训练结束将选点、状态 hash 与状态 tensor 通过即时匿名管道存至本轮 runner 托管进程 RAM；无 weights/checkpoint/序列化模型文件。沿用 R10 RAM 管道的标量数量/消息长度界限、state digest 检查及 role/epoch 验证。全局 freeze 前每个新轨迹都要验证被选状态实际读回且 digest 与 Validation 选点一致；精确历史复用 A5 重放也完成验证，形成独立历史候选复用收据；全部 RAM 状态保留到冻结后验证历史 Test 行，成功复用的状态随即释放。全量 195×3 状态估计约 2.48 GiB（KR 85×3×1,614,254×4 bytes + ML 110×3×773,470×4 bytes ≈ 2.67GB），实际 RAM 记账包含其他对象和并发 worker。CPU 状态脱离 CUDA 后传输，保留所有正式 Test 待评端点至评价完成，避免重复训练。

全局 Test release 流程：

1. 全 195 键、50 epoch、三读出、全部 seed、source/config/order/data/init hashes、全量选点 receipt、历史 replay parity、必要诊断及 RAM readback 完成。Validation-only 统计计算三点 HPO 胜者，冻结全 roster、每个正式 cfg/readout/seed/selected_epoch/model_hash、各 winner、历史候选复用收据及来源哈希；写不可覆盖 `VALIDATION_SELECTION_FROZEN.json`（canonical hash，包括本轮会话/设计/源/环境/数据身份）。此前 raw CSV/Test cache、Test evaluator 的任何访问为零，历史已有 Test 数表的复用行在冻结后 join，HPO 选点阶段仅用 Validation 数据。
2. 确认当前 stop 状态和用户授权，验证 freeze hash/全部 receipt/RAM readback，创建本轮独占 `TEST_ACCESS.json`，全局仅一次 claim。使用 R10 `test_evaluation.load_verified_cache` 的经授权的数据校验原语，编写本轮独立 authorization wrapper；历史 `TEST_ACCESS.json` 或旧 runner 的 claim 不得复用替代，历史 gate 不作修改。以本轮已认证的原始协议的 raw paths、SHA、encoder/scaler、array hash、row-id hash、fingerprint 与 rows 验证新 Test cache，复用 `experiments/history_information_20261124/sources.py` 的 `_population`、`_encode(dataset,path,bounds,('test',))`、`_verified`（按 R10 先确认共用 source 文件只读身份，防止 recovery 改动）。原始 CSV 路径 `/home_new/xzf/datasets/ml-1m/ml-1m.csv`、`/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`，若历史 manifest 地址别名变化，用源代码/协议中已确认内容 SHA 做显式路径映射，保持原始 bytes、split、vocab、scaler 和 array fingerprints。每数据集一次 logical Test cache acquisition（含源码既有 SHA、Train-only vocab 和编码所需读取步骤），仅于 RAM 持有 250,767 KR 或 100,021 ML 行，数据只读，不输出原始样本。
3. 按冻结的 per-seed selected 模型及相同 eval kernel、batch 40960，执行单模型一次 Test 推理。每个读取端点写 one-shot claim 和模型/缓存 hash。相同状态的 A8 Fast/Teacher 共享推理，重复的历史精确 A5 端点直接引用已冻结结果，既不再次 Test inference，也不将历史访问次数登记为本轮访问。新 Test 结果保留完整指标，按真实新 cache/endpoint claim、历史复用、同状态 A8 alias 计数。判断实际 inference pass 数应由端点身份去重，预期若全部 A5 replay 精确，通过的 540 个新读出中 10 个 A8 Teacher 为 Fast alias，实际 530 个新 readout inference pass。失败时记录已 claim/cache/endpoint 状态，当前授权不允许通过重开已评价端点进行算法选择或重复计算。保留未完成状态并按明确的一次性 claim 管理剩余未评价项。评价完成后立即释放状态与 Test cache。
4. 全局冻结后只允许评价、汇总与研究分析，所有配置、选点、推理方式与 seed 选择固定。保存日志、指标、可追溯身份、结果表和报告，所有本轮权重/训练状态文件数为 0。

## 9. 代码位置、依赖与三个并行实现责任

只写本轮 `/home_new/xzf/va_hat_20261220/experiments/va_hat_20261220/` 与 `research_report/26-12-20/`。历史模块保持原 SHA。使用独立环境 clone，显式 `CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_20261220 conda run --no-capture-output -n phase0-3-env python`（或该 clone bin/python 的绝对路径）；要求 Python 3.13.5、torch 2.9.0+cu126 和 lock snapshot、记录 interpreter/torch/CUDA/cuDNN/driver 版本。历史实现可读导入 `PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3:/home_new/xzf/va_hat_20261220`。显式 cd 工作区/对应 examples 启动入口，校验 import origin，不能调用旧 dispatcher/CLI/autonomous driver。历史 provenance 的根路径、旧 Python 路径检查与旧 task approval 的 scope 保留在原历史代码，新入口验证本轮环境与授权。R10 计划和已冻结数据身份写入本轮 manifest；导入 `r5.models`、`r7.models`、`r10.models`/provenance 的必要纯函数。历史 R10 的完整 `preflight_inputs()` 已验证数据和冻结参照，且 post-aggregation build_tables.py 的变化与训练核无关。复制/适配本轮特有 roster、resource gate、selection、Test authorization wrapper，避免修改历史 source/config。

**接口合同**（三位 coder 以此并行工作，主 orchestrator 合并审查）：

### 9.1 算法及训练 coder
拥有 provenance.py、models.py、worker.py、examples/train.py、check_algorithm.py。负责唯一 roster/config、数据入口、历史精确核、模型、EMA、train loop、RNG、dose、逐 epoch 完整指标及收据、算法基本检查。

- provenance.py：`PROFILES=("KR_R5","ML_A00","ML_7R")`，`SEEDS=(2022,2023,2024,2025,2026)`，`READOUTS=("online","ema_fast","ema_teacher")`，`EPOCHS=range(1,51)`，`ROOT`/ `REPORT`/ `PYTHON`/ `GLOBAL_FREEZE`、`roster()->tuple[key,...]`，key 三元 (profile,arm_variant,seed)，`config(key)->dict` 至少包括 profile、dataset（kuairand/movielens）、arm_variant、mechanism（A0..A8）、parameter_setting、seed、batch_size、eval_batch_size、epochs、lr/weight_decay/betas/eps/adam_backend、dropout、rho_fast/rho_teacher、eps_rel/lambda_max/xi、non_domain_width、steps_per_epoch/tail_rows/train_rows、expected_updates、parameter_count、diagnostics（bool）、historical_arm（A5 BASE 才为 R10 对应名称）。A0 BASE lambda_max=0。提供 `load_inputs(dataset)`、`expected_init(key)`、`expected_order(key)`、`order_generator(key)`、`epoch_order(key,epoch,bundle,generator)`、`verify_sources()->dict`、`preflight_inputs()`、`stop_marker()->str|None`、`run_root(key)->Path`（REPORT/runs/profile/arm_variant/s{seed}）、`key_id(key)`、`digest/sha_file/read_json/write_json/require`。供应 `historical_parity(key,selected)->dict|None`（A5 BASE 核对 R10 Validation 已冻结值，每 readout，任何来源匹配差异列明；此函数读取 Validation 表，不读 Test 数表）。
- models.py：`build_model(bundle,config)` 返回 CPU model（A00 的构建传给 R10 的 arm 参数映射 ML_A00_HAVAT_005；其他 profiles 映射各自 historical model build profile），`initialize(bundle,config,device)`，`Shadows(model,config)` 具备 fast/teacher、update()、readouts(model)->dict。提供 `embed(model,dataset,x)`、`forward_from_embedding(model,dataset,embedding,masks)`、`membership(domain)`、`forward_clean_logits(model,dataset,x,masks)`、`eval_kernel(dataset,epoch)`、`evaluate(evaluators,dataset,epoch,x_values,y_values,batch_size,device,readouts=READOUTS)`、`consistency_weight(config,epoch)`、`loss_terms(model,teacher,config,x,y,masks,epoch,step)`。Terms 至少包含 supervised、consistency（None for warmup/A0）、total、embedding_norm、dose（每行 detached raw grad norm、实际 r norm、relative radius、clamp 与零标记供累加；A1 的 raw grad 为 None）、difference。统一保留 R5 和 R7 的原生计算细节。
- worker.py：命令行 `--profile --arm --seed --output --ram-fd --session --gpu-uuid`，arm 指 arm_variant。worker 启动时确认路径/key、session、GPU、source/input/init。每 epoch 调用 diagnostics coder 提供的 `diagnostics.measure(model,teacher,config,bundle,epoch,device)`（config.diagnostics 时），并使用 selection coder 提供的 BestStates.update；原子写 `epoch_{epoch:03d}.json`，schema={epoch,train,evaluations,diagnostics,resources,validation_seconds,diagnostic_seconds,wall_seconds,evaluation_kernel,test_access_count:0}；evaluations[name] 是原 R10 metrics 字典另附 model_hash。完整日志包含 raw dose 聚合。结束写 `validation_frozen.json`，schema 至少 key(list),session,trajectory_id,profile,dataset,arm_variant,seed,split='validation',source_hash,data_hash,config_hash,init_hash,row_order_digest,optimizer_steps,complete=True,epochs=50,selected（BestStates.entries 的 endpoint 字典）,incumbent_parity（历史核对结果）,gpu_uuid,pid,wall_seconds,manifest_sha256,epoch_sha256（逐 epoch hash）,test_access_count=0,saved_weights=0。随后 CUDA 清理并由 selection.deposit(fd,entries) 向 runner 传 RAM state；失败原子写 FAILED.json 与原因。完整 manifest含原 config、版本和身份。R10 风格的选点收据不写任何 tensor 或 weights。
- check_algorithm.py：合成真实几何输入的最小数值验证与数据/RNG/源检查（仅 Train/Validation，禁止读取 Test）。所有正式 seed 检查初始化/order，必要单位验证使用五 seed 的固定子样本或小合成张量；禁止制造算法效果数据。生成算法实现报告给 reviewer。

### 9.2 机制诊断与聚合 coder
拥有 diagnostics.py、build_tables.py、check_tables.py。按 §6 实现 `measure(model,teacher,config,bundle,epoch,device)->dict`，返回纯 JSON 标量行列表字典（四个数组名 components、quality、task_direction、pairwise，及 panel 及分解汇总），内层行含 d/t、direction/dose_kind/component、metrics、n 等适用字段；worker 将其直接置于 epoch JSON 的 diagnostics 字段，无额外状态。使用 9.1 models 的 embed/forward_from_embedding/membership；eval mode、私有 RNG。用缓存 panel 索引与 hash 减少重复抽样耗时。按 §7 schema 聚合 runner receipts、epoch JSON、全局 freeze、历史 reuse receipt 和新 Test metrics，检查选点及 HPO freeze、raw table coverage、统计、配对与 2×2；`python -m experiments.va_hat_20261220.build_tables` 在全部冻结后可生成所有表。Validation-only 中间表生成不访问 Test 表和 Test cache。聚合 check 用可预测人工数值单元检查公式、完整性及 tie rule，不制造实验指标。

### 9.3 调度、RAM 选点与 Test coder
拥有 selection.py、dispatch.py、test_evaluation.py、check_ops.py。复用 R10 selection 的 `Selection(endpoint,states)`（单模型 tuple 长度 1），`BestStates()` .entries 和 `update(epoch,values,evaluators)->dict[readout,model_hash]`，`deposit(fd,selections)`、`receive(fd,expected_scalars)->dict[readout,Selection]`、`verify_deposit(key,receipt,entries)`，按 9.1 的三读出及 key schema。endpoint 与 R10 对齐：readout、selected_epoch、selected_model_hash、component_hashes=[hash]、component_roles=[readout]、metrics。按 §8 管理 live states、start/stop/资源、自适应调度、全局 freeze、独立 Test claim、同状态 alias/历史精确引用、一次推理、日志和清理。输出每轨迹 `test_selected.json`（key,freeze_hash/cache_hash/历史身份,selected: readout -> {readout,selected_epoch,selected_model_hash,component_hashes,evaluation_kernel,metrics,source,inference_passes},test_access_count,saved_weights,test_seconds）和 `_SUCCESS.json`。A5 历史复用标记 source='historical_r10'，new='new_test'，A8 alias='same_state_alias'。统一冻结 standings 包含 profile/arm_variant/seed/readout，HPO ranking 按 §5；保存 wins/排名及所有选点。提供 runner 入口 `python -m experiments.va_hat_20261220.dispatch`，以当前会话前台运行并监督所有机械 worker；freezing 和 Test 可在同一 supervised 进程中自动执行或经 runner 同会话控制指令执行。check_ops 做合成 RAM pipe/freeze/停止/拒绝 Test 访问验证，任何合成 Test 仅 mock 函数而不打开真实数据。

## 10. Reviewer 验收标准

独立 reviewer 阅读本 DESIGN、三位 coder 的报告及实现源码。按影响当前结果的 critical/relevant/irrelevant 分类，阻塞问题修复后才允许 RUN。

- 注册键恰为 195，全部五 seed，三 profile 的固定与搜索设置、model layout、原始数据和 50 epoch/updates 完全符合表格。ML_A00 所有臂使用 native no-dropout，KR 精确 R5 核、ML 精确 R7 核；R5 与 ML 小批/大批原 init/order pins 全匹配。KR clean warmup WD E1/E3 原生历史 parity，ML 与全部 profile 组初期同 seed clean hash 验证。A5 replay 最终逐 readout 与 R10 frozen Validation epoch/hash/所有指标核验；若异常走前述修复与新轨迹判定。
- 对相同模型、同 batch、同 delta0、同 eval logits，在 FP32 检查 g_HA 与 g_local+g_hist 的 raw gradients，及每任务 g_t0+g_t1=joint（测试以全局 L2 相对残差建议 <=1e-4，绝对 atol=1e-7 及 rtol=1e-4 作为浮点误差参考，同时报告比例、最大值及零梯度；近零时同时查看绝对残差）。A3/A6/A7 与公式逐项核对；A4 teacher shared Student base 的 clean/probe 核正确，真正 q target 来自 Teacher 自身 embedding；Teacher params 无梯度，direction grad 非零在有信息样本上验证。检查 BCE 归约为 2B，监督标签和 targets 处于正确路径。
- 确认 clean supervision / probe / Adv mode、RNG key、restore mode、A1 random unit, protected slices、detach(s,direction,target)、probe autograd only_inputs、优化器与 EMA update order、A8 single teacher/fast alias，以及实际梯度范数截断比例和尺度日志和零梯度保护。以小 batch 和真实 A00 形状代表样本验证实际半径 <= 名义半径、归一化公式与 protected slices 逐位等同（数值容差仅用于计算出的 L2 norm），精确等半径 diagnostic 的非零共同支持正确。禁止把 clamped mean gradient 的方向长度改为无条件单位长度并当作 R5 精确重放。
- 诊断不改变 S/T 权重、buffer、optimizer 或 ambient CPU/CUDA/Python/NumPy RNG；用同状态的一次真训练步比较开启/关闭诊断的 loss、model/EMA hash/RNG 与 optimizer 状态。基于小合成输入检验所有方向与六格、两任务的正确归属及 panel 复现性。
- Phase 1 只访问白名单缓存，历史代码保持源 SHA，评价全部自然人口。独立验证 Test 门、当前 stop、完整 roster+frozen HPO 排名与 selected RAM digest，Test 访问申请独占，历史已匹配 Test 行复用；模型权重不落盘。以 mock 检验未冻结/状态缺失/stop/重复 claim 会拒绝真实 Test 路径；校验实际资源代码没有 8GiB 或 worker cap、GPU 独立 admission、OOM 后物理容量判定。
- 测试选择 strict greater，earliest tie、同选点 LL、五 seed paired sign/count/CI、效应公式和正确分组、无定义数值处理、所有表可关联原收据；Fast 单模型主读出，三读出区分和 A8 alias 计数。

运行阶段验收另包含 complete trajectory=195、epochs=9750、Validation readout rows=29250、selected=585、Test logical rows=585（含可核实历史复用与 A8 alias），真实 inference count 依实际复用/alias receipt 判定。模型 state file count=0；全部已登记诊断与实际半径字段齐备。run 进度异常或 HPO 结果不佳仍完成全部固定矩阵，常规技术问题修复原受影响键，不因结果方向自选种子。

## 11. 假设证伪、证据强度和最终决策

主要以已冻结选点对应 Test AUC 判断，LL 单独评价，结合 Validation 与峰前、峰后及 common epoch 曲线；AUC +.002 为新机制研究价值参考，直接组件对照 +.001 为组件保留参考，单格稳定下降超过 .001 需结合种子与支持量讨论。这些标准用于决策，历史 R7–R10 +.0100 外部门槛与本轮组件裁定用途不同。

- H1 若 A5−A3、A6−A2 的五 seed 配对结果均未显示支持历史方向的实际收益，历史分量在同状态中显著改向本身只能说明方向发生变化。若标准 VAT 与历史方向表现等效或优于它，方向作为核心创新的独立收益假设缺乏支持；若一数据集有稳定收益，按其数据/训练协议限定适用范围。A7−A3、A5−A7 与等半径诊断进一步区分纯历史有效性和 local/hist 组合的价值。
- H2 若方向主效应或目标主效应为非正，评估其独立贡献是否必要；交互近零支持可加性，负交互关注替代/互相削弱，正交互需五 seed 稳定且与效应量共同支持互补。历史预测自身可靠性由真实标签 BCE、优势/受损六格及阶段数据衡量。
- H3 若匹配 A4 的固定和公平调参表现达到或超过 A5，或其置信区间与方向诊断均不能支持实质额外收益，跨时间方向的性能优势缺乏支持。教师局部方向在严格等半径下的诊断用于判断剂量混淆。H4 若 A8 与 A5 结果相近或更优，且逐格/LL 和阶段性证据未显示稳定优势，则二时间尺度有简化依据。H5 若 A1 与 A5、A2 与 A0 的结果支持随机增强或普通 VAT 已解释主要增量，核心贡献须据此修订。
- 证据 STRONG 指同协议直接对照、五 seed 配对方向稳定（优先 4/5 或 5/5）且 CI/效应量/Validation-Test 对应关系支持清晰的机制判断；MEDIUM 指有可重复实质信号但不确定性、协议异质性或相反格/阶段限制外推；WEAK 指五 seed 差值不稳定、估计小、区间宽、仅诊断相关或非精确历史参照。明确披露对实际扰动尺度的解释限制；强证据需要方向比较不被系统实际剂量差单独解释。未观察到优势与证实等效分别表述，等效需配对 CI 落在实质区间内，例如 ±.001 AUC。
- 分析六格、域规模、标签先验、难度、模型和训练阶段之间关系，核对是否存在小域 gain/大域 decline；保留相反现象，域样本规模和基线难度分开记录。分析训练教师可靠性、任务梯度冲突及其与排序/LL 结果的一致程度，形成后续 MDMT 扰动协调、域任务教师可靠性、自适应强度或 local/history 协调的优先级。

最终 REPORT.md 按核心研究问题组织五 seed 证据。INNOVATION_ASSESSMENT.md 将每项已支持创新的数学公式、相关工作差异、匹配证据及尚无实验支持的主张列出，将每组件裁定为核心创新、稳定辅助、必要工程、可简化或建议移除，回答顶会方法论文的当前证据充分性。NEXT_RESEARCH_DECISION.md 根据全部结果选择 A（方法定型）/B（需一个 MDMT 特有机制）/C（通用机制主导、重构核心）/D（简化优先）并明确依据。独立科研复核后按 AGENTS.md 更新相应实验编号 01/02/03 及路由，人工记录按规范追加且 AI 不读取 04 的既有内容。原任务要求将代码、完整表和报告提交 main 的独立目录，交付由 orchestrator 负责。完成第一阶段报告及交付后停止，不派发第二阶段搜索。
