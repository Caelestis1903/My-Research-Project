# Direction A · Phase 1 执行设计规格书

2026-12-08。适用范围为 KuaiRand-Pure 冻结 Validation 的 D1–D5 及其分阶段确认。以原始 [预注册规格](/home/xzf/Code/phase0-3/research_plans/26-12-08_direction_a_phase1/DESIGN_SPECIFICATION.md) 和 [启动规范](/home/xzf/Code/phase0-3/g_start.md) 为上游。本补充固定实现、诊断、配对及调度口径。原规格的可选 D6、组合臂、AdamW、兜底诊断及 Phase 2 属于后续决策。Test 始终封存，全部产物的 `test_access_count = 0`。

## 1. 研究问题

以同 seed、同模型主干的冻结历史 Validation 为参照，分别检验五项干预能否解释 M3oE WD 与 HyperGate A2 的 d1/d2 分裂。关键结果是 d2 的配对变化、d1 的容量代价及 E50 的稳定性。域规模、正例率、参照性能与训练阶段分别报告。d2 的观察范围是一个具有特定标签分布的小域。

## 2. 假设

- H1 · 删除 M3oE 嵌入的 coupled Adam WD 后，d2 提升且 d1 与 E50 达到预注册门槛。
- H2 · STAR 低秩残差调制、共享式初值和 STAR dropout 的组合改善 d2，并保住 d1。
- H3 · 跨域任务塔、域 FiLM 与部分共享域专家的组合改善 d2，并保住 d1。
- H4 · HyperGate 删除两项辅助监督后，d2 下降。预测侧仍可训练两个增强模块，经辅助损失学习的锚向量在 D4 中保持初值。
- H5 · HyperGate 联合旁路嵌入门与偏置门后，d2 下降。融合门、辅助监督和原专家输入维度继续生效。

## 3. 改动及比较

| 实验臂 | 配对主参照 | 改动 |
| --- | --- | --- |
| `D1_M3_NO_EMB_WD` | EXP086 `S2_M3_WD` | `model.embedding` 的可训练参数 WD 设为 0，其他可训练参数仍为 1e-5 |
| `D2_M3_LOWRANK_STAR` | EXP086 `S2_M3_WD` | 所有域的 STAR 改为秩 16 残差调制，在 `star_mlp` 的 ReLU 后加 0.3 dropout |
| `D3_M3_SHARED_HEAD` | EXP086 `S2_M3_WD` | 两个共享任务塔、域 FiLM、`bal_d=.5` |
| `D4_HG_NO_AUX` | EXP085 `A2_HG_SHADOW_EMA` | `lambda_d=lambda_t=0` |
| `D5_HG_FUSION_ONLY` | EXP085 `A2_HG_SHADOW_EMA` | 嵌入门及偏置门旁路，保留动态融合门与辅助监督 |

另外复用 EXP085 `A1_M3_HG_PROTO` Fast 作为无 WD 的时期对照。H2、H3 与 H5 的比较单位是表中的组合干预。解释效应时保留各组成项的归因不确定性。

## 4. 冻结条件

- 数据根 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124`。沿用 EXP085 `provenance.load_inputs` 和 `SOURCE_LOCK.json` 的文件白名单、形状、行 ID、阵列摘要和指纹。数据哈希 `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`。Train 共 2,006,132 行，分域 172,782 / 1,743,898 / 89,452。Validation 共 250,767 行，分域 2,692 / 246,232 / 1,843。两任务的六格正例数按 d0、d1、d2 顺序为 (245,101)、(51,644,27,460)、(1,063,829)。
- `batch_size=1024`，每轮包含尾批 116 行，1,960 更新 × 50 轮 = 98,000，累计曝光 100,306,600。沿用 EXP085 `setup`、RecStudio 锁定初始化及 `epoch_order(seed, N, epoch, None)`，epoch 从 1 开始，PCG64 使用 `SeedSequence([seed,1,1,1,epoch])`。每轮记录行 ID 顺序哈希并核对同 seed 历史主参照。
- 用耦合 `torch.optim.Adam`，`lr=.001, betas=(.9,.999), eps=1e-8`，常规协议的 Adam backend 参数为空字典。FP32，AMP 与 TF32 关闭。每批一次 backward、一次 Adam，再按 EXP085 `Shadow` 更新一次 Fast EMA，初始 shadow 为在线模型的副本，`rho=.999`。每轮训练结束后验证 Online 和 Fast。
- M3oE 用冻结的概率 BCE，对全批两任务一起取均值。D2、D3 的 WD 仍为 1e-5。HyperGate 用 EXP085 的两任务 logits BCE 各取均值后相加，独立叠加两辅助项，WD 为 0。D5 的 `lambda_d=lambda_t=.1`。EXP086 `worker.objective(regularizer="none")` 是 M3 专用路径。
- 验证批大小按历史来源固定为 M3oE 40,960、HyperGate 512。本次采用原验证口径，超参白名单只接受这两个模型对应的数值。任务顺序、激活、dropout、数值指标与完整自然数据顺序沿用各自主参照。

## 5. 算法定义

- **D1** 按参数对象身份划分 `model.embedding.parameters()` 与其补集。每个可训练参数恰好出现一次。保持主参照建模、状态键及初始化。禁用 WD 覆盖全部嵌入表，包括域标识表，结论的作用范围是整个嵌入模块。
- **D2** 先完整构建冻结 M3oE，以保留未改参数的初始化。删除原三块 `slot_weight`，保留 `shared_weight`、`slot_bias[d]`、`shared_bias` 与 `skip_conn`。令 `U[d]` 形状 544×16，以 Kaiming uniform（PyTorch 默认 `a=0, mode=fan_in, nonlinearity=leaky_relu`）初始化，`V[d]` 形状 16×512 且全零。使用同 seed 的独立局部 CPU RNG 流，保留冻结构造结束后的全局 RNG。对每域计算 `W[d]=shared_weight * (1 + U[d] @ V[d])`，其中 `*` 为逐元素乘。域选择和两项 bias 保持源码的计算顺序。在 `star_mlp` 的唯一 ReLU 后应用 dropout，再按原顺序加 skip。每域调制参数为 16,896。秩 16 约束作用于 `U[d]@V[d]`。
- **D3** 先构建冻结 M3oE。任务塔 t 继承冻结构造的 `tower[t*3]` 初始层组，其他原塔移出模型。每塔为 Linear 64→64、LayerNorm、ReLU、Dropout(.3)、Linear 64→1，保持原 sigmoid 和域掩码。对匹配任务域的融合表示 `fused_fea[t*3+d]` 先用 `(1+gamma[d])*h+beta[d]` 调制，`gamma[d]` 与 `beta[d]` 各 64 维，全零初始化并跨两个任务共享。保留六个原 gate 和索引顺序。域专家的组合系数为自域 .5、其他两个域各 .25，`exp_d, exp_t, bal_t` 仍为 1。保留冻结构造完成后的全局 RNG。
- **D4** 首先构建冻结 A2，设置两项辅助损失权重为零。保留预测前向的 domain/task controls、`detach` 边界、所有门、嵌入、锚及 trunk。训练依然走 EXP085 的官方适配目标。两项加权辅助损失为零，锚无辅助梯度，增强模块仍可由预测学习。
- **D5** Phase 1 的显式配置仅允许此臂使用 `(enable_embedding_gate,enable_biasing_gate,enable_fusion_gate)=(false,false,true)`，D4 用全开。A2 原构造保留 33 个非域字段的 528 维主嵌入、独立 16 维域嵌入、padding ID 0、原始 gate/expert 参数及初始化。以未乘门权重的 `concat(emb, domain_embedding[d+1])` 直接作为 544 维专家输入。原四个偏置型 MLP 专家以逐层零附加偏置运行，保留原 Linear bias、激活及 dropout。两种控制仍基于 `emb.detach()` 和各自 detached anchor。域 CE 与两个 task BCE 辅助项完整保留，两个任务继续使用原融合 gate softmax 和共享塔。停用门模块保留原状态但前向跳过，参数无梯度。历史适配器的 `_recstudio_config` 硬编码全开，上游直接用双关构造会导致增强模块输入 544/528 不匹配，且上游 `score` 无法为 fusion-only 路径建立 `domain_control`。开关应落实在 Phase 1 的局部前向路径。

## 6. 文件与来源

- 新实现、命令入口和 CPU 检查位于 `experiments/direction_a_phase1_20261208/`，新报告及 runs 位于 `research_report/direction_a_phase1_20261208/`。将局部模型、worker、dispatch、配对汇总和审查入口控制在新目录。历史目录保持原样。
- 复用 `experiments/kuairand_diagnosis_20261205/{train,provenance,sources}.py`、`SOURCE_LOCK.json`、`_hypergate.py`、锁定 fixed1 `vendor_ga31/reference.py` 及 RecStudio。EXP086 `experiments/kuairand_step2_20261207/worker.py` 是 M3 WD 训练协议参照。固定基提交 `872037a92ed70f0751736646745cdcf3f79316f0` 与 EXP085 提交 `ece7133ad3f262d99ea72a8ed3604496dbcdacbb`。
- 为每个历史臂和 seed 从其发布提交中的 `research_report/<历史实验>/runs/<arm>/s<seed>/attempt1/` 读取 `run_manifest.json`、`_SUCCESS.json`、`validation_epochs.csv`。先校验运行时文件 SHA-256 等于上述 Git 提交中相同 blob 的 SHA-256，再核查 CSV SHA-256 与历史 success receipt 一致。记录 commit、相对路径、SHA-256、原 `trajectory_id`、数据/源/配置/初始化摘要、行顺序及选点。校验 complete、Validation、零 Test、训练预算、每个使用的 readout 的 50 唯一行，以及按源码重选的峰值与历史回执一致。A2 与 S2 复用 Online/Fast，A1 复用 Fast。来源异常暂停受影响配对，完成修复后再验收。
- 每次执行校验 EXP085 锁定的本地源闭包和适用的 RecStudio 文件，另对新代码、入口、配置与引用清单记录 SHA-256。源文件实际摘要进入运行清单。数据验证沿用白名单里的 Train/Validation manifest、features 与对应六个数组。

## 7. 实施、并发与前置条件

完成设计、编码、独立审查后启动运行。CPU 审查使用 `/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python`，对固定自然 Train 数据取可覆盖三域、两任务的一个小批次。构建、前向、一次反向/更新及 Fast EMA 的检查在内存中完成。正式任务从新实验 `examples/` 入口显式设置 seed、模型、数据绝对路径、设备和独立 attempt 目录。启动前检查 PyTorch/CUDA 与 NVIDIA 驱动可用性以及执行方的停止控制。

每张卡独立采样和准入。令 `C` 为当前整卡 NVML 已用 MiB，`F` 为当前驱动可用 MiB，`P` 为其当前功耗，`G = sum(max(0, peak_i - resident_i))` 为当前本实验 worker 的正常增量，`W` 为候选 worker 的完整 PID 驻留需求。仅当当前 `C/total<.85`、`P/power_limit<.85`、主机 RAM <.90 且 `C+G+W <= 8192 MiB` 与 `G+W <= F` 同时成立时准入。外部进程及驱动驻留已计入 `C`。使用完整驱动 PID 测量估算峰值，PyTorch 分配/保留值用作补充诊断。启动时每卡一次增加一个进程，等待启动分配并重采样。未测臂以历史 M3 976 MiB、HG 436 MiB 作为初值，同卡暂缓追加，待第一个正式 worker 完成首次训练与原批大小验证并测得完整驻留，再继续按实际同臂峰值准入。持续核验 8 GiB。意外超额时暂停该卡投放，记录来源，必要时关闭该卡最新的本会话 worker，保持外部任务运行。遇到可恢复 OOM 时更新完整驻留需求、减少并发并以原配置重试。实际墙钟以运行记录为准。

## 8. 实验矩阵与种子

Stage 1A 完成 D1–D5 × 2022、2023、2024，共 15 条 50 轮轨迹。全体 15 条及历史配对验收后，一次性输出第 11 节所定的判定和 Stage 1B 名单。每个命中臂在 Stage 1B 补 2025、2026，各 50 轮。其余臂依据三种子筛查记录。五种子报告明确披露先筛选后补种子的流程，并单独列出两个新增种子的效果。缺失、失败、重复有效回执、身份、哈希或预算错误进入技术处理，修复或按原 seed 重试后再计算门槛。

## 9. 指标及日志

- 每臂、seed、readout 各自按 1–50 轮未舍入 `macro_auc` 取最大值，同值取最早轮。以相应 readout 该轮的全部指标给出峰值表，同时输出同 readout E50。三个域 AUC 各取对应两任务等权均值。输出六格 AUC、LogLoss、样本和正例数、分任务 macro/pooled 指标、Macro AUC、Macro LogLoss、Traffic AUC（`sample_weighted_cell_auc`）和 Pooled AUC（`pooled_task_mean_auc`）。阶段决策仅用 Fast，E50 与选点均保留原始精度。
- **D1–D3 嵌入诊断**。按锁定 schema 的 33 个非域稀疏字段，在 Train 中以 `(列索引, 编码 token ID)` 构造 `n[d,j,id]`，对应 fixed1 的 `embedding.embed_dict[str(j)]`。此 schema 的粒度是特征类别，原始 `user_id`、`video_id` 不在输入中。token 0 是 OOV，单列计数并从三组排除。每字段的 d1 高频组取所有 `n[1]>0` ID 中按 `(-n[1],id)` 排序的前 `ceil(K/10)`。d2 独有组满足 `n[2]>0,n[0]=n[1]=0`，d2 低频组满足 `n[2]>0,sum_d n[d]<=10`，两组允许重叠。按组及字段记录 ID 数、组掩码摘要，以及各 epoch/readout 的整体 Frobenius L2 和逐 ID RMS L2。空组以 count=0 和 null 范数记录。域标识表的 3 行单独记录，禁止把不同字段中的同一整数视作同一 ID。分别记录 d0/d1/d2 的 `||slot_weight[d]||_F`（D1/D3）或 `||U[d]@V[d]||_F`（D2），类型写入日志。统计直接读取当轮参数。历史参照未留存对应权重，范数用于新臂内部的组间和时期诊断。
- **D4–D5 gate 诊断**。在 Online/Fast 已有的全部 Validation eval 前向内，即时按真实域累积每个 gate 输出分量的行数、和、平方和，以 float64 归约，结束后计算均值和跨样本总体 SD。嵌入 gate 使用 SENet 返回的乘数 `2*sigmoid(...)`，偏置 gate 用每专家层的附加偏置，融合 gate 用每任务四个 post-softmax 权重。嵌入与偏置每域每层保存分量均值的平均值、分量 SD 的平均值及相对中性值（乘数 1／偏置 0）的 RMS。融合每域每任务保存四个专家各自的均值与 SD。D5 停用门保存 disabled 和 null 统计。遍历的行数按域核对冻结 Validation。现有评估批执行一次模型前向，诊断脱离梯度且不向磁盘写逐行量。
- 保留 `run_manifest.json`、逐轮 JSON、`validation_epochs.csv`、`_SUCCESS.json`、阶段选择和配对表、引用清单与执行日志。写入运行身份与本次配置、输入/源/初始化/行序/读出状态哈希，所有 readout 的诊断、训练损失项、行数/更新/曝光、计时及资源峰值。完成回执包含 CSV SHA-256、50 轮及两 readout 的完整覆盖和选点。调度事件记录每次采样与判定的时间、GPU UUID、PID、显存、功耗、主机 RAM、attempt 和重试原因。权重、优化器 checkpoint 及预测向量只在内存中使用。

## 10. 独立审查验收

- 核对本规格、实际 diff、编码报告、CPU 检查输出，确认只有新目录发生实现改动。检查训练、预审与汇总仅从锁定 Train/Validation 输入加载器取得数据，零 Test。真实输入及历史引用的身份、哈希和期望的 Train/Validation 预算全部通过。
- 对五个 seed 比较 D1/D4 CPU 初始状态摘要与各自已发布的历史 `init_hash`。检查 D1 参数组完备无重复，单批更新验证 Train 未出现且初值非零的嵌入行在 D1 保持，而原 coupled WD 产生更新。D4 的初始 logits 与 A2 完全相同，等权重移除的损失差为两项原加权辅助损失，锚无更新而增强模块有预测梯度。
- D2 验证三个 `U@V` 精确为零、`W[d]` 精确等于原 `shared_weight`，固定同批输入在 dropout 关闭时与纯共享矩阵加各自 bias 的 STAR 前向等价。确认未改参数逐键相等，旧 slot 已退出模型，且新可训练参数 829,358。用单批检查新调制进入计算图，零初值允许初步梯度流入 V。
- D3 验证初始 FiLM 恒等、两任务塔原结构与指定初值、六 gate 索引和三域专家配比。检查任务塔在多域被调用且梯度汇入对应任务的同一模块，新可训练参数 1,597,226。
- D5 校验只接受注册开关组合。验证停用的两门无调用且无梯度，544 维专家输入等于原非域和域嵌入拼接，专家附加偏置为零，两个融合门输出非负且每行和为 1。确认两项辅助损失有限且均在训练目标内，梯度和尺寸符合第 5 节，并保留 A2 未变组件的初始化。
- 确认五臂单批完成有限的 loss/backward/Adam/Fast EMA。以小型表格检查并列取最早、独立 readout、E50 固定取值、Stage 1A 边界、全部近零、未匹配与缺行，以及含外部显存的调度准入边界。正式启动以独立 reviewer 的 PASS 或已完成必要修复的 PASS WITH FIXES 为准。

## 11. 判定与证伪

对每个 seed 独立选点后，以实验臂 Fast 减同 seed 主参照 Fast 得到 `delta_d1` 与 `delta_d2`，再对该阶段固定 seed 等权取算术平均。`E50 Macro AUC` 的门槛指实验臂 Fast E50 的等权均值。比较使用未舍入数值，严格正负方向中零均不计。输出每臂的 seed 差值、差值均值、样本 SD、正/负/零方向数、选点、E50 和参照覆盖。

| 臂 | Stage 1A 补种子条件 | Stage 1B 五种子确认 |
| --- | --- | --- |
| D1 | 平均 `delta_d2 >= .0025`、3/3 为正、平均 `delta_d1 >= -.0010`、平均 Fast E50 Macro AUC `>= .690` | 同样的均值门槛，至少 4/5 `delta_d2>0` |
| D2、D3，分别判定 | 平均 `delta_d2 >= .0025`、3/3 为正、平均 `delta_d1 >= -.0010` | 同样的均值门槛，至少 4/5 `delta_d2>0` |
| D4、D5，分别判定 | 平均 `delta_d2 <= -.0025`、3/3 为负 | 同样的均值门槛，至少 4/5 `delta_d2<0` |

多臂同时命中时分别补种子。若五臂均满足 `abs(mean(delta_d2)) < .0015`，记录模式 4，结束本阶段并披露逐 seed 范围及方向。其余未命中情形标记为三种子证据未满足补种门槛，逐项记录原因，包括中间效应、反方向、方向不一致、d1 代价或 D1 E50 低于门槛。恰好 .0015 不进入模式 4。缺失或无效配对无研究判定，不能触发近零或未命中分支。

M3 侧 d2 效应小、方向相反、种子不一致或过度消耗 d1 均削弱对应假设的预注册版本。D1 的后期不稳定同样削弱 H1 的可用性。HyperGate 侧的 d2 近零、上升或方向不一致削弱对应机制的必要性。若补两 seed 后未达五种子门槛，记录为筛查信号未确认。三种子均值接近零且方向不一致时保留可能的异质性。H2、H3、H5 的成分效应和域规模的独立贡献超出本矩阵的识别范围。
