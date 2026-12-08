# 方案二 DESIGN SPECIFICATION

冻结对象为阶段 2.1A、2.1B 和条件阶段 2.2。正式种子为 2022、2023、2024、2025、2026。实验范围为自然 KuaiRand-Pure 和 MovieLens-1M 的三域两任务。代码和产物分别进入 `experiments/scheme2_agnostic_noise_multiscale_20261209/` 和 `research_report/scheme2_agnostic_noise_multiscale_20261209/`。两个路径由方案二独立工作树承载。阶段 2.2 先生成并独立复核分支冻结回执，再启动所触发的训练。 [宏观方案](../../research_plans/26-12-09_scheme2_agnostic_noise_multiscale/MACRO_DESIGN.md) · [项目规范](../../AGENTS.md) · [启动规范](../../g_start.md)

## 1. 研究问题

1. 固定两时间尺度后，同一无反馈训练轨迹上的等权 logit 集成能否提高独立 Validation 选点表现？与 Fast EMA 及相同两状态的参数平均分别比较，以识别增量来自多时间尺度、预测空间集成还是权重衰减。
2. 在 KuaiRand M3oE-WD 的 E5/E15/E30 状态，原版 G-D0 相对 clean 的共享嵌入梯度变化有多少来自条件均值、坐标方差和方向相关？单独改变 Adam 分母能否保持 G-D0 的局部 Validation 收益并减少 d1 的 AUC 损害？若分母检验通过，再验证零额外训练前向的正式适配。
3. 通过组件门的同一框架能否跨主干和数据集保留预注册净收益？MovieLens HyperGate 的 WD 干预单独检验固定 E50 的 AUC 与 LogLoss。

## 2. 假设

- **A**。Fast 与 Slow 的时序信息通过非线性读出互补。预测是 `ms_logit` 同时超过 `ema_fast` 与 `ms_param`。同一主干的两种 WD 配置分离正则作用。
- **B**。共享嵌入的视图残差中心方差改变了给定 Adam 历史条件下的有效步长。固定 clean 梯度与一阶矩时，仅增加共享嵌入分母可以复现 G-D0 局部收益。竞争解释包括条件梯度均值、分子变化、层间响应、相关结构及非线性读出。S1 区分均值与方差，S2 直接检验分母充分性。
- **迁移**。冻结两尺度读出、干预对象与控制关系后，数据集和主干变化仍允许实用增量。六格保护界定总体增量是否伴随局部退化。

EXP075 的 IID2−EVEN 与本方案 G-D0−clean 采用不同的目标函数和轨迹。2026-11-29 的精确回放已经完成，20 个锚点均拒绝仅凭独立高斯坐标匹配还原局部函数响应。借用其固定状态、真实 Adam 和独立 Monte Carlo 流设计。B 的数据来自本方案指定的 WD 历史。 [EXP075 精确回放报告](/home/xzf/Code/phase0-3_gradient_noise_structure_20261129/research_reports/gradient_noise_structure_20261129/REPLAY_FINAL_REPORT.md)

## 3. 变量与正式矩阵

| 阶段 | 数据 | 正式训练或诊断 | 每臂种子数 |
| --- | --- | --- | ---: |
| 2.1A | KR | `S2_M3_WD_MS`，EXP086 `S2_M3_WD` 主干协议，WD 1e-5 | 5 |
| 2.1A | KR | `S2_HG_WD0_MS`，EXP085 `A2_HG_SHADOW_EMA` 主干协议，WD 0 | 5 |
| 2.1A | KR | `S2_HG_WD1E5_MS`，上一臂只改耦合 WD 至 1e-5 | 5 |
| 2.1B | KR | 在上述 M3 WD 五条轨迹的活锚点运行 S1/S2，E5/E15/E30 各一锚点 | 5 × 3 |
| 2.2，S2 过门 | KR | M3 WD 与获选 KR HG WD 各加显式预调节，沿用匹配的 2.1A 无预调节臂 | 5 × 2 |
| 2.2，A 或 S2 过门 | ML | 原生 M3 A0 WD 1e-4、原生 HG WD 0、同 HG WD 1e-4，运行冻结框架 | 5 × 3 |

2.1A 共 15 条，2.1B 复用其中五条，无额外全量训练。若必须恢复丢失的活状态，从同种子与完全相同的 M3 WD 初始化重放至缺失锚点。2.2 的 KR 只新增 10 条。2.2 的 ML 固定 15 条，包含 HyperGate 的 WD 同协议对照。本次 2.1B 的必需诊断范围为 M3 WD。主干迁移在条件正式训练中检验。

## 4. 常量、数据及历史来源

### 4.1 数据身份与历史映射

只打开 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124/train_validation_inputs/{kuairand,movielens}/` 的白名单文件 `features.json`、`{train,validation}_{x,y,row_ids}.npy`。核对 `DATA_MANIFEST.json`，该文件实测 SHA-256 为 `dcc4590fd4ddd7696b0a3e3d41a59ce6a0fb14ce1f855acb6cef94afed1f2119`。核验每个数组的文件及规范哈希、原始行序、行指纹、整数域标签、浮点类型、编码及尺度摘要和正负支持。KR 直接复用 EXP085 `provenance.load_inputs` 的文件哈希与内容哈希双检。ML 同时验证下列 Train/Validation 文件实测 SHA-256 和规范哈希。阶段首读必须重新核验，任何哈希差异先解决实际数据身份。原始路径仅作为来源身份，正式训练直接读取既有编码数据。诊断拟合只使用 Train。Validation 仅供冻结评估。

| 数据集 | 本次 data_hash | Train / Validation | Train 域样本 |
| --- | --- | --- | --- |
| KR | `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3` | 2,006,132 / 250,767 | 172,782 / 1,743,898 / 89,452 |
| ML | `1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b` | 800,167 / 100,021 | 155,949 / 318,599 / 325,619 |

| ML 文件 | 文件 SHA-256 |
| --- | --- |
| `train_x.npy` | `d2f7ed6ac13360d2b2a1bd468bb6c3db4fc4beb98075c0cc6ba98d63c1e113c2` |
| `train_y.npy` | `d69a0f802ca56182ff59393c69ce5fed89fdd647cd4c257a60129b6675912d8f` |
| `train_row_ids.npy` | `cce56fbd1b15bb6708b3d6912aaf0056bedadeac388609c0d0c3f0bd310b2471` |
| `validation_x.npy` | `e700a7dfc6912038f04e356cff2ca0f86e97ac973cd3653a163bc63750fb31fa` |
| `validation_y.npy` | `dd79e306077a791e7395061d5045b9dc272020f650067afa66500d12786986fd` |
| `validation_row_ids.npy` | `5930142ad14d8674fdd5af27188db1675466a5fa383d46f821b7ca232c173a51` |

KR EXP069 的历史封装键 `5f517f805abf4fa475069a8e27b1ba0eca024f0945437382e8c4151fdd6f87f7` 与 EXP085/086 本次键不同。六个 Train/Validation NPY 文件逐一实测匹配 EXP085 `SOURCE_LOCK.json` 的 `exp069_cache_sha256`，以该桥接加编码/行指纹建立复用。ML 的 Train+Validation 清单与 EXP068/069 规范数组、编码及行指纹一致。分割口径由清单和源曲线共同证明，汇总 AUC 不能替代。

### 4.2 代码、收据与无重训 Validation 参照

设 `KR_SRC=/home_new/xzf/kuairand_diagnosis_20261205`，`GA_SRC=/home/xzf/Code/phase0-3_gaussian_coverage`。运行前固定文件哈希表，逐文件从实际导入路径计算 SHA-256，与历史 manifest 或独立源分支比对。记录真实绝对路径、Git commit、源码闭包摘要和本次 worker 摘要。若代码来自工作树拷贝，复核拷贝内容摘要。禁止通过重新生成当前摘要将预期与实测同时替换。

| 身份 | 来源及实测 |
| --- | --- |
| EXP085 A2 | `KR_SRC` 分支 `26-12-05`，实现提交 `058a4be7b03315039480621c0052029c5e9826a0`。使用 `experiments/kuairand_diagnosis_20261205/{train,provenance,sources,_hypergate}.py` 与 `SOURCE_LOCK.json`。五份历史 manifest 的 `local_sources` 全部逐文件实测匹配，集合摘要 `b8393052767af0f8520ef6565c48f8aa7c8ed7d8ca87352198960d3a2c8c6dc6`。 |
| EXP086 WD | 同分支，`experiments/kuairand_step2_20261207/worker.py` 实现提交 `279a4f30fcf8267684fcc278f988eff4294b45e2`，文件 SHA-256 `b04ddcc78b119632fdeb5368e5e2e767dcffd17d30d46f62bc1ef31b52e10764`。五份历史 manifest 的 `local_sources` 全部逐文件实测匹配，集合摘要 `b973bb0d71dde042e3dbc24b79bf9bb78209657548f4d6b4dd173d58f8cf61bc`。 |
| 源锁 | EXP085 `train.py` 与 `SOURCE_LOCK.json` 实测 SHA-256 分别为 `0b4906768f8fe42b90bdbf5eb36f8d7712b161f82b1c1144717ff696a95dc220` 与 `8bfe0807f1fdbbec9b133e9abe19bf295822e66288d77b1fded46a1b15180558`。RecStudio 源缓存 `/home/xzf/.cache/cct_20261130_v3/upstream/recstudio` 的四文件实测匹配锁定提交 `f08cca607e998e8be4c5e915a393346baffa71f6`。HyperGate 祖先提交 `fdc82e3f3feee23694a8123f91092615f977900e`。 |
| EXP068/069 | `GA_SRC` 分支 `research/26-11-04-gaussian-domain-coverage`，提交 `c8675ae2923c15b6965884b140b5b646690cd95e`。EXP068 的独立执行分支为 `execution/26-11-03-overnight-ab`，工作树 `/home/xzf/Code/phase0-3_overnight_ab`，HEAD `92a592418d3f11a588f1e628fbe9364ceab71e18`。GA_SRC 中 EXP068 的七个锁定文件与 EXP069 的三个锁定文件已对实际内容逐项核实，匹配 EXP085 的 `SOURCE_LOCK.json/history`。KR 的正式 G-D0 集合摘要 `c8c76da2cb644559ea1cdf69d56e75fef00ae1fb70e214529708a023884b096d`。 |
| 诊断设计复用 | 11-29 分支 `26-11-29` HEAD `db30e6d61882db52aa146de7a201d9a080c0f72e`，`rv_stats.py` SHA-256 `baadbe92b81e4b0aedc3ebaf2b200b97d1ff043a596f5e8a81f834ddc837104e`，`diagnostics.py` `ef7fb50260117160749db897427da6db6cbfc0765d4d130150744a735f4eda0c`。11-30 分支 `26-11-30_v1` HEAD `e4ee43931680fd816b584ef66533e9202d451d32`，`adam_response.py` `ad75ca68bfea4696ee835d5dbf8198bbfbddef7cc0a231c12c0c1613da01768d`。 |

KR 五种子历史参照逐种子从 `KR_SRC/research_report/{kuairand_diagnosis_20261205/runs/A2_HG_SHADOW_EMA,kuairand_step2_20261207/runs/S2_M3_WD}/s<seed>/attempt1/` 读取 `run_manifest.json`、`_SUCCESS.json`、`validation_epochs.csv` 和每轮 `epoch_NNN.json`。按完成回执核验 CSV SHA，保留唯一路径和择峰重算。ML 使用专用 Validation 曲线 `GA_SRC/research_reports/2026-11-03_overnight_AB/VALIDATION_CURVES.csv.zst`，实测 SHA-256 `f402dcb76cdcb54892776fb520b2747d7c4906200d50959eac3ed2a01ad2d57d`。键为 `movielens/A0/online`（发表 M3oE）、`A0/fixed_ema`（Clean EMA）、`HYPERGATE/<空 model_kind>`（Online）及 `Gaussian/fixed_ema`（ML G-D0）。KR G-D0 使用 `GA_SRC/research_reports/2026-11-04_gaussian_domain_coverage/VALIDATION_CURVES.csv`，SHA-256 `ac62eb75319b066e25af906445966c5e69dcab61272a6eaa5f934579a6772a71`，`G-D0/fixed_ema` 与上面的 EXP068 曲线中 `kuairand/A0/fixed_ema` 组成原版训练增量参照。两者的原生 KR 协议均为 batch 40,960、lr .01、WD 1e-5、EMA .995。预启动逐种子核对配置、选择及固定 E10/E50 一致性。ML 历史同划分 M3 Online 选点宏 AUC 为 0.7566651238，HG Online E50 为 0.7273820477 / LL 0.6144538237，ML G-D0 选点为 0.7595220144。 [EXP085 源锁](/home_new/xzf/kuairand_diagnosis_20261205/experiments/kuairand_diagnosis_20261205/SOURCE_LOCK.json)

### 4.3 基线训练

- KR M3 用 EXP086 `worker.train_epoch` 的 WD 路径和 EXP085 `build_model(A1)`。EXP086 的 `regularizer=none` 直接执行 A1 的两任务概率 BCE。M3 fixed1、四专家、16 维稀疏嵌入、固定融合系数、gate 输入 detach、指定隐藏 ReLU dropout .3。HG 用 EXP085 `train.py` 的 HG 原生两任务 BCE-with-logits 总和加域/任务辅助项，各权重 .1。HG 两个 WD 臂的模型、风险计算及 RNG 除 WD 外一致。
- KR 两主干均 batch 1,024、自然尾批 116、每轮 1,960 更新、50 轮、Adam lr .001、betas (.9,.999)、eps 1e-8，采用原生耦合 WD 与历史默认 Adam 后端。每轮 `PCG64(SeedSequence([seed,1,1,1,epoch]))` 抽自然行序。M3 eval 40,960，HG eval 512。数据暴露每条 100,306,600 行。
- ML 的 M3 用 EXP068 的 A0 源固定主干及其原生 clean 样本 BCE，沿用原生 batch 40,960、尾批 21,927、每轮 20 更新、lr .01、耦合 WD 1e-4、betas (.9,.999)、eps 1e-8、50 轮、无 dropout。以 GA 供应商 `vendor_ga31/resolved_protocol.json`、`vendor_ga31/protocol.py` 和 EXP068 源协议的真实后端、loader 和 EMA 外训练路径为准。HG ML 用 EXP068 `published_training.py` 的 HG 原生源码调用链，以 `_stage_rng` 产生原生 ML 行序 `[seed,0,1,1,epoch]`，配置同 HG KR（WD 0/1e-4），batch 1,024、尾批 423、每轮 782 更新。使用同样的默认 Adam 后端。每个 ML 主干的无方法 Online 与其历史实际 epoch 指纹或标量校验。
- FP32，AMP 与 TF32 关闭，50 轮固定，保留自然尾批和所有支持。冻结目标口径、架构、非方法超参数、输入顺序、训练随机流、Validation 顺序与指标定义。每种主干保留自身训练协议。

## 5. 算法定义

### 5.1 A 多尺度读出

初始化 Fast、Slow 为 `theta_0` 的完整内存复制。每次真实 Adam 更新后立即执行 `E_r ← r E_r +(1−r) theta_t`，沿用 EXP085 `Shadow.update` 的参数操作顺序以及 online buffers 逐次复制。Fast 取 `r=.999`，注册 Slow 取 `r=.999875`。额外历史兼容检查用 EXP085 的精确 `ema_equiv=.995**(49/1959)=.9998746303457241`。从历史 EXP085 的 `run_manifest.json` 与各轮旧 `ema_equiv` 数值回执独立核对精确系数、更新数、模型指纹与历史 CSV 哈希。分别登记注册 Slow 和旧 `ema_equiv` 系数身份，当前 worker 仅维护注册 Fast 与 Slow。精确轨迹对齐的当前同系数比较限 Online 和 Fast。

每轮固定 Validation 行序计算 `online`、`ema_fast`、`ms_param` 和 `ms_logit`。`ms_param` 对全部具名参数取等权算术均值并使用同期 online buffers，在独立 scratch model 推理。`ms_logit=sigmoid(.5 z_fast+.5 z_slow)`，两 logit 按原行、域和任务对齐。另在 KR M3 WD、HG WD0 输出 `ms_logit_07=sigmoid(.7 z_fast+.3 z_slow)`，登记为敏感性对照，所有晋级与选择使用 .5。Fast 和 Slow 的 logit 同一前向捕获并在内存重用。可登记 `ema_slow` 用于审计，无择优权限。M3 取六个 tower 最后 Linear 的 pre-sigmoid 输出按源 `task*3+domain` 索引；HyperGate 直接取 `HyperGateAdapter.forward` logits。保持原始 Online/Fast 概率路径，核对 `sigmoid(z)` 与该路径一致。训练路径、模式和 RNG 独立于读出。影子更新有参数读写成本，多读出有验证和推理成本，新增训练前向/反向为零。

HG 各臂沿用历史验证批 512，全程固定。M3 使用原生验证批 40,960。

### 5.2 B 的共用锚点与原版 G-D0

在 KR M3 WD E5/E15/E30 最后一自然尾批 Adam 与全部 EMA 更新完成后捕获在线状态，锚点 global step 分别为 9,800、29,400、58,800。捕获发生在下轮排列生成前。直接使用活模型、真实 Adam moments/计数/参数组、当前 buffers、RNG 和行序身份。诊断在该 worker 阻塞执行，完成后释放暂存对象并恢复既有轨迹。正常不另起训练。E1 的首两个完整 1,024 Train batch 按原排列保留行索引和有序 row-ID 摘要。第一批为所有锚点的梯度拟合/参考，第二批为 Train 函数读出。按同种子固定 E1 批次以识别阶段效应。若需复放，使用 EXP086 初始化、Adam、自然行序、dropout、wd 与 fast EMA 从 E0 重建，验证 E1 与到达锚点的历史 `init_hash`、`row_order_hash`、`model_hash`、更新数与 train objective，复算当前尝试的真实 Adam 状态。`model_hash` 证实历史参数和 buffers，Adam 矩来自重放的真实步骤。历史 EXP086 数值回执不含 Adam 矩，禁止从固定 EMA 或归档 AUC 反求优化器。

锁定原版 EXP069 的视图函数与样本预算。令清洁全批逐行两任务 BCE 为 `ell`，d0 子批的视图 BCE 为 `ell_view`。活动分支 `L_D=(sum(ell)+.5*(sum(ell_view)−sum(ell[d0])))/(2B)`，无覆盖或零噪声时走源 clean 路径。视图在 d0 每行每个非路由稀疏字段加 `κ · RMS(e_field).detach() · N(0,I)`，KR `κ=.1`，ML 原版参照 `κ=.05`。原版梯度贯穿嵌入，只有 RMS 幅标 detach。调用 `GA_SRC/experiments/gaussian_domain_coverage_20261104/objectives.py` 单域分支及其 `source_losses`、`views.draw_view/apply_view`。EXP085 `B1_GD0_DETACH_EMB` 独立拆除增强分支嵌入反传，禁止用其作原版 G-D0。S1/S2 在 WD 锚点按相同样本预算与导数施加真实 G-D0 视图，使用锚点主干 dropout 和 batch 等条件。将其记为 `G-D0 @ WD`，历史原始 G-D0 使用自己的大批轨迹。

固定每个锚点的 Train 模式 full-batch dropout RNG。clean 与 G-D0 使用相同第一次 full-batch forward RNG，所有 G-D0 draw 使用相同第二次 d0 forward RNG。自然模型 RNG、设备 RNG 与私有视图、bootstrap RNG 分开，draw 结束恢复。使用独立键 `scheme2-v1|kuairand|seed|e|step|row_digest|purpose|draw`，由原 `derive_seed` 执行 SHA-256 字节选取与转换，记录实作约定。用途至少分 `fit`、`g_ref`、`diag`、`iso`、`bootstrap`。在 `κ=0` 复核源 clean 分支的 loss/grad 一致性。凡锚点不能恢复原 optimizer/RNG/样本身份或覆盖行缺少，记录 technical unresolved。

### 5.3 S1 固定状态梯度审计

`g_C=∇L_C`，`δ_j=∇L_D(ξ_j)−g_C`。保持每个名字的 `grad is None` 与数值零区别。主干共享作用组为所有非路由稀疏特征 embedding table 的 trainable 权重，按实际模型字段和参数路径一一映射，原版 scope 由 `perturb_slices` 定义。M3 的 STAR、skip、experts、gates 和 towers 分组记录，HG 迁移用 `network.embedding` 中同语义稀疏表，不包括 domain embedding、dense 梯度或门网络。输入只干预 d0。按源核验其他域的**视图残差损失项**与梯度为零，共享作用与 d1/d2 的**函数泛化影响**在 S2 测量。同一全批 reduction 保持不变。下游计算以原全模型真梯度为 reference。

维护 FP64 流式条件均值 `μ`、原始二阶矩 `M2=mean(δ²)` 和无偏中心对角方差 `D=var(δ)`。分别记录 `||μ||²`、`sum D`、`sum M2`、每层/字段/域能量、稀疏 support与具体任务。对固定 SHA 排序的各组至多 128 个正方差坐标汇报相关系数统计。独立对角 S1 对照使用 `δ_diag~N(0,D)`，在同 mask 与坐标上报告匹配的中心能量与相关性。它是梯度空间的对照，S2 另检验范数匹配 isotropic。报告均值占比 `||μ||²/(||μ||²+sum D)`，允许真实 `μ≠0`。IID2−EVEN 的均值等价要求不适用于 G-D0。

fit 采用 K=64、128、256 累积检查，按 draw index mod 16 建立 16 个 interleaved block。共享残差 RMS 与中心能量的 delete-block jackknife 相对 SE 分别至多 .05/.10，达到首个满足的 K 后冻结。主要字段组以至少 1% 共享方差能量定义，其中心能量相对 SE 至多 .10。零附加噪声与全零结构单独校验，无可测中心方差的锚点标为 `DEGENERATE`。达 256 仍不足为 `S1_UNRESOLVED`。所有完成的锚点均保留。S2 逐锚点报告，在完成五种子三个阶段后裁定 B。报告未解决的精度、零方差及支持范围。技术缺失造成五种子不可比较时暂停裁定。确证局部等价与跨种子区间使用不同的重复单位。 [历史诊断实现](/home/xzf/Code/phase0-3_gradient_noise_structure_20261129/experiments/gradient_noise_structure_20261129/diagnostics.py)

### 5.4 S2 真实 Adam 的隔离虚拟单步

使用当前真实参数组和 per-parameter step。对活动梯度令 `h=g+wd·theta`，`m'=β1 m+(1−β1)h`，`v'=β2 v+(1−β2)h²`，`vhat'=v'/(1−β2^(step+1))`，`mhat'=m'/(1−β1^(step+1))`。基础 Adam 更新是 `−lr·mhat'/(sqrt(vhat')+eps)`。未获梯度者保持虚拟状态不动，历史无 lazy state 者按源惰性初始化。对标准比较直接运行复制的源 Adam，逐名字迁移真实状态并用相同精度和后端。预调节 clone 的 canonical m/v/counters 按 clean 更新，唯共享组这一虚拟步参数计算使用 `sqrt(vhat'+D)+eps`。固定 `β_v=1`，以 bias-corrected 梯度平方单位解释 `D`。若用 raw EMA 矩运算，等价注入 `(1−β2^(step+1))·D` 至分母专用缓冲区，禁止写入真实或虚拟 canonical EMA 矩。保留原 WD、eps 放置与 `grad is None` 处理。

从同一状态输出以下动作，所有暂存副本在同一初始状态上运行一 Adam 步。

| 动作 | 梯度与分母 | 区分对象 |
| --- | --- | --- |
| CLEAN | `g_C`，标准 Adam | 局部增量零点 |
| TRUE | 每个独立 holdout draw 的全模型 `g_D`，标准 Adam | G-D0 完整响应 |
| ISO | `g_C+η`，标准 Adam，独立各向同性方向，`||η||=||δ_ref−μ||` | 等残差范数独立方向控制 |
| DIAG | 共享 `g_C+N(0,D)`，标准 Adam，其他组 `g_C` | 方差匹配随机梯度路径 |
| V-EXACT | `g_C`，共享 `vhat'+D` | 匹配共享对角方差的分母充分性 |

ISO 作用组与共享干预一致，`δ_ref` 与 `μ` 的范数也在同一共享作用组内计算。独立参考、ISO 与 DIAG 各运行和 S1 最终 K 相同数量的 draws。同一 draw 下用 TRUE 的共享中心残差范数匹配独立 ISO 方向，其余 RNG 独立。对同一锚点用 full Validation 上 6 格 Macro AUC、LogLoss、d1 两格均值计算动作与 CLEAN 的差，随机动作取每 draw 指标差的均值。用第二 Train 批报告分组参数更新、m/v 与 6 格函数响应。对随机动作报告 draw block 95% Monte Carlo 不确定性。`D` 只由 Train 拟合，报告独立 TRUE 抽样与拟合方差的比较。

**S2 推进条件**。每 seed 各动作分别对 E5/E15/E30 等权平均后才跨种子。记 `G=TRUE−CLEAN`，`P=V-EXACT−CLEAN` 的 Macro AUC 差，`J=V-EXACT−TRUE` 的 d1 两任务 AUC 均差。要求 `mean G>0`、`mean(P−.70G)≥0`、`J` 的名义双侧 95% CI 下界 >0 且 ≥4/5 同向。报告每 seed 的 `G`、`P`、`J` 及其区间。ISO/DIAG 用于解释结构。若匹配对照表现相近，结论限于显式分母是否复现，坐标结构特异性尚待区分。

**条件 2.2 训练适配**。S2 通过即打开显式预调节阶段，不再要求其他 2.1 诊断门。开跑前另行冻结并独立审查一个 Train-only 的逐坐标估计量，或按每非路由稀疏表分块的估计量。目标是对当前数据和主干保持 `\hat D` 为中心残差方差、梯度平方单位、相同共享作用范围与非负性。校准设计必须写明实际估计函数、使用时钟、合法的 Train 来源、作用 scope、成本与相对准确匹配的可检验误差，覆盖 M3/HG 及 KR/ML。训练更新保持同一公式 `sqrt(vhat'+\hat D)+eps` 与分母专用缓冲，不篡改原生 m/v。若选择分块，按块将估计的坐标均方扩展到当前共享活跃坐标，复核其与实测对角在块能量上对应。短程 S2 的精确对角、正式估计量及其进样本成本各自登记。正式候选每步零额外模型前向；若静态 Train 校准需额外模型计算，单独报告其一次性开销，并在阶段 2.2 review 前冻结安排。2.1 代码不提前启用任何正式估计器。

## 6. 模块与并行实现交接

所有任务只改方案二目录。优先调用已锁源函数或按原 SHA 定位所需的最少移植。文件职责和边界如下。

| 文件/模块 | 合同 |
| --- | --- |
| `source.py`，`config.py` | 注册矩阵、父源路径与逐文件摘要、只读数据加载、臂和种子白名单、历史曲线绑定，提供源模型、训练批和主干的共享嵌入 scope 适配器。 |
| `examples/train.py`，`worker.py` | 接受绝对白名单数据根、输出目录、臂、种子、设备、冻结回执。维护在线/EMA 与评估、原训练轨迹摘要和 stop 状态；E5/E15/E30 在 M3 WD 调 `audit_anchor`。 |
| `readouts.py` | 不改变训练路径的 EMA 和 logit 捕获，参数平均、整行预测对齐、兼容审计和历史择峰。 |
| `diagnostics.py` | `audit_anchor(model, optimizer, shadows, train_batches, evaluate_validation, context, emit, stop_requested)`。传入 B1/B2 tensors 及 row-ID 摘要，`context` 含 seed/epoch/global_step、scope、真实 optimizer flags、源标识与固定 scope 映射。`evaluate_validation(model)` thunk 返回固定六格/总指标，诊断拟合无需标签回传。`audit_anchor` 返回普通标量或结构化 dict，包括 `status`、前后状态摘要、S1/S2 梯度及验证摘要、raw draws 输出索引、计时/峰值和错误码。输出 `runs/<arm>/s<seed>/<attempt>/diagnostics/e<epoch>/{s1,s2,receipt}.json` 及可选 `draw_metrics.jsonl` 原子发布。不得跨进程传张量、模型或 optimizer。只需在 M3 worker 接入，A 臂其余照常。 |
| `preconditioner.py` | 共享分母更新实现供 S2 的 V-EXACT 与后续候选使用，作用 scope 明确，调用 native Adam 更新 m/v/step。可以保留当前 d0 触达行的步前参数，在 native step 后用相同分子与有效分母从步前参数算该行的最终值，恢复原参数 dtype。其他行与状态沿用 native，随后仅更新一次 EMA。因而每个真实批次只有一次 Adam 时钟推进。条件训练代码与启用均受 S2 门和独立 review 控制。 |
| `build_tables.py`，`dispatch.py` | 只读取已锁原始 Validation 标量和本次完成记录，重算统计与逐门回执。runner 负责当前会话授权、资源遥测和进程监督。 |

原始可用源为 `KR_SRC/experiments/kuairand_diagnosis_20261205/{train,provenance,_hypergate}.py`、`KR_SRC/experiments/kuairand_step2_20261207/worker.py`、`GA_SRC/experiments/overnight_ab_20261103/{published_models,published_training}.py`、`GA_SRC/experiments/gaussian_domain_coverage_20261104/objectives.py`，及 GA31 的 `vendor_ga31/reference.py` 仅供 M3 logit 计索引识别。诊断复用 11-29 实现的真实 Adam 克隆、状态认证与 block 统计，11-30 的 shadow 等价测试可辅助验证。EMA 评价用锁定 `ema02/evaluate.py:metrics`。 

## 7. 实现、统计与运行规则

每 readout 独立以未经舍入六格等权 Validation Macro AUC 在 E1–E50 取首次最大值。所有选点附同轮 LogLoss、六格 AUC/LL、Traffic、Pooled、域/任务聚合与 train loss。Traffic 为按样本数加权的 cell AUC/LL，Pooled 为每任务先跨域聚合再等权，保留各任务 pooled。另报告 E10/E50 与同 epoch 差，避免独立选峰混淆两机制。训练 loss 按实际暴露计权重，HG 保留预测/辅助项。评价端 source metrics 继续使用概率 BCE 的原规约与端点处理。

对比为五个同种子差 `candidate−base`，报平均、样本 SD、名义双侧 95% CI `mean±2.7764451052·SD/√5`、严格正 AUC 或严格负 LL 胜数、五个留一均差。种子内锚点、重复 draw 和六格不当作独立 seed。所有报告列出条件、种子、选择轮次、样本数、类数支持与两个方向的退化。以 clean/base 的域 AUC、LL 描述固定模型和任务的难度，并列自然域样本数。用三域跨模型、数据集、训练阶段方向检验域规模解释和大小域 trade-off。禁止用聚合数据替换五种子配对。

**历史轨迹等价**。KR 两对基线臂分别核对 E1/E5/E10/E15/E30/E50、每轮 row/order/update、完整 50 轮 Online/Fast 曲线及独立选点；HG 精确旧慢尺度按 §5.1 核对历史回执及标量来源。优先要求 `init_hash`、`model_hash`、`row_order_hash` 一致。若硬件/库身份差异导致模型 hash 不同，保留 `NUMERIC_REPLAY` 原因与单 seed 各轮对比，构型、初始化、顺序、计数仍须一致；每轮选点基线的 6 格 AUC、LL 和总体指标绝对差均 ≤1e-6，选点轮次与协议决定一致，才接受数值对齐。HG WD1e-5 检查和 HG WD0 初始化、配置、首批行、算子一一对应。若已知源或 RNG 失配，先修复路径并重跑受影响实验。所有实验臂在摘要注明源数据、运行源和参照 source hash。

**准入与恢复**。当前 conversation 的 runner 激活 `phase0-3-env`，从方案二 `examples/` 启动，显式绝对数据路径、seed、模型/臂及产物路径；记录 `nvidia-smi`、PyTorch/CUDA、backend、CPU/RAM 和各进程 GPU resident。检查原控制 workspace 与本工作树的当前 stop/pause 控制及当前会话人工 latch。已退役 driver、guardian、其他方案与历史文件保持只读。逐卡在**当前**显存与**当前**功率均低于各自上限 85%、主机 RAM 低于 90%、该卡当前本会话进程合计显存未超过 8 GiB 时评估下一次机械分配。8 GiB 是对 g_start「8GB」的 MiB 遥测操作定义，数同会话的 PID。每次启动后立即复测并等待实际 residency 可见，卡间独立。历史 OOM 后遵循真实可用容量与实测完整进程 residency 的物理 fit 条件，使用当前可用总量并记录根据。功率判定保持当前测量，勿设置固定进程数或要求两卡同时可用。诊断首条从单 worker staged allocation 实测诊断峰值，再准入同卡可能重叠的进程。发生 OOM 记录批、draw、内存、阶段和设备，先清除诊断暂存、改卡或待容量恢复，固定正式 batch。用户 stop 在当前更新或 draw 完成后写数值进度；进程失活恢复使用同种子从头精确 replay，禁止落盘权重、optimizer 或 checkpoint。无需读旧长程 driver 的状态作为运行门，遵守本流程实际控制信号。

**成本**。分开报训练 forward/backward 次数、纯训练 CUDA 时、每种读出 Validation 时间、S1/S2 时及 CPU、RSS、CUDA allocated/reserved/full residency。使用各 seed 首条实测重新估计剩余 workload。S2 全 Validation 对不同虚拟状态的评估有实际成本，macro 的离线时估仅作预算参考；每锚点一次只保留当前 draw 的模型/optimizer 临时内存，不保存参数或坐标向量。允许仅记录数值摘要与按 draw 的数值指标。方案之间可共享只读历史数据，训练、调度日志和判断分开。

## 8. 必须发布的对照与条件晋级

### 8.1 A、S2 与阶段 2.2 调度

- **A 门**。至少一个预注册单臂满足 `ms_logit−ema_fast` 的平均 ΔMacro AUC ≥+.0010 且 ≥4/5 AUC 胜，或 ΔMacro AUC ≥+.0005、平均 ΔMacro LL ≤−.0015 且五个 LL 差均 <0。两种入口均同时要求同臂 `ms_logit−ms_param` 的配对平均 ΔMacro AUC 严格 >0。逐臂报告自然域任务的 AUC 与 LogLoss。跨主干统一增量需在两种主干各至少一臂独立过 A 门。报告 WD 差的 `HG WD1E5−HG WD0` 同读出对比及 A 交互 `(MS−Fast)_WD1E5−(MS−Fast)_WD0`。
- **B 诊断门**。按 §5.4。组件 B 过 S2 门后启动两主干 KR B 训练。A 有效时将 .5 MS 作为冻结主读出；只有 B 过门时，以 Fast 为冻结主读出，同时仍输出全部已注册 MS 读出。KR HG 胜出 WD 按 2.1A 冻结主读出的跨 seed 独立峰均值选择，完全相同取 0。仅凭单 seed、单锚点或混合 split 的指标不改变矩阵。
- **进入 2.2**。A 门或 S2 门至少一个通过时运行 ML 三臂。A-only 时保持普通 Adam，B 通过则按 §5.4 的阶段审查冻结一个可部署的共享分母估计量，框架和读出与 KR 同规则。若 A 与 S2 均未过门，且 M3 WD 与两个 HG 臂的 `ms_logit−ema_fast` 皆 <+.0008、其 LogLoss 改善均无名义 95% CI 上界 <0 且 `S2_HG_WD1E5_MS.ms_logit−A2_HG Online` 均差 <+.003，则登记宏观明确 STOP。若 A 与 S2 均未过门、明确 STOP 的附加条件没有全部达到，登记 `NO_PROMOTION`，不启动 2.2；完整输出处于两阈值间的现象。技术缺失按恢复/技术待定处理。
- **B 完整训练门**。KR 每主干分别比较同协议 `预调节 + Fast` 对 2.1A 的 `WD + Fast`，要求 ΔMacro AUC ≥+.0010 且 ≥4/5 胜。反事实 d1 已通过匹配 G-D0 的 S2 门。完整训练的 d1 以 `(V+Fast)−(WD+Fast)` 与历史原版 `G-D0 fixed_ema−A0 fixed_ema` 同种子增量比较，要求 d1 两格 AUC 的配对双差均值严格为正，并逐格报告。这一完整训练门是跨协议历史参照；S2 给出同锚点机制比较。宏观矩阵的 10 条预算未注册两个主干的同小批 G-D0 完整轨迹，故无法作同主干同协议的完整 G-D0 优越性归因。若归因成为后续研究问题，需另行冻结完整对照。
- 成本判据为候选相对同主干 G-D0 的纯训练 wall-time 配对差的名义 95% CI 上界 <0。阶段 2.2 冻结回执指定同设备、同初始化和同自然批的最低必要计时窗口，分别登记训练前向/反向数、影子更新、同步后的训练耗时与一次性方差校准开销。HG 同时保持两项 clean 辅助损失，仅替换 d0 预测损失以构造 G-D0 视图计时对照。
- ML E50 的 HyperGate 修复看同协议 `WD1e-4−WD0` 的 Online 配对 E50 AUC 增、LL 降，附五 seed CI 与胜数，读出效应分别看各臂相对 Online 的 E50 差。历史 EXP068 E50 Validation 同 split 可绑定，宏观稿的 0.739264 是历史外部 Test 叙述常数。

### 8.2 双数据集总门、外部数值目标及封存

总门使用**同 split Validation** 的五种子配对。KR 参照 A2 Online，精确五 seed 均值 0.6956003222。ML 对应 EXP068 `A0/online` Validation，均值 0.7566651238。两数据集各自要求 ΔMacro AUC ≥+.0030、≥4/5 胜、五次留一均差都 >0，且六格配对均差各 ≥−.0010。独立登记宏观稿的绝对目标 KR .698600、ML **.778190**。ML 的 .778190 来自宏观稿提供的历史 .775190 加 .003，作为固定外部数值标准，当前不与历史 Test seed 配对。两项数值门均须满足才有冻结复核资格。若同 split 配对门过、外部绝对门未过，报告 Validation 净增量并结束本轮，完整方法未达绝对目标。若绝对目标过而配对/六格门未过，报告已达数值与失败门，停止推进。两种情况下都继续完成已触发的 2.2 矩阵，权限状态保持封存。评价时 KR primary 在已过相应组件门的腿中按同 split 五种子已登记主读出均值选唯一 arm，完全同分以 M3 后 HG WD0 后 HG WD1e-5 的次序。ML 同样允许三个已注册腿参加资格判断，以相同框架、同一冻结主读出、同 split 总门和外部目标比较，合格腿按五种子配对主读出均值择一，完全同分按 M3、HG WD0、HG WD1e-4 的次序。独立报告每腿与各自主干基线的结果。若 2.2 的 B 完整训练门失败，该组合不能通过总门，已通过 A 的 A-only KR 结果保留；跨数据集 A-only ML 结论仅可来自实际已运行的普通 Adam 条件。

仅在总门及相应组件门通过后冻结唯一读出、KR/ML primary arm 和对应方法。宏观稿要求 Train 内部留出稳健性复核，通过时另行冻结并审查隔离的 Train-only 复核设计与判据。本方案执行阶段 `test_access_count=0`；唯一方案通过、独立复核、显式获授权仍须满足项目相应用户停止、最后冻结及适用的 selected-RAM 门，才可能单次解封。当前方案未授权 Test。

## 9. 数值产物与访问记录

每次尝试写入 `run_manifest.json`、`epoch_NNN.json`、`validation_epochs.csv` 和 `_SUCCESS.json` 或 STOP/ERROR 收据。记录 source/config/data/init/trajectory/input-order hashes、设备、优化器 flags、每轮真实 optimizer/EMA 计数、forward/backward、所有预注册指标、峰值 epoch、当前 RNG 身份、5 seed 启动/完成矩阵。诊断按 §6 输出固定 E1 批次摘要、d0 覆盖、字段参数映射、真实 Adam schema、MC key、精度、均值/中心与未中心方差、支持、相关、每分支响应及前后未变摘要。分析产物需有 `manifest`、原始按 seed 差值、全阶段门值、参照哈希、stop/资源日志及最终评估。记录预期/实得逐阶段覆盖、重放差异和历史参照不适用范围。

量化两个访问项。当前正式 Test 数组、预测、状态和评估访问计数为 0。设计阶段的历史静态资料核对打开三个公开的混合分割标量表，其中对 EXP069 `MOVIELENS_ENDPOINTS.csv` 的表结构预览呈现了两个已发表 AutoIFS Test 标量行，门值、配置、选择及比较使用次数均为 0。另两份是 EXP068、EXP069 各自的 `ENDPOINTS.csv`，查询仅提取 Validation 行。纠正后机器输入只接受 §4.2 的专用 Validation 文件，所有 Test 数据、凭据和评价入口保持封存。宏观文档预先给出的 .775190 与 .739264 仅承担 §8 指定的固定外部目标和背景用途。

## 10. 独立实现审查通过条件

1. 核对十五条 2.1A 轨迹、十五个 M3 活锚点、所有五种子及 2.2 路由测试。严查实际 runtime 源路径和 SHA、已签历史参照、原行序/数据权限、真实 GPU gate 及进程所属会话。
2. 复核 1024/116、每轮 1,960 steps、M3 WD 与 HG objective、原始 HG RNG、旧/新 Slow 分支，验证无反馈轨迹、logit 索引、`sigmoid(z)`、buffer 复制与参数平均。HG 全程固定 512，历史基线一致性闸须在现有正常入口覆盖。
3. 锚点注入时机验证位于末个真实 Adam/EMA step 后。抽验同种子进程中原模型、optimizer、EMA、RNG、梯度/mode 在 S1/S2 前后摘要相等。基础虚拟 Adam 与原生真实 Adam 对齐，覆盖 coupled WD、默认 flags、显式零、`None`、惰性 moment、每参数计数及只改分母的零方差还原。原版 G-D0 κ 与 λ 的零值返回 clean，视图的 RMS detach 保留真实嵌入反传。
4. 确认 S1 fit、S2 reference、ISO、DIAG 的独立 RNG/key，计算中心和未中心量、可重复度和终止条件，揪出梯度空间与输入噪声空间错配。用受控小例验证全模型/共享 scope、异方差与恒为零、均值偏置及 S2 负 G 与门传播。正式五种子数据之外只用无评估含义的小型公式一致性例。
5. 检查 unrounded 择峰、每 readout 独立读出、六格/域/任务指标、df=4 与留一法、阶段门互相独立、Test 封存、按 Git 与会话规范的交付。Coder 给出实施报告，独立 reviewer 的 PASS 或阻塞事项关闭后的 PASS WITH FIXES 才可进入 Runner。

## 11. 假设证伪

- 在 A 获得同一轨迹的历史对齐后，MS 未过 Fast 净增量门或未严格高于 MS-Param，冻结方法的预测空间独立增量不成立。仅 WD 改善时，结论归于正则。两个 HG WD 中一个通过仅支持该训练条件。
- G-D0 局部 Validation 增益无法稳定分辨为正、显式分母未达到 70% 门、d1 差别不显著，关闭本次显式训练干预。大条件均值或对角与 isotropic 相近，均改变因果解释。S1 精度或真实状态不足归为待定，公布支撑与缺失范围。
- S2 局部可复现但完整训练未达到独立门时，局部机制在所选配置上未转化为长期效果。跨数据集、跨主干、六格、同划分或外部数值目标任何失败，按对应范围报告并执行预注册止损。
