# DESIGN SPECIFICATION · KuaiRand-Pure 五种子 Validation 诊断

## 1. 研究问题

拆解 HyperGate 与 M3oE fixed1 的 d0 差距，检验 HyperGate 是否同样受益于固定参数 EMA，检验扰动分支经过共享 EMBED 的梯度是否解释 d1 损伤，并量化各域选点不同步提供的 Validation 提点空间。

## 2. 待检验假设

- **协议**：M3oE 改用 HyperGate 的更新频次、学习率与 dropout 后缩小 d0 差距。匹配后的残差涉及主干、原生目标和各自的层结构。
- **EMA**：HyperGate 的两条固定衰减读出至少有一条带来稳定的 +0.003 至 +0.005 量级 Macro AUC 增益。
- **梯度**：切断 G-D0 扰动视图到共享 EMBED 的路径可恢复 d1，且保留部分 d0 收益。B2 检验恢复能否延伸至 d0 与 d2 联合覆盖。
- **异步**：域独立选点带来的提升达到值得继续研究按域读出的量级。

## 3. 改动变量与矩阵

所有臂使用 seeds 2022–2026。四个核心臂各五条共 20 条新轨迹。

| 臂 | 训练定义 | 每轮读出 |
|---|---|---|
| B1_GD0_DETACH_EMB | EXP069 G-D0，仅扰动视图 detach EMBED | online、fixed_ema |
| B2_GD02_DETACH_EMB | EXP069 G-D02，仅扰动视图 detach EMBED | online、fixed_ema |
| A2_HG_SHADOW_EMA | 原 EXP068 HyperGate | online、ema_equiv、ema_fast |
| A1_M3_HG_PROTO | M3oE fixed1，匹配 A2 更新协议，专家和塔 dropout=.3 | online、ema_equiv、ema_fast |
| B0_REF · Clean | M3oE fixed1，原 KuaiRand clean objective | online、fixed_ema |
| B0_REF · G-D0 | 原 EXP069 G-D0 | online、fixed_ema |

B0 的 Clean 与 G-D0 各五条归档均通过完整性核查，共复用 10 条。训练和归档优先做 B，再做 A。两条 shadow 与一次 Online 训练同步产生三个读出。

## 4. 固定变量与数据身份

- 仅打开 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124/train_validation_inputs/kuairand/` 下的 `features.json` 与 `{train,validation}_{x,y,row_ids}.npy`，mmap 只读，`allow_pickle=False`。禁止重建划分、加载原始整表与打开 Test 输入。该目录之外的历史材料仅用于源码、身份收据和 Validation 标量复用。
- 自然 80/10/10、`split_id=original`、Train 拟合特征编码。Train 2,006,132 行，d0/d1/d2 为 172,782 / 1,743,898 / 89,452。Validation 250,767 行，依次为 2,692 / 246,232 / 1,843 行，两任务正样本依次为 (245,101)、(51,644,27,460)、(1,063,829)。d0/d1/d2 = tab 0/1/4，t0/t1 = is_click/long_view。34 个稀疏字段，最后一列为 domain_indicator。
- 用同目录树的 `DATA_MANIFEST.json` 中 KuaiRand 字段核验 dtype、形状、四个 array hash、两个 row-id hash 与 encoder/scaler。用源 `vendor_ga31/audited_data.py:{array_hash,row_ids_hash}` 口径核对。EXP069 `RUN_MANIFEST.json` 的相应 Train/Validation 字段逐项一致。两种 manifest 的整体 hash 口径不同，当前 Train/Validation data hash 为 `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`，EXP069 原 data hash 为 `5f517f805abf4fa475069a8e27b1ba0eca024f0945437382e8c4151fdd6f87f7`。
- 全精度 FP32，关闭 AMP/TF32。每轮遍历自然 Train 的全部行，保留尾批，50 轮。Validate 仅使用原样输入与原顺序。任何调度、源缓存和审阅路径均维持本次 Test 访问数 0。

## 5. 数学与算法定义

**B 组。** 按 EXP069 用 `torch.Generator().manual_seed(seed+11000)` 逐轮生成完整 randperm。batch=40960，包含 40,052 行尾批，每轮 49 次更新，50 轮共 2,450 次。每步先加一再生成一基 global_step。Adam lr=.01、wd=1e-5、betas=(.9,.999)、eps=1e-8、foreach/fused/amsgrad=False。每批全行 clean forward 后，只在目标域非空子批各做一次扰动 forward。保持源求和顺序：

$$
L = \bigl[\sum_{i,t}\ell(p_{it},y_{it}) + 0.5\sum_{d\in D}\sum_{i\in d,t}\bigl(\ell(\tilde p_{it},y_{it})-\ell(p_{it},y_{it})\bigr)\bigr]/(2B).
$$

B1 的 \(D=\{0\}\)，B2 的 \(D=\{0,2\}\)。扰动 hook 位于 `model.embedding` 输出，先将整份子批嵌入 detach，再沿 EXP069 的字段顺序对 33 个非 domain 字段加 \(0.1\,\operatorname{sg}(\operatorname{RMS}_{field}(e))z\)。domain_indicator 字段前向不改值，其扰动分支梯度随整份 embedding detach 切断。切断点位于 STAR 与 skip 之前。原 clean forward 和混合目标中原始损失项保留正常梯度。每步一次 backward、Adam.step、fixed EMA 更新，固定 ρ=.995。B0 复跑若触发，Clean 全批原 BCE，G-D0 沿用 attached 路径。

**原始行与噪声对应。** EXP069 键为 `GA31-R3|kuairand|{seed}|train|{global_step}|gaussian|1`。SHA-256 前八字节按 little-endian 转整数并保留低 63 位，用当前设备独立 torch.Generator。每个目标域分别以同键初始化，再按源 `perturb_slices` 循环调用 `torch.randn((n_d,16))`，沿字段堆叠为 [n_d,33,16]。每个噪声行对应原批次掩码后的同位置行，域间按源规则重置同键。归档 raw trace 同时记录原批行 SHA、目标行 SHA、键、seed 和噪声张量 SHA。EXP080 `EMA02V2` 的 SplitMix64/Box–Muller `A1|gaussian` 对应另一随机流，不能作为 EXP069 实现。第一批五个 seed 的对照收据在 §6。

**A 组。** batch=1024、lr=.001、wd=0、betas=(.9,.999)、eps=1e-8、Adam 默认实现、50 轮。每轮 1,960 次更新，含 116 行尾批。A1/A2 对齐 EXP068 HyperGate 的 Train 排序 `PCG64(SeedSequence([seed,1,1,1,epoch]))`。A2 保留 EXP068 的建模、初始化、三个 gates、每任务 BCE logits 均值之和及原生 domain/task 辅助项（权重各 .1），Validation logits 转 FP32 后做一次 sigmoid，eval batch=512。A1 保留 M3oE 概率 BCE 的全批均值和 M3 eval batch=40960。在九个共享/域/任务专家的每个隐藏 ReLU 与六个塔的隐藏 ReLU 后加入 Dropout(.3)，位置在下一拼接或线性层前。STAR、skip、gate 和最终输出沿用 fixed1。原 fixed1 模型 1,614,254 个参数，dropout 无参数。

**Shadow。** 初始为 Online 参数和 buffers 的独立复制，后继每次 optimizer.step 后以 `shadow.mul_(rho).add_(online, alpha=1-rho)` 更新 FP32 参数，并复制 buffers。shadow 只读 Online，每轮在 eval/inference 模式评估，不消费训练随机数。用 `ema_equiv=.995**(49/1959)=.9998746303457241`、`ema_fast=.999`。按任务指定的 1959 计算衰减，包含尾批的实际更新数为 1960。

## 6. 关联源码与实现落点

工作树 `/home_new/xzf/kuairand_diagnosis_20261205`，基线 `19760952c2a9de67cb72eba1920a80140555a9ca`。新增执行与汇总模块放在 `experiments/kuairand_diagnosis_20261205/`。依赖通过本仓库历史 Git 对象定向提取或通过窄范围源码归档固定，不依赖旧工作树的未追踪副本。

| 身份 | 可定位的历史源 |
|---|---|
| EXP068 A2 | Git `9e682f3e3f608c7d63c2e9306b8657b16d822541` 下 `research_plans/26-11-03_overnight_AB/protocol.json`、`experiments/overnight_ab_20261103/{published_training,published_models,evaluation}.py`、`vendor/sota2526/{hypergate.py,sources.py,SOURCE_MANIFEST.json}`（后者相对于 EXP068 package） |
| RecStudio | `f08cca607e998e8be4c5e915a393346baffa71f6` 下 `recstudio/model/{init.py,module/ctr.py,module/layers.py,multitask/hypergate.py}`。这四个文件在 `/home/xzf/.cache/cct_20261130_v3/upstream/recstudio/` 的缓存 SHA-256 与 EXP068 `SOURCE_MANIFEST.json` 全部一致。缓存没有 .git，可用按四文件 SHA 验证的窄适配，保留原加载器组装与原始层实现。 |
| EXP069 B | Git `c8675ae2923c15b6965884b140b5b646690cd95e` 下 `experiments/gaussian_domain_coverage_20261104/{config,objectives,worker}.py`，实现提交 `de7947e01c49aaecbd9d438c5ef662de46cca8f9`。归档 source hash `c8c76da2cb644559ea1cdf69d56e75fef00ae1fb70e214529708a023884b096d`。 |
| fixed1／噪声／评估 | 当前仓库 `experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/` 的 `{views,protocol,objectives}.py` 与完整 `vendor_ga31/`（含 `{model,reference,metrics,protocol}.py`、`resolved_protocol.json`），已核对与 EXP069 同路径 Git blobs 一致。 |
| CUDA 噪声对照 | `/home/xzf/Code/phase0-3_three_directions_20261128/artifacts/three_directions_20261128/SOURCE_AUDIT.json` 的 `gaussian_first_draw_archived_replays` 中五条 KuaiRand 记录，EXP069 原 trace 来自 `research_reports/2026-11-04_gaussian_domain_coverage/raw_training_scalars.tar.gz`。 |

## 7. 实现要求与工期

- Loader 仅接受固定七个 Train/Validation 文件。每条轨迹记录源码、配置和数据身份、时间、设备与完整 epoch 记录。状态仅在进程或既有获准 RAM 设施中保存，落盘记录保存可重算的选点身份与标量。
- EXP068 `NEW_TRAINING_COST_SUMMARY.csv` 的 KuaiRand HyperGate 五种子 worker 合计 53,326.5 秒，均值 2.96 小时/轨迹。A2 以 14.81 小时串行 worker 加两条 shadow 开销预算。A1 缺同小批协议的测时，暂用 14.81 小时的同更新次数 HyperGate 代理，首个正式 epoch 后更新估计。EXP069 `COSTS.csv` 中对应附着前向的 G-D0/G-D02 合计分别 6,579.6 / 7,382.1 秒 worker（1.83 / 2.05 小时），B1/B2 假定同量级。四臂首估约 33.5 串行 worker 小时，双卡各持续完成一条等速轨迹对应约 17 小时，新增 shadow、启动间隙和实测并发争用另计。
- runner 先检查两处 stop controls 和 CUDA。各 GPU 根据当前实测独立准入，显存和功耗各低于 85%，主机 RAM 低于 90%，并执行本次启动规范的单卡并发显存与进程限制（准入前低于 8 GB，新增后最多 3 个进程）。每次启动或分配后重新测量，先 B 后 A。项目 Python 使用 `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python`。

## 8. 必需比较与复用门槛

- B0 Clean 从 Git `ffa3de067fcda5a1293af83a465d741e069493f1:research_reports/2026-11-06_ema_mechanism/VALIDATION_CURVES.csv` 导入（SHA-256 `d19ea38e233a12389515280b3d0dd0dd5f6c3487ca7f9e138119f233ea9171e7`）。筛选 `dataset=kuairand,objective=clean,readout_id∈{online,F}`，将 `F` 映射为 `fixed_ema`，`state_hash` 映射为 `model_hash`。同目录 `COSTS.csv` 按 dataset、objective、seed 取 `training_seconds`。EXP068 A0 的 500 行原始曲线与 EXP071 Clean 数值一致至 8.33e−17，EXP071 同时提供每轮状态哈希。
- B0 G-D0 从 Git `c8675ae2923c15b6965884b140b5b646690cd95e:research_reports/2026-11-04_gaussian_domain_coverage/VALIDATION_CURVES.csv` 导入（SHA-256 `ac62eb75319b066e25af906445966c5e69dcab61272a6eaa5f934579a6772a71`）。筛选 `arm=G-D0`，将 `estimator` 映射为读出。同目录 `COSTS.csv` 筛选 `arm=G-D0,cost_origin=new_training` 取按 seed 的 `training_seconds`。两个来源均将 `sample_weighted_cell_auc` 映射为 Traffic AUC，将 `pooled_task_mean_auc` 映射为 Pooled AUC。
- 独立核查确认 B0 十条均具备 1–50 轮、两个读出、完整六格 AUC/LL、Macro/Traffic/Pooled 和状态哈希。两组逐 seed×epoch 的初始模型、排序、更新次数均相同。按 2022–2026 排序，Clean Online/EMA 选点为 44/33、18/50、40/50、50/50、43/47，G-D0 为 21/25、31/44、41/43、37/38、37/50。复用验收核对数据和轨迹身份、全轮唯一性、E10/E50、选点及耗时。EXP068 的 250 条原 HyperGate Online Validation 作为 A2 身份核对。
- 主表包含所有读出。固定 EMA 主比较为 B1−Clean、B1−G-D0、B2−Clean、B2−B1。Online 同读出用于核对趋势。A2 的两条 EMA 分别减 A2 Online。A1 的 Online、ema_equiv、ema_fast 分别减 Clean fixed EMA、A2 Online。归因额外使用同读出 Clean Online→A1 Online→A2 Online，逐 seed 对每个 d0 格和 d0 域均分做加法拆解。若 EXP069 已有完整匹配的 G-D02 Validation，列出 B2 对同覆盖 attached 的差值供机制解释，仅复用归档。
- 全部比较在配对五种子内做差，以“新−参照”统一方向。AUC 正差计向上，LL 从新减旧并用负差表示改善。报告每臂 5-seed 均值、差均值、配对 SD (`ddof=1`)、\(\bar\Delta \pm 2.776445\,s_\Delta/\sqrt 5\)、AUC 正向种子数（严格 >0）及六格均差。以完整精度选择后再四舍五入。

## 9. 日志与零额外训练诊断

- 每个 arm×seed×estimator×epoch 一行。保留六格 AUC、LL、正例数、总行数，Macro AUC/LL、Traffic AUC、Pooled AUC、每域每任务汇总。Macro 为六格等权。Traffic 为按域人数加权的域内两任务 AUC 均值。Pooled 为每任务跨域合并样本先算 AUC，再对两任务平均。每条轨迹记录耗时（Train、Validation、总墙钟）、训练 objective、原始曝光、有效覆盖行数、更新次数、行序与模型哈希及所选轮次。
- 分别对每个读出严格最大化 Validation Macro AUC，精确并列取最早轮次。输出同轮 Macro LL、六格、Traffic 与 Pooled，以及 E10/selected/E50 的 5-seed 均值、选点范围和实测耗时。
- 对每个 seed 计算统一峰值 \(U=\max_e\mathrm{mean}_{d,t}(A_{dte})\)、域峰值 \(D=\mathrm{mean}_d\max_e\mathrm{mean}_t(A_{dte})\)、格峰值 \(C=\mathrm{mean}_{d,t}\max_e A_{dte}\)。三个层级都取最早精确并列峰值。报告两个配对上界差 D−U、C−U 及 C−D，六格峰值/轮次均值±SD、按域峰值/轮次和实际各 seed 峰值位置。保留这些 Validation 后验上界的含义。
- 交付可复用 `validation_epochs.csv`、`selected_summary.csv`、`paired_seed.csv`、`paired_summary.csv`、`asynchrony.csv`、阶段与耗时表、复用/运行 manifest 及四问诊断报告。归档只含源码、Validation 标量、身份和日志。

## 10. 独立 reviewer 验收

1. 对允许目录核对六个数组、schema、所有 Train/Validation 指纹、域总数与任务正例数。检查 CLI、loader 和 evaluator 的可达调用以及归档导入的 split 过滤，确认当前 Test 计数为 0。
2. 五种子 B 路径的首批同 EXP069 收据逐项核对键、global_step、原批行、d0 行、噪声 CUDA 哈希。B2 再核对 d2 的同键、行序与独立生成顺序。若存在需要归档噪声校验的不同 GPU 运行时，先验证同一运行时上的 pinned 源与 adapted 路径一致，再解释与历史哈希之间的差异。
3. 同模型、同批次、同噪声下，attached/detached 的扰动 forward 和 scalar loss 逐项相同。只取扰动项梯度时，B1/B2 的 EMBED grads 为空/零，上层保留原附着梯度，clean 项的 EMBED gradient 与原路径相同。每步检查一个 backward、一个 optimizer step、一个对应 EMA 更新。
4. A2 用原 adapter 和原配置构造，以短数值检查对比关闭/开启双 shadow 的 Online 参数、optimizer state、随机状态和训练排序。Shadow 的初值、两个衰减及第一步更新符合递推，不调用 backward 或 optimizer。检查 A1 dropout 的 15 个位置与 A2 小批顺序、学习率、wd、预算。短检查限于实现正确性。
5. 逐 seed 核对 50 个有效 epoch、B 的 2,450 次更新、A 的 98,000 次更新、每轨迹 100,306,600 次原始行曝光。测试并列最早的选择逻辑、Pooled 按任务定义与 \(U\le D\le C\) 的汇总不变量。完整的历史验证条目与新轨迹采用同一输出 schema。

## 11. 反证与结论规则

- **协议与差距。** 对每个 d0 格及域均分，原差距 A2 Online−Clean Online = 协议部分 A1 Online−Clean Online + 匹配后残差 A2 Online−A1 Online。若协议部分为非正或种子不稳，协议缩小差距的假设缺少支持。残差同时包含骨干与原生目标差异，报告其配对区间。
- **HyperGate EMA。** 对两条 decay 分别读出效应和区间。正区间支持稳定提升，均值附与 +.003–.005 的对照。上界低于 .003 排除目标量级。跨零区间保留不确定性，两条读出的同方向和种子一致性用于判断稳健程度。
- **共享 EMBED。** 先核实 G-D0−Clean 的 d1 两格是否下降。若出现下降，B1−G-D0 的两格需向上，且 B1−Clean 的残余差需接近或超过零，才能支持恢复。区间跨零保留不确定性，不将统计不显著视为伤害消除。d0 逐格报告收益和保留量，原收益均值大于零时可另报保留比例。B2 相对 Clean 三域及其六格报告协同或剩余代价。若 B1 的 d1 仍有稳定下降，或 d0 收益消失，分别削弱污染解释和上层足以保留收益的解释。
- **异步收敛。** 以 .003 作为预声明的候选规模参照，和 EMA 目标量级下界对齐。若 D−U 的区间上界低于 .003，按域选点空间不足以支持该量级。只有 C−U 较大时，细粒度空间主要位于域内任务间。若域上界稳定且达到候选规模，支持后续检验按域读出的可实现性。
