# 补充实验 DESIGN SPECIFICATION — Validation 最优选点达到训练上限时延长预算

2026-12-21，EXP094 的独立 epoch 延长子研究。依据用户补充任务。原 VA-HAT 195 轨迹、冻结和评价按原计划完成。独立补充代码和结果目录。

## 1. 研究问题

检查 R5、7R、R9、R10、本轮 VA-HAT、两数据集的正式发表基线和各轮直接参照，识别有限 epoch 预算是否截断最优选点。对具有早停机制且最优 checkpoint 等于最后完整 epoch 的轨迹，从相同初始条件重训，提高 epoch 上限 50，重复直到最佳选点早于末轮。量化该干预对 Validation、合法 Test 端点和既有关键比较的作用。

## 2. 假设

H1：部分早停轨迹在原预算末轮仍有更高 Validation 峰值，延长预算能观察到新的峰值和随后的非改进轮次。
H2：各模型受原预算截断的程度存在差异，补充结果可能改变五种子配对差和排名。Test AUC 与 LogLoss 的变化方向均由实际观察决定。

## 3. 变量和范围

唯一干预变量是训练 loop 的 epoch 上限。依据实际代码区分三类训练。

- P：具有基于 Validation 的 patience 提前终止机制，属于用户本次补充范围，即使原执行走 max-budget 分支。
- V：完整运行固定预算，独立选择最佳 Validation checkpoint，无 patience。原 R5/7R/R9/R10/本轮及 EXP068 统一预算模型为 V。默认完整清点边界，沿用原预算。若用户明确将此定义也纳入早停机制，启用 §5 的 V 分支。
- F：固定末轮、固定阶段或特定诊断端点。保留原端点含义；F 本身不触发最佳选点延长。
- 各正式 selected readout 原规则独立检查；任一合资格 readout 命中时每条训练轨迹只复跑一次。E10/E50 固定端点属于 F。若用户明确限定为 primary readout，以原注册 primary 为触发集合，同时保留全部 readout 的清点数据。
- 正式比较使用 2022–2026 五个 seed。每个组仅重跑触发 seed，同时核验和引用未触发的原 seed，得到完整五种子结果。R9 和 EXP088 中 seed2022-only 的原探索性筛查保持探索身份，补充数据仅为 Validation，保留原冻结 LR/HPO/operating point 与旧结果，单 seed 不作为正式性能裁定。不得用 Test 重挑候选。

## 4. 固定变量

模型、原配置、原始自然数据/标签/split/预处理/样本比例、原生训练步骤和 route/group、初始化、seed、RNG 顺序、batch 及完整尾批、优化器和 LR 调度、指标/选择目标、teacher/EMA/mask/图/原算法内增强与原生阶段。保持原 CUDA FP32 后端、threads、环境包版本。新独立环境预定 /home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python，实际检验 Python3.13.5/PyTorch2.9.0+cu126。原 DATA SHA256 为 ML f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4，KR a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f；核验 Train/Validation 身份及原 receipt。

特殊依赖 MPT-Rec 的 model.py:89：gradient reversal coefficient 的 progress=(batch_index+(epoch-1)*batch_size)/(config["max_epochs"]*batch_size)。原分母中的 max_epochs 为10。新增独立 loop 参数 epoch_limit，模型 config 继续保留10，该公式随额外 epoch 自然趋于1。保存原 schedule horizon、新 loop cap、每轮首末 GRL 剂量，保证 E1–E10 原剂量精确一致。其他 cap 派生训练 schedule 同样保持原数学形式。

## 5. 算法定义

对完整原轨迹设 cap=C，实际末轮 L，readout 集合 R。一般 f_r 取六格等权 Macro AUC 的最早最高点 b_r=min argmax_{1<=e<=L} (1/6) sum_{d,t} AUC_{r,d,t}^{val}(e)。旧合法 LL 选点、容差、选择起点和 domain-local score 执行各自产生该结果的原规则。原四轮及 EXP088/091/092/093 同步训练严格刷新 AUC，精确并列取最早，禁止按四舍五入数值选点。

必须以训练 manifest/完整 receipt 查证 L。只存 selected/E10/E50 的稀疏表用原终止证据确定 L；最大可见 epoch 不能代替 L。失败/校准/未完成/用户中断 receipt 不作为已完成。适用 P 或用户已纳入的 V 且 b_r=L=有效 C 时触发新上限 C'=C+50（10→60、20→70、50→100、实际自动扩展75→125）。

- 从原 seed 初始状态重放，在原 patience/min/strict comparator/调度下完成各 epoch。P 保留提前终止，若 b'_r=L' 且 L'=C'，再将 cap 加50，从原初态复跑；接受所有合资格 b'_r<L' 的第一次完整结果。用户条件不要求未经提高的完整 patience 轮数。无隐藏总轮数或 revision cap。
- V 仅在用户明确纳入后运行至新的 C'，使用原 f_r 保留完整曲线，直到各适用 b'<C'；保留原固定 E10/E50 真实比较。
- 逐域源诊断规则：域两任务 AUC 等权，从 E1 起累计10轮 patience，无 min20，严格刷新，patience 分支优先于 cap。patience 时返回 b，cap 时返回 H。原 b=H=50 的域在补充版用 cap100+，若原更长同源曲线已覆盖100以前首个 patience stop，则以完整可验证原曲线直接判定新的 H、b、r，不重复训练；若未覆盖，从相同初态独立域重放，核验全部原前缀再继续。原50-cap诊断保留，补充同时报告 b、H、r、分支。cap 时 r=H 但 b<H 的情况记录实际返回和区间最佳两语义，不因固定末轮返回触发另一次。
- 所有原正式 readout 在同一新轨迹上独立选点；mh_logit 始终用同一 epoch Fast/Slow 两状态及原 logits 合成，保留有序双 hash。补充端点取该新轨迹所有原 selected readout 的结果。
- 新轨迹在原 cap C 的可观察前缀也计算 b_prefix，比较历史 b、复跑 b_prefix 与最终 b'，分辨复跑波动和额外训练效果（若提前 patience 结束，前缀至真实终止）。只在用户停止或真实技术暂停时记录未完成，保留原子状态，不把截断轨迹登记为完成。

## 6. 原始数据覆盖与源路径

路径 W=/home_new/xzf/va_hat_20261220，P=/home/xzf/Code/phase0-3，B=/home/xzf/Code/othermodels/baselines_20261217，R=W/research_report/26-12-20。本轮研究上下文固定 W 的 origin/main 228cd7752754f248072c1793a46312aaaebc27e2。以下为只读 Validation/训练元数据核对，正式 CPU inventory 须逐键认证完整性。

### 6.1 R5、7R、R9、R10、本轮及直接参照

P/research_report/m3oe_{havat_r5_20261215,dsmh_cross_r7_20261215,hparam_search_r9_20261215,havat_hpo_test_r10_20261216}/tables/validation_epochs.csv、endpoints.csv（R10 validation_selected.csv）、trajectory_costs.csv 与所属 runs/ complete receipt。对应 W/experiments/<round>/worker.py、provenance.py；R10 selection.py。R5/7R/R9 的 baseline.best_by_readout 使用 (macro_auc,-epoch)，worker 完成全50；R10 BestStates 严格刷新。本轮 worker.py 遍历 p.EPOCHS，selection.py 同法。均 V。

| 原范围 | Validation 覆盖 | E50 边界 readout / 轨迹 |
|---|---|---|
| R5 | 3000 rows，60 selected readouts，25 trajectories incl15 references | 4 / 3 |
| 7R | 6780 rows，155 readouts，含20稀疏历史组，25条新轨迹 | 4 / 3，R5 重复参照 |
| R9 | 7206 rows，28新配置 seed2022×5读出，6历史参照 | 24 / 10 |
| R10 | 8750 rows，35轨迹×5读出 | 26 / 11 |
| 本轮 | 完整目标29250 rows，195×3 readouts | 原全部195份 validation_frozen 与 epoch JSON 完成后盘点 |

边界名单如下。

- R5/7R 共用 KR S2_M3_WD 2024/2026 Fast，M3_HAPSC_NAT 2025 Online/Fast。R5 两自有臂无边界，7R 六组中的新训练无边界。源 /home_new/xzf/kuairand_diagnosis_20261205/research_report/{kuairand_step2_20261207,kuairand_diagnosis_20261205}/runs/，P/research_report/m3oe_hapsc_20261214/runs/。前者源 worker.py/train.py，后者 worker.py 均全50.
- R9 seed2022 ML A00_HAVAT_005 (5/5 readouts)、A00_HAVAT_010 (Teacher)、WD_1E3 (Fast/Teacher/Slow/MH)；KR EPS_004 (Fast/Teacher/Slow/MH)、EPS_007 (Slow)、LAM_200 (Slow/MH)、ASAM_0005 (Fast/Teacher/Slow/MH)、PGD2_010 (Slow)、SYM_HIST_010 (Slow)、EPS_013 (Teacher)。
- R10 KR_R5_DEFAULT 2023 (Slow/MH)、KR_RHO_T_9998 2023/2025/2026 (Slow)；ML_LAM_200 2023 (Slow/Teacher/MH)、2024 (Slow)，ML_A00_HAVAT_005 2022 (5/5)、2023 (Slow/Teacher/MH)、2024/2025 (Fast/Slow/Teacher/MH)、2026 (Teacher)。

7R 的 ML A00/M3OE_FIXED1_ADAPTED/HYPERGATE/AUTOIFS 稀疏参照源 P/artifacts/conditional_history_shared_update_20261122/S5/endpoints.csv、P/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv（SHA eb260009b1172f3fb4ed25a12cc1836c06a1ffb24bf583cea1e7e08de4943fce）、research_reports/2026-11-03_mdmt_five_seed_completion/endpoints.csv；验证全曲线可查 /home/xzf/Code/phase0-3_overnight_ab/research_reports/2026-11-03_overnight_AB/VALIDATION_CURVES.csv.zst。EXP068 正式 M3oE、HG、AutoIFS、A00 为 V，原 DESIGN_SPECIFICATION 明确无早停，experiments/overnight_ab_20261103/published_training.py completed_final==50。ML 各正式选点无E50；KR A0 Online2025、fixed_ema 2023/2024/2025 命中，HyperGate/AutoIFS 无命中。额外历史比较 C_MIX fixed_ema KR2026、CP KR2024 有边界，按 estimator 确认；P01/Gaussian 非末轮。R10 所引 EXP080 A21/A22 fixed_ema（S5/endpoints.csv 按 selected 和 region/metric 去重）A22 KR2024 有边界，A21 无；均固定50。EXP085/086 为 R5 参照。旧 SOTA 非同协议 experiments/mdmt_sota_baselines_2526/training.py 的 HyperGate max1000/patience10、AutoIFS reuse max50/patience1，旧 LL 选择，P/research_reports/mdmt_baselines_2526/FINAL_REPORT.md L97–104 两模型双数据20记录无末轮峰值。保留独立协议身份。

### 6.2 发表基线与协议诊断

EXP088 官方 CUDA 70条，B/experiments/published_models_20261215/。B/research_report/published_models_20261215/raw/<model>/<dataset>/{CONFIGURATION_FROZEN.json,seed_YYYY.json,seed_YYYY_attempts/*/SELECTION_FROZEN.json,events.jsonl}；只提取 fit/validation/selection/backend/config/source metadata，核对 canonical attempt 的 fit_complete+validation。14组各两 LR seed2022，额外14 losing fit 保持原探索性。原 CPU 版本和失败替换保留身份，MGOE GPU/CPU variants 单独检查来源，禁止算作重复正式 seed。实际 P 配置如下。

| 模型 | cap/min/patience | 正式触发 |
|---|---|---|
| MGOE | 10/4/5 | 0 |
| MMFI | 25/4/5 | 0 |
| MPT-Rec | 10/5/3 | KR 2022/23/25/26，ML 全五 |
| STEM | 20/4/3 | 0 |
| HiNet | 20/4/3 | 0 |
| SDSP | 20/7/4 | KR 2022/24/25 |
| AREAD | 20/4/3 | KR 2026 |

总13个主端点触发。冻结 LR MPT-Rec=.001、SDSP KR=.001、AREAD KR=.0005。3个 losing 探索候选另触发：HiNet KR2022 lr=.0001 (E20)、MPT-Rec KR/ML2022 lr=.0001 (E10)。核验相应 fit_complete 并独立 Validation-only 延长。旧冻结 LR 不随此次改变。

EXP091 B/experiments/published_models_20261217/runner.py:344–373，MMoE/PLE/STAR/MultiFS 同步 min20/patience10/cap50，E50 best 时自动延长75。B/research_report/published_models_20261217/raw/<model>/<dataset>/CONFIGURATION_FROZEN.json candidates[].seeds[] 共130（MMoE40 PLE40 STAR20 MultiFS30），包括 winner 和其他候选，均 selection.epoch<last_epoch。

EXP092 B/experiments/ple_recheck_20261218/runner.py:134–146，同政策，B/research_report/ple_recheck_20261218/raw/PLE/<dataset>/CONFIGURATION_FROZEN.json 两数据各R1/R2五seed共20，无命中。C1–C4来自EXP091按精确身份引用。保留两轮冻结的 winner。本节所有已批准候选池的统计都只取合法 Validation。

EXP093 B/experiments/ple_protocol_20261218/runner.py:289–342，min20/patience10/50→75；B/research_report/ple_protocol_20261218/raw/<dataset>/<arm>/<model>/{CONFIGURATION_FROZEN.json,seed_YYYY.json}，120种子轨迹，无末轮峰。具不同 population/对齐变体，保持原诊断 scope。
逐域 source-stop 诊断 B/experiments/ple_domain_stop_20261218/{history.py,replay.py}，B/research_report/ple_protocol_20261218/domain_stop/analysis/coverage.csv、domain_stop/raw/coverage/*/COVERAGE.json 和每域 attempt_*/RESULT.json。120域，106 patience、14 cap；8个 b=H=50，KR S arm d2，PLE2022/23/25/26、MMoE2022/23/24/26。按 §5 执行八域 +50，Validation-only，先核原更长 L=60/64 曲线能否覆盖新首个源 patience stop，充分覆盖时直接复用，否则独立域重放。其他6个 cap-return r=H 而 b<H 不触发。只读原 accepted Validation curve 初步复算：MMoE 2023 原 L64 足以确定新 cap100 下首次 patience 停止 H64，b=r54，可直接复用；其余7域需补跑（PLE 2022 L50/b50、2023 L60/b56、2025 L64/b62、2026 L60/b60；MMoE 2022 L50/b50、2024 L60/b56、2026 L50/b50），原较长曲线均未覆盖10次连续未改善。正式 inventory 独立复核这一映射。

### 6.3 复用身份

每行的原 source study/config/readout/seed/reference role 映射唯一轨迹。以数据、原配置、初始化、训练核、顺序、全部可用 state hash/Validation 证据验证重复训练；相同 arm 名不足以合并。R5→7R 共用直接复制参照合并；R9/R10/current A5跨版本 source hash 不同，必须认证真实训练和评价轨迹/前缀及扩展行为等价才合并。当前 VA-HAT 195 完成前只报告 progress；中途最大不可视为边界。

## 7. 实现模块和接口

新增 W/experiments/va_hat_epoch_20261221 与 R/epoch_extension。历史 W/P/B 源码及当前 runner 不改写。各 coder 所有权明确。

A（inventory/domain）：inventory.py 仅加载白名单 Validation 和 train metadata，输出逐来源 endpoint、唯一 trigger roster、去重、scope、缺失及 hash。domain_worker.py 复用 B/experiments/ple_domain_stop_20261218/replay.py 的独立域 model/init/data/训练、history.py SourceStop 规则，cap 可参数化。输入 unique key、cap、output、device；先能否从原已验证更长曲线得出完整停止，再按设计重放；输出统一完成 receipt 和可核验全曲线标量。无 Test 状态持有或访问。按原120域覆盖及八个边界键复核。

B（baseline worker/data）：baseline_worker.py 接收 model/dataset/seed/frozen LR/role/cap/output/RAM channel/device，返回逐 epoch train/Validation events、完成 receipt、原生相应选点 RAM state。引用 B/experiments/published_models_20261215/runner.py 的 Selection、build_members、batches、train_epoch、evaluate、decay_lr，保留 Member.random_state、route_seed=seed+100000*index、同步训练所有 route 后评价及 plateau、patience。旧完整入口伴随 Test 与权重写入，新增 wrapper 调训练子函数。recovery.py 的状态/排序只读用于实际来源核验，相同 CUDA/recovery 语义；模型、优化器/RNG不写磁盘。MPT-Rec 按 §4 固定 schedule horizon=10。HiNet losing 参照其 run.py。模型 source_sha、import closure、环境、原实际后端与配置均认证，旧绝对路径依据归档相对位置和 SHA 映射。

原 data.Population constructor 创建 cache 时可能物化所有角色，包括 Test。新增 data_adapter.py 使用原 Train/Val cache fingerprint 或原 EXP068 Train/Validation-only loader，精确复用原 features/encoder/scaler/train_ids/val_ids/source_sha/data_identity 和 Packed/route 布局。未冻结前只 materialize 原 Train/Validation，禁止新打开 Test 数组/生成含 Test 的 cache/调用旧 Test 人口 materialization。原始 CSV 合法哈希、Train-only encoder 及切分角色可以核验，原 encoder/token order、label、row-id/array fingerprint 与所有原训练输入一致。数据身份缺失时列阻塞并核对原 receipt，不以新 split 替代。

SDSP 复用 SDSP/native.py 原 fit 的 build_members/train_epoch/after_validation/routing/eval。每轮先全 route train，后 validate scoring mask，后 after_validation 更新 continuation state，再用原 tracker 保存 scoring mask 对应模型。保留原 quota、真实样本、mask/prototype/controller/phase，记录选点 mask 和有序 state digest。若 CUDA 非确定差异，记录原与新全精度前缀/最早偏离、mask、RNG、数据和状态差异并按下述审查。
AREAD 保留 AREAD/run.py native hooks、training.py 原预训/掩码/候选/增强、augmentation.resolve_train_items 使用原 Train item 投影与 raw hash，KR 原 graph source /home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data 已存在；训练前核验原自然 Train identity 与 graph receipt。只选取 Train rows 对应 item，保持原方法内增强规则、原生阶段计数和时序。新增 wrapper 避开完整入口的 Test/写 state 路径。

C（supervisor/selection/tables）：selection.py、dispatch.py、test_evaluation.py、build_tables.py、check.py。接 inventory certified manifest，按合资格 key 逐次提交 cap，统一 receipt 校验，独立 RAM transfer（有序 route/role 数组及 state digest，验证 deposit/readback），预算循环、停止控制，冻结等。支持所有原成员状态及必要 buffer/nonpersistent identity。Test 接口独立授权，优先认证精确历史状态复用。表聚合按原正式和探索性 scope。

D（仅用户确认 V 分支时）：round_worker.py 按不同原 round worker/profile 复用该轮实际模型、损失、EMA、评价和诊断；扩展 loop cap，历史 E1–E50 init/order/epoch hash 与 counters 仍核对，新增 E51+ 依原公式计算，配置 expected updates 以新 cap 推导。A00 持有相同 dedicated CPU Generator(seed+11000)，每轮恰一次 randperm；R5原概率核、R7/R10/current routed logits 与 warmup 切换依原源码。R9 单 seed 仅 Validation。冻结前原 HPO 胜者固定。

前缀一致性：每次扩展重放比较历史可获得完整前缀的 train/Validation、state hash、row order、update counts、LR和 GRL、mask及native stages。若有差异先排查版本、配置、数据、RNG、route/backend、状态。历史只保存有限 hash 时注明能验证的实际 coverage。可证实 CUDA 数值非确定性须由独立 reviewer 认定，记录最早偏离、原与新 prefix 差、真实新状态模型 hash，作为同协议新轨迹；相近数值不可声称精确身份。新真实选点按 §5 判定。只有完全相同 data/state/epoch/readout/eval 身份才允许复用已评估端点。

### 7.1 前台资源调度

CPU inventory/实现/review 可在现有训练时进行。补充验证训练由当前会话专属前台 runner 监督；主195进入尾部、195键全部在跑或完成、主队列无待派发/失败重试/未解决 worker/未完成启动、两方调度状态稳定时，可在空闲 GPU 上提前进入补充 Validation。仅在主监督明确发出准入移交/共享物理容量核对后启动，双方实时共享 GPU PID/实际进程 residency 和 host RAM 账目，避免同卡同时准入与潜在启动争用。主队列恢复待启动时，停止补充新准入，维护实时安全和现有进程；当前主 Test /补充 Test 无重叠。检查两 workspace stop control 和实际 CUDA 可用性。
每 GPU 独立当前显存和功耗均<85%，当前主机RAM<90%即允许启动；当前会话已发生真实 OOM，所以再查实际 CUDA 可用物理容量（非预计85%），全进程 NVML residency 而非 allocator alone。历史测量参考 B/research_report/published_models_20261215/raw/resources/EXP088_supplement_resources_20261216.jsonl（AREAD KR534 MiB、SDSP KR398、HiNet KR712），gpu_replay/{samples,launches}.jsonl 与 memory_calibration.tsv MPT-Rec ML398/KR516；B/research_report/ple_protocol_20261218/domain_stop/resources/device-samples.jsonl KR d2 MMoE412/PLE484 MiB（核对S几何）；确认测量来源、实际设备和阶段完整性，必要时按首个真正触发任务在空卡测量 full-process residency 与 context overhead，沿实际 epoch/native stages 更新分组。考虑活跃进程实际测得的可增长物理需求与待启动 worker 的实测 residency，启动与首次 allocation 后逐卡重采样。pending allocation protection 可用；无固定 worker 数、旧8GiB cap 或预计功耗/显存加入85%阈值。原 batch 不降低，真实OOM重新核实 fit 与重试。记录每卡每PID、实际 peak、墙钟/进程小时、RAM custody，维持已有 guardian、环境和 source identity。两独立 coder/reviewer/runner 交接遵循原会话要求。

### 7.2 Test 与 RAM

原195科学计划照常冻结和执行原授权。补充 scope 的新选择仅从 Validation 作出。R5/7R/R9、EXP088 losing、EXP093逐域以及原 Validation-only 配置保持 Validation-only。本次操作者已明确按 g_start 授权补充的正式预登记 baseline Test 端点一次评价；必须在原195训练与原冻结/Test流程完整结束释放后、补充 roster 全部选择冻结且实际 selected RAM readback hash 验证后，用本版独立 one-shot claim 执行。原授权独占文件不得替代新授权。旧已评价状态禁止重复推理。若后续用户授权 V，则 R10/当前正式新状态遵从相应明确 Test 授权，Test-only historical scalar 不参与新选择。
新冻结之前只接收 Train/Validation 数据和旧 selection metadata，候选、预算均不读取 Test 指标。冻结后才连接原标量 Test receipt。相同 dataset/split/data/model state hash/epoch/readout/eval kernel/指标身份（含所有 route、组合状态角色、SDSP scoring mask、AREAD selected restoration）可直接引用原完整端点，推理0次；否则仅对新冻结的选点执行一次原合法自然 Test 推理，按原 evaluator、batch、encoder 与 Test role 校验。保存实际新 inference count 与历史引用/同状态 alias。所有必要的 model 状态只存 supervised CPU RAM，训练结束经 digest verified/readback，清理 GPU 及 RAM 状态。无权重文件和新 Test array 预生成。

## 8. 必要对照

不增加新 architecture/超参或无关机制消融。原历史 vs 新同配置 prefix 比较 Validation 数值复现影响，prefix vs 延长后比较预算作用。正式五 seed 以新结果与原未触发端点组成完整表，按 seed 配对，重算既有主指标/LL及原报告注册的比较；原报告完整保留。阶段图展示原 cap，与新选点和 last 对照。单 seed 与逐域诊断各按原 scope 记录。若 V 授权，沿原研究 A0–A8、2×2 effects 及所有预登记 primary comparisons，在相同原模型/参数条件评价已完成的新五 seed；保持原冻结 HPO/主要 oper. point。

## 9. 记录与交付

inventory.csv（原来源、scope、role、dataset、config、seed、readout、P/V/F、selection/tie、cap、actual L、b、stop reason、coverage、trigger、evidence/source/data/config/init/trajectory/model hashes）；trigger_manifest.json（unique key+aliases、原候选映射、每条 cap 路径及 scope）；inventory_review.md。
逐 attempt manifest、全 epoch Validation 六格 AUC/LL、Macro/Traffic/Pooled/domain/task/support/positive counts、train BCE/objective、原生阶段、state/route/mask hashes、row-order/optimizer updates、GRL/LR、原cap/schedule cap/current cap/actual L/b、stop reason、资源与成本、技术失败与重试；prefix_parity.json 记录实际可核验前缀和不一致原因。
validation_selected.csv、extension_path.csv、selected_summary.csv、paired_seed.csv、paired_summary.csv、availability.json，五 seed mean、sample SD、配对95% t 区间(2.776445×SD/√5)、胜负数。原历史、新 prefix、扩展后差值保留，AUC/LL独立，域规模、基线困难度、样本支持、标签比例与训练阶段完整。授权后 VALIDATION_SELECTION_FROZEN.json、RAM readback receipt、TEST_ACCESS.json、test_selected.csv（新推理/精确复用/alias），未授权保持 Test sealed。诊断不生成 Test 输出。REPORT.md、coder implementation report、独立 reviewer verdict、runner raw report、主研究分析与独立科研复核。

## 10. Reviewer acceptance criteria

- CPU inventory 完整核对指定轮次/full validation 与直接参照，EXP088 70正式+14 losing、EXP091 130、EXP092 20、EXP093同步120及域120；真实 L 来自原完成 receipt；无 sparse/末轮误报；source/role/seed/tie/配置及训练机制可追溯。
- 适用范围与用户解释冻结。默认 P，V 全审计不补跑；13个主端点、3探索候选、8逐域诊断（预期7实际补跑+1完整曲线精确复用）必须对应独立键与正确 scope。所有合资格触发均进入 manifest。五种子正式数据完整，未扩展端点真实可核验。
- 仅 loop cap +50，保持 MPT GRL 分母10、SDSP scoring/continuation、AREAD native hooks/item identity、所有原生训练/RNG/route/data、原 config，保存前缀及真实终点。读出独立/共享一次轨迹。固定阶段及原冻结候选不改。
- 轻量 CPU 检查严格并列、min/patience、末轮判定、50→100/75→125重复、sparse、scope/domain-stop次序、五 seed 聚合、Test gate 与原数据分区隔离。未冻结不 materialize Test；无模型权重/optimizer checkpoint 文件；合成检查不访问真实 Test。
- 独立 coder/reviewer，审定完整前缀重放差异与数据 adapter。通过 PASS/PASS WITH FIXES 且实际阻塞已修复后运行。独立 GPU 当前85%/85%与RAM90%、真实物理 fit，原 batch，安全处理停止与失败；无主195干扰。
- 补充最终完成条件为所有适用最佳点严格早于完整末轮（或原已非末轮），每个正式组完整五 seed。正式新 Test 须独立冻结/授权/真实RAM readback/一次性推理或完整精确历史复用。Validation-only Test访问0。

## 11. 证伪条件

H1 的经验反例包括同配置延长训练没有新的 Validation 峰值、原末轮现象源于非完整记录/复跑非确定性、新曲线在原预算内峰值已出现。报告实际差异与原前缀。Validation提高后 Test不提高、AUC/LL方向不同均保留。
H2 的反例为原主要比较和排名在新完整五种子配对下保持稳定，不确定性覆盖变化。支持 H2 要求可观察的预算作用跨 seed 一致，并能和真实 prefix/replay 波动区分。域规模或困难度的解释按实际配对、标签率及阶段数据裁定，使用 STRONG/MEDIUM/WEAK 证据等级。
