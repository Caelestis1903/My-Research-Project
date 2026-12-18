# EXP093 补充设计：逐域源 callback 停止与返回状态诊断

## 1. 研究问题

在 EXP093 的已固定源人口及模型配方内，采用公开源码的逐域 Validation AUC 停止规则时，PLE 与 MMoE 的各格及整体 Validation AUC、LogLoss 和两模型相对差值改变多少？停止触发时的峰值恢复、到达上限时的末轮返回，以及同步选点和源式逐域选点，分别贡献多少变化？

直接接续 [EXP093 DESIGN](../ple_protocol_20261218/DESIGN.md) 的 H4/H5、§3–4 及 §11。在原曲线上观察到的选中轮与末轮之间的变化构成开展本补充诊断的依据。例如 ML E 的 PLE−MMoE Validation LogLoss 差值由选中轮移到末轮的配对均值变化为 +0.081265（五 seed 同向）。KR S 的各域峰值时间明显错开，部分同步轨迹触发 E50 延长。原曲线在一些域于源 callback 作出停止决定之前已经结束。由此预先固定源规则，并补齐确定该规则所必需的逐域历史。

## 2. 假设及源码依据

- H4a：同步 Macro AUC 选点与逐域 callback 返回状态的差异，能导致显著的 PLE 相对 MMoE 表现变化，尤其是 LogLoss。竞争解释是两模型同幅变化、仅任意末轮造成差值变化、或源规则改变幅度不足。
- H4b：callback 的 patience 恢复与 cap 时保留末轮这两种返回行为，会使训练阶段效应随模型、数据集、域和配方而异。区分每域实际触发分支和该域源停止区间内最佳 AUC。
- H4c：KR S 的 E50 延长和同步选点可能对相对差值产生独立贡献。在预定配方及 Validation 支持不变时比较 E50 截断的同步选点与原同步选点。

[M3oE §3.2](https://arxiv.org/pdf/2404.18465v3) 的 MTL 为每域独立双任务模型。官方固定提交 `1b30217477836cac8f9bb68329a91e1c805aa4f5` 的 [run_movielens.py](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py) 默认 epoch=50，CTRTrainer patience=10。[CTRTrainer.fit](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/trainers/ctr_trainer.py) 每轮验证，向 [EarlyStopper](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/basic/callback.py) 传入各域任务 AUC 平均值，仅在 callback 返回 True 时 load_state_dict(best_weights) 后 break，循环自然结束时保存当前状态。EarlyStopper 初始化 best_auc=0、trial_counter=0，以严格大于判断改善，第十个连续未改善轮次触发停止，没有 min_epochs。

项目本地历史提交 `228cd7752754f248072c1793a46312aaaebc27e2:m3oe/examples/run_kuaishou.py` 同样为按域参数分别训练、epoch=50、patience=10。用户确认 KR 原 CSV 获得自作者，作者 PLE 专用入口仍缺失。因此本补充设计识别将公开停止与返回状态规则施加于 EXP093 固定训练轨迹的作用，论文实际 PLE callback 使用情况有待作者脚本核验。

## 3. 变化变量与预固定矩阵

| 数据集 | arm | 模型及 seed |
| --- | --- | --- |
| MovieLens | E、S | PLE、MMoE，各 2022、2023、2024、2025、2026 |
| KuaiRand | A、S | PLE、MMoE，各 2022、2023、2024、2025、2026 |

4 个 population/arm × 2 模型 × 5 seed × 3 域 = 120 个现有域历史，来自 40 条 EXP093 轨迹。逐域检查原历史覆盖度，按 §5 的同一规则确定所有补跑对象。原曲线足以确定源返回状态时直接使用原数表。原曲线未覆盖源停止决定时只重放该固定域。四 seed（2022–2025）敏感性结果直接由完整五 seed 表抽取。

唯一变化是 Validation 选点的聚合范围、停止规则和返回状态。新结果为本补充设计的 Validation 聚合诊断。EXP093 的组选择、预算审查、原端点资格及授权沿用原冻结记录。

## 4. 固定变量

- 固定 EXP093 训练源提交 `79bd289f9b27504a4a6aa59caf99ecfe99846f33`，其矩阵、各模型及 arm 的完整 config、数据文件与角色、物理域与任务、字段词表、编码、初始化、损失、模型结构和优化路径均从原收据取得。主矩阵 ML PLE R1、ML MMoE C1、KR 两模型 C4；S 使用各自固定公开一般配方，具体值由原 config_for 生成。
- 每个域的独立 route_seed = seed + 100000*d，保留物理 route/domain=d、task=None、2 个任务，CPU shuffle generator、Python/NumPy/Torch CPU 及目标 CUDA RNG、原 Adam 状态演化、自然尾批、同一 FP32 backend、无放回完整 Train 行。
- 相同 Train/Validation 行序、计数、数组指纹及模型字段次序。E/S 为 ML 源人口，A/S 为 KR 作者数据人口。沿用原批准的只读预处理缓存及 S 的 base_arm 映射。仅加载本次域的 Train/Validation 数据和源人口身份元数据。
- Validation 每轮使用一次 sigmoid 和 EXP093 独立二元 AUC/LogLoss 计分，评估完整域两任务。全部比较使用同一人口和对应 epoch 记录，参数和计分语义固定。六格 Macro 等权（AUC 保留 EXP093 的 math.fsum 聚合方法）。选择只涉及 AUC。域大小和困难度分别记录。
- 设计、代码、运行、结果各属 EXP093 的独立补充目录。整个补充过程只访问 Train/Validation 范围；原 Test 文件、标签、预测、授权入口及原组运行文件均处于补充入口的读取和写入范围之外。原正式结果和选中 RAM 状态由 EXP093 原流程使用。

## 5. 数学定义及必要比较

对固定数据集、arm、model、seed 的第 d 域，记第 e 轮的验证任务 AUC 为 a_{dt}(e)，LogLoss 为 l_{dt}(e)。

\[
A_d(e)=\tfrac12\sum_{t=0}^{1}a_{dt}(e),\qquad
A(e)=\tfrac16\sum_{d=0}^{2}\sum_{t=0}^{1}a_{dt}(e).
\]

原曲线长为 L，原同步选点为 \(e_{\rm sync}=\min\arg\max_{1\le e\le L} A(e)\)。原 selected 与 last 的六格数值从原冻结 seed 记录直接读取。

### 5.1 逐域源停止

各域从 e=1 独立运行逻辑。设最佳值 B=0，最佳轮 b 未定义，连续未改善次数 w=0。

1. 若 A_d(e)>B，则 B=A_d(e)，b=e，w=0。
2. 否则 w←w+1，若 w=10 则本轮 callback 触发停止，H=e，返回轮 r=b。相等视为未改善。
3. 若本轮没有触发停止且 e=50，则 H=50，返回轮 r=50。
4. 否则进入下一轮。e=50 同时是第十个未改善轮时，步骤 2 优先，返回最佳轮。AUC 必须有定义且有限；若源逻辑需恢复而 b 未定义，报告该历史不可用及实际原因。

H 为源规则完整可观察的训练区间终点，r 为其返回状态轮次，b 为该区间内最早严格最高 AUC 轮次。源规则从 E1 即可能累计未改善，最多训练 50 轮，采用实际 callback 触发次序。训练的每轮演化固定沿用 EXP093。

### 5.2 原曲线覆盖与唯一补跑条件

按 5.1 从原曲线 E1 至 min(L,50) 依次处理。如果已触发 patience 或到达 E50，则 H、r、b 及对应任务指标均可从现有曲线得到。即使原曲线有后续轮，也在首次源停止处结束。每域独立判定。

如果在 min(L,50) 既未触发 patience 又未到达 E50，该域历史右删失。只对这种域从相同初态重新训练，并以 5.1 的首次终止决定结束。原同步训练至 L 的全部 prefix 必须通过 §7 的同源复算检查，之后继续至 H。每域仅补足一次有效轨迹，实际错误及身份不匹配的重试单独记录。源 horizon 已可观测的域不重放；不可观测且无法重现的域记未完成。所有 120 个域的覆盖分类及重放任务表在补跑前由同一无指标目标筛选的算法生成，各已冻结组可依次进入，不等待其他组的 Test 端点。每组五 seed 冻结后统计其完整 15 域；判定只用截至源 horizon 的 AUC。

### 5.3 返回状态和消融

每个 seed、模型及 arm 的原生 Validation 固定形成下表。逐域的两任务使用同一个返回轮，跨域聚合六格等权。任何一个域缺失时，依赖该域的六格结果记 NA，保留可用格及实际覆盖。

| 端点 | 第 d 域评价轮 | 作用 |
| --- | --- | --- |
| 原同步选中 | e_sync | 原 EXP093 参照 |
| 原同步末轮 | L | 任意末轮阶段对照 |
| 逐域源实际返回 | r_d | 主要诊断 |
| 逐域源区间最佳 | b_d | 每域始终恢复 AUC 最佳的消融 |
| 逐域源区间末轮 | H_d | 相同源停止区间直接返回末轮的消融 |

记录三种逐域端点的 epoch、每格 AUC/LogLoss、训练 BCE 及累计步数，同时报告 H_d、b_d、r_d、停止分支、未改善次数、观察或补跑来源。H_d=50 且未触发 patience 时，实际返回与区间末轮重合；patience 触发时，实际返回与区间最佳重合。使用已记录同轮指标即可获得对应模式的数值，无需重新推理或恢复持久化状态。

KR S 额外从原同步曲线前 min(L,50) 轮提取最早最高同步 AUC 轮及对应六格，作为原同步规则保持 min=20、patience=10 且 cap=50 的选点敏感性。若 L<50，且原同步 patience 已触发，则该截断协议的停止与选点已确定。另记录 E50 实际末轮（仅当原同步曲线覆盖 E50 时）及原延长后选中/末轮。比较逐域源实际返回、同步 cap50 选中、原同步选中及末轮，分辨 E50 延长的作用。不为 E50 末轮敏感性补跑超出源实际 H_d 的历史。

### 5.4 配对量

记某端点 k、指标 m 的同模型同 seed 六格/域/任务/Macro 表现为 Y_{model,s}^{k}，原同步选中为 sync，定义

\[
D_{model,s}^{k}=Y_{model,s}^{k}-Y_{model,s}^{sync},\quad
C_s^k=Y_{PLE,s}^{k}-Y_{MMoE,s}^{k},\quad
I_s^k=C_s^k-C_s^{sync}=D_{PLE,s}^k-D_{MMoE,s}^k.
\]

主配对为逐域源实际返回减原同步选中。分别计算三个逐域端点、原同步末轮及 KR S 的同步 cap50 敏感性所对应的模型内变化 D、模型差 C、双重差 I。额外给出实际返回减源区间最佳、实际返回减源区间末轮的同 seed 差值，定位恢复与 cap 返回的贡献。每模型的 S 相对其 E/A 配对参照也在真实源端点及原同步端点上计算 C 的变化，以检验固定配方与停止规则交互。所有统计使用 Validation 的等权六格及原物理域/任务分层。

## 6. 受影响模块与路径

新增 `experiments/ple_domain_stop_20261218/`，本文件固定设计，补充入口和必要的薄逻辑由 coder 实现。复用下列原文件中的实际依赖：

- `experiments/ple_protocol_20261218/runner.py` 的 config_for、SourcePLE、SourceMMoE、PhysicalPacked、原 build_members 的单域构建语义、score_split 的预测语义。
- `experiments/ple_protocol_20261218/population.py` 的 Population 及按域按角色的 _role_array（使用现成数组校验和 base_arm 解析）。
- `experiments/published_models_20261217/runner.py` 的 train_epoch、member_identity、optimizer_settings、state_digests。
- `experiments/published_models_20261215/runner.py` 的 Member、batches、logits、backend；`published_models_20261215/data.py` 的 exp068.metrics、state_digest、JSON IO 等现有工具和实际依赖。

原 EXP093 目录的 source_receipt 会扫描本目录下的代码和配置，并校验历史依赖；新增实现位于同级独立目录以保持原文件收据有效。补充日志根为 `research_report/ple_protocol_20261218/domain_stop/raw/`，统计输出为 `research_report/ple_protocol_20261218/domain_stop/analysis/`。原 24 个组目录为只读输入，代码及数据缓存路径独立于诊断输出路径。

## 7. 实现要求

### 7.1 参数、来源及原冻结记录

固定矩阵、种子、50/10 源规则和原提交由补充入口读取或定义，验证与本设计一致。每个入选组从原 `SOURCE.json`、`POPULATION.json`、`CONFIGURATION_FROZEN.json`、五个 `seed_<seed>.json` 取得冻结身份，按原 freeze 中的 seed_file_sha256 核对各 seed 文件，核对 dataset/arm/model/seeds/config、selection/state digest、曲线完整及连续轮次、由原曲线复算的最早最佳同步选点与末轮。原 seed 冻结记录和完成文件足以确定历史，无需读取 Test 文件或归档测试结果。原日志若用于硬件或 peak hashes 验证，仅顺序读取 start 及 fit_start、epoch、validation_peak、fit_complete 等原 Validation 前缀，在 configuration_frozen 事件处结束读取。

缓存复用 `/home_new/xzf/ple_protocol_20261218_run/checked_cache`，审批来源为 `/home_new/xzf/ple_protocol_20261218_run/preflight/POPULATION_APPROVED.json`。校验原 PREPARATION.json 中 source 收据内部 digest、原记录 repository_commit=79bd289f、原 source.files 的每个文件 hash 及 explicit_config hash（历史收据列出的归档文件仅计算完整性 hash，不解析其内容）；核验原冻结组收据与原 preparation 完全相符。重新获取原 raw_data_identity 并与 preparation.inputs 对照，仅 stat 原输入。核验 AUDIT.json hash 等于 preparation.audit_sha256 和批准记录 audit_sha256，且批准 source_commit 匹配原训练源。人口 manifest 经原 Population 构造校验，并与原组 POPULATION.json 及冻结 population 一致；Train/Validation 数组按 manifest 校验，S 正确解析 base_arm。

补充提交的 HEAD 单独记录。原 runner.source_receipt 直接调用时会把当前 HEAD 纳入新收据，故其新 digest 可能不同。按原固定提交、原完整文件哈希、原批准缓存身份验证复用，并为补充代码及其实际依赖另登记新收据。原 PREPARATION、批准或原收据文件无需重写。原历史依赖与补充代码的两套来源均应可追溯。补充入口的角色参数只允许 train/validation，直接使用该域已审核缓存的 x/y/rows，禁止调用 Test 读取或预处理重建路径。

### 7.2 单域重放

- 仅构建待补跑域一个 model、Member、Adam、shuffle generator，保持真实 d 的 route/domain、route_seed 及原构造顺序。复用 SourcePLE/SourceMMoE（S）或对应原 build_model（E/A），传入当前域相同 schema、config、train_data 与固定 local config。FP32、Adam 参数组、initial_model_hash、model geometry、initial_generator_hash、train row_id hash 与原 fit_start / seed 记录该域身份对应。原 build_members 对列表 enumerate 产生 route ID，单域适配须显式保留 d。
- 每轮复用 train_epoch(..., stage="final", epoch=e, star_positions=None)，原函数独立恢复 member RNG、完整自然批次和更新 Adam。评估使用与原 score_split 同样的 per-member 预测循环、batch size、position 和精度。model.eval、no_grad、完整域每行一次 sigmoid，预测形状为 N_d×2。复用 exp068.metrics 单域输入分支取得当前 d 的有限两任务格值、正负例计数；仅取当前物理域两格，三个域均齐全后再算六格汇总。原独立二元 LogLoss 采用 float64 概率并对 log(p)、log1p(-p) 使用 −100 floor，与原六格分支逐格相同。单域中 physical domain sidecar 始终为 d。
- 从 E1 到原曲线 L 的每个对应轮，比对当前域的两任务 AUC/LogLoss、训练 objective、rows/labels/updates/cumulative_updates/domain_rows、计数和基率，要求数值及离散记录精确一致（资源和耗时与身份无关）。初始状态及原同步选中轮该域 state_sha256 要求逐字一致，原 Validation peak 事件可用时逐对应 peak 比对其该域状态 hash。原同步选中轮必处于待补域的重放 prefix 范围内。若 mismatch，记录首个异值、实际 backend 和环境，检查原构造/路由、随机状态和设备身份后纠正可复现原因；在原身份检查通过前，补跑新增数值不计入有效结果。
- 在同一进程、同一 member 的原 Adam 和 RNG 演化上，从已核验 prefix 接续至首次源 H_d，按 §5.1 更新最佳轮、未改善计数。可直接由同次预测的聚合记录取得 b/r/H 数值；重放时对当前最佳轮和终止轮计算状态 hash，记录源所返回状态对应 hash。状态、优化器、预测、逐事件标签均为内存对象，持久化限聚合数表和身份 hash。

### 7.3 执行及成本

使用独立、精确锁定的 Conda clone `/home_new/xzf/envs/ple_domain_stop_20261218/phase0-3-env/bin/python`（Python 3.13.5、PyTorch 2.9.0+cu126 和原锁定包，保留原 GPU backend、threads、autocast=False）。显式绝对路径指定原缓存、审批、原曲线根、补充输出、待补跑域及 CUDA device。记录版本和设备身份，与原记录逐项对照。

先对各已冻结组仅用数表扫描，输出每域完整/删失分类、目标域以及当前可观测的 H/b/r。按该列表逐域补跑，优先使用原轨迹所用同型/同设备条件以满足精确前缀重现；需要时按资源条件等待。资源预估用原 curve 中该 route 每轮训练及验证耗时乘最多 50 轮，记录已覆盖域节省的训练轮数和待补跑实际耗时。逐卡独立遵循当前显存/功耗均低于 85%、主机 RAM 低于 90% 的准入条件；同一会话单卡训练显存达到 8 GiB 后停止新增，启动分配后重新测量。在原 EXP093 仍运行时同样计入其当前资源占用，补充流程不干预其训练或 live RAM 保存。实际 OOM 按已测完整进程实际显存和可用物理容量单卡重试，记录错误及恢复，固定 batch 和模型不变。由当前会话 runner 监督执行。最终统计以真实覆盖和完成状态为准。

## 8. 必需消融与分析输入

仅执行 §3 固定矩阵和 §5 比较。原同步选中、原同步末轮与三个逐域源规则端点构成同历史消融，共同使用原来完整的域轨迹或最小补齐轨迹。KR S 附 E50 cap 同步敏感性。五 seed 以及四 seed 子集直接配对，无新参数、模型或独立随机种子。域间的训练量、Validation 支持及基率、原同步阶段同格 MMoE AUC/LogLoss（困难度代理）与各端点结果一并报告。分析须区别共同模型变化及模型相对差变化，观察各格对 Macro 的贡献、域规模关联、基线困难度关联、训练阶段与是否发生大小域之间的表现取舍。

## 9. 日志与交付

- 补充 SOURCE、原组 freeze/seed 源文件 hash、人口及审批身份、环境、数据与域级身份核验。每域可重算的覆盖清单及原 L、原同步选中轮、原源区间已覆盖轮数、H/b/r、返回分支、来源。固定任务键为 dataset/arm/model/seed/physical_domain。
- 补跑独立 events.jsonl 及该域逐轮聚合训练与 Validation 指标、前缀检查、原与新增区段、实际成本、终止状态和状态 hashes，供独立 reviewer 核对。失败记录附重试状态及可用覆盖。完整原曲线使用原 seed 文件定位 epoch 与字段，无须复制整个输入曲线。
- 按 §5 端点生成逐 seed、域、任务、六格和 Macro 数表，含样本数、正负例、基率、Train 行数、BCE、累计更新数和各端点实际 epoch。不同源端点的 epoch 可跨域不同。只用可观测的完整六格计算 Macro；空缺格及缺失 seed 如实列出。
- 各 arm 的模型内 D、两模型 C 及双重差 I，五 seed 原值、均值、样本 SD、配对差 95% t 区间和方向次数；附预定四 seed 全部对应统计。注明配对完整性、相反方向以及出现的 cap 分支、patience 分支、延长种子。汇总仅基于同人口 Validation，配对差的方差为固定人口下种子波动。

## 10. Reviewer 验收标准

- 独立审查本补充 DESIGN、coder 实现报告、实际新增源码。确认原固定源文件和全部旧组记录保持原身份，缓存原批准链有效。新增来源差异登记于补充收据。实现只有原冻结 Train/Validation 数据入口及域级只读曲线读取，原 Test 路径及授权状态不被调用。
- 固定矩阵有 120 个唯一域键；按原曲线的首个源停止规则穷尽地分为完整或删失。对可观察轨迹直接派生，对删失域只启动真实 d 单域补跑，原配方和 train_epoch 复用。源规则的最小逻辑检查覆盖严格并列、E1 起累计、未改善 9/10、恰在 E50 patience 触发、自然 cap 时返回 E50、改善重置计数及右删失。用已完成至少一组冻结曲线独立复算覆盖分类和选点，以实际记录核验实现。
- 核对单域构造代码与原构造逐项等价、单域评价的两格指标与原六格对应子项语义一致。实际重放逐轮前缀、原选中状态 hash、初始化及批序记录精确匹配后方能认定后续为原轨迹延续。重放达到首个 H 或 E50 当轮终止，不拟合额外 epoch。检查每轮真实数据覆盖、真实物理域、两任务、同次预测的指标和 cumulative_updates。
- 核对每个派生端点严格按 5.3 构造，六格、域、任务、Macro 与配对统计可从冻结或重放记录复算。KR S 的 E50 与延长敏感性遵循实际已观察区间；四 seed 子集身份固定。任何缺失、复算不匹配或中途失败不得计为完整配对。必要时按预定目标重新执行受影响的域。
- 运行前达到 PASS 或 PASS WITH FIXES 且阻塞项修复。实际前缀及状态 hash 验收是重放结果纳入分析的前提。全部预定域获得有效源区间或明确记录无法覆盖及实际原因，完成独立统计后结束补充诊断。

## 11. 证伪条件与证据强度

以实际源返回与原同步选中的配对变化以及其模型间双重差为主证据；每模型、每格及 Macro 均报告数值。沿用 EXP093 §11 的 evidence 规则，五 seed 同向且 95% 配对 t 区间不跨零为 STRONG，至少四 seed 同向为 MEDIUM，其余 WEAK。四 seed 的敏感性统计报告方向及区间，缺失配对时证据按实际覆盖注明。量级参照与证据一致性分别解释。

固定诊断量级参照沿用 EXP093（ML Macro AUC .00369、LogLoss .01548；KR Macro AUC .00977、LogLoss .02165、d0t1 AUC .02394）。对 PLE−MMoE Macro LogLoss 双重差另列原统一协议与论文相对差之差的四分之一，ML .01354、KR .02397，依据原 DESIGN §1 的公开数表。报告原量纲、方向及区间。参照用于检验有意义变化的可能性及对历史差距解释的尺度，所有端点由前述 AUC 规则确定。

- H4a 若实际源返回相对原同步选中的模型间双重差小、方向不一致，或两模型仅出现近等量共同偏移，则停止规则解释 PLE 相对残差的假设被削弱。若双重差区间完全落在量级参照的正负范围内，排除该量级的有意义变化；若区间宽且跨越量级参照，保留未知。若变化方向与论文相对差距相反，报告反证。
- H4b 若原同步末轮产生大差值，而实际源返回及源区间最佳的相对差值小或方向相反，则原末轮阶段现象不足以支持公开 callback 导致 PLE 相对残差的解释。比较源区间末轮及始终恢复最佳的两种对应消融，结合实际触发分支辨析该解释。若实际发生的 cap 和 patience 分支均缺少实质影响，恢复/返回行为解释被削弱。
- H4c 若 KR S 原同步选点与 cap50 同步选点差小、或截断后相对差值仍同幅存在，则 E50 延长解释被削弱。若差异稳定，结合独立源返回与同步 cap50 的相对变化，报告可归于延长和逐域停止的部分。缺失 E50 的固定末轮对照按实际覆盖标记。
- 比较 ML E/S 与 KR A/S 同人口内不同固定配方的表现，检验机制是否依赖配方。域与任务证据方向相反时保留其异质性和对 Macro 的贡献。

源停止诊断为 Validation 结果，能够检验在当前冻结配方和人口上该机制的作用及其量级。论文 Table 2 实际停止与选点规则的归因取决于作者 PLE 训练脚本和分割/训练记录。完成本补充即回到 EXP093 原有总体分析。
