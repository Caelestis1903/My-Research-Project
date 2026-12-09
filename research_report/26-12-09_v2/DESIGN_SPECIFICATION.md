# DESIGN SPECIFICATION · 方案一双层解耦与语义锚定路由

依据 [宏观实验设计](/home/xzf/Code/phase0-3/research_plans/26-12-09_scheme1_decoupled_anchor_routing/MACRO_DESIGN.md) 和 [实验启动规范](/home/xzf/Code/phase0-3/g_start.md) 冻结。首轮交付为 KuaiRand-Pure 阶段 1.1 的 4 臂 × 5 种子 Validation 实验。按 Design → Implement → 独立 Review → Run → Analyze 执行。阶段 1.2 和 1.3 依据完整五种子结果启用，每次启用时复核实际实施改动。开发运行的 `test_access_count=0`。

## 1. 研究问题

1. 在完整嵌入 WD 和 Fast EMA 的小批 M3oE 上，EXP069 的单域高斯损失替换能否增加排序 AUC，并保护其他域任务格及概率预测？
2. 在保留 9 个专家和 6 个独立塔的前提下，带辅助监督的语义路由能否超过同容量无辅助监督路由、改善 KuaiRand 的 d2，并通过预注册保护线？
3. 在相同语义路由中，只读 Fast EMA 嵌入是否比在线嵌入提供额外排序收益或更稳定的路由？过线方案能否用同一机制在 MovieLens-1M 重现？

## 2. 待检验假设

- **G-D0。** 单域噪声改善小批 WD 底座的五种子配对 Macro AUC，且六格保持在保护线内。扩大优化步数可能使原剂量只在早期有效，E10、选峰和 E50 用于区分早期增益与持续改进。
- **辅助监督。** `ANCHOR_ON` 对同架构、同初始化、同在线输入的 `ROUTER_CTRL` 提供排序净增量。无辅助的路由可能仍通过主任务学到有效门。门动态性是机制诊断，正式晋级使用验证排序和损失。
- **EMA 锚定。** `ANCHOR_EMA` 与 `ANCHOR_ON` 的训练和评估机制仅在辅助特征输入的权重来源上变化。配对 AUC 与相同验证行上的路由波动分别检验性能和稳定性。
- **历史动机。** EXP087 的 D4 去辅助监督后，d2 的 Fast E50 融合门接近常数。D5 同时移除嵌入门和偏置门，D3 同时改变任务塔、FiLM 和域专家混合，D2 同时改变 STAR 初值、秩和 dropout。这些结果来自 2022–2024 三个种子，可定位实验对照，五种子晋级依据使用本方案和可核验的 EXP085/086 记录。 [EXP087 报告](/home_new/xzf/kuairand_diagnosis_20261205/research_report/direction_a_phase1_20261208/REPORT.md)

## 3. 干预变量

| 阶段 1.1 臂 | 自然样本主路径 | 干预 | 关键配对 |
| --- | --- | --- | --- |
| `S1_M3_GD0` | EXP086 `S2_M3_WD` | 仅训练时，d0 损失按 `κ=.10`、`λp=.50` 替换 | G-D0 − WD |
| `S1_M3_ANCHOR_ON` | WD，替换 `model.gate` | 在线非域稀疏嵌入，辅助权重 `(.10,.10)` | ON − CTRL，ON − WD |
| `S1_M3_ANCHOR_EMA` | WD，替换同一 `model.gate` | Fast EMA 非域稀疏嵌入，辅助权重 `(.10,.10)` | EMA − ON，EMA − WD，EMA − CTRL |
| `S1_M3_ROUTER_CTRL` | WD，替换同一 `model.gate` | 在线非域稀疏嵌入，辅助权重 `(0,0)` | CTRL − WD |

EMA − CTRL 同时含辅助监督和锚定来源的差异。辅助监督的单因素归因使用 ON − CTRL，EMA 来源的单因素归因使用 EMA − ON。后续组合沿用获选的单组件配置。

## 4. 固定变量

- **运行协议。** 种子恰为 `[2022,2023,2024,2025,2026]`。KuaiRand 沿用 EXP086 `S2_M3_WD` 的 setup、A1 模型构造、coupled Adam 及 `adam_backend={}`，学习率 .001、完整参数 WD `1e-5`、betas `(.9,.999)`、eps `1e-8`。FP32，AMP 和 TF32 关闭。每种子 50 轮，Train batch 1024，eval batch 40960，保留短批 116 行。每轮 1,960 次更新，总计 98,000 次更新，访问 100,306,600 个自然训练行。增强前向和主训练曝光分别计数。
- **模型。** 固定 M3oE fixed1 的稀疏嵌入 16 维、FCN `[512,256,256,64]`、STAR 与 skip、4 个共享专家、3 个域专家、2 个任务专家、`exp_d=exp_t=bal_d=bal_t=1`、6 个独立塔。保留专家和塔 ReLU 后的 .30 dropout。短批长度、域任务塔顺序和自然前向沿用固定实现。WD 覆盖完整嵌入和 STAR，在阶段 1.1 中只有 gate 输入及融合权重依臂改变。
- **行序。** 第 (e) 轮使用 `Generator(PCG64(SeedSequence([seed,1,1,1,epoch]))).permutation(N)`。`epoch` 从 1 起，所有臂按同一种子的相同行序训练，逐轮记录按 dtype int64 的原始 `row_ids[order]` 连续字节 SHA-256。常规优化、EMA 评估与诊断的随机流独立。
- **训练与推断。** 统一两任务、三域及自然人群，每一步一份主目标、一次 backward、一次 Adam 和一次 EMA。评估仅自然前向，无 dropout，整段按冻结顺序。每种子、每臂、每读出独立选取未舍入 Validation Macro AUC 最大轮次，同值取最早。E10 与 E50 按固定轮次读取。
- **数据与域属性。** KuaiRand 任务为点击、长看，原 tab 0／1／4 对应 d0／d1／d2。MovieLens 任务为 `rating>3`、`rating>4`，保留原年龄域和编码。每张结果表随表提供各域 Train／Validation 行数、两格正例数与基率、Validation 流量权重和相应参照 AUC。下表为冻结数组的实测计数。Traffic 使用 Validation 权重，域困难度以同 split 的基线 AUC 和基率讨论。

| 数据集 | 域 | Train 行数 | Train 两任务正例 | Validation 行数 | Validation 两任务正例 |
| --- | --- | ---: | ---: | ---: | ---: |
| KuaiRand | d0 | 172,782 | 15,704 / 7,121 | 2,692 | 245 / 101 |
| KuaiRand | d1 | 1,743,898 | 658,901 / 446,583 | 246,232 | 51,644 / 27,460 |
| KuaiRand | d2 | 89,452 | 55,180 / 43,367 | 1,843 | 1,063 / 829 |
| MovieLens | d0 | 155,949 | 87,494 / 36,615 | 27,111 | 14,634 / 5,781 |
| MovieLens | d1 | 318,599 | 179,455 / 70,158 | 35,523 | 21,027 / 8,541 |
| MovieLens | d2 | 325,619 | 196,071 / 78,007 | 37,387 | 22,148 / 8,889 |

## 5. 数学及算法定义

### 5.1 G-D0

令 $e_{if}\in\mathbb R^{16}$ 为自然训练行 $i$ 的非域稀疏字段 $f$ 的共享嵌入。对 d0 的每行每字段计算

```text
scale_if = stop_gradient(sqrt(mean(e_if ** 2)))
e_view_if = e_if + κ * scale_if * ε_if
ε_if ~ N(0, I16)
L_pred = (sum(BCE_clean) + λp * (sum(BCE_view_d0) - sum(BCE_clean_d0))) / (2 * B)
```

自然前向涵盖完整 batch，另做一次仅包含 d0 的增强前向。按照 `model.field_slices` 和冻结的 `perturb_slices` 应用 33 个 16 维字段扰动，位于嵌入输出进入 STAR 及 skip 前。域字段保持原值。两任务 BCE 按原有概率接口计算，分母恒为 $2B$。保留增强嵌入的恒等梯度以及正常网络上的梯度，尺度与噪声停止梯度。无 d0、零剂量或零混合权重时直接返回 EXP086 自然 BCE。自然样本曝光保持一次，另计增强前向的 d0 行数。额外前向的 dropout 使用局部随机流，恢复自然前向的全局 RNG 状态。额外视图的 dropout 从历史 `derive_seed` 派生 `scheme1|dataset|seed|epoch|global_step|gd0-view-dropout`，只播种前向使用的当前设备 RNG。

EXP069 原代码按全局步和增强视图键生成逐字段独立张量。方案一宏观稿要求按行键固定，因此保留源码的分布、尺度、字段、梯度及损失替换，并冻结小批移植的随机索引。每轮每个 d0 原始行 ID 独立构造 `Generator(PCG64(SeedSequence([seed,dataset_key,epoch,raw_row_id])))`，`dataset_key` 为 KuaiRand 1、MovieLens 2，`standard_normal((F,16), dtype=np.float32)`，字段顺序沿 `perturb_slices`，同一行同一轮跨 batch 位置得到同一数组。训练噪声独立于 PyTorch dropout，整批上传；剂量分支沿用同键。编码或排序行号变化后仍使用原始自然行 ID。历史数值验收用源码原步键和 vendored `draw_view/apply_view`，本实验运行使用行键。 [EXP069 objective](/home/xzf/Code/phase0-3_gaussian_coverage/experiments/gaussian_domain_coverage_20261104/objectives.py) · [源变换](/home_new/xzf/kuairand_diagnosis_20261205/experiments/mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/views.py)

### 5.2 语义锚定路由

令 $h=\mathrm{STAR}(e_\mathrm{main},d)$ 为固定流程产生的 256 维向量。KuaiRand 将 33 个非域稀疏字段按冻结顺序拼为 528 维 $u$，用 `field_slices` 选取。独立 `domain_aug`、`task_aug` 都使用 `Linear(528,64) → ReLU → Linear(64,16)`。路由沿用六个任务优先索引 $k=3t+d$，门输入为 320 维。辅助头复用 EXP087 的点积锚监督方式。

```text
u = stop_gradient(concat(non_domain_sparse_embeddings_from_anchor_source))
a_d = domain_aug(u)  # [B,16]
a_t = task_aug(u)    # [B,16]
A_d = trainable table [3,16]
A_t = trainable table [2,16]

domain_logits = a_d @ A_d.T                           # [B,3]
task_logits   = a_t @ A_t.T                           # [B,2]
L_domain      = mean CrossEntropy(domain_logits, domain_id)
L_task        = sum_t mean BCEWithLogits(task_logits[:,t], label[:,t])

gate_input_t = concat(stop_gradient(h), a_d, stop_gradient(A_d[d]),
                      a_t, stop_gradient(A_t[t]))      # [B,320]
logits_k     = Linear(256,6)(ReLU(Linear(320,256)(gate_input_t)))
prior        = [1/4, 1/4, 1/4, 1/4, 1, 1] / 3
w_k          = softmax(logits_k + log(prior), dim=-1)  # [B,6]
fused_k      = 3 * sum_j w_k[j] * E_k[j]               # [B,64]
E_k          = [shared_0, shared_1, shared_2, shared_3, domain_d, task_t]
L_total      = L_pred + λd * L_domain + λt * L_task
```

原生 `bal_d=bal_t=1` 下，域／任务残差分别取自身专家输出。固定 prior 与乘 3 使零 logit 时四个共享专家权重各为 1/4，域与任务残差权重各为 1，保留原固定融合的分支尺度。门隐藏宽度 256 延续 HyperGate 源宽度，新增模块采用线性层默认初始化，锚表用 `nn.Embedding` 默认初始化，新增门与增强头无额外 dropout 或归一化。三个路由臂实例化同一结构，统一在构造完整原模型后替换门，并隔离初始化消耗的训练 RNG。KuaiRand 基础模型为 1,614,254 参数，附加路由拓扑为 2,180,266 参数。主塔保持原来的 sigmoid 概率和任务优先索引。

主预测 BCE 能经专家、STAR、skip 更新活跃的在线嵌入，也能经门更新两条增强 MLP。门输入的 `stop_gradient(h)`、$u$ 和取出的锚向量阻断相应反向路径。辅助损失只更新对应增强 MLP 与相应锚表。CTRL 保留相同前向、辅助 logits 与监督标量计算，目标以零系数包含两项损失，显式零监督梯度保留 coupled WD 对锚表的作用。自然数据两任务标签皆已观测，当前损失等价于 EXP087 的逐任务 masked mean。辅助标签用于 loss 及诊断，门输入仅含域 ID 和任务索引，两阶段共用同一预测图。 [EXP087 模型](/home_new/xzf/kuairand_diagnosis_20261205/experiments/direction_a_phase1_20261208/models.py) · [辅助损失来源](/home_new/xzf/kuairand_diagnosis_20261205/experiments/kuairand_diagnosis_20261205/_hypergate.py)

### 5.3 EMA 时间顺序与双读出

用 EXP085 的 `Shadow` 配置 `ρ=.999` 完整复制模型，同步初始化全部参数。第 $t$ 步训练先用在线预测参数和该步指定的锚源取得输出。EMA 锚读取上一更新后的影子嵌入表 $\bar{E}_{t-1}$。执行一次优化器步骤后在 `no_grad` 内更新全模型影子参数 $\bar\theta_t=ρ\bar\theta_{t-1}+(1-ρ)\theta_t$，按原实现复制缓冲区。评估 Fast 读出要覆盖全模型影子参数，以保持和历史参照一致。训练阶段的 EMA 锚只查影子嵌入表。

| 臂 | 训练主路径／锚 | Online Validation 主路径／锚 | Fast Validation 主路径／锚 |
| --- | --- | --- | --- |
| G-D0 | 在线／无锚 | 在线／无锚 | 全模型 Fast shadow／无锚 |
| ON 或 CTRL | 在线／在线、训练步开始时 | 在线／在线 | 全模型 Fast shadow／该读出自己的 shadow 嵌入 |
| EMA | 在线／前一步 Fast shadow | 在线／同轮末 Fast shadow | 全模型 Fast shadow／同轮末 Fast shadow |

实现通过当前批次的只读锚输入传递影子查表结果，不在 model 内挂另一份 shadow 对象。Fast readout 中 ON 与 EMA 的推断函数一致，比较因此检验训练期间的锚源。组合臂的锚始终来自同批自然嵌入，d0 增强只替换主路径嵌入，两项辅助监督只在自然前向计入一次。

## 6. 代码及依赖位置

写入限定为 `/home/xzf/Code/phase0-3/experiments/scheme1_decoupled_anchor_20261209/` 和对应 `research_report/scheme1_decoupled_anchor_20261209/`。两目录已指向 `/home_new/xzf/scheme1_decoupled_anchor_20261209` 中同名位置。实现按职责分为 `models.py`（路由和视图入口）、`worker.py`（标准 worker、数据与验证读出）、`provenance.py`（输入和只读参照验收）、`build_tables.py`（汇总及阶段判定）、`examples/train.py`（显式 CLI）与最小业务校验入口。可沿用新 checkout 现有工具惯例并按独立审查需要调整文件切分。

| 依赖 | 可用来源及用途 |
| --- | --- |
| EXP086 WD | `/home_new/xzf/scheme1_decoupled_anchor_20261209/experiments/kuairand_step2_20261207/worker.py` 的 `configuration`、`objective`、`run`，参考标准训练预算和记录 |
| EXP085 | 同 checkout 的 `experiments/kuairand_diagnosis_20261205/{train.py,provenance.py,SOURCE_LOCK.json}`。复用 `build_model(A1)`、`setup`、`make_optimizer`、`Shadow`、`epoch_order`、指标和数据核验 |
| EXP069 | `/home/xzf/Code/phase0-3_gaussian_coverage/experiments/gaussian_domain_coverage_20261104/{config.py,objectives.py,worker.py}`；历史原始 KR 验证记录在该工作树的 `artifacts/gaussian_domain_coverage_20261104/attempt1/runs/kuairand.G-D0.s{seed}/`；vendored `gradient_aug_20261031_v2/{objectives,views,protocol}.py` 和 `vendor_ga31/{model,reference}.py` 可由 EXP085 `SOURCE_LOCK.json` 核对 |
| EXP087 | 同 checkout 的 `experiments/direction_a_phase1_20261208/models.py`；`Phase1M3` 用于核对公式和任务优先顺序，`Phase1HyperGate` 用于定位辅助头。模型初始化及训练调用继承 EXP086 |
| 运行环境 | `/home_new/xzf/envs/scheme1_decoupled_anchor_20261209/phase0-3-env/bin/python`，按该环境检查依赖和 CUDA。由新方案的 `examples/` 调用并传绝对路径、显式 seed、arm、device、输出及冻结训练配置 |

## 7. 实现与启动要求

### 7.1 输入和五种子参照验收

冻结根为 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124`。读取 `DATA_MANIFEST.json` 及 `train_validation_inputs/<dataset>/` 下的 `features.json` 和 `{train,validation}_{x,y,row_ids}.npy`。核验文件 SHA、数组哈希、原始行 ID 哈希、按行序的联合指纹、各域行数和正例数。只读 mmap，核对 `features`、dtype 和形状。KuaiRand manifest data hash 为 `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`。EXP069 的旧 cache 使用另一层 data identity `5f517f805abf4fa475069a8e27b1ba0eca024f0945437382e8c4151fdd6f87f7`，EXP085 锁记录了两者关联。当前这六个文件的 SHA 与 EXP085 中的 `exp069_cache_sha256` 逐项一致。原协议间的分批、行序、步数、dropout 和 EMA 仍不同。

参照根为 `/home_new/xzf/kuairand_diagnosis_20261205/research_report`。正式复用目录为：

- EXP085 `kuairand_diagnosis_20261205/runs/A2_HG_SHADOW_EMA/s{seed}/attempt1/`，使用 `online`、`ema_fast`。
- EXP086 `kuairand_step2_20261207/runs/S2_M3_WD/s{seed}/attempt1/`，使用 `online`、`ema_fast`。

启动前为每条轨迹锁定 `run_manifest.json`、`_SUCCESS.json`、`validation_epochs.csv` 和逐轮 JSON 的 SHA-256，并核验 CSV 摘要与成功收据相同。按来源记录核验模型、训练配置、数据哈希、split、种子、readout、50 轮连续性、六格行数、0 次 Test 访问。复算每种子的 50 个自然行序 SHA，与两组历史记录逐轮一致后才使用。轮次 JSON 与 CSV 的指标、epoch 和选点一致；重算峰值并和 `_SUCCESS.json` 的模型哈希与全精度 AUC 核对。`A2_HG_SHADOW_EMA` 带额外 `ema_equiv` 记录，正式复用仅两种预定读出。已完成只读审计，十条参考 CSV SHA 与成功收据相同，逐轮行序与冻结 Train 数组重新排列结果相同，峰值如下。加入代码锁时独立校验所有字段。

| 参照 | 读出 | 五种子独立峰值 Macro AUC 均值 |
| --- | --- | ---: |
| EXP085 A2 HyperGate | online | 0.6956003222399485 |
| EXP085 A2 HyperGate | ema_fast | 0.697053561542072 |
| EXP086 S2 M3 WD | online | 0.6942382614192627 |
| EXP086 S2 M3 WD | ema_fast | 0.6977406614134218 |

若完整五种子来源、数据或行序身份无法核验，相关阶段暂停使用该参照并定位具体缺项。已完成有效轨迹可以保留。历史参照只读，多个读出来自同一轨迹。EXP087 的原始筛查目录仅有 2022–2024，保留为历史机制线索。

### 7.2 阶段 1.1 的边界

CLI 只接受四个首轮臂、规定种子及 Validation 数据入口。影子和模型状态留在进程 RAM 或 GPU，重试使用独立 attempt，从头恢复原 seed，且每臂／seed 只认一条通过审查的完整成功轨迹。原子写入标量记录。GPU 独立按 `g_start.md` 当前资源规则调度。Runner 完成阶段清单后交付原始记录，独立科学分析计算门槛并决定条件分支。后续臂、MovieLens 训练、内部留出与 Test 入口均在相应门槛触发后进入对应实施和审查。

### 7.3 MovieLens 的同划分参照及协议

此节仅在 KuaiRand 出现过线候选时启用。Train／Validation 行数为 800,167／100,021，data hash 为 `1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b`。已将两 split 的六个文件 SHA 与 EXP069 `MOVIELENS_SOURCE_AUDIT.json` 中同 split 的 `cache_sha256` 逐一核对。沿用冻结 sparse／dense 列顺序，STAR 主路径保留连续年龄特征。路由锚输入取 6 个非域稀疏字段，宽度 96，新增网络的其余维度及路由语义固定。G-D0 的可扰动字段同为这六项，年龄与域字段沿用原值。采用和 KuaiRand 一致的 50 轮、小批 1024、eval 40960、lr .001、dropout .30、Fast EMA .999、行序与完整暴露规则，WD 用历史 MovieLens 原生 `1e-4`。每轮 782 步，总 39,100 步。若候选带 G-D0，`κ=.05` 沿 EXP069 MovieLens 刻度，混合权重保持 .50。

MovieLens 的 Validation 主门使用 EXP068 `M3oE online` 的 5 个同种子 Validation 源端点。便于零重训复用的已核验归档为 [MOVIELENS_ENDPOINTS.csv](/home/xzf/Code/phase0-3_gaussian_coverage/research_reports/2026-11-04_gaussian_domain_coverage/MOVIELENS_ENDPOINTS.csv)，SHA-256 `8b81fa077bc0832a13b40f7ff827a05616b89b9497fe87b4022d45aef58dec5a`。仅读取其 `split=validation` 的历史标量，核对 `AUC_SELECTED_V1`、自然原划分、每 seed 六格与人数及源审计。五种子 Macro AUC 均值为 M3oE Online `0.7566651237953675`、HyperGate Online `0.7546291462024313`、AutoIFS Online `0.7524485771164222`，历史 G-D0 fixed EMA `0.7595220143897777`。宏观稿中的 `0.775190`、`0.771412`、`0.772425`、`0.779357` 均为历史 Test，只用作标明 split 的背景。归档 G-D0 为历史 `GAUSSIAN_A1/H2`，batch 40960、lr .01、ρ `0.9828205985452511`，它的差值用于协议标明的历史对照。部分历史原始源路径中的端点文件已从早期工作树清理，归档和来源审计仍在，正式复用绑定归档文件 SHA 和可用原始曲线或收据。 [MovieLens source audit](/home/xzf/Code/phase0-3_gaussian_coverage/research_reports/2026-11-04_gaussian_domain_coverage/MOVIELENS_SOURCE_AUDIT.json) · [EXP068 报告](/home/xzf/Code/phase0-3_overnight_ab/research_reports/2026-11-03_overnight_AB/FINAL_REPORT.md)

## 8. 预注册对照、条件消融与晋级

记 `Δ` 为候选减同 seed 对照，未特殊标注时使用 Fast Validation 独立峰值，保留每 seed 未舍入值。d0／d1／d2 由两个任务格等权。六格保护为每格五种子配对平均 `ΔAUC≥−.0010`。正向种子严格 `Δ>0`。固定阶段只对齐同 epoch。

1. **阶段 1.1 STOP。** 完成所有 20 条后，若四个臂相对 S2 WD Fast 的 Macro AUC 均差均 `≤0`，并且 ON、EMA 各自对 S2 WD 的 `Δd2<+.0015`，立即关闭方案一。剩余条件分支保持未触发。
2. **阶段 1.2A 剂量。** G-D0 对 S2 WD 在 E10、峰值、E50 的 Macro 三项均差均为负，或峰值 `Δd1<−.0020` 时，关闭 G-D0 分支。否则，若 `ΔE10 Macro>0`、平均选峰至少提前 8 轮、G-D0 自身平均 E50 Macro AUC `<.690` 同时成立，补 5 条 `S1_M3_GD0_K005`。只将 `κ` 减半为 .05，`λp=.50`。其它情况保持原剂量候选。
3. **阶段 1.2B 组合。** 在 ON／EMA 中选通过对 `ROUTER_CTRL` 的创新性门且相对 S2 WD `ΔMacro>0`、六格受保护的最高均值臂。对 G-D0（可含已触发 K005）采用同样的 S2 WD 正差和六格规则选最高均值臂。两者均存在时需要 5 条 `S1_M3_FULL`。两路并行但选择顺序在 K005 结果后固定。组合逐种子比较两个单组件，另报告交互 $\Delta_{FULL-WD}-\Delta_{router-WD}-\Delta_{GD0-WD}$。
4. **阶段 1.2C STAR。** 两个路由单臂相对 S2 WD 的 d2 均差均 `<+.0020`，且至少一个相对 S2 WD 的 d1 均差 `≥−.0010` 时，在 d1 过线的最高平均 Macro 路由上补 5 条 `S1_M3_ANCHOR_STAR_FREE`。将 `W_shared * slot_weight_d` 替换为 `W_shared * (1 + U_d @ V_d)`，秩 16，$U_d$ Kaiming 初始化、$V_d$ 零初始化，沿 EXP087 相同构造。只有 $U_d,V_d$ 免除 coupled WD。保留所有原偏置、原 STAR dropout 位置和完整嵌入 WD。报告相对父路由、WD 的五种子比较，以及域调制 Frobenius 范数。该比较同时改变域共享初值、秩与因子 WD，支持对该整体修订的判断。
5. **KuaiRand 门 1。** 相对 EXP085 A2 HG Online，`ΔMacro≥+.0030`、六格保护、严格正差 `≥4/5`、五个去一均值全部大于 0。
6. **KuaiRand 门 2。** 对 S2 WD Fast、EXP085 A2 HG Fast 的 Macro 均差均大于 0。相对 S2 WD Fast 的 `Δd2≥+.0025` 且严格正差 `≥4/5`、`Δd1≥−.0010`。对 A2 HG Fast 的 `ΔMacro LogLoss≤0`。
7. **创新性门 3。** 方案所用路由对 CTRL 必须有 `ΔMacro>+.0010`、至少 `4/5` 严格正差。组合或 STAR 候选同时报告完整候选对 CTRL 及父路由对 CTRL，单因素归因依据父路由的匹配对照。EMA 来源独特性另用 EMA − ON，`ΔMacro<+.0005` 时结论限于 detach 语义路由。若超过阈值但主要受一个种子驱动，报告配对全表、去一均值及方差结果。
8. **阶段 1.3。** 仅一个同时通过 KuaiRand 三门的方案在 MovieLens 启动。若多个过线，先按 KuaiRand 五种子 Fast Macro 均值，精确并列按较少干预（单路由、组合／STAR），仍并列时用固定臂名字典序。此排序也用于前述同时可选的路由或剂量。锁定具体路由源、组合开关、代码和超参。训练 `ML_M3_WD_PROTO`、`ML_S1_ROUTER_CTRL`、`ML_S1_CAND` 各 5 条。MovieLens CTRL 保持候选的路由拓扑和容量、锚源、G-D0／STAR 条件，辅助系数为 0。若候选含 G-D0，先复用可核验的历史同 split G-D0/H2 五 seed，注明协议。MovieLens 门 1 使用历史 M3oE Online **Validation** 五 seed 配对并沿用同一 SOTA 阈值。门 2 对 ML WD Proto Fast 要求 Macro 均差大于 0。门 3 对 ML CTRL Fast 沿用 (>+.0010) 和 (≥4/5)。
9. **内部留出及 Test 授权。** 双数据集通过后，先冻结一次 KuaiRand 内部稳健性复核，使用固定随机键 `20261209` 将原 Train 行随机作自然 90/10 拆分，保持数据任务和种子集，候选对匹配 WD 对照均运行完整五种子，记录内部 split 的六格保护、Macro 与 d2 配对方向。KuaiRand 稀疏字段的留出未见类别按内部训练行重新判 OOV。该阶段启用前独立核验冻结的输入、预算、选点与留出规则。完成复核后报送单一冻结方案、稳健性结果与无落盘权重的复现计划。Test 的一次五种子评估需要用户明确授权，并在内存中核对冻结选点和复现权重身份。此设计阶段的实现范围以 1.1 为限。

## 9. 记录与汇总

- 每轮每读出记录 6 格 AUC、LogLoss、总行数、正例数、域／任务等权 AUC 与 LogLoss、Macro、Traffic、逐任务 Pooled 及两任务平均 Pooled。使用 EXP085 指标定义，Traffic 为按格流量加权，Pooled 为各任务跨域合并后计算并等权平均。补齐 E10、E50 和各自 selected 端点。训练记录原始及加权目标、学习率、批大小、步数、自然曝光、增强前向及 EMA 次数。
- 路由臂在全量 Validation 中流式聚合真实域、任务的 6 项门概率均值、跨样本总体 SD 和平均熵 $\mathbb E[-\sum_j w_j\ln w_j]$。使用归一化 $w$，同时记录共享组、域残差、任务残差总质量便于解释 $\ln 6$ 与非均匀 prior 下的近常数门。对同 readout 的固定 Validation 原始行槽位，计算相邻两轮门概率平均绝对变化，上一轮临时门向量留在内存。逐轮记录辅助域 acc 和两个辅助任务 pooled AUC，CTRL 同样计算。
- G-D0 每轮汇总 d0 增强 BCE 与原始自然前向中同一批 d0 BCE 的和、均值和比值。以总损失和之比汇总整轮，E10、E50 从完整衰减曲线读出。记录总增强行数、首个有效 batch 的 row-ID 与噪声摘要及空 d0 批次数，扰动数组本身留在内存。
- 每个尝试写 `run_manifest.json`，包含完整配置、源摘要、Init hash、底座同名参数 hash、数据和种子身份、轨迹 ID、运行版本、设备、`test_access_count=0`。逐轮 `epoch_NNN.json` 及 `validation_epochs.csv` 保留标量，`_SUCCESS.json` 记录 CSV SHA、完整轮数、选中轮次与参数摘要、实际成本和计数。表格最终由只读新旧记录生成。
- 每个比较按 5 个配对差输出全精度均值、样本 SD（ddof=1）、名义双侧 $df=4$ 的 95% CI $\bar\Delta\pm 2.776445105\,SD/\sqrt5$、严格优胜数、逐 seed 值、去一均值及宏观稿要求的域属性。Loss 的改善胜数采用 `Δ<0`。种子为独立重复单位。附上训练阶段、模型、各域属性、选峰差与固定轮差。各条件规则给出已触发／未触发／数据不足的明确状态。

## 10. Reviewer 验收标准

1. 审查 `DESIGN_SPECIFICATION.md`、实际提交和 `CODER_IMPLEMENTATION_REPORT`。确认首轮矩阵、5 个种子、绝对路径、来源核验、读出和门槛的严格／含等号方向。确认预启动复验可逐轮定位参照不一致。
2. 复用 EXP086 setup 和底座。固定同一 seed，新臂的所有未替换底座参数与 EXP086 初值哈希一致。三个路由臂完整参数与 buffer 的初值和拓扑一致，KuaiRand 共享专家、域专家、任务专家及塔各为 4／3／2／6。零干预图复现自然 BCE、梯度、一次 Adam 和 EMA 更新。
3. 使用小批受控输入核对 G-D0 公式、行键确定性、域字段不变、只影响 d0、非零剂量下增强路梯度可达在线共享嵌入。对手工固定噪声求前向及梯度，与 vendored `apply_view` 和 replacement loss 对照。验证配对同自然训练 RNG、分母 $2B$、零剂量及无 d0 分支。
4. 对同一输入拆测主 BCE、纯辅助损失和固定专家输出下门控损失。纯辅助和门输入路径对在线嵌入、STAR 与 shadow 的梯度为 None 或严格零。主损失仍能更新主路径，并经门更新增强 MLP。锚表辅助梯度有效，CTRL 的两个系数为零，锚表允许 coupled WD。查验门按当前域选取、每行权重和为 1、范数与熵合理、六个真实域任务矩阵映射正确。
5. 受控两步验证 EMA 锚在前向使用更新之前的影子表，影子初始化和 Adam 后更新正确。在线路由源与对应评估读出的对照验证覆盖全部读出。指标计算确认同 split、同六格权重与原始行序，应用未舍入选择及最早并列规则。
6. 用构造的标量表核查 STOP、剂量、组合、STAR 和候选门的边界值。核验可用性记录、无 Test 访问、只保留允许的标量产物。审查通过条件为 `PASS` 或完成全部阻塞修复后的 `PASS WITH FIXES`。

## 11. 否证条件

- G-D0 相对 WD 的全程配对 Macro 差为负或损伤 d1 保护，否定原剂量在该小批协议中的适配性。E10 增益与 E50 退化同时出现时，以条件剂量结果区分过量与持续收益。
- ON 对 CTRL 的五种子相对增量未越过创新性门，削弱由辅助监督带来排序改进的假设。CTRL 具有与 ON 接近的跨样本变化时，三种子 HyperGate 的 E50 近常数现象无法推广到本 M3oE 路由。
- EMA 对 ON 未达 `+.0005`，EMA 特异排序假设不成立；仅方差或门变化减少时报告该诊断结果。若 EMA 源提升 AUC 同时损伤 d1／d0 保护或 Macro LL，报告收益分布并按正式门拒绝晋级。
- FULL 对两个单组件任一无净排序增益或破六格保护时，不支持可叠加优势。STAR_FREE 的 d2 改善伴随 d0／d1 恶化，或学习后的残差再次接近零，将削弱释放 d2 并保护其他域的机制解释。
- KuaiRand 或 MovieLens 的同 split 五种子门未全过，双数据集性能主张未成立。分析按 STRONG／MEDIUM／WEAK 标记证据，结合基线 AUC、样本结构、任务基率与 E10/E50，检查大小域取舍和竞争解释。
