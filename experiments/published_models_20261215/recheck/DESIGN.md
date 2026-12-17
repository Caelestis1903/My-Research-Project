# EXP088 低分复查设计规格

历史版本为 `f2ead5267`。本文件规定 MGOE、MMFI、MPT-Rec 的公共复查流程及 MPT-Rec 的候选配置。MGOE、MMFI 的源码差异和候选配置以各自经审通过的专项设计为准。

## 1. 研究问题

EXP088 中三种模型的本地结果受适配偏差、训练预算还是迁移难度影响？在相同 MovieLens-1M 和 KuaiRand-Pure 人口与选点协议下，经源码校对和轻量调参后，哪些改动能在五个配对种子上改善 Validation，并缩小与本地参考模型的差距？

MPT-Rec 的首要问题是三域分别训练后，直接沿用 Byte-Rec 的 4000 批量和 10 轮预算是否使模型在仍能持续改善时结束。第二个问题是增加每轮更新次数或提高学习率，能否在同一长预算下提高 Validation AUC。原论文 §4.2 覆盖 Census-income、Ali-CCP 和 Byte-Rec 的两个已知任务。论文的跨数据集排名用于定位复查范围，排名差距用 EXP068 同人口参考量化。 [MPT-Rec 论文](https://doi.org/10.1145/3736403) · [公开全文](https://arxiv.org/abs/2408.17214)

## 2. 待检验假设

- 预算假设。MPT-Rec 在旧版批量与学习率下继续训练会提高最佳 Validation Macro AUC，延长轨迹的最优点经常出现在第 10 轮之后。
- 更新假设。在相同最大轮数和停止规则下，batch 2000 或学习率 0.003 会让模型更早达到给定 Validation AUC，或者改善最终 Validation 最佳点。分别对照 batch 4000、学习率 0.001 的长轨迹。
- 迁移解释。若源码核对通过、长轨迹出现 Validation 平台、六格和配对分数仍与 EXP068 的参考存在差距，则保留模型与本地任务或人口差异的解释。论文数据和本地数据的绝对 AUC 分开报告。

EXP088 的 MPT-Rec 在 MovieLens 5/5 和 KuaiRand 4/5 种子上选择末轮。两个数据集的 seed 2022 都选择学习率 0.001，Validation Macro AUC 在第 9 到第 10 轮分别从 0.654004 升到 0.666480、从 0.611939 升到 0.614168。这些是延长预算的依据。 [历史预算与选点](../../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md) · [复现记录](../../../research_report/published_models_20261215/REPRODUCTION.md)

## 3. 变量改动

每个模型与数据集最多三个候选。只有经专项设计指定的配置字段和适配模块可以变化。MPT-Rec 调整最大轮数、最小轮数与 patience，再分别单改训练批量或学习率。MPT-Rec 的梯度反转进度与停止上限解耦，继续沿用旧版 10 轮进度标尺。全轮数、每轮和累计优化步、阶段成本随实际轨迹记录。

## 4. 恒定条件

- 固定 EXP068 的自然人口、80/10/10 分割、Train 拟合的特征变换、原始行 ID、三个域和两个任务。公共协议为 `FULLTRAIN_NATURAL80_10_10` 与 `AUC_SELECTED_V1`。复用数据身份、支持量与指纹校验，使用相同六格 AUC 和 LogLoss 定义。
- 保持各专项规定的任务路由。MPT-Rec 在每个域独立训练一个双任务成员。各成员使用同一个外层 epoch，在全部 Validation 样本上合成一份六格读出和一个同 epoch 的选中状态。训练使用 FP32 CUDA，路由随机种子为正式 seed 加 `100000 × route_id`。正式种子为 2022–2026。
- MPT-Rec 保持对 EXP088 适配所用的 Byte-Rec 双任务结构，含每域共享和任务特有专家、提示向量、门控、共享和融合 BCE、梯度反转、潜在分类、Train 行键及每偶数轮 Train 重分配。保留 embedding 维度 4、专家宽度 128/64、塔宽 32/32、原行序、全部自然尾批、Adam 及其参数、损失权重和正则。不引入第三任务。 [原适配规格](../MPT-Rec/DESIGN.md) · [公开代码固定提交](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)

## 5. 算法定义

### 候选选择与正式组

1. REVIEW 前列齐六组候选的有序列表和完整有效配置。候选比较只用 seed 2022，在同一 Train/Validation 上分别从相同派生随机种子初始化。每轮计算 \(A_e=\frac16\sum_{d=0}^2\sum_{t=0}^1\mathrm{AUC}_{d,t,e}\)。每条轨迹选最早的全精度最大 \(A_e\)；候选间最大值严格并列时按预置列表顺序取第一条。
2. 冻结唯一候选、seed 2022 的选中点及五种子矩阵。seed 2022 的正式结果复用胜者的实际选中状态，后四种子各从头训练该配置一次。每个种子须将选中状态摘要、Validation 和矩阵条目写入对应选点凭证，经原 Test 门读取该状态的 Test 一次。各专项允许的额外诊断限 Train/Validation，成本和轨迹独立记录。
3. 针对每个模型与数据集，从 `f2ead5267` 对应的选点凭证读取五个历史 Validation Macro AUC。令 \(\delta_s=A^{\mathrm{new}}_s-A^{\mathrm{EXP088}}_s\)。五个种子均验收后，当 \(\frac15\sum_s\delta_s>0\) 且至少四个 \(\delta_s>0\) 时，整组新结果成为推荐基线；其余情况推荐 EXP088 整组。全精度执行规则，输出五个差值、均差及 2023–2026 的方向和均差。保留新旧两组的全部分数；Test 结果只进入效果分析，推荐规则的输入只有 Validation 矩阵和相同人口的历史凭证。

### MPT-Rec 候选与预算

以下候选按表顺序运行两个数据集。各候选 `shuffle=false`、`min_epochs=15`、`max_epochs=60`、`patience=8`、`grl_horizon_epochs=10`，使用固定 LR。原模型中用于 GRL 的 \(H=10\) 保持固定，训练按 \(p=(j+(e-1)B)/(HB)\) 和 \(\rho=2/(1+\exp(-10p))-1\) 计算系数，\(j\) 从 0 开始。第 11 轮以后继续代入原公式，系数渐近于 1。

| 候选 ID | 批量 B | 初始 LR | 对照用途 |
| --- | ---: | ---: | --- |
| `long-b4000-lr001` | 4000 | 0.001 | 原 batch、LR、最初 10 轮 GRL，延长到 Validation 平台 |
| `long-b2000-lr001` | 2000 | 0.001 | 与前者对照增加每轮更新次数，借用公开 Ali-CCP 批量 |
| `long-b4000-lr003` | 4000 | 0.003 | 与第一条对照提高 Adam 学习率 |

历史 Train 行数按 d0/d1/d2 为 MovieLens 155949/318599/325619，KuaiRand 172782/1743898/89452。每轮更新数为 \(\lceil n_d/B\rceil\)。batch 4000 时分别为 39/80/82 和 44/436/23，batch 2000 时为 78/160/163 和 87/872/45。论文表 1 的 Byte-Rec 训练集有 1570 万行。每批对完整 embedding 表计算 L2，改变 batch 会同时改变累计正则更新次数和梯度噪声，因此按 epoch 和累计步数读轨迹，并将该候选的效果解释为批量方案的合成效应。 [MPT-Rec 论文](https://arxiv.org/abs/2408.17214) · [公开设置](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)

第 50 轮为诊断位置。若当轮结束仍无连续 8 轮严格未提升，则原 fit 继续到满足 patience 或到第 60 轮。保留第 50 与第 60 轮前的最佳点及最后 8 轮的增量。触顶且最后 8 轮出现新最佳时标记预算仍受限，训练预算结论按截尾轨迹解释。到达预定上限后按现有 Validation 规则冻结，本轮预算到此结束。

## 6. 涉及模块和文件

- 新增 `recheck/examples/train.py`、`recheck/run.py`、`recheck/configs.json`。入口接受 `--model --dataset --data --seed --device --output`，支持现有 `--graph-source --cache-dir --threads` 语义。参数采用规范数据路径，`--output` 指向复查的 raw 根目录。候选由已审 `configs.json` 选择，种子 2023–2026 读取已冻结配置。
- 新增 `recheck/mpt_rec.py`。以薄层调用原 `MPT-Rec` builder，对传给该 builder 的局部配置副本设置 GRL 的 `max_epochs=grl_horizon_epochs`，公共 fit 继续使用真正的 60 轮上限。显式记录这两个值。MGOE、MMFI 的新增适配文件见专项设计。
- 公共训练和端点复用原 `data.py`、`runner.py` 的 `Population`、`Packed`、`graph_keys`、`fit`、`Selection` 与 `final_evaluate`。旧版冻结器以 LR 为唯一候选标识，复查的矩阵冻结、校验与选点凭证由新入口实现，继承端点要求的字段。
- 启动复用 `research_report/published_models_20261215/gpu_replay_launch.py` 的设备采样、前台子进程、CUDA 可见卡与 allocator 约束。用复查的入口、输出目录、源码摘要与准入条件构造启动计划。
- 原始记录、逐种子对照、图表和报告位置为 `research_report/published_models_20261215/recheck/`。复用 `tables.py` 的指标、支持量、聚合和成本计算规则；新的汇总入口解析复查矩阵和候选 ID，旧入口及已发布结果留在原路径。

## 7. 实现要求

- `configs.json` 以模型和数据集索引，每个候选含唯一 `id`、`lr`、`overrides`，及有需要时的 `model_module`。从原 CONFIG 合并专项允许字段，解析后固定全量有效配置、路由和候选模块。候选 ID 是调参记录、事件目录和胜者的键，允许不同候选共用 LR。
- 冻结矩阵与选点凭证绑定既有 `runner.source_receipt`、复查共享可执行文件、该模型候选可执行模块与依赖的源码清单、该模型与数据集的经审候选配置摘要。按组对规范化的记录计算配置摘要，便于独立复核和运行。保留原来源摘要给原端点校验使用，进入 `final_evaluate` 前重新验证复查源码、冻结胜者、种子条目、配置、状态、人口与图来源。Test 数组仅由原端点在授权写入后加载；EXP068 缓存建立沿用既有逻辑。
- seed 2022 先完成所有 Validation 候选比较，再写同组冻结凭证。保留胜者快照并及时释放落选模型、优化器的 GPU 内存。并发使用种子文件锁，已完成或已授权的种子不得生成第二个正式端点。凭证和结果写入沿用原原子 JSON 约定。故障留存尝试日志并核对授权状态，训练权重仅存在进程或既有受控 RAM 中。
- 运行环境为 `/home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env/bin/python`。RUN 前实测 CUDA/PyTorch、版本和显卡 UUID，显式提供绝对数据路径。由本会话的 native runner 前台监督，按卡独立调度。本会话完整进程显存实测合计低于 8192 MiB 的 85%、主机 RAM 使用率低于 90%时，可以在该卡为新任务核对物理空间和启动余量。启动余量计入本会话 8192 MiB 硬上限，启动及分配后重新采样。沿用旧采样的 NVML 数据和 PID 归属，其他会话进程仅影响设备物理可用空间。功耗与进程数供记录。OOM 按相同配置排查和重试，保留失败和资源记录，所有训练使用 GPU。

## 8. 必需消融

- MPT-Rec 的 `long-b4000-lr001` 用自身前 10 轮复现旧预算的选点范围。比较前 10 轮最早最佳与完整轨迹最早最佳。另与原配对 seed 的 Validation 凭证和旧学习曲线核对，注明 CUDA/运行时数值差异。seed 2022 必有这一严格控制。若该候选成为胜者，对五个种子都计算该控制；若其他候选胜出，则同轨迹预算因果判断限于 seed 2022，其五种子正式差值反映获选方案。
- 比较另两项 seed 2022 候选与上述长轨迹。将 \(A_{\le10}\) 定义为 `long-b4000-lr001` 前 10 轮的最佳 Validation Macro AUC。每个候选报告首次达到这一分数的 epoch、耗时和各域累计步数，保留全部搜索记录。另在第 5、10、20、30、50 轮汇报仍运行的候选的 Validation 六格指标，使用已保存的逐轮日志按累计步数比较同域指标。

## 9. 预期日志与报告

- 复查 raw 目录每组保留 `CONFIGURATION_FROZEN.json`，每次保留命令、有效配置、按候选 ID 区分的 `events.jsonl`、`SOURCE.json`、`RECHECK_SOURCE.json`、`POPULATION.json`、`CANDIDATE_SEARCH.json`、`SELECTION_FROZEN.json`、`TEST_AUTHORIZED.json`、最终 `seed_*.json` 与失败退出信息。记录绝对数据路径、硬件与软件版本、GPU UUID、种子、配置和选中状态摘要、数据和授权摘要。Validation 保存每轮，Test 保存选中点。
- 每个读出保存六格支持量和正负样本数、AUC、LogLoss、域与任务平均及六格 Macro。每轮记录 LR、实际和累计优化步、停止原因、选中轮和上限。MPT-Rec 每域记录融合与共享 BCE、潜在分类 NLL、L2、总目标、GRL 系数区间、潜在类计数、重分配次数与变更行数。源审查区分论文公开方案、上游实现和本地适配。
- 成本记录成员及合计参数量，模型构建、数据准备、训练、重分配或图建模、Validation、Test 的墙钟与可得 CUDA 时间，以及峰值 allocated/reserved、进程显存和主机 RSS。正式 winner fit 计一次，落选与额外 Train/Val 诊断计入搜索，另列准备与 Test。复用原图缓存记账区分冷启动和命中。
- 输出逐种子数据、五种子均值和样本 SD、配对差的均值、方向和 95% t 区间，兼报 2023–2026 的敏感性检查。最终表保留 EXP088 原数据，另列复查新数据、配对差与 Validation 推荐决策，并同表对照同人口 EXP068 的 M3oE、HyperGate、AutoIFS 和自研变体。分析六格、域与任务、样本规模、独立的难度证据、参考性能变化和训练阶段，标注 STRONG、MEDIUM 或 WEAK。

## 10. Reviewer 验收

1. 对照冻结计划检查六组候选至多三条，候选全部在 seed 2022 依同序完成，精确平手与 epoch 最早最大规则有可审的简单检查。已胜出的 2022 状态原样晋升，同一配置用于后四种子。
2. 从主入口追踪 Train/Validation、冻结、状态校验、Test 授权与读取的唯一调用路径。用替换源码或候选 ID、历史或当前人口身份、矩阵摘要等可改变入选结果的情形核对拒绝条件，确认原 CLI 和原表仍使用历史协议。
3. 用小夹具验证 MPT-Rec 局部构建参数。旧版与 `long-b4000-lr001` 在前 10 轮的 GRL 系数、初始化、优化器、批序、损失与重分配触发相同。验证长候选的 GRL 单调、三域独立、偶数轮全域覆盖各训练行一次、持久状态可恢复、候选间无权重或优化器传入。核对同 LR 的两个候选各有独立身份和成本。
4. 复核 launch 记录、CUDA 运行环境及 8192 MiB/RAM 条件。每组须有五条有效且同人口的新结果和五条历史 Validation 配对后才能产生推荐结论；推荐规则可由 Validation 凭证重算。未完成组保留全部现有记录和具体阻塞。

## 11. 可证伪条件

- 若 `long-b4000-lr001` 达到 Validation 平台而第 10 轮后没有更高最佳点，则该数据集与种子的旧预算解释被反证。把最佳点提高至少 0.002，且第 10 轮后存在连续三个 epoch 均高于 \(A_{\le10}\) 至少 0.001，作为存在实质预算效应的描述性标准。若仍触顶且晚期改进，视为未观测到平台。若与 EXP068 的差距仍大，按改善量和剩余差距评价预算能解释的幅度。
- 若较小 batch 或较高 LR 在相同长训练规则下，既未更早达到 \(A_{\le10}\)，也无较高最佳点，对应优化解释缺乏支持。seed 2022 的候选差解释搜索结果，五种子一致性决定该方案能否升级为推荐。
- 若整组 Validation 改善不满足第 5 节规则，EXP088 整组继续作为推荐。把 Test 的方向、六格与 LogLoss 的改善或恶化作为独立观察报告。人口、路由、选点或源码身份校验不通过时，该比较技术无效，修正到可审状态后再作结论。
