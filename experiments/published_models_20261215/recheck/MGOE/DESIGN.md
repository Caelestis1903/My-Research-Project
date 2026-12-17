# MGOE 低分复查设计规格

## 1. 研究问题与诊断依据

在 EXP068 的 MovieLens-1M 和 KuaiRand-Pure 原始人口上，恢复上游宏图聚合的输出尺度、为 MovieLens 冷用户训练共享嵌入、提高 KuaiRand 显式 L2，哪些改动能提高六格 Validation Macro AUC？同轮和选中轮的 LogLoss、分域任务指标及历史覆盖能解释多少差距？历史对照为 EXP088 MGOE，公开实现固定于 `5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28`。 [原适配](../../MGOE/DESIGN.md) · [公共设计](../DESIGN.md) · [论文](https://arxiv.org/abs/2506.10520v5) · [公开源码](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28)

| 已核对的事实 | 影响路径 |
|---|---|
| 上游 Q/K/V 存在普通列表中，注意力在长度为 1 的键轴做 softmax，实际得到宏邻居的结构加权和、微邻居的掩码求和。EXP088 注册参数并沿邻居轴归一化。均匀注意力下，宏输出相当于上游结构加权和再除以活跃簇数，微输出由和变成均值。 | 尺度差异可能改变宏图和历史相对微观 ID 的权重。恢复输出尺度也可能放大邻居数量偏差。 |
| MovieLens 三域 Train 行数为 155,949、318,599、325,619，其中按查询前缀未见用户的行分别为 150,218、304,014、317,166。Validation 用完整 Train 图时的未见用户行分别为 20,862/27,111、27,065/35,523、28,249/37,387。现有未知用户行仅收正则更新，缺少来自 Train BCE 的梯度。 | 上游 Taobao 预处理要求目标用户和物品均有历史。EXP068 完整人口有大量自然前缀冷行，可用这些行学习共享用户嵌入，检验冷启动适配。 |
| MovieLens 历史 LR `0.005` 五 seed 的早停选点为 E5–E6，Validation Macro AUC 范围 `0.739220–0.740739`。seed 2022 的 E5 AUC/LogLoss 为 `0.739986/0.551008`，E10 为 `0.736384/0.568721`。LR `0.001` 的最高 AUC 为 `0.734910`。 | 现有预算已覆盖 AUC 峰值，优先检验冷启动和聚合。 |
| KuaiRand 历史 LR `0.005` 的五个最优均在 E1–E2，Validation AUC 为 `0.691810–0.700276`。seed 2022 从 E1 到 E6 的 AUC 由 `0.700276` 降至 `0.677425`，LogLoss 由 `0.447491` 升至 `0.517577`。d2 两任务 Train BCE 由 `0.619105/0.688002` 降至 `0.429525/0.553351`。LR `0.001` 的最高 AUC 为 `0.695922`，选中 LogLoss 为 `0.482782`。 | 训练与验证方向分离支持检验过拟合或环境变化。论文正则网格中的 `5e-5` 提供单变量检验。 |
| KuaiRand d1 两任务正率在 Train 为 `0.377832/0.256083`，在 Validation 为 `0.209737/0.111521`。历史 seed 2022 选中点 d1 LogLoss 为 `0.518884/0.393139`，采用 Train 正率的常数预测为 `0.579154/0.414755`，Validation 标签分布熵为 `0.513608/0.349683`。d2t1 的模型 LogLoss `0.705067` 高于 Train 正率常数的 `0.690558`。 | 排序能力和概率误差可呈不同方向。固定 Train 正率只作概率参照，按域任务查看平均预测与标签流行率。 |
| KuaiRand seed 2022 的 d0 完整 Train 物品图有 6,181/6,200 个物品进入一个簇。d0、d1、d2 的 Validation 人口为 2,692、246,232、1,843，长观看正率分别为 0.038、0.112、0.450。 | 图表示辨识度、支持量、任务正率和跨阶段变化各有独立影响。保留当前宏图作为共同条件，按域任务解释结果。 |

论文 §4.1 与附录 A.1 使用 Taobao、QB-video、QK-article 的四行为任务。公开 Taobao 脚本按时间分出历史和预测窗口，并筛掉窗口内缺少用户或物品历史的行。EXP068 的三域双任务、完整人口和六格 Validation 选点定义本地比较的范围。原论文的绝对 LogLoss 随行为正率、人口及选点规则而变化。 [论文 §4.1、附录 A.1](https://arxiv.org/abs/2506.10520v5) · [历史 Validation 与 Train 记录](../../../../research_report/published_models_20261215/raw/MGOE/) · [上游窗口构造](https://github.com/RainmannnnN/MGOE/blob/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28/data/taobao/data_process.py#L356)

## 2. 待检验假设

- 恢复上游输出尺度可提高 seed 2022 的最佳六格 Validation AUC，并改善宏图和历史有支持的人口的指标。
- MovieLens 自然前缀冷行若能对共享用户嵌入提供监督，冷用户 Validation 的 LogLoss 会下降或 AUC 会提高。以已见用户的指标检验改善的分布。
- KuaiRand 较强 L2 若缓解过拟合，应减小同轮的 Train/Validation 分离和概率偏差，降低 Validation LogLoss，并可能提高最优 AUC。

## 3. 改动变量与候选

按表中顺序比较。每条 `lr=0.005`、batch 1024、最大 10 轮、最少 4 轮、patience 5。公共配置每条含 `id, lr, overrides, model_module`。相对模块路径为 `MGOE`，`overrides` 使用顶层 `attention_scale`、`cold_user_embedding` 及嵌套 `architecture.explicit_l2`，保留原 architecture 其他字段。候选冻结使用完整有效配置。

| 数据集 | 候选 ID | `attention_scale` | `cold_user_embedding` | `architecture.explicit_l2` |
|---|---|---|---|---:|
| MovieLens | `source_scale` | `source_count` | `entity` | `1e-5` |
| MovieLens | `source_scale_cold` | `source_count` | `snapshot_oov` | `1e-5` |
| MovieLens | `cold_only` | `normalized` | `snapshot_oov` | `1e-5` |
| KuaiRand | `source_scale` | `source_count` | `entity` | `1e-5` |
| KuaiRand | `source_scale_l2` | `source_count` | `entity` | `5e-5` |
| KuaiRand | `l2_only` | `normalized` | `entity` | `5e-5` |

历史 EXP088 `0.005` 组的五 seed 冻结 Validation 是 `normalized/entity/1e-5` 对照。两条历史 `0.001` 轨迹用于诊断。 [历史配置](../../../../research_report/published_models_20261215/raw/configs/MGOE.json)

## 4. 固定项

固定 EXP068 自然原行序 80/10/10、原始行键和指纹、标签和全人口。MovieLens 任务为 `rating > 3` 和 `rating > 4`，KuaiRand 为 `is_click` 和 `long_view`。每域独立训练一个双任务成员。固定 Train 前缀、标签并集秩、20 簇加权 Gram KMeans、簇对齐、两跳双侧宏图、温度 1.3、双侧最近 20 条历史、维度 10、专家数与宽度、共享专家、对侧专家输出的 `detach()`、Dice 塔和可训练级联。固定 FP32 CUDA、耦合 Adam、betas `(0.9, 0.999)`、eps `1e-8`、weight decay `1e-5`、shuffle、原尾批和批序随机数。成员 seed 为正式 seed 加 `100000 × route_id`。损失保留两个任务的平均 BCE 之和、显式 L2，L1 为 0。

各候选用 seed 2022，从配对初始化开始。三个域成员每次完成相同 epoch 后计算六格等权 Macro AUC，每条轨迹取全精度最早最大点。候选严格并列按表顺序。冻结唯一胜者配置及三成员选中状态，复用胜者 seed 2022 的选中状态，独立训练 2023–2026。在公共冻结门下每个胜者种子做一次新 Test。五 seed 推荐只使用配对 Validation，要求均差大于 0 且至少 4/5 严格改善。 [公共设计](../DESIGN.md)

## 5. 数学与算法定义

**邻居聚合。** 令 $M$ 为有效集。宏侧是该行快照和对应侧上的活跃簇，微侧是未被 padding 掩码的历史事件。保留 $a_j=\operatorname{softmax}_{j\in M}((Qe_j)^\top Ke_{\mathrm{center}}/\sqrt{2d})$ 和注册的 Q/K/V。宏输出为 $g\sum_{j\in M}a_j w_j Ve_j$，其中 $w_j$ 是现有对数平滑结构权重。历史输出为 $g\sum_{j\in M}a_j Ve_j$。`normalized` 取 $g=1$，`source_count` 取 $g=|M|$。空集输出为零。均匀分数时恢复上游的求和尺度，非均匀分数时保留可学习权重。每行计数直接乘于聚合结果。 [上游注意力](https://github.com/RainmannnnN/MGOE/blob/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28/code/model.py#L22) · [本地实现](../../MGOE/model.py#L23)

**冷用户微观表示。** 对 `snapshot_oov`，`u_seen[version,user]` 为真时保留真实用户微观嵌入，否则取现有 OOV 行 `len(u_vocab)+1`。用该行生成当前用户的任务及共享微观嵌入和用户侧 attention key。Train 与推理使用同一规则。原用户 ID 继续用作宏图行、频数和用户历史的查询键，历史邻居按自身 ID 取嵌入，物品路径沿用原版。OOV 从自然冷 Train 行收到 BCE 更新，空历史仍为空。`entity` 沿用原按当前 ID 查表。 [原身份与读出](../../MGOE/model.py#L154)

**级联、损失和概率。** 保留 $q_0=\sigma(z_0)$、$q_1=\sigma(z_1+wq_0)$，$w$ 是注册标量。保留 $p_0=q_0\sigma(10)$ 及 $p_1=q_1\sigma(F[u,c(i),1])$，用稳定等价 logits 计算 BCE。$F$ 是前缀内真实任务正事件数，重复事件保留。未见用户、未知簇或零频数时 $F=0$，故 $p_1=q_1/2\in(0,0.5)$。0.5 是概率上界，有正例时其单行 LogLoss 至少为 $\log 2$。正率低于 0.5 的组仍可在该范围内得到合理的边际概率。保留上游零频数校正。Validation 诊断读出可比较同状态未校正的 $q$，正式目标、选点及推理均使用 $p$。L2 候选只将 $\lambda\sum_{v\in\theta}\Vert v\Vert^2$ 的系数提高到 `5e-5`，Adam 的耦合衰减仍为 `1e-5`。 [论文式 22–24 及 §4.1.3](https://arxiv.org/abs/2506.10520v5) · [上游优化器](https://github.com/RainmannnnN/MGOE/blob/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28/code/main.py#L57) · [本地损失](../../MGOE/model.py#L228)

## 6. 涉及文件与接口

- 新增 `recheck/MGOE/__init__.py` 及必要的 `recheck/MGOE/model.py`。沿用 `ROUTING = "mtl"`、`CONFIG`、`build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`、`prepare_graph_keys`、`graph_source_identity`、`graph_receipt`、`graph_coverage` 和 `[B,2]` logits 契约。模型变动集中在邻居输出尺度和当前用户微观查表。在共享 `recheck/configs.json` 注册表中候选。 [原入口](../../MGOE/__init__.py)
- 复用原 `MGOE/graph.py`、`MGOE/graph_keys.py`、`MGOE/_cache.py`、三项 `__graph_user`、`__graph_item`、`__graph_time` 及同域 Train 包。训练图缓存可跨候选和 seed 复用。复用公共训练、选点和冻结 Test 端点，复查 raw 写入新目录，历史实现、记录和表保留原路径。 [图构建](../../MGOE/graph.py#L202) · [身份校验](../../MGOE/graph_keys.py#L127)
- 诊断入口为 `validation_diagnostics(members, weights, train, validation, *, batch_size, device)`，由公共 fit 在复制候选选中模型状态后调用一次。按选中模型权重、原路由和原验证批次推理，返回可序列化指标与成本。Train 包在此只计算参照正率，预测不接收标签。新增适配模块及诊断实现纳入公共源码摘要，通过 `SOURCE_DEPENDENCIES` 声明入口使用的复查文件。

## 7. 实现要求与泄漏核查

1. 核对身份。MovieLens 用 CSV 的 `user_id/movie_id/timestamp` 原行键。KuaiRand 用 P3 三源日志稳定重建的 `user_id/video_id/time_ms`，对已授权角色保存源标识、逐行 36 列投影对齐和行键摘要。预处理以同域 Train 包及 Train 标签为构图器的唯一人口。Validation 和 Test 的身份作为固定图查询键，标签只受相应指标器访问。
2. 查询快照继承原版 0%、10%、30%、60%、100% 的同域 Train 前缀和整时间并列组规则。检查每个 Train 行查询的前缀中最大时间严格早于该行。用重复用户-物品对和时间并列夹具，分别翻转被预测 Train 行两任务的标签，验证该行及同时间其他被预测行的图量、簇、频数、历史、OOV 选择和固定参数输出一致。其后合法历史快照允许随标签更新。Validation 以 `y=None` 使用完整 Train 图，替换对齐后的 Validation 标签验证推理输出不受影响。MovieLens Train/Val 审计确认无 Validation 行早于该域 Train 末时间，d2 有 1 行恰与末时间并列且原行键不同。按 EXP068 的离线角色定义使用完整 Train 图，并记录边界统计。
3. 对每个冻结状态核对聚类及校正频数由同一 Train 图缓存还原。Validation 和授权 Test 使用候选选中的三成员、冻结 E 轮权重及完整 Train 图。检查稳定 logits 概率与源乘积、已见零频数和 OOV 边界，确认第二塔接收未作校正的 $q_0$。Dice 延用上游批内统计，推理数值会受同批其他输入影响。推理固定原行顺序、批量 1024 和原尾批。同批输出在状态恢复后须一致。
4. 在非退化批次中，从 BCE 核对两侧 Q/K/V、当前任务门和级联获得有限非零梯度。单个任务的专家融合中，对侧专属专家的直接值路径梯度为零。完整第二任务可以经 $wq_0$ 回传第一塔。两个任务均可使用共享专家和宏表。`snapshot_oov` 用自然冷行证明 BCE 更新 OOV，验证暖用户的微观查表值与原规则相同。`entity` 下真实 ID 的 Train BCE 对 OOV 无直接梯度。梯度检查使用 BCE 分量，避免用 L2 非零梯度冒充数据路径。

## 8. 对照与预算

尺度效应看 `source_scale` 对历史 `0.005`，以及 MovieLens 的 `source_scale_cold` 对 `cold_only` 或 KuaiRand 的 `source_scale_l2` 对 `l2_only`。冷启动和正则效应分别在归一化尺度和上游尺度内比较。看相同 epoch 和累计步数的六格、最佳轮和末轮。历史运行时或后端若不同，涉及历史轨迹的比较按同人口档案对照解释。冷用户和零频数分组的直接候选比较来自新 seed 2022 诊断，五 seed 评估的是获选方案的配对效果。

每轮 MovieLens 三域更新数为 153/312/318，KuaiRand 为 169/1704/88。历史 AUC 在 E6 或更早见顶，沿用 10/4/5。每数据集最多 7 次 fit，包含 seed 2022 的三条候选和胜者后四种子。历史 seed 2022 LR `0.005` 的 MovieLens 10 轮约 115 秒训练、三图约 8 秒构建，KuaiRand 6 轮约 274 秒训练、三图约 22 秒构建。实际按设备、有效轮数、诊断和缓存状态记账。每张卡本会话占用上限 8192 MiB，主机 RAM 低于 90%，按公共调度记录完整进程显存。 [公共设计](../DESIGN.md)

## 9. 日志

- 每轮保留六格 Validation AUC、LogLoss、正负支持量、域与任务和宏汇总。逐域记录两个 BCE、显式 L2、总目标、实际更新数、LR、选中轮和停止端。确认候选对应种子、初始化与批序。
- 图缓存凭证记录前缀时间、行键、图边数、簇重合与占用、缓存命中及 RAM。分域记录 Train 和 Validation 的全域未见、当前前缀冷用户/物品、历史覆盖，以及 $F=0$ 和 $F>0$ 的支持量。
- 对 seed 2022 每个候选在其选中状态补做一次 Validation 读出，原批次预测后按组汇总。每域任务报告已见/冷用户及任务 1 的 $F=0,F>0$ 两组的支持量、正率、平均 $p$、AUC（正负均有时）和 LogLoss。另报同状态 $q$ 的 AUC 和 LogLoss，以及固定 Train 正率常数的 Validation LogLoss。诊断结果与额外成本独立记录，选点用正式 $p$ 的六格 AUC。可复用 `Packed` 和成员路由，在冻结扫描中将必要的中间量交给 Validation 指标器聚合。
- 按公共协议保留各成员和合计参数量、建图和对齐、训练、Validation 和授权 Test 开销、显存、RSS。共享图按缓存键记录冷构建和命中。最终给出候选以及胜者和历史的逐 seed 对照、均值、样本 SD、方向和证据等级。

## 10. 审查验收

1. 三候选的配对配置和顺序精确。用小夹具在相同权重、同批、同图验证 `normalized/entity/1e-5` 的 logits、损失和一步 Adam 与原实现等价。历史 Validation 提供正式对照。组合候选之外的两个因素可独立切换，原模型架构、路由、人口与图身份保留。
2. 用显式循环验证两种聚合。均匀分数和 $m>0$ 个有效邻居时，恢复尺度与归一化处理相差 $m$ 倍，前者等于上游宏结构加权和或历史和。检查非均匀分数、空集、单邻居、重复事件、单例尾批和稳定概率。两个 L2 档位的显式罚项在相同权重下相差五倍，BCE 定义和 Adam 衰减相同。
3. 从公共入口追踪域内 Train 专用构图、身份验证、前缀排除目标行、Validation 标签隔离、冻结图与成员的推理读取。确认预设快照修正实际进入 Train 与评估，六格覆盖、最早最大值、候选排序、2022 状态原样晋升和恢复均可从记录复核。Test 访问次数、来源及硬件合规采用公共验收。

## 11. 可证伪条件

- 两个尺度对照均缺少 Validation AUC 提升，且有历史支持的人口也无改善，则数据不支持聚合尺度导致低分。两个尺度方向不一致时，报告交互及适用数据集。
- MovieLens 冷用户 LogLoss 和 AUC 在两种尺度下均无改善，或全员增益主要来自已见用户组，则数据不支持冷用户嵌入是改善机制。原人口的冷启动覆盖仍影响论文间比较。
- KuaiRand 加强 L2 后同轮 Validation LogLoss、预测偏差及 Train/Val 分离均无改善，则缺乏正则不足的证据。若改善仅在概率指标或部分域任务出现，报告相应范围。在 E10 出现新最佳的候选标记预算截尾。
- 胜者达不到公共配对 Validation 门时继续推荐历史 EXP088。若 AUC 上升同时 LogLoss 恶化或某项任务下降，报告具体范围。只有通过人口、图、参数及选点校验的结果进入正式比较。
