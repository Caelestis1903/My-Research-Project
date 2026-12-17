# MMoE-MTL 与 PLE-MTL 设计规格

## 1. 研究问题

在 MovieLens-1M 和 KuaiRand-Pure 的 EXP088 固定协议上，分别复现原论文的 MMoE 和 PLE 域内双任务架构，测量其六格 AUC 与 LogLoss，并比较两者及同协议已发表模型的表现。各域独立训练一个成员，三个成员构成一个可选点的模型状态。

## 2. 待检验假设

M3oE 表 2 在两个数据集上均报告 MMoE-MTL 的整体 AUC 高于 PLE-MTL。本次检验该方向能否在 EXP088 人口、特征和选点下按数据集重现。逐格 AUC 与 LogLoss 各自检验，保留不同任务或域方向相反的结果。 [M3oE §3.2–3.4 和表 2](https://arxiv.org/pdf/2404.18465v3)

## 3. 变化变量

MMoE 通过两个任务门读出同一组专家。PLE 在两层抽取中区分两个任务专属专家组和一个共享专家组，并逐层传递共享信息。两个模型按相同的四候选预算搜索初始 Adam 学习率和各自的专家数。

## 4. 固定变量

复用 EXP088 的自然原行序 80/10/10、Train 词表与年龄缩放、固定列和标签定义、自然尾批、FP32、六格等权 AUC/LogLoss 及 seeds `2022–2026`。MovieLens 的域为年龄 `{1,18}`、`{25}`、`{35,45,50,56}`，任务为 `rating > 3` 和 `rating > 4`。KuaiRand 的域为 `tab=0,1,4`，任务为 `is_click` 和 `long_view`。每域每轮无放回遍历自然 Train 行，按 EXP088 的 `seed + 100000 × route_id` 隔离路由随机流。每个样本的两个标签与该域成员的一次前向对应。 [EXP088 设计与数据](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md) · [EXP088 数据、路由与选点](../../research_report/published_models_20261215/REPRODUCTION.md#数据路由与选点) · [EXP068 自然人口协议](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP068.md)

## 5. 算法与来源审计

### 共同输入与损失

按 `schema["columns"]` 从 `Batch.x` 读取每个字段，按顺序拼接宽度 16 的字段向量。每个类别字段独立使用 `Embedding(schema["vocab_sizes"][name],16)`，零 ID 是上游保留的未知类别索引，对应可学习向量。保留 `domain_indicator` 作为既有类别特征和路由键。每个连续字段以 `Linear(1,16)` 编码已缩放的值，MovieLens 使用年龄，KuaiRand 的输入全为类别字段。类别 embedding 与线性层权重使用 Xavier uniform，线性偏置初始化为零。专家和塔隐藏层使用 `Linear → ReLU`，门使用无偏置线性层在专家轴做 softmax，任务塔末层使用单输出线性层。模型统一返回两个 logits，训练用 FP32 `BCEWithLogits`，评价计分器负责 sigmoid。

设 \(L_t=|I|^{-1}\sum_{i\in I}\mathrm{BCEWithLogits}(z_{it},y_{it})\)。MMoE 直接使用通用损失 \((L_0+L_1)/2\)。PLE 公式 (9) 中的观测掩码均为 1，两个 EXP088 标签均已观测，零标签保留负例语义。`PLE.training_loss(batch, output, *, epoch, batch_index)` 实现式 (8)–(10) 的 \(L=\sum_t\omega_{t,0}\gamma_t^{\mathrm{epoch}-1}L_t\)，其中 trainer 的 `epoch` 从 1 开始，同轮内权重相同，权重直接乘各任务 BCE 后求和。配置固定 `task_loss_weights=[0.5,0.5]` 和 `task_loss_decay=[1.0,1.0]`，对应等权训练。目标数据没有已发表的任务权重衰减率，本地冻结该值。 [PLE §4.3](https://doi.org/10.1145/3383313.3412236) · [EXP088 `Batch` 与 `Packed`](../published_models_20261215/data.py)

### MMoE

给定域内输入表示 \(x\)，并行计算共享专家 \(e_j(x)=\mathrm{ReLU}(A_jx+b_j)\)，\(j=1,\dots,E\)，每个专家宽度 256。两个独立门各自读取同一个 \(x\)，对全部 \(E\) 个专家打权重 \(p_t=\mathrm{softmax}(W_t x)\)，混合 \(v_t=\sum_jp_{tj}e_j(x)\)。每个任务有独立的 `[128,64]` 隐藏层任务塔，从 \(v_t\) 产生 \(z_t\)。全部专家参与可微混合，两任务分别更新各自的门与塔，并共同更新域内专家和输入 embedding。 [MMoE §4.2，式 (6)–(8)](https://doi.org/10.1145/3219819.3220007) · [MMoE 全文](https://openreview.net/pdf/f882371dc9facbe888493796f280807f2535a69e.pdf)

### PLE

两个任务流和共享流均从 \(u_0^0=u_1^0=u_s^0=x\) 开始。抽取层 \(\ell=1,2\) 的单层 ReLU 专家宽度依次为 `256,128`。在层 \(\ell\)，组 \(g\in\{0,1,s\}\) 的专家栈 \(E_g^\ell\) 由各个独立专家对 \(u_g^{\ell-1}\) 的输出构成。各组同层各有 \(K\) 个专家。

- 任务 \(t\) 的门读取 \(u_t^{\ell-1}\)，按 `[本任务组, 共享组]` 的顺序对 \(2K\) 个输出做 softmax 加权和，得到 \(u_t^\ell\)。
- 第一层共享门读取 \(u_s^0\)，按 `[任务 0 组, 任务 1 组, 共享组]` 的顺序对 \(3K\) 个输出做 softmax 加权和，得到 \(u_s^1\)。本层所有专家与门使用同一层的输入快照。
- 第二层保留共享专家并供两个任务门使用。两个任务输出 \(u_t^2\) 各自进入一层宽度 64 的 ReLU 塔和线性 logit 层。第一层共享路由保留跨任务梯度，两任务各自的第二层专属专家只从自己的任务损失接收梯度。

该配置沿用原论文两层抽取和单层专家的实验结构，将文中 `[256,128,64]` 隐藏宽度沿输入至任务输出路径分配。 [PLE §4.1–4.2，式 (2)–(7) 与图 5，§5.1.3](https://doi.org/10.1145/3383313.3412236) · [PLE 全文镜像](https://github.com/guyulongcs/Awesome-Deep-Learning-Papers-for-Search-Recommendation-Advertising/blob/dc744bf3a22fbf7a5a122ef3506b08a01077595d/04_Ranking/2020%20%28Tencent%29%20%28Recsys%29%20%2A%2A%20%20%5BPLE%5D%20Progressive%20Layered%20Extraction%20%28PLE%29%20-%20A%20Novel%20Multi-Task%20Learning%20%28MTL%29%20Model%20for%20Personalized%20Recommendations.pdf)

### 上游审计与本地选择

核对 `easezyc/Multitask-Recommendation-Library` 固定提交 `32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428` 的模型、层、配置及训练入口。按论文公式编写本地模块，按项目 `Batch` 适配输入。 [MIT 许可](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/LICENSE)

| 位置 | 上游行为与本地选择 |
| --- | --- |
| MMoE | 共享专家栈、两任务独立 softmax 门与独立塔符合论文。源码例程用 `[512,256]` 专家、`[128,64]` 塔和带偏置 gate。采用单层 ReLU 专家与论文式 (8) 的无偏置门。 [模型](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/mmoe.py#L13) |
| PLE | 专属门与共享门的选择范围符合论文，最后一层共享门在构造时注册但未调用。只实例化第一层共享门。保留最终共享专家。源码的 `from layers` 裸导入不适配 `models.ple` 的包入口，使用本地包内相对导入。 [模型](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/ple.py#L23) |
| 支持层 | 上游用单表加字段偏移、固定拼一个连续投影，并在各隐藏层加入 `BatchNorm1d` 和 dropout。采用各字段独立表、仅编码真实列、论文的 ReLU 隐藏层和无偏置门，支持自然尾批 `B=1`。 [层](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/models/layers.py) |
| 训练与评价 | 上游以概率 BCE 等权训练，其 AliExpress 入口每轮读 Test 并据此落盘选点。采用稳定的 logits BCE 与 EXP088 六格验证读出。本地 Adam、batch 和基准 LR 以该入口为参考，embedding 宽度 16 来自 M3oE §3.3。 [训练入口](https://github.com/easezyc/Multitask-Recommendation-Library/blob/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428/main.py#L151) · [M3oE §3.3](https://arxiv.org/pdf/2404.18465v3) |

MMoE 原文的合成实验使用 Adam 和 8 专家，Census-income 以主任务验证 AUC 调参，工业方案用 SGD 且在已有共享底座的顶层用 MMoE。本地沿用 §4.2 的直接输入架构，所有任务同权。PLE 原文的腾讯任务包含回归和任务特有支持，Ali-CCP 的 CTR/CVR 也采用其自身任务定义。这里比较基于共同的两列全曝光二分类标签。 [MMoE §5–6 全文](https://openreview.net/pdf/f882371dc9facbe888493796f280807f2535a69e.pdf) · [PLE §4–5 全文镜像](https://datawhalechina.github.io/torch-rechub/file/PDF/2020%20%28Tencent%29%20%28Recsys%29%20%5BPLE%5D%20Progressive%20Layered%20.pdf)

## 6. 实现文件与接口

- `MMoE/{__init__.py,model.py,config.json}` 和 `PLE/{__init__.py,model.py,config.json}` 位于当前实验目录。两个包均导出 `ROUTING = "mtl"`、`CONFIG` 和 EXP088 的 `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`，校验 `num_domains=1` 和 `num_tasks=2`，从 schema 实例化模型。训练数据由共享 trainer 管理。
- 在当前实验目录的 `layers.py` 复用字段编码和简单 ReLU MLP。STAR 可共用结构和初始化相容的部分。各模型独立构造编码器、专家、门及塔实例。
- `forward(batch)` 返回 `[B,2]` FP32 logits，列顺序等于协议 `t0,t1`。共享 trainer 负责域路由、损失调度、选点和评价。MMoE 使用默认 BCE，PLE 损失钩子返回 `loss`、两个任务的未加权 BCE 和两个实际权重。对应参考入口为 EXP088 的 `runner.py`、`data.py` 与 `examples/train.py`。 [EXP088 `runner.py`](../published_models_20261215/runner.py) · [EXP088 `data.py`](../published_models_20261215/data.py)

## 7. 实现与配置要求

两个数据集与三个域共用候选表。每个模型 `config.json` 在固定配置旁提供有序的 `candidates`，MMoE 覆盖键为 `lr,num_experts`，PLE 为 `lr,experts_per_group`。固定 `batch_size=2048`、`embedding_dim=16`、Adam `betas=(0.9,0.999)`、`eps=1e-8`、coupled `weight_decay=1e-6`。使用常量 LR、原始模型在线状态和单次双任务 BCE 的 Adam 更新。每个域各自持有参数、优化器和随机流。训练预算与尾部峰值处理采用共用设计。

| 顺序 | `lr` | MMoE `num_experts` | PLE `experts_per_group` |
| ---: | ---: | ---: | ---: |
| 1 | 0.001 | 8 | 4 |
| 2 | 0.0003 | 8 | 4 |
| 3 | 0.001 | 4 | 2 |
| 4 | 0.0003 | 4 | 2 |

每个候选和 seed 在每轮同时完成三个域成员后，按原行键回填 Validation 两列分数。严格最大六格等权 Macro AUC 选点，并列取最早完整 epoch。每模型和数据集按五个 seed 的独立最高 Validation Macro AUC 等权均值选择候选，精确并列取候选顺序靠前者。正式 Test 在候选及同轮三成员状态共同冻结并获准后执行，从同一组选中状态计算 AUC 与 LogLoss。权重和优化器状态驻留内存，日志保留配置、指标与冻结凭证。

## 8. 必要比较及消融

两个完整模型的五种子配对比较，以及与同数据、同协议 EXP068/088 发表参照的比较，是本次基线复现的正式矩阵。2×2 Validation 网格可检查选定容量是否依赖学习率。组件拓扑由数学对照和梯度检查确认，本轮的性能矩阵只包含完整发表架构。PLE 与 MMoE 的模型级比较同时改变专家组织和层间路由，组件的独立效果留待匹配控制实验。

## 9. 日志要求

记录源代码提交及本地实现身份、配置候选顺序、三路由的 seed 与参数量、每轮行数、标签数、优化器步数、平均 BCE、Validation 六格与宏 AUC/LogLoss、选中 epoch、停止原因和选中状态哈希。正式结果给出每种子六格及宏 AUC/LogLoss、五种子均值和样本标准差、与参照的配对差值、标签基率、格支持量及训练成本。分析并列报告域大小、基线 AUC 和训练阶段。

## 10. 审查验收

1. 用人工指定输入和非对称参数，分别把两模型的门权重、专家混合及 logits 与独立公式对齐。确认 softmax 横跨专家且每行和为 1，测试两列顺序与 `B=1` 的前向和反向。
2. MMoE 单任务损失能更新同一共享专家池及本任务门/塔，另一任务门/塔梯度为零或未定义。PLE 单任务损失能经第一层共享门传到另一任务的第一层专属专家，另一任务第二层专属专家和另一任务塔梯度为零或未定义。用非饱和门及激活区间内的固定参数验明梯度路径，三种专家组及所有实际门均注册，第二层共享专家参与计算，第二层没有可训练的共享门。
3. PLE 损失用一行 `logits=[0,ln(2)]`、`labels=[0,0]` 的张量核验。默认配置在第 1 轮和第 3 轮均给出 `0.5×ln(2)+0.5×ln(3)`。测试配置 `γ=[0.8,1.1]` 在第 1 轮保持初始值，第 3 轮给出 `0.32×ln(2)+0.605×ln(3)`。确认返回的任务损失与权重各自正确。
4. 逐域检查不同参数存储、优化器隔离和正确子集。一域更新后，其他两域的状态及预测保持一致。每 epoch 每条 Train 行贡献两个观测标签，两个评价分割各行的每列均只计一次。单例尾批保留。
5. 用已有共用检查覆盖整组三成员的序列化内存恢复，以及相同峰值取最早和冻结前 Test 不可读的路径。配置覆盖只作用于指定键。测试范围为合成张量与协议接口检查，阶段边界遵从用户的运行授权。

## 11. 可证伪条件与论文参照

在每个数据集独立计算 `MMoE − PLE` 的五种子 Test Macro AUC 差值。正的配对均差且至少四种子为正支持论文所报告的方向。非正均差且至少四种子非正反驳该数据集的方向复现。种子方向分裂或数据集结论不同，按配对均差、区间和六格位置记录证据边界。LogLoss 独立报告，逐格方向相反时保留实际取舍。架构正确性由第 10 节裁定。

下表为 M3oE 表 2 的已发表值。六格顺序 `d0t0,d0t1,d1t0,d1t1,d2t0,d2t1` 对应原表的 1 起始下标。原表 LogLoss 的公布粒度为数据集整体。EXP088 汇总三分割的域总行数与 M3oE 表 1 一致，MovieLens 为 `210747/395556/393906`，KuaiRand 为 `178087/2236414/93165`。M3oE 公开 MovieLens 示例在切分前拟合输入人口的年龄缩放和分类编码，单域参数会先筛选该域。EXP088 在全数据 Train 分割拟合词表及缩放后做域内路由。M3oE 论文给出比较口径，但各基线的完整选点细节未公开。用指标差异定位需审查的种子、格和训练曲线，接受符合协议的结果及任何排序。 [M3oE §3.1–3.4 和表 1–2](https://arxiv.org/pdf/2404.18465v3) · [M3oE 官方 MovieLens 示例](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py#L21) · [EXP088 分割逐格汇总](../../research_report/published_models_20261215/tables/seed_metrics.csv)

| 数据集 | 模型 | 原表六格 AUC | 原表整体 AUC | 原表整体 LogLoss |
| --- | --- | --- | ---: | ---: |
| MovieLens | MMoE-MTL | .7535, .7696, .7658, .7873, .7319, .7463 | .7590 | .5127 |
| MovieLens | PLE-MTL | .7542, .7623, .7587, .7832, .7273, .7249 | .7518 | .5649 |
| KuaiRand | MMoE-MTL | .6203, .6019, .6881, .7091, .6408, .6432 | .6505 | .4407 |
| KuaiRand | PLE-MTL | .5856, .5348, .6808, .6939, .6363, .6332 | .6274 | .5405 |
