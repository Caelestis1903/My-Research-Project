# EXP093 · PLE-MTL 复现差距的数据协议与计分诊断

## 1. 研究问题

EXP092 扩展学习率和 batch 搜索后，统一协议的 PLE-MTL 在 MovieLens 为 0.766549 / 0.502962，在 KuaiRand 为 0.666486 / 0.453890（Test Macro AUC / Macro LogLoss），论文 Table 2 对应 0.7518 / 0.5649 和 0.6274 / 0.5405。KuaiRand 的 d0t1 AUC 差距尤其大。相同本地协议下，PLE 相对 MMoE 的整体 LogLoss 差为 −0.001960、+0.003915，论文为 +0.0522、+0.0998。数据协议、概率计分、训练阶段与模型及其配方的交互，分别能解释哪些差距？

已完成的 LR、batch、权重汇总及存档曲线诊断见 [EXP092 报告](../../research_report/ple_recheck_20261218/REPORT.md)。本次保留 EXP088/091/092 的正式基准与已冻结端点，建立独立的源协议诊断。论文值仅用于最终解释差距，实验矩阵不依论文分数变化。原 ±1.5% 区间作为历史复现目标列示。

## 2. 假设及来源

- H1（切分成员）。M3oE Table 2 的 MTL 是每域各训练一个双任务模型。官方 MovieLens 入口的 domain 参数使过滤先于 80/10/10 切分，EXP088 在全人口切分后才分域。ML CSV 已核验 SHA-256 一致。EXP092 已发现 KR 当前顺序的先分域切分将使 d0、d2 Validation 与全量先切分的对应 Validation 完全不交。成员、基率和训练支持量变化可能影响 AUC/LogLoss。
- H2（预处理）。公开 MovieLens 入口对筛选后的域在切分前拟合 MinMaxScaler 与 LabelEncoder。两次 LabelEncoder 的净结果为从 0 开始的连续值。EXP088 使用全局 Train 拟合、全局词表及 OOV。域内词表大小、未见值的映射、年龄缩放变化可能改变概率质量。区分域内 Train 拟合与包含 held-out 特征的全域拟合。
- H3（KR 作者数据）。用户已确认原文件 `/home_new/xzf/datasets/kuairand/kuai_rand.csv`（SHA-256 `1791e29af552ebd21adb4c791136089624cb9d4c8defabf0f39524b4dad69798`）直接获得自 M3oE 作者，未获得 PLE 训练脚本。该文件与 P3 原始事件键多重集合一致，近似按视频分组，P3 按日期时间排序。EXP092 记录两者全量 Validation 中 Train 已见 video_id 的覆盖分别为 60/250767 和 250767/250767；更接近实际输入的 d0 八视频字段联合覆盖也明显不同。先比较同一批 P3 行的顺序效应，再直接以作者数据的实际字段训练，区分行序与源文件内容的作用。
- H4（计分与阶段）。官方 evaluator 对每格以一维二元 log_loss 评价，Overall 还直接将两任务二维 targets/predicts 交给 sklearn.log_loss。独立二元概率的和通常不为 1，版本不同会产生不同结果。官方通用训练器在 patience 停止时恢复最佳 Validation 状态，达到 epoch 上限时可直接保留末轮。EXP092 的选中轮后过拟合现象提示训练阶段也是竞争解释。
- H5（PLE 相对差距）。人口改变可以对 PLE 与 MMoE 的训练配方产生共同影响或不同影响。配对的模型间差值及双重差分能区分共同偏移和 PLE 相对残差。固定源组合 S 检验数据人口贴近作者来源后，公开一般性训练参数及字段表示的联合效应。

源依据为 [M3oE §3.1–3.3 和 Table 2](https://arxiv.org/pdf/2404.18465v3)、[官方 MovieLens 入口](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/examples/run_movielens.py)、[官方 trainer](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/trainers/ctr_trainer.py)、[官方 callback](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/basic/callback.py)。固定公开提交及其完整历史均无 PLE-MTL 专用入口、KR 入口或 Table 2 的分割指纹与 sklearn 版本。现有 PLE 原理/实现依据及独立审查见 [EXP091 MTL 设计](../published_models_20261217/MTL_DESIGN.md) 与 [REVIEW](../published_models_20261217/REVIEW.md)。项目历史 `origin/main:experiments/history_exp/first/p3_prepare.py` 和 `origin/main:m3oe/examples/run_kuaishou.py` 只作为本地 KR 数据顺序、域过滤和字段来源，登记其中实际使用的 git blob 与 commit。

## 3. 变化变量及固定实验矩阵

每个 arm、模型、数据集使用 seeds 2022、2023、2024、2025、2026；每个 seed 含三个完全独立的域内双任务模型。固定以下 10 个数据协议组 × 2 个已验收模型及其配方 × 5 seeds，共 100 条主矩阵轨迹；另固定两组源组合 S，各模型和五 seed 共 20 条，合计 120 条。G 控制重跑仅用于生成相同诊断所需的 Validation 预测及支持子集，正式 Test 引用原存档。

| arm | 数据集 | 原行序 | 自然切分 | 词表/年龄缩放拟合 |
| --- | --- | --- | --- | --- |
| G | ML、KR | EXP088（KR P3） | 全局后分域 | EXP088 全局 Train，原编码 |
| D | ML、KR | 同 G | 先分域 | D 三域 Train 并集，原编码 |
| T | ML、KR | 同 D | 同 D | 当前域 Train，按源字段类型编码 |
| E | ML、KR | 同 D | 同 D | 当前域完整 X，源式编码 |
| E_order | KR | 作者文件的已核验 P3 事件排列 | 先分域 | 同 E |
| A | KR | 作者文件原序、直接使用作者 X/y | 先分域 | 同 E 的编码规则 |
| S | ML E、KR A | 同各自源人口 | 同各自源人口 | 同各自 E/A；固定公开一般性配方组合 |

T 将 MTL 域内词表作用与 E 的 held-out X 拟合作用区分开。D 的编码只采用 D 自己的 Train；G 与 D 的差值衡量整个自然切分协议（包括由成员改变带来的训练词表、更新量变化）。D 与 T 的差值含局部词表、OOV/类别编码规则及年龄局部缩放，T 与 E 在同一分割和 typed LabelEncoder 规则下改变拟合范围及相应的 OOV 配置。KR E_order 对 E 只改变 P3 事件顺序及由此产生的自然成员和训练支持量，A 对 E_order 用经核验相同成员的作者文件实际输入与标签识别内容差异。ML E、KR A 为预定源人口端点。KR 历史域内入口为项目本地实现，作者表 2 的精确 PLE 入口仍未知。

S 仅作 Validation，分别以 ML E 与 KR A 的同一数据及编码为配对参照，每模型固定 LR .01/.003（ML/KR）、batch=40960、weight_decay=1e−5，使用公开一般性字段表示，稀疏 embedding 初始化 N(0,1e−4²)，ML age 按标准化后的单标量输入。来源为 M3oE §3.3 的 LR、官方 MovieLens 脚本的 batch/WD、[SparseFeature 和 DenseFeature](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/basic/features.py) 与 [EmbeddingLayer](https://github.com/Applied-Machine-Learning-Lab/M3oE/blob/1b30217477836cac8f9bb68329a91e1c805aa4f5/MDMTRec/basic/layers.py)。KR batch/WD 的依据含项目历史 KR 入口，作者具体 PLE 设置未知。S 是一个组合敏感性对照，固定原模型其余结构、专家数、任务 BCE、优化器和选点。EXP092 R2 已在 G 上检验大 batch 和论文 LR，S 在新源人口上增加明确来源的 WD 与字段表示，无 LR/batch 网格。不同组成因素的单独贡献由此组合无法识别，维持主矩阵对照的完整性。

## 4. 固定变量

- ML PLE = EXP092 R1（LR .01，2 experts/group）；KR PLE = EXP091 C4（LR .0003，2 experts/group）。ML MMoE = EXP091 C1（LR .001，8 experts）；KR MMoE = EXP091 C4（LR .0003，4 experts）。每个模型内逐 arm 保持历史冻结完整配置及原模型代码。比较模型及各自已选配方的相对表现。MMoE 与 PLE 配方之间的差异包含结构、专家数及优化设置。本次无新超参数搜索。
- 主矩阵保持 16 维字段 embedding、原 gate、专家与任务塔结构、原输入字段和二元标签、两个任务 BCE 等权、batch 2048、自然尾批、Adam betas=(.9,.999), eps=1e−8, weight_decay=1e−6、恒定 LR、FP32、在线权重；S 仅按第 3 节固定改动。训练种子及路由 seed 为 `seed+100000*d`，独立随机批序，无放回，每轮完整自然 Train。数据量及 batch 变化所引起的更新次数差异记入日志。固定原 backend/torch 设置。
- ML 域为年龄码 {1,18}/{25}/{35,45,50,56}，任务为 rating>3、rating>4。KR 域为 tab 0/1/4，任务为 is_click、long_view。物理域 ID 始终为 0/1/2。用户、视频、时间事件键用于身份及支持诊断，保持历史模型的输入字段（KR 不含 user_id/video_id/time_ms）。
- 三域同步训练和最早最高 Validation 六格 Macro AUC 选点，min=20、max=50、patience=10、原 E50 peak 延长至 E75 规则及预算审查。各 arm 按本身 Validation 选择，指标均共用这一个模型状态。保留选中轮与末轮曲线。各域独立最早最高 Validation 两任务 AUC 的派生诊断可从原曲线获得。该诊断、源代码的阶段行为及 E1/E10/末轮统计不改变选点。禁止按论文值或 LogLoss 选 epoch。

## 5. 算法和人口定义

### 5.1 不变的事件及分区

为每条原始输入赋予唯一 canonical row_id（ML 原 CSV 行号，KR P3 原 CSV 行号）。A 同时保留作者 CSV 行号，通过已核验的映射取得 canonical row_id；映射失败时使用作者行号作为独立人口身份，跨 P3 的事件配对标为不可用。域标记及模型标签仅由上述固定规则确定。对任意有序序列长度 N，分区边界为 floor(.8N)、floor(.9N)。G 对全序列执行，D/T/E/E_order/A 对每域的相对行序执行，S 继承源人口及身份。保持源行序且分区内无采样。每个域和 arm 的 Train、Validation、Test 行号互斥，三者并集等于该域全量人口，两个任务标签对应同一事件。D/T/E 的三类 row_id 集合及顺序必须逐字相同；E_order/A 在成功的全量事件映射下亦然。使用原行 ID 保存交集与身份，不因重排重新编号。

D/T/E 预期基本行数（Train / Validation / Test，源 [EXP092 切分表](../../research_report/ple_recheck_20261218/analysis/split_order_composition.csv)）如下。

| 数据集 | 域 | D/T/E |
| --- | --- | --- |
| ML | d0 | 168597 / 21075 / 21075 |
| ML | d1 | 316444 / 39556 / 39556 |
| ML | d2 | 315124 / 39391 / 39391 |
| KR | d0 | 142469 / 17809 / 17809 |
| KR | d1 | 1789131 / 223641 / 223642 |
| KR | d2 | 74532 / 9316 / 9317 |

ML 总人口 1,000,209，KR 2,507,666。E_order/A 每域行数同表，成员由作者文件相对行序确定。G 使用原 EXP068/088 身份、行数和完整指纹；ML Train 800167、KR Train 2006132。记录各新 arm 之间每域 3×3 分区交叠矩阵、与 G 的交叠及有重复的事件键。源域先切分可能将 G 的 Test 行分至该协议的 Train/Validation。隔离规则见第 7 节。

### 5.2 P3 与作者行序、内容核验

本地绝对路径 ML `/home_new/xzf/datasets/ml-1m/ml-1m.csv`，KR P3 `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`，作者 KR `/home_new/xzf/datasets/kuairand/kuai_rand.csv`。按 [EXP092 源身份](../../research_report/ple_recheck_20261218/raw/resources/input-origin.json) 核验 SHA-256 和原始事件源：

1. 从原始三段日志按历史 p3_prepare.py 的文件拼接、稳定 (date,time_ms) 排序、tab 筛选及三张实际特征表 inner join 重建 P3 行号与事件键映射。按 P3 的缺失值和类型规范生成其原字段顺序的 X。逐行核验域和全部模型输入，核验所有允许访问的 Train/Validation 行的两个标签。源日志原始行序号保留为辅助身份。P3 物理 CSV 缺少事件 ID，必须建立此对应关系，避免仅依据总体或 tab 计数推断行身份。
2. 作者 CSV 过滤 tab 0/1/4、保留原相对行序。以 (user_id, video_id, time_ms, tab) 多重键及重复 occurrence 建立与 P3 行号的双射。重复键若有不同特征/标签，必须用合法可辨识的源字段消歧，或在该协议允许的 Train/Validation 范围证明重复匹配对象的完整 X/y 等价；无法确认进入训练/验证的匹配即阻塞 E_order。核对每域行数、键多重集合、排列一一对应、重排无缺失/复制。输出排列哈希、重复键计数及消歧方法。E_order 输入只通过排列索引取 P3 的 X/y，全组保持 P3 特征值、标签及字段。
3. A 直接使用作者 CSV 本身的原始顺序、字段和标签，依据 `origin/main:m3oe/examples/run_kuaishou.py` 的字段清单 `x_used_cols`，选择 tab、7 个非 onehot 用户字段、onehot_feat0..17 以及 video_type/upload_dt/upload_type/server_width/server_height/music_type/tag/counts，另读 is_click、long_view。按名称明确重排列顺序，删除 tab 后追加 domain_indicator。只允许这 34 个输入（含映射后的域字段）、这两个任务标签；user_id/video_id/time_ms 只用于身份与支持诊断。保留作者 CSV 实际类别和缺失值的 typed LabelEncoder 行为，不以 P3 值代填、不加入其它原始行为标签或派生标签。
4. 通过合法匹配后的 P3、作者 X 逐行核对每个共同输入字段，记录原值不一致行数、缺失值差异、各字段类别之间的配对关系是否为双射（one-to-many / many-to-one 数量），实际两标签在 Train/Validation 的不一致行数；Test 标签核对仅在 A 获授权后，且仅对双方已在各自合法标签范围的事件执行。是否存在单纯类别重新编码、不同原值或真实标签差异据此判断。记录 E_order/A 的 Train/Validation 编码数组、schema、标签、row_id、批序及初始状态身份。即使完全相同，默认按矩阵独立跑 A 以保有端点冻结状态；只有 pre-run 已证实上述训练/验证输入逐字相同、全量 X 拟合身份相容、同模型同配方及 seed 后，可按主会话批准复用同一次轨迹（A 状态保留给 A 自身 Test）；日志明确该 arm 为等价重复，禁止使用同一次轨迹作独立重复证据。
5. 若源重建失败、发生不可消歧的键/标签错配或 P3 逐行对齐失败，先修复可验证的映射错误；E_order 及依赖失效事件元数据的支持统计保留为未完成。G/D/T/E/A 及 S 按各自有效人口继续，A 的作者文件身份与自然切分独立验收。禁止以域计数或排序后数组长度作为事件对齐证据。

### 5.3 编码器

G 直接使用 EXP088 预处理和 schema。D 在三个 D Train 的并集按原 `audited_data` 中的全局 Train 拟合规则（相同字符串规范、0=OOV、1 起始类别、ML 年龄 min/max）重新拟合，保留三值物理域字段及原整体 schema。T/E/E_order/A 按域建各自 schema：

- ML 按官方入口读取 CSV 的字段类型，年龄使用 MinMaxScaler，cate_id 取 genres 首项，稀疏字段 user_id、movie_id、gender、occupation、zip、cate_id、domain_indicator。T 对当前域 Train 拟合 typed LabelEncoder，已知类别从 0 起，预留尾部独立 OOV 槽供未见类别；E 对当前域全量 X 拟合 LabelEncoder，按官方两次编码的净效果映射为 0..K−1、词表 K。常量年龄按 sklearn MinMaxScaler 行为处理。T/E 在 Train 未见类别的验证行覆盖、嵌入槽及年龄缩放范围单独记录。
- KR P3 arms 保持 P3 缺失值，A 保持作者 CSV 实际缺失值，分别按源字段类型读取。T/E/E_order/A 使用同一 typed LabelEncoder +1（已知类别 1..K、词表 K+1、0 为预留槽），T 仅域 Train 拟合并将未见类映为 0，E/E_order/A 对当前域全部 X 拟合。此编码源自项目历史 KR 入口，用户确认作者数据文件来源，作者实际 KR 编码未知。核验实际 typed parse，维持 34 个字段次序。
- T/E/E_order/A 的每个域 member 输入中 domain_indicator 恒为 0；ML 词表为 1，KR 按项目历史 KR 入口为 2（额外保留槽）。路由、指标与物理域计数通过单独 sidecar 始终保留真实 0/1/2，防止单域编码后把全部记录路由到 d0。数据 pack 的 physical domain 与 model field 必须明确区分。按实际每域 schema 初始化现有 FieldEncoder；词表维度随拟合范围自然变化。主矩阵保持字段次序和密集字段投影结构，S 用第 3 节源式表示。
- T/E 的 Train/Validation row_id、标签、预编码字段逐一相同，编码差异限于对应拟合规则。E/E_order/A 准许访问全域 X（包括本协议 Test 特征）执行无监督编码，标签仍严格按角色隔离。记录全体词表大小、拟合行号与编码/缩放哈希、每域 Train 未见但存在于词表的类别数与 Validation 各字段及任一字段未见比例。

### 5.4 训练与统一正确计分

每个域、每个 batch 的联合目标为

\[
L_d = \frac{1}{2|B|}\sum_{i\in B}\sum_{t=0}^{1}\mathrm{BCEWithLogits}(z_{it},y_{it}).
\]

p = sigmoid(z)（原 FP32 输出），每格 AUC 与独立二元 LogLoss 按 EXP088 实现的概率及裁剪规则计算，Macro 为六格等权。选点为每 seed 的最早严格最高 Validation Macro AUC 轮次。每轮记录完整六格及联合值，选中状态、E1、E10 及末轮的同次预测用于下面的诊断。

**同一预测的计分对照。** 以每域独立的两任务矩阵及全人口拼接矩阵分别计算：

1. EXP088 六格 LogLoss 和 Macro，以及一维独立二元 sklearn.log_loss、按样本数加权的两任务 BCE。记录裁剪 eps 及浮点类型差异。
2. 官方 `log_loss(targets, predicts)` 的二维 list 输入路径，使用当前 pinned sklearn 1.6.1 原调用，捕捉 warnings/exception。1.6.1 中，我方独立的解析复算为 \(-\frac1N\sum_{it}y_{it}\log q_{it}\)，q 为按 float64 epsilon 裁剪的 p（官方 .tolist() 路径）。两列总和非 1 时当前实现给出 warning 且不再归一化。
3. 旧版 sklearn 1.2.2 源码等价复算，在同一裁剪后先令 \(r_{it}=q_{it}/(q_{i0}+q_{i1})\)，再计算 \(-\frac1N\sum_{it}y_{it}\log r_{it}\)。保持原始二元标签矩阵，按域等权汇总及全人口汇总均列，标记版本及公式。验证数值等价的手算例包括 [0,0]、[1,0]、[1,1] 标签及不等于 1 的概率和。1.2.2、1.6.1 两个源码路径见 [1.2.2 log_loss](https://github.com/scikit-learn/scikit-learn/blob/1.2.2/sklearn/metrics/_classification.py#L2301-L2436)、[1.6.1 log_loss](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py)。作者实际安装版本及 Table 2 汇总过程未知。

保存各路径差值、概率行和分布、标签组合计数。二维计分缺少独立任务的负例项且依赖版本，此项为复现诊断，选择和正式六格结果继续使用独立二元指标。还可按官方直接二维 roc_auc_score 路径计算逐域均值和拼接值，保持六格 AUC 主指标。

## 6. 受影响文件及最小实现要求

新增目录 `experiments/ple_protocol_20261218/`，包含 `DESIGN.md`、固定矩阵配置、`population.py`（独立诊断人口及事件对齐；仅 G 复用原人口）、`runner.py`（薄训练及端点流程）、`metrics.py`（同预测对照、支持子集校准诊断）、`examples/train.py`。允许按实际函数职责合并小模块。新日志根为 `research_report/ple_protocol_20261218/raw/`，每个 dataset/arm/model/seed 唯一输出。复用下列已验收主体；历史目录保持只读。

- `experiments/published_models_20261217/{PLE,MMoE}/model.py`、`layers.py` 及 build_model。共用模型类和既有 seed、Adam、自然遍历、训练损失、状态 CPU 内存快照及 hash 逻辑。
- `experiments/published_models_20261217/runner.py` 的 build_members、train_epoch、fit、score_split 等负责训练路径。G/D 可沿用全局 schema。T/E/E_order/A 需在新入口按物理 d 提供各自 schema（或同样的 Member 构建方式），维持原 route_seed 和 optimizer。使用 `published_models_20261215/data.py` 的 Packed 实现或薄适配。在 local-domain 特征条件下，Member.positions/Batch.domain 必须由 physical sidecar 驱动。复用原 evaluator 的完整覆盖和概率语义，增加一次预测的 row_id/标签/概率内存输出，用于峰值、末轮和固定轮的聚合诊断。避免对同一层输出重复 sigmoid。
- S 的字段表示复用 `FieldEncoder(schema, 16, scalar_dense=True, embedding_std=1e-4)`，ML 为 7×16+1 维（原 8×16），KR 保持 34×16 维，仅改稀疏 embedding 初始化。新目录的薄构造器按原 PLE/MMoE 初始化流程使用新 encoder 的 output_dim 构建相同 CGC/gate/专家/塔，沿用原 forward/training_loss 与现有 ExtractionLayer、linear、relu_mlp 等。保持其余配置和训练程序，字段次序沿用本地约定。主矩阵全部使用原模型构造器和原 embedding 设置。
- 原 `Population` 对 EXP068 身份写死，新人口需要自己分割与编码标识。原 runner 的四候选选参和 Test 门控不适用于本固定诊断矩阵，故新增本次范围的独立冻结/授权读取流程。源码收据覆盖固定配置、全部新代码和实际复用的历史依赖，与历史收据匹配。禁止将 alt population 写入历史缓存/结果。
- 使用 `/home_new/xzf/envs/ple_protocol_20261218/phase0-3-env` 的固定依赖、CUDA，显式绝对数据路径、配置、arm、model、seed、device、缓存及输出。执行当前会话资源约束，逐 GPU 独立准入当前显存和功耗低于 85%、RAM 低于 90%，本会话单卡总训练显存达到 8 GiB 后停止新增；每次启动分配完成重新测量。保留原 batch 处理实际 OOM，按真实容量单卡重试，确实无法运行则记录。EXP092 20 条新轨迹约 30 分钟；本次矩阵以相同预算在 24 小时内执行，逐条记录成本。技术阻塞只影响对应 arm，记录实际状态并完成可运行组。

## 7. 隔离、冻结及读出

EXP093 的 G/D/T/E/E_order/A/S 均属于独立诊断。G Validation 重跑复现存档曲线/峰值；G Test 只引用 EXP091/092 已冻结的数表。新 G 入口禁用 Test 读出。既有 Population 可能建立三分区的物理预处理缓存，训练器只能取得 Train/Validation，禁止加载 G Test 标签/预测数组或新增 G Test 评价。

D/T/E/E_order/A/S 来自全量自然事件的独立重分区，部分本地 G Test 事件可能处于他们的 Train/Validation。实施 RUN 前提交包含上述交叠及全量拟合范围的诊断人口清单，由主会话授权该独立诊断范围。训练使用每个 arm 自身 Train 标签，验证使用该 arm 自身 Validation 标签。E/E_order/A/S 编码阶段允许全量 X；新 arm 的 Test 标签保持隔离。预处理只需 X/事件键及允许角色的标签，读取原 CSV 时也只将允许角色的标签交给对应训练/计分器。G Test 与其他 arm 的标签、参数、结果流隔离，禁止将 alt population、状态、预测或选点回流至 EXP088/091/092。联合分析仅使用已归档的正式 Test 数表及本次规定聚合诊断，共享事件数如实记录。

**预先固定诊断 held-out 协议为 MovieLens E 和 KuaiRand A（各 PLE、MMoE、五种子，共 20 个独立诊断 Test 端点）。**依据是 ML CSV 精确一致及官方预处理直接实现、KR CSV 经用户确认获得自作者并有历史域内加载入口可据。此处采用已固定的本地模型配方，KR 的具体 Table 2 训练/编码过程仍需作者记录。运行前预提交完整矩阵及两人口的端点资格。每个 dataset/arm/model 五种子组独立运行，在该组五种子 Validation 完成、预算审查通过、配置与各 seed 最早最高同步 Validation Macro AUC 选点、各三域选中 RAM 状态 hashes、数据/源身份及冻结选择经主会话核验并授权后，访问该组自身 Test 标签。组冻结和授权独立于其他组指标，组内五选中状态留在当前会话监督的同一活跃进程 RAM，完成该组读出即释放；无需跨组同时留权重。每 seed 一次完整预测产生标准六格与同预测的全部计分诊断，禁止以结果追加其它端点或改选轮次。若冻结校验失败，修复并验证同一身份后继续。读出明确标注已记录源式人口下固定本地模型/配方的 diagnostic Test，与 EXP091/092 正式 Test 分别列，并保留分区交叠、分割差异及预处理范围。KR P3 E/E_order、所有 D/T/S 仅有 Validation。任何此范围以外的 Test 需新增来源依据和独立设计。

## 8. 必要配对和支持量诊断

- 每模型内同 seed、同阶段比较 D−G、T−D、E−T 以及 KR E_order−E、A−E_order；并列 ML E−G、KR A−G 总效应及 S 与本身 E/A 配方对照。六格与 Macro AUC、LogLoss 均报告。G 对历史存档做复现核验，差异超过浮点/设备可解释误差时先定位真实配置或实现差异。
- 每个 arm 计算 \(C_{a,s}=m_{\mathrm{PLE},a,s}-m_{\mathrm{MMoE},a,s}\)，再对上述每个相邻配对计算同 seed 的 \(C_b-C_a\)。同时查看各模型 native Validation 与共同支持子集。用每个模型的变化、两者差值与双重差分辨析共同人口效应和配方相关残差。对 ML E、KR A 隔离端点与正式 Test 存档分别计算模型差值，参照论文的 PLE−MMoE 整体与逐格 AUC 差距。
- 比较 native Validation 全人口和相邻 arm 同一物理域的 Validation row_id 交集 \(I_d=V_{a,d}\cap V_{b,d}\)，在两 arm 相同事件/标签上复算 AUC/LogLoss。各组训练前计算交集 row_id 掩码及标签相同的格掩码；各模型从自己的预测一次性汇总这些子集，跨组只保存数表，无需同时持有模型或预测。若匹配的 A/E_order 行两标签不一致，记录各格不一致计数及共同事件各自标签下的指标，另报预定共同事件且该格标签相同的诊断子组。比较选择轮、E10、末轮（保留各自训练更新数）。在 I 非空、标签一致且两类齐备的格上，定义 \(\Delta_{native}=m_b(V_b)-m_a(V_a)\)，\(\Delta_I=m_b(I)-m_a(I)\)。\(\Delta_{native}-\Delta_I\) 衡量由评价成员变化引起的差值成分，\(\Delta_I\) 在共同评价事件上包含训练人口、预处理和训练阶段效应。对 I 空或缺类别格记 NA、支持量、实际基率，Macro 不以可用格冒充六格。KR G 与 D 的 d0、d2 已知 I 为空；这些格用原生人口、支持覆盖、配方交互及基率解释，清楚保留成员与训练效应未识别的部分。
- 在每个 arm 的 Train 到 Validation（以及 ML E、KR A 授权后 Test）记录每域标签基率、用户/物品 ID 覆盖以及实际输入类别在同域 Train 已见的覆盖。ML 分别按 Train 已见 user_id 和 movie_id，KR 按八视频字段联合组合（video_type、upload_dt、upload_type、server_width、server_height、music_type、tag、counts）是否在同域 Train 出现过，固定 seen/unseen 子组报告每格的 n/正例/AUC/LogLoss。KR video_id 交集作辅助，八字段覆盖反映实际输入。此处既定子组仅用于诊断。记录全体字段的 OOV 及 Train 未见而获编码比例。
- 同一预测记录每格平均预测、真实正例率、差值、Brier、固定十个等宽概率区间的计数/概率均值/实测频率及 ECE、p<.01 或 p>.99 的数量、按本域 Train 正例率计算的常数 LogLoss。共用选中、E1、E10、末轮的六格 AUC/LogLoss 与 Train BCE、步数，识别排序能力变化、基率变化、置信度和训练阶段的影响。概率不做训练后校准，也不拟合指标口径。

## 9. 日志与交付

保留 `SOURCE.json`、`POPULATION.json`、行号/排列、词表和缩放指纹、跨臂分区交集及输入身份核验日志、`events.jsonl`、每 seed 轨迹、每组 `CONFIGURATION_FROZEN.json`、四个具备资格的组（ML E、KR A 各两模型）各自 `TEST_AUTHORIZED.json` 与端点指标。另输出可独立复算的逐 seed/arm/model/阶段/六格/支持子组的聚合数表、二维计分的原始公式与数值对照、pair/interaction 所需的对应统计、版本/运行成本/实际更新数。预测及标签交集计算在 RAM 使用相同 row_id 对齐，持久化聚合统计、行身份及哈希，不保存模型权重、优化器、checkpoint 或逐事件标签预测文件。源或资源失败保留原始错误及受影响范围。

统计按 2022–2026 五 seed 完整报告各值、均值、样本 SD、配对差均值与 95% t 区间、方向次数。附 2022–2025 四 seed 的相同统计作为种子范围敏感性分析，配置和选点各自保持固定。区分固定数据划分的 seed 波动与成员变化。域规模使用实际自然 Train 行数，域任务难度使用同人口/同指标 MMoE 的格表现及该格基率、支持量；检查域规模与模型变化的关系及小域/大域取舍。记录相反结果和 STRONG/MEDIUM/WEAK 证据级别。

## 10. Reviewer 验收

- 独立审查设计、实现报告和新实际源码。历史目录与正式结果身份完整；固定矩阵、五 seed 模型配方、训练目标、自然尾批、原字段结构符合本设计。G 的原人口和结果复现验证可以沿用已知身份及历史测试。
- 数据预处理先核对分区计数、canonical row_id 唯一且各自分区互斥、自然人口完整性、D/T/E 的同成员、D 与 T 词表仅拟合各自 Train；E/A 的全域 X 无标签拟合范围明确。KR E_order 具有逐行对齐、双射、重复键处理、允许角色标签及实际训练索引证据。A 的原文件来源、列名与顺序、tab 过滤、原标签、独立源身份及与 E_order 的特征/标签等价或差异核验齐备。检查真实物理域在 local 特征 0 编码时仍正确路由。抽查 ML E 的源式字段、全域词表和 age scaler 与直接 sklearn 调用一致；抽查 S 实际 LR/batch/WD、稀疏 embedding 初始化、ML age 原标量、首层维度及其它模型结构。
- 每 epoch 100% Train/Validation 行和两个标签正确消费；Validation 选点复算原精度并列取最早；校准、支持子集和两种 sklearn 路径使用同次预测并可复算。用不同标签组合和独立概率和的已知数值例验证两个 2-D 公式与一维 BCE 确实分开。共同 Validation 子集按原 row_id 交集，仅评价各模型本身未训练的共同 Validation；单类或空子集标 NA。
- 隔离的 alt 命名空间、分区交叠清单与源证据齐备；只有 ML E、KR A 的四组，在各自五 seed Validation 完成、选择及 RAM 状态核验、主会话授权后可获取自己的 Test 标签。其它 Test 禁用，G Test 仅引用既有数表。验证选中状态 hashes、数据/源身份、两指标来自同次预测。验收训练及分析所需的固定日志和资源路径，权重不落盘。针对性检查局部编码域路由、授权前 Test 阻断、重复事件对齐和二维指标；复用既有训练器的审查证据，不扩大无关测试。
- Reviewer PASS 或 PASS WITH FIXES 且阻塞修正后进入运行；实现问题按 Critical/Relevant/Irrelevant 分类。实际确认影响训练/计分的错误须修复、重跑受影响轨迹。源版本未知导致的差异保留为待验证的解释。

## 11. 证伪条件与结束

对每个相邻诊断对照、模型及指标，首先检验本人口 Validation 的真实变化（五 seed 同向且 95% 配对 t 区间不跨零为 STRONG，至少四 seed 同向为 MEDIUM，其余 WEAK），并看至少四 seed 子集统计、共同事件、基率及训练阶段是否一致。对相同评价支持上无法得到可靠格指标的情形标记未识别。准确列出原量纲与公开差距尺度，ML E、KR A 的隔离 Test 端点计算与 Table 2 的新 Test 偏差。

固定以原统一端点与论文差距绝对量的四分之一作为诊断变化的量级参照（ML Macro AUC .00369、LogLoss .01548；KR Macro AUC .00977、LogLoss .02165、d0t1 AUC .02394）。若配对区间全部位于该参照的正负小范围内，该因素单独造成该量级 Validation 变化的解释受削弱；区间跨越量级参照则保留未知。此参照度量的是变化幅度，与方向一致性分别呈现。最终报告源人口 Test 的原量纲偏差和剩余差值，不按此参照淘汰或选择实验。

- H1 在 D−G 的六格变化不稳定、且共同事件上差值小且方向不一致时，切分成员足以解释较大差距的推断被削弱。若主要 native 差值在共同 Validation 上消失，支持评价成员的贡献；若共同支持上差值保留，则训练协议的贡献需要解释。
- H2 若 T−D、E−T 均只有种子量级波动，且实际未见类别/缩放及校准变化缺少对应表现变化，则编码解释被削弱。若 E 明显劣化，则直接报告全域编码条件下的结果。
- H3 若 E_order−E 虽大幅改变支持覆盖却在关键 KR d0t0/d0t1 的 AUC/LogLoss 缺少稳定实质变化，作者文件行序通过未见视频属性解释主要差距的推断被削弱。若差值稳定，结合 MMoE 及各格已见覆盖解释受影响模型。A−E_order 在同事件同自然分区下检测文件内容的贡献；源字段等价且编码后完全相同的轨迹视为同一行为的等价证据。作者实验实际是否采用所取得文件的自然行序切分仍需作者运行记录。
- H4 若各计分路径差值很小，或两模型的 LogLoss 差异对口径、阶段均稳定，则计分或阶段解释不足。若 2-D 路径发生警告/错误、公式与标准 BCE 不同且改变模型相对差值，记录源评估路径的具体指标问题和影响幅度。此为可归因的计分语义差异，Table 2 实际采用何路径仍取决于作者证据。
- H5 若新协议使两模型同向近等量变化且相对差残留，单一共同偏移不足以解释 PLE 相对残差。若相对差出现稳定变化，依据相同支持及训练阶段的模型×协议交互解释。S 若在源人口内仍缺稳定的模型相对差变化，则该公开一般性配方组合的解释被削弱。模型及各自配方共同构成该比较，架构单独效应仍需作者 PLE 配置或匹配配方证据。

完成固定矩阵、ML E/KR A 经核验的隔离端点、独立分析与复核后结束本轮。记录仍待核查的作者 PLE 训练入口、实际训练/验证/测试有序键及逐域支持量、实际 sklearn 版本及总体计分定义；新证据才支持进一步独立诊断。严格统一的 EXP088/091/092 主表保留原身份与结果。
