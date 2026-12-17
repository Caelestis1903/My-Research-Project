# DESIGN SPECIFICATION · MultiFS–DeepFM

## 1. 研究问题

在 EXP088 的固定人口及六格协议下，MultiFS–DeepFM 在 MovieLens-1M 和 KuaiRand-Pure 的同口径表现如何？每个任务内的层级搜索能否从自然样本中学出实际参与预测的场景特征选择？

## 2. 待检验假设

三个域的共享掩码和各自特有掩码可从同一任务的 Train 学出非平凡的特征选择。正式比较测量 MultiFS 能否达到各数据集最强的 EXP068 发表参照（MovieLens 的 M3oE online，Macro AUC `.775190`，KuaiRand 的 HyperGate online，Macro AUC `.682113`），并检查是否有域任务格受损。掩码活性及效果排序是两个终点。AUC 与 LogLoss 分别解释。[EXP068 正式比较](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP068.md)

## 3. 改变的变量

新模型采用 MultiFS 层级门控与作者三场景 DeepFM、连续掩码搜索、早期 backbone 权重回绕及固定硬掩码再训练。配置顺序如下。每个数据集独立选出一个配置，两任务共用该配置并独立训练。LR 同时用于 search backbone、门和 final backbone，阈值 LR 为其百分之一。[作者训练入口](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L17-L45)

| 配置 | `candidates` 覆盖项 | Search epoch | 设计依据 |
| --- | --- | ---: | --- |
| 1 | `{"lr": 0.0003}` | 5 | 作者三域 CLI 默认 |
| 2 | `{"lr": 0.001}` | 5 | §5.1.5 学习率范围 |
| 3 | `{"lr": 0.001, "search_epochs": 10}` | 10 | 延缓温度升至 100，给初值 0.5 的门更多移动时间。MovieLens 每轮 196 次更新，五轮搜索配合高温可能过早饱和 |

## 4. 固定的变量

- 使用 EXP088 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。按原始行序固定三划分，保留全部自然 Train 及尾批。MovieLens 每个任务成员的三个域 Train 行数为 `155949/318599/325619`，KuaiRand 为 `172782/1743898/89452`。词表、年龄 MinMax、OOV ID `0`、特征顺序、标签与域定义均取 EXP088。每个成员在每轮使用本成员独立的 seed 派生无放回 Train 排列。各任务优化器、参数、掩码、快照及随机流独立。[EXP088 统一数据与路由](../../research_report/published_models_20261215/REPRODUCTION.md#数据路由与选点)
- `mdr` 路由。MovieLens 两成员分别预测 `rating > 3` 和 `rating > 4`，域为年龄 `{1,18}/{25}/{35,45,50,56}`。KuaiRand 两成员分别预测 `is_click` 和 `long_view`，域为 `tab=0/1/4`。每行的同一域 ID 同时用于选择域输出及 EXP088 已有 `domain_indicator` 字段输入。
- Batch 4096、嵌入维度 16、ReLU MLP `[1024,512,256]`、dropout 0、关闭 BN，耦合 Adam weight decay `3e-6` 仅作用于 backbone，Adam `betas=(0.9,0.999)`、`eps=1e-8`，无调度器、梯度裁剪、EMA、HA-VAT 或其他额外训练机制。Train/Validation 使用项目 FP32 设置。正式随机种子为 `2022–2026`。[三域配置与 Adam](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L17-L45) · [参数组](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L357-L367)

## 5. 算法

**特征与 backbone。** 按 `FeatureSchema.columns` 为每个字段划分互不重叠的索引段。类别字段使用现有 ID 和词表大小，普通类别字段的 OOV `0` 有独立可训练槽位。`domain_indicator` 使用 `0/1/2` 三个有效域 ID。MovieLens 年龄用已有连续值乘以该字段唯一槽位的可训练 16 维向量，同一槽位具有共享与各域门。三域共享一个合并的 Xavier-uniform 嵌入矩阵 $E\in\mathbb R^{N\times16}$，每个任务各有一个矩阵。对任一组掩码后字段向量 $H=(h_1,\ldots,h_F)$，域 $k$ 的 logit 为 $f_k(H)=\mathrm{MLP}_k(\mathrm{flatten}(H))+\sum_{i<j}\langle h_i,h_j\rangle$。三个 `MLP_k` 各带一个线性 logit 层，使用源码 PyTorch `Linear` 默认初始化及偏置。每个头的共享视图和域视图共用 $f_k$。保留作者 `MaskDeepFM` 的 FM 二阶项与 MLP，第一阶无独立分支。[源码模型](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L254-L293) · [FM 与 MLP](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/layers.py#L30-L63)

**连续搜索。** $W_s,W_0,W_1,W_2\in\mathbb R^N$ 均以 0.5 初始化。一基搜索轮次 $e\in[1,T]$ 的温度为 $\tau_e=100^{(e-1)/(T-1)}$。令 $a=1/\sigma(0.5)$，$u_j=\sigma(\tau_e W_j)$，$m_j=a u_j$，阈值 $\theta$ 初值 0.95。$q=\operatorname{LBSign}(\operatorname{ReLU}(m_s-\theta))$ 的前向为符号函数，反向将上游梯度裁到 $[-1,1]$，再按普通 ReLU 反传。共享特征向量乘 $m_s$ 后输入三个域头。域 $k$ 的相同向量乘 $q m_s+(1-q)m_k$ 后输入该域头。每个门只缩放当前字段向量的全部坐标，整表门参与正则。[论文式 (9)–(15)](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=4) · [作者门层](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L10-L75)

**搜索目标。** 令 $B$ 为当前批的实际行数，$d_i$ 是各行域，$p_k=B^{-1}\sum_i\mathbf 1[d_i=k]$。域视图监督该行所属域头。共享视图用同一标签监督全部三个域头。取 $L_{\mathrm{dom}}=B^{-1}\sum_i\operatorname{BCELogits}(\ell^{\mathrm{dom}}_{i,d_i},y_i)$，$L_{\mathrm{sh}}=(3B)^{-1}\sum_{i,k}\operatorname{BCELogits}(\ell^{\mathrm{sh}}_{ik},y_i)$。搜索优化

$$
L_{\mathrm{search}}=L_{\mathrm{dom}}+3L_{\mathrm{sh}}+10^{-8}\sum_v u_s[v]+2\times10^{-9}\sum_k p_k\sum_v u_k[v]+5\times10^{-9}\sum_{k<j}(p_k+p_j)\sum_v u_k[v]u_j[v].
$$

门正则使用缩放前的 $u$ 和全表求和。缺失域的 $p_k=0$，重叠正则中另一域存在时，该 pair 仍有贡献。使用单个 Adam 三组等价表达作者三个 Adam，backbone `(lr, 3e-6)`、四个门向量 `(lr, 0)`、阈值 `(0.01*lr, 0)`。三域代码用自然批域占比加权式 (16)–(17) 的全域求和，本地沿用该规则。论文 §5.1.5 将小量级搜索范围标为 $\lambda_1$、大范围标为 $\lambda_3$，与对应的源码共享 BCE 和重叠正则相反。本地采用式 (20) 的项定义及三域 CLI 的系数。[论文式 (16)–(21)](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=5) · [作者三域训练目标](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L85-L113) · [正则定义](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L120-L142)

**硬掩码与后续训练。** 完整执行 $T$ 轮搜索。从末轮的门权重取 $z_j=\mathbf 1[W_j>0]$，零归为移除。沿用源码 ticket 中实际顺序，固化选择 $q^*=\mathbf 1[a z_s>\theta]$，共享掩码为 $a z_s$，最终域掩码为 $a[q^*z_s+(1-q^*)z_k]$。论文式 (9) 的布尔并集在 $0\leq\theta<a$ 时与该实现的保留集合相同。记录实际保留位数及与论文并集的差异计数。以第一完整搜索轮末的 $E$ 和三个 MLP 权重及偏置回绕 backbone，保留搜索末轮的门、阈值及硬掩码。新建仅含 backbone 的空状态 Adam，继续优化 $L_{\mathrm{dom}}+3L_{\mathrm{sh}}$。掩码各位在此阶段固定。正式预测仅输出每行所属域的 $\ell^{\mathrm{dom}}$。[论文式 (14)–(15)、(21)](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=5) · [源码硬掩码](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/modules/multiMask3.py#L43-L75) · [搜索、回绕与再训练](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L132-L158) · [再训练入口](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L223-L250)

## 6. 文件和来源

- `experiments/published_models_20261217/MultiFS/{__init__.py,model.py,config.json}` 提供模型、参数组、阶段钩子及有序配置。`config.json` 使用 `{base, candidates}`。`base` 包含 `search_epochs=5`, `rewind_epoch=1`, `final_temp=100`, `embedding_dim=16`, `mlp_dims=[1024,512,256]`, `mlp_dropout=0`, `mlp_bn=false`, `mask_weight_init=0.5`, `mask_scaling=1.0`, `init_thre=0.95`, `lambda1=3`, `lambda2_s=1e-8`, `lambda2=2e-9`, `lambda3=5e-9`, `batch_size=4096`, `adam_betas=[0.9,0.999]`, `adam_eps=1e-8`, `adam_weight_decay=3e-6`。候选覆盖项见 §3，final 预算和共用运行设置继承共用配置。共用 `runner.py` 与 `examples/train.py` 负责阶段调度、批次、选点与 Test。复用 EXP088 的批次与数据接口。[EXP088 数据接口](../published_models_20261215/data.py)
- Liu 等，WSDM 2024，434–442 页。已核对九页全文，PDF SHA-256 `bc7cec8bf960d6bb352cdeb623999d42247ad33b2c3ada674c2e5e4a38ec44a5`。作者代码固定 `b9e5c2bd85fa6781afced74f60823f86b62d7969`，2024-05-31。以 `multiMaskTrainer3.py` 与 `modules/multiMask3.py` 的 AliCCP 三域 DeepFM 为主，核对 `modules/layers.py`、`modules/models.py`、`dataloader/Dtfloader.py`、两域入口和 README。按公开公式及审计行为独立编写 PyTorch 实现。源码许可为 GPLv3，原项目依赖快照记录 PyTorch 1.7.0 和 TensorFlow 2.4.1，本地依赖由共用实验配置锁定。[DOI](https://doi.org/10.1145/3616855.3635859) · [全文](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf) · [固定官方代码](https://github.com/dgliu/WSDM24_MultiFS/tree/b9e5c2bd85fa6781afced74f60823f86b62d7969) · [许可](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/LICENSE)

## 7. 实现要求与选点

- 模块导出 `ROUTING = "mdr"` 和 `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`，用于构建三域单任务成员。`forward(batch)` 在训练返回 `logits` `[B,1]`、共享视图 logits `[B,3]`，用于 `training_loss(batch, output, *, epoch, batch_index)`。该钩子返回 `loss`、`domain_bce`、`shared_bce`，搜索期还返回已乘系数的 `sparse_penalty`、`overlap_penalty`。评价仅需 `logits`，支持 `y=None`，逐行使用 `batch.domain`。按域先选出行再算该域视图，或先算全部域视图再逐行收集，两者在官方默认无 BN/dropout 条件下等价。共享视图始终由三个头处理全部行。[源码域路由与共享目标](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L85-L130)
- 模型实现 `make_optimizer(*, stage, lr)`，支持 `stage="search"`、`stage="final"`。`begin_search_epoch(epoch)` 在每轮开始设置温度，进入第二轮时将第一轮结束的 backbone 参数快照复制到 CPU RAM。共用训练循环产生新一轮 Train 迭代器并沿用阶段内 Adam。`finish_search()` 固化掩码、回绕并释放快照，置入可序列化的 ticket flag，返回纯标量及嵌套标量字典的审计统计。随后训练器调用 `make_optimizer(stage="final", lr=...)`。硬掩码和 flag 以预分配固定形状的 `state_dict` 缓冲保存，末轮阈值和门参数也随 `state_dict` 保存。新建成员加载选中 RAM state 后直接处于硬掩码读出状态。
- 上游 AliCCP `get_train_data` 在每阶段入口对 Train 打乱后构造批次列表，随后跨轮复用。本地采用共用训练器的逐轮无放回打乱，保持同一完整 Train 和尾批。上游按 `domain[0]` 路由仅适用于分域文件，本地适配自然混合批。作者 README 的调用保留默认 `mlp_bn=False`，与论文 §5.1.5 所述 BN 不同。年龄连续字段及域指标沿用本地 schema，AliExpress/AliCCP 的低频筛选和划分由 EXP088 替代。[上游数据迭代器](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/dataloader/Dtfloader.py) · [上游评估与训练循环](https://github.com/dgliu/WSDM24_MultiFS/blob/b9e5c2bd85fa6781afced74f60823f86b62d7969/multiMaskTrainer3.py#L116-L158)
- 搜索每轮完整执行且仅使用 Train 更新。搜索阶段 Validation 用于诊断。正式选点使用硬掩码再训练 Validation。按共用预算完成两成员同一轮后，汇总六格等权 Macro AUC，逐 seed 保留严格最高分，完全并列取最早轮。每个数据集对候选比较五个种子各自最高点的均值，配置精确并列取表中更早者。按共用设计复核训练预算。正式 Test 读取由共用授权门控制，配置及该 seed 的两成员状态在授权前冻结，以同一状态产出 AUC 和 LogLoss。取消源代码在搜索末尾及原生 early stop 时的 Test 读出和磁盘权重保存。实验启动待用户批准。

## 8. 必要比较与公开参考

正式矩阵仅包含完整 MultiFS–DeepFM 的三组选参。通过逐阶段 Validation 诊断及既有 EXP068/088 对照判断排序。组件因果作用需要专设对照，本轮仅比较整模型。作者对照显示，DeepFM 去掉再训练时七个场景 AUC 均下降，移除正交项或稀疏项对同一 backbone 的 AUC 方向混合。[原文表 3](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=7)

| 原文数据与域顺序 | MultiFS–DeepFM AUC | MultiFS–DeepFM LogLoss | 原文全特征 DeepFM AUC |
| --- | --- | --- | --- |
| AliExpress-1，NL / FR | .7437 / .7402 | .0941 / .0893 | .7333 / .7320 |
| AliExpress-2，ES / US | .7370 / .7504 | .1116 / .0756 | .7296 / .7407 |
| AliCCP，SA / SB / SC | .6278 / .6049 / .6260 | .1652 / .1787 / .1594 | .6048 / .5853 / .6024 |

公开性能标尺来自作者单任务数据。表 5 中对应方法共享保留率为 `.3002/.2390/.6195`，三个数据集各自的域特有率在 `.0112–.0701`。核查所及的两篇目标数据比较论文中，M3oE 给出 MMoE、PLE、STAR 参考，AutoIFS 将 MultiFS 列为相关工作。MultiFS 在本地两数据集的性能以同口径 EXP068/088 和本次新基线为参照。[原文表 2](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=7) · [原文表 5](https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf#page=8) · [M3oE §3](https://arxiv.org/html/2404.18465#S3) · [AutoIFS](https://scholars.cityu.edu.hk/ws/portalfiles/portal/475069125/460559672.pdf)

## 9. 日志

- 每数据集、候选、seed、task、阶段保存有效超参数及参数组、轮次、温度、阈值、四类搜索目标分量（域 BCE、共享 BCE、稀疏、重叠）、各域 Train 覆盖、样本和标签数、优化步数、阶段耗时与显存。参数和成本跨两成员合计，分列 search、final、调参与 Test。
- `finish_search()` 按任务记录总槽位数、共享位数、三域私有正门位数、三域实际最终保留位数、三域仅由私有分支保留位数、三对私有保留集合的重叠计数、三个实际掩码与论文并集的不同位数及首次回绕和末次搜索步。每轮搜索后 `search_diagnostics()` 返回 `temperature` 与 `threshold`。首轮 final 的常规批次内，`final_batch_coverage(batch)` 返回按域排列的同设备 `int64[3]` 张量 `masked_fields` 和 `total_fields`，由共用训练器累计并写出汇总标量。按该行实际掩码计数，含 OOV 和连续零值槽位。记录 hard ticket 哈希，权重和原始掩码张量留在 RAM。
- 输出正式 Validation 与 Test 六格 AUC/LogLoss、样本量和正负例、等权 macro、每种子最早峰值轮次，候选五种子综合分及选择与授权凭证。五种子 Test 均值、样本 SD、每种子配对差、胜平负和描述性 95% t 区间按 EXP088 口径。[EXP088 读出及成本协议](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md)

## 10. 审查验收

- 在小张量上核对字段 offset、OOV、连续 age（含零）与混合域的逐行 readout，核对 FM 和使用同一 MLP 的共享/域视图。用手工门值覆盖阈值等号、共享覆盖、每域独立选择和全掉四种情况。测试原版缩放下阈值落在 $\theta<0$、$0\leq\theta<a$、$\theta\geq a$ 时的 hard ticket 行为。
- 数值核对含不同域占比以及缺域的搜索损失，验证共享 BCE 给所有域头梯度并验证四门与阈值被正确注册并具有有效更新路径。检查本地 temperature 第 1/末轮分别为 1/100，回绕快照对应第一轮末。搜索末与 final 起始对照证明骨干恢复、末轮门不回绕、Adam 矩为空、两阶段始终完整覆盖尾批。final 后硬掩码逐位保持且阈值不更新。
- 用形状和状态断言核实两任务的所有参数及门独立，调参以五个种子为单位，选点只经过 final Validation。把选中的两份 RAM state 加载到新构建的成员后，同一输入逐行 logits 一致。核对 Test 门与硬掩码及来源、人口、配置、选点身份绑定。审查以实现和证据为依据，历史指标不作为代码验收阈值。

## 11. 可证伪条件

若某任务在至少三个种子上出现三域实际保留位集合完全一致，或所有 Train 字段值均保留或均丢弃，则该任务关于有效场景区分与筛选的预期失去支持。结合门和阈值轨迹、Train 实际覆盖及搜索预算分析原因。相对主参照，五个种子重复下降且配对均差为负，则反对该数据集上达到参照的假设。若均差为正但低于 `+0.003`，或任一格均差低于 `−0.001`，按 EXP088 口径不构成联合 AUC 优势。LogLoss 变化与排序、任务、训练阶段、格内支持和基线难度一并报告。域样本量独立记录。
