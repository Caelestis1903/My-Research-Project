# 03 · CCT 工程实现规范

## 0. 目标、源码基准与交付边界

本文件把原始 CCT 的公式落实为代码接口、状态、执行顺序及验收条件。下一阶段 Codex 在独立 coder 完成实现、独立 reviewer 通过后，由当前会话监督的 runner 执行训练。本次交付完成设计；训练阶段、实验编号、超参数搜索与科学判定分别使用 [04](04_EXPERIMENT_MATRIX.md)、[05](05_HYPERPARAMETER_PROTOCOL.md)、[07](07_EXECUTION_RUNBOOK.md)、[08](08_EVALUATION_AND_DECISION.md)。公式定义以 [02](02_CCT_MATHEMATICAL_SPECIFICATION.md) 为准。

源码核验基准为仓库 `main` 的提交 `c438e2153d057f233d04a5ebe236ef861f7a0219`。以下源码定位均已在此提交核对。执行前生成新源码清单，保留来源提交、每个依赖文件 SHA-256、配置哈希与数据哈希；只读取 `main` 中已归档的历史实现。

本文件统一使用：`beta_h` 为历史统计衰减，`r_ema` 为模型参数 EMA，`rho_ridge` 为正岭系数，`alpha_pair` 为普通配对项权重，`lambda_cct` 为传输项权重。历史 `rho`/`lambda_pair` 字段只在旧实现适配器边界转换，避免三个完全不同的系数共用变量名。

### 0.1 已核实的源码入口

为缩短下文路径，定义以下**仓库根目录相对路径**；这些是定位别名，不是新的 Python 包。

| 别名 | 实际目录 |
|---|---|
| `V3` | `experiments/conditional_information_momentum_20261102_v3` |
| `EMA02` | `experiments/conditional_information_momentum_20261102_v3/vendor/ema02` |
| `GA31` | `experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2` |
| `BACKBONE` | `experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31` |
| `HISTORY` | `experiments/conditional_history_shared_update_20261122` |
| `THREE` | `experiments/three_directions_20261128` |
| `CCT` | **新增** `experiments/cct_20261130_v3` |

| 已存在的文件 / 函数 | 核实事实与本次使用方式 |
|---|---|
| `BACKBONE/reference.py::MDMTRec` | 真正 fixed1 网络：4 个共享专家，3 个域专家，2 个任务专家，6 个 gate/tower；`exp_d=exp_t=bal_d=bal_t=1`；gate 输入 `emb.detach()`。保留其前向与反向图。 |
| `BACKBONE/model.py::make_model`；`GA31/views.py::make_model` | `fcn_dims=[512,256,256,64]`，稀疏 Embedding 16 维；后者增加可选 embedding view。构造器显式检查没有 BatchNorm、Dropout、可训练融合系数。 |
| `THREE/a_step.py::forward_logits` | 在同一次 `model(x)` 中 hook 6 个 tower 的最终原始输出，按 `tower[t*3+d]` 路由成 `[B,2]` raw logits，同时返回原 `[B,2]` sigmoid 概率；不增加模型 forward。 |
| `V3/objectives.py::train_step`；`GA31/objectives.py::losses` | 旧非零PAIR的自然项用 `BCE(...,reduction='mean')`；Clean A0/EXP083 B0进入GA31的elementwise BCE后 `mean(1).mean()`。两者都是 `B×2` 自然平均，CCT/PAIR_CCT沿Clean的原reduction路径；普通pair用 `F.softplus(-margin)`。 |
| `V3/boundary_sampler.py::sample` | 批内联合标签条件采样：每步选一个 `(domain,task,joint_pos,joint_neg)`，条件内正负分别有放回抽 2048；使用 `w/q`。不能直接当成 CCT 匹配 PAIR。 |
| `THREE/macro_pair_sampler.py::MacroPairSampler` | 从全 Train 池每步抽一个联合标签条件，2048 对，以 importance 权重估计六格 Macro pair 目标。其数据支持和采样过程也不同于 CCT。 |
| `HISTORY/history_controls.py::history_config, make_history_optimizer`；`V3/optimizers.py::PairOptimizer` | 原 A21 为静态 collapsed PAIR 梯度历史，作用于 `S_DENSE`，有自定义共享参数 Adam 分子。保留为独立历史对照。 |
| `EMA02/protocol.py::make_optimizer, update_ema` | 原生 `torch.optim.Adam`，coupled weight decay；EMA 参数逐步平滑，buffers 直接复制。CCT 使用这条普通 Adam 路径。 |
| `GA31/objectives.py::losses`；`GA31/views.py::draw_view, apply_view` | Gaussian 使用按样本、按稀疏字段 RMS 缩放的噪声；保留自然标签质量。主组合复用其 D0 版本。 |
| `BACKBONE/audited_data.py::FeatureSchema, _load_movielens_base, _load_kuairand_base` | 自然原行序 80/10/10、train-only 编码；ML age 使用 train min-max，KR 所有输入字段按类别编码。 |
| `THREE/protocol.py::load_train_validation` | 验证只读 Train/Validation cache、行 ID、encoder/scaler、数组及人口哈希；不加载 Test。新入口沿用该契约。 |
| `EMA02/evaluate.py::evaluate, metrics`；`HISTORY/runner.py::select` | 六格指标及 Macro、Domain/Task Macro、traffic 与 pooled；严格 `score > best` 更新，精确并列保留最早轮。 |
| `THREE/ram_state.py`；`THREE/runner.py::_restore`；`HISTORY/state.py::capture, commit, restore` | 完整状态驻 RAM、提交后读回核验、model/optimizer/EMA/loader/RNG 恢复。新适配器增加 CCT 状态。 |
| `HISTORY/b_virtual.py::registry, virtual_step` | 固定模型参数坐标分组与原生 Adam 同状态克隆，可复用到 CCT 诊断；保持 `grad=None` 身份。 |

源码链接：[固定模型及预处理](https://github.com/Caelestis1903/My-Research-Project/tree/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31)、[旧 PAIR/优化器](https://github.com/Caelestis1903/My-Research-Project/tree/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/conditional_information_momentum_20261102_v3)、[A21](https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/conditional_history_shared_update_20261122/history_controls.py)、[EXP083 raw-logit/Gaussian 入口](https://github.com/Caelestis1903/My-Research-Project/blob/c438e2153d057f233d04a5ebe236ef861f7a0219/experiments/three_directions_20261128/a_step.py)。

## 1. 固定训练身份

| 设置 | MovieLens-1M | KuaiRand-Pure |
|---|---:|---:|
| 自然 Train 行数 | 800,167 | 2,006,132 |
| Validation 行数 | 100,021 | 250,767 |
| Train 域行数 `(d0,d1,d2)` | `(155949,318599,325619)` | `(172782,1743898,89452)` |
| 域定义 | age `{1,18}` / `{25}` / `{35,45,50,56}` | 原 tab `0/1/4` 映射 `0/1/2` |
| 任务 | `rating>3`、`rating>4` | 已存 `is_click`、`long_view` |
| 每轮 batch / 步数 | 40,960 / 20 | 40,960 / 49 |
| 训练轮数 / 总 Adam 步数 | 50 / 1,000 | 50 / 2,450 |
| Adam learning rate | 0.01 | 0.01 |
| coupled weight decay | `1e-4` | `1e-5` |
| 参数 EMA `r_ema` | `0.9828205985452511` | `0.995` |
| Gaussian D0 `kappa` | `0.05` | `0.1` |

共同固定：seeds `2022,2023,2024,2025,2026`；FP32 网络；Adam `betas=(.9,.999), eps=1e-8, foreach=False, fused=False, amsgrad=False`；自然无放回 epoch shuffle、尾批保留、`num_workers=0`；无 AMP、无 TF32、无 scheduler、无 gradient accumulation、无 gradient clipping、无 warmup。`r_ema` 从模型初始化复制状态开始，在每次成功 Adam 更新后执行。

本轮主方法基于上述 vendor fixed1。根目录 `m3oe/MDMTRec/models/multi_domain/model.py` 创建 `_weight_exp_*` / `_weight_bal_*` 可训练融合参数，不能因名字同为 M3oE 而替换 fixed1。主实验也不继承该目录旧 trainer 的选点规则。

数据路径使用 `AGENTS.md` 的现址：ML `/home_new/xzf/datasets/ml-1m/ml-1m.csv`，KR `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`。执行环境为 `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python`，依赖锁定 `requirements-phase0-3.lock`。这些数值和路径来源于 [当前协议](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md)、`V3/protocol.py`、`BACKBONE/resolved_protocol.json` 与 [AGENTS.md](../../AGENTS.md)。

## 2. 新增模块、修改位置与接口

新建独立 `CCT` 包，以适配器接入已有训练循环，不修改已归档 EXP080/EXP083 的算法语义。历史源码保持可核验。

| 新增模块 | 必须提供的接口 | 责任 |
|---|---|---|
| `protocol.py` | `CCTConfig`, `resolve_config`, `validate_config`, `source_manifest` | 解析矩阵；禁止未知字段；冻结模型、数据、采样、投影、求解及选点身份。 |
| `data.py` | `load_train_validation`, `prepare_train_validation_cache` | 复用当前只读 cache 契约，修复位置映射并逐项核对内容身份；Test 接口独立隔离。 |
| `projection.py` | `ProjectionSchema`, `FixedSignProjector.project_rows`, `state_dict` | 无标签固定输入映射；稀疏类别查表加法；可复现 R；按需计算 pair 端点。 |
| `pairs.py` | `sample_cell_pairs(x,y,row_ids,context,M)->dict[cell,PairBatch]` | 当前 batch 内每有效格独立均匀有放回采样；独立 RNG stream 与身份哈希。 |
| `history.py` | `CCTHistory.read`, `make_event`, `write`, `state_dict`, `load_state_dict` | 四个 raw EMA 矩、有效事件时钟、bias correction；读旧/写新接口分离。 |
| `solver.py` | `ridge_solve(C,b,rho_ridge)->(slope,status)` | FP64 对称化与 Cholesky；严格记录有限数、残差和微小数值 jitter。 |
| `objectives.py` | `forward_with_logits`, `cell_losses`, `aggregate`, `CCTAdapter.step` | 单次 clean forward，普通 pair 与有符号 CCT，原生 Adam→EMA→history。 |
| `controls.py` | `build_history_term(control_id,...)` | [02](02_CCT_MATHEMATICAL_SPECIFICATION.md)/[04](04_EXPERIMENT_MATRIX.md) 已定义对照的 loss 工厂；所有控制复用同 pair、R、矩和日志接口。 |
| `legacy_adapters.py` | `LegacyPAIRAdapter`, `LegacyA21Adapter` | 按原配置运行旧 PAIR/A21；独立命名其采样、监督权重、历史作用域。 |
| `diagnostics.py` | `observe_pre_step`, `observe_post_step`, `parameter_registry` | 标量/矩诊断、预注册频率的梯度与真实 Adam 克隆诊断；不改变训练 state 或 RNG。 |
| `state.py` | `capture`, `restore`, `commit_verified` | RAM 完整状态封装、原子提交与恢复；磁盘只写 hash/receipt/数值记录。 |
| `runner.py`, `cli.py` | `audit`, `check`, `roster`, `run`, `select-hparams`, `analyze`, `evaluate-test` 子命令 | 外部统一入口为 `python -m experiments.cct_20261130_v3.cli <subcommand>`；接收runbook冻结roster；当前会话监督Train/Validation；Test只允许单独授权后的显式子命令。 |
| `tests/` | 本文件第 12 节测试组 | 针对公式、历史时序、身份、恢复和评价的必要验收。 |

主要改动是新增适配器与注册新 study 的 runner。可以抽取 `THREE/a_step.py::forward_logits` 为公共函数，前提是原函数路径保持兼容且原预测/梯度等价测试通过；更简单的实现是把该小函数保留原语义放入新包，并记录来源。禁止改动 gate detach、领域路由、Embedding、LayerNorm、tower 或固定融合值来方便 CCT。

每个 `RunSpec` 必须含 `method_id,dataset,seed,config_hash,source_hash,data_hash,projection_hash,pair_protocol_hash,parameter_manifest_hash,view_protocol_hash,selection_rule`。同一科学身份的重试复用 `run_id`，另增 `attempt_id`；物理重算成本单列。

配置校验至少断言`K,M`为正整数、`0<=beta_h<1`、`0<=r_ema<1`、`rho_ridge>0`，所有数值有限；权重和控制参数必须落在[05](05_HYPERPARAMETER_PROTOCOL.md)注册范围内。未知key直接报错，不把拼写错误默默回退为默认值。训练开始前验证六格ID、任务/域标签、vocab偏移和parameter manifest完整覆盖。

### 2.1 正式发表基线的源码恢复任务

当前 main 的 [EXP068 归档报告](../../research_reports/2026-11-03_overnight_AB/FINAL_REPORT.md) 第一段明确：原实施源码与训练工件没有复制到 main。当前已核查的 `experiments` 树没有可直接调用的 HyperGate/AutoIFS 当前实现。B01/B02 因而包含**源码恢复和适配**，不能把报告中的 historical endpoint 当成本轮已可执行的模型槽位。

先在执行服务器按已有本地 manifest 查找归档源码和冻结配置；保留文件checksum、原始来源身份和已审查修订。此步骤不读取项目其他研究分支。若本地归档缺失，按 runbook 锁定的官方上游版本恢复并新增 `CCT/baselines/hypergate_adapter.py`、`autoifs_adapter.py`、`source_lock.json`；新接口 `make_baseline(name,schema,config)` 返回模型、原生目标与optimizer/阶段driver。不能假称这些新接口已存在于main。

| 模型 | 已有 main 报告冻结的配置 | 恢复时必须保留 |
|---|---|---|
| HyperGate | 官方 `XuHwang/HyperGate` commit前缀`fdc82e3`，RecStudio `f08cca6`；4 experts，expert `[256,256]`，gate `[256]`，tower `[256,128]`，dropout .3；batch1024，lr .001，WD0，50轮 | 三种gate、原生辅助目标、原optimizer组；将上游短SHA解析并冻结为完整SHA；超参数来源沿用历史 `UNVERIFIED_PROPOSAL` 标记。 |
| AutoIFS | 官方 `ChaohuaYang/AutoIFS` commit前缀`65fc27c`；MLP `[1024,512,256]`，rank ML2/KR16，batch4096；search10轮lr .0003/WD3e−5，gate lr=base×.01；reuse50轮新Adam lr .0001/WD3e−4 | 原生search→rewind→selector移植→hard ticket→reuse；search各互斥optimizer组及随机流；原已审查四处bias接口修正若能恢复则逐项保留。 |

只恢复到官方源而没有旧适配器/修订完整身份时，标记 `RECONSTRUCTION_NOT_EXACT`，按本次数据和评价协议重新训练五seed；不复用旧性能为exact结果。四处bias修订若没有补丁原文，就从锁定上游的实际张量接口推导最小适配，提交函数、输入/输出shape、梯度和search/rewind状态测试，由reviewer审查；不得编造“原四处补丁已恢复”。

数据adapter必须消费与M3oE相同Train/Validation行和标签/类别词表，输出六格相同定义；额外模型专用训练参数不能来自Validation/Test拟合。发表模型保留其原训练目标与阶段预算，不强制改成M3oE batch或lr。AutoIFS的E10/E50指reuse阶段，search epoch另列；best checkpoint只在reuse阶段选择。预算、参数量、search成本与optimizer调用数逐模型记录。

验收覆盖：输入schema和自然人口；六格输出路由；上游目标/辅助loss组成；optimizer参数互斥覆盖；HyperGate训练/eval Dropout；AutoIFS初始化→search末态→rewind→selector→fresh reuse Adam的状态对应；同Validation选点和RAM恢复。仅M3oE fixed1具备“无BN/Dropout”的已核实性质，不能推广到发表基线。

条件跨骨干使用HyperGate与MMoE。MMoE源码也已核验：`XuHwang/RecStudio@f08cca607e998e8be4c5e915a393346baffa71f6` 的 `recstudio/model/multitask/mmoe.py` 及 `config/mmoe.yaml`。新增 `CCT/baselines/mmoe_adapter.py`，保持原共享expert、按任务softmax gate、任务tower；两个真实标签对应两个gate/tower，domain作为输入特征，评价及CCT历史仍按六格，不能临时将其改成六个独立任务专家。配置embed_dim10、4 experts、expert[256,256]、gate[256]、tower[256,128]、ReLU、各MLP dropout .3、batch_norm=False；输入embedding的拼接维度按同Train schema解析，复用上游数值/类别字段接口并记录shape。该配置是锁定上游默认结构的直接迁移实验，不冒充已在项目内训练完成的旧MMoE。

两骨干raw logits都必须在同一次clean forward中取得；Dropout随机状态、BN buffers（若上游存在）、原辅助loss及调用顺序均保持。额外pair前向或在eval模式重算margin会改变训练语义。MMoE采用batch1024、lr .001、WD0、50轮、原生Adam；HyperGate采用B01冻结配置。三臂内部模型结构和优化配置完全相同，其余CCT迁移规则见05。基线恢复可与CCT实现并行，不阻断已可执行的M3oE主研究。

跨骨干Gaussian adapter按该模型真实embedding模块/字段offset实现稀疏字段RMS噪声，不能假设M3oE属性名存在；只对D0同字段作与C01一致的view规则。增强forward保留train模式，其Dropout使用独立 `CCT-DROPOUT-AUG-v1|backbone|dataset|seed|global_step|view` 键（SHA-256前8字节little-endian）派生随机流，不含arm ID。在覆盖CPU和实际使用CUDA设备的 `torch.random.fork_rng` 内设定该增强流，完成forward后恢复原模型RNG；X06/X07与对应最终Gaussian臂共享该增强键。clean forward仍走原生Dropout顺序，额外view不改变下一步clean随机流。额外forward保留图上的dropout mask供backward，不重算mask。baseline及两个新骨干配置的BN状态以源码manifest核验；当前MMoE默认无BN，若恢复的HG含BN，增强forward使用显式保留/恢复running buffers的adapter，clean一次更新规则不变并写入视图身份。验收Gaussian关闭时clean训练路径一致、打开时clean/aug RNG彼此隔离、同骨干匹配臂同view、各字段shape及梯度可达性。

### 2.2 本地原manifest缺失时的确定重构配置

恢复优先级是“原本地完整manifest及补丁→本节冻结fallback”。上游HyperGate固定commit实际包含`hypergate.py`，但没有`config/hypergate.yaml`；其构造器必须显式接收augmentation和auxiliary参数，不能期待`get_model()`自动补齐。下面给出缺失时的**本方案重构配置**，其身份为`RECONSTRUCTION_NOT_EXACT`，不声称恢复了旧未归档参数。使用这条fallback时，05的baseline技术HPO门被触发。

HyperGate完整fallback：`embed_dim=10,num_experts=4,expert_mlp_layer=[256,256],gate_mlp_layer=[256],tower_mlp_layer=[256,128]`；三类MLP activation均`relu`、dropout均`.3`、batch_norm均`False`；`enable_embedding_gate=True,enable_biasing_gate=True,enable_fusion_gate=True,gate_input_type='augmented_embedding',aug_embed_dim=16,aug_layers=[128,64],aug_dropout=.3,lambda_d=.1,lambda_t=.1`。两个真实任务对应两个fusion gate/tower，三domain对应三类。domain-control内部ID映射`d+1`，0保留padding，domain embedding/anchor为4行；数据评价仍用原d0/d1/d2，不能把d0映成padding。任务anchor两行。原生训练目标为两个任务BCE均值之和，另加源码的domain CE与两个task-augmentation BCE之和及各自λ，不把它改成M3oE的平均或去掉辅助项。

HyperGate训练batch1024、lr .001、WD0、50轮，Adam betas(.9,.999)/eps1e−8、foreach=False/fused=False/amsgrad=False；两任务主loss权重均1。初始化按锁定源码和同seed默认初始化；字段顺序按本轮冻结schema，所有missing config key在构造前拒绝。Gaussian跨骨干只替换各任务点式BCE中的D0质量，原生auxiliary loss取clean一次，不重复加入增强forward的aux项；额外pair/CCT权重按05直接迁移并报告原生目标尺度。

AutoIFS完整fallback来自已读取的官方`autoifs_trainer.py`默认项与main归档rank：`latent_dim=16,mlp_dims=[1024,512,256],mlp_dropout=0,use_bn=False,domain_list=[0,1,2],task_num=2,lora_r={movielens:2,kuairand:16},reg_lambda1=0,reg_lambda2=0,final_temp=100,rewind=9`。task/domain gate初始化与原源码一致，`ticket=False`开始search。每任务BCEWithLogitsLoss按batch自然均值后两任务相加；没有另设class/domain重加权。

Search固定10轮，温度在zero-based epoch index `j=0…9`为`100**(j/9)`。`rewind=9`指**进入第10个search epoch前**保存模型，即已完成前9个epoch；不是无说明回到随机初始化，也不是search结束权重。完成第10轮后保存末态gate_hypernet、两个gate_head及**末态主embedding复制给gate_embedding**，按官方移植关系；加载rewind主模型后再移植上述selector，设`ticket=True`，以logit>0产生hard mask，创建全新reuse Adam。Search主参数Adam lr .0003/WD3e−5，gate组Adam lr .000003/WD0；reuse仅非gate参数新Adam lr .0001/WD3e−4，50轮，原gate读出冻结于search末态。其他Adam参数同上。每步按上游`network.zero_grad()`清全网grad，避免未更新gate残留梯度累计。

上游trainer在search末和early-stop路径内直接评价Test，并写`.pth`；**只移植算法函数，不直接运行该入口**。本轮统一runner移除early stopping和自动Test，保持search10+reuse50全长，以named RAM替代其rewind/gate/model落盘。基线RAM state增加search/reuse phase、phase epoch/cursor、temperature、rewind packet、末态selector packet、两个search optimizer/全新reuse optimizer以及阶段RNG，保证跨阶段恢复。search Validation不参与reuse模型主选点，最终Test仍走07唯一授权入口。

三个外部骨干的输入adapter均使用相同Train-only编码与数值尺度。类别字段使用独立全局offset后查表；ML age是现行缩放的数值，不能`.long()`取整成为类别ID。需要定长每字段embedding的AutoIFS/MMoE/HyperGate接口，将每个dense字段保留为一条可训练embedding向量乘原缩放数值，或复用上游数学等价的dense线性embedding；其坐标数和值进入manifest。AutoIFS的主embedding与gate_embedding使用同一字段映射、各自参数；`field_num=len(schema.columns)`，`feat_num=sum(category_vocab_sizes)+number_of_dense_fields`，domain字段保留原输入语义。adapter验证连续age改变能连续改变输入embedding、label/row_id不进入模型特征、未知类别按原OOV处理。该数值字段适配是明确登记的重构接口，不能用它声称与缺失的旧adapter位级一致。

## 3. 输入、预处理与固定随机投影

### 3.1 复用原输入语义

ML 输入按 `FeatureSchema.columns` 为 `user_id,movie_id,gender,age,occupation,zip,cate_id,domain_indicator`；`cate_id` 是原 genres 的第一项。age 在 Train 前缀拟合最小值和最大值，采用 `(age-min)/(max-min)`；常量列映射 0。其余字段各自独立类别词表：Train 值转稳定字符串后排序，编号从 1 开始，OOV 为 0。

KR 采用 `KUAIRAND_FEATURE_COLUMNS` 的既有全部类别字段；`server_width,server_height,counts,upload_dt` 等名称看似数值，当前 backbone 的 `FeatureSchema` 仍把它们作为类别。CCT 主方法直接复用该分类，既不把编码 ID 当连续数字，也不另行改为数值标准化。

定义 `v(x)` 为每个 sparse field 的独立 one-hot 块与既有 dense scalar 的拼接。`D=sum_f vocab_size[f]+len(dense_columns)`；稀疏字段的 OOV 也占一个坐标。保持 `FeatureSchema.columns` 的字段顺序，在每个类别块内部用现有 ID 顺序。包含域 one-hot 可直接复用 schema；同域 pair 的域块差严格为零，不会为更细历史组引入额外标签特征。

`v` 排除 `y`、rating 原值、is_click、long_view、row_id、预测、loss、任务编号和可训练 embedding。row_id 只用于身份/RNG/历史 replay 索引。模型现有输入中含 age、domain、用户与物品属性是允许的；不根据标签另建特征。

CCT 不重新拟合 encoder/scaler。优先读取已有 Train/Validation cache；若迁移后 cache 缺失，按原行序与冻结边界重建至 Validation 结束，只用 Train 拟合，输出相同 Train/Validation 数组和哈希。原 `_load_*_base` 会构建 Test 数组，不能直接作为训练入口。原始 CSV 完整文件 SHA-256 可核对，Test 行的 label/特征解析、预测和指标均留在授权后的独立入口。

### 3.2 R 的精确定义与生成

主配置 `K=64`，同一数据集/seed 的所有匹配方法和所有历史粒度共享同一个 R；`projection_seed=training_seed,projection_salt=0`。S06/S07投影敏感性仅将salt改为1/2，训练seed仍为2022–2026。算法使用 `R[k,l]∈{-1,+1}/sqrt(K)`，不额外按字段数、pair 范数、当前 batch 方差归一化。

固定生成协议 `sha256-sign-v1`：

1. `schema_hash` 由字段顺序、vocab 大小、偏移、dense 定义、encoder/scaler hash、OOV 定义的 canonical JSON 计算；JSON `sort_keys=True,separators=(',',':')`、UTF-8。
2. 对全局输入列 `l` 和坐标块 `b=floor(k/256)`，计算 `SHA256('CCT-RP-v1|dataset|schema_hash|projection_seed|projection_salt|l|b')`，字段值按上列顺序、十进制整数、无空格连接；salt0也显式写入key。
3. 读取 digest 的第 `floor((k mod 256)/8)` 个 byte 中第 `(k mod 8)` 个 bit，least-significant-bit 优先；bit 1 映射 `+1`，bit 0 映射 `-1`。
4. 符号先存 `int8`，计算时转 FP64 并乘 `1/sqrt(K)`。不同 K 共享前 K 个符号坐标，仅比例因子不同；K 不进入 bit key。

这是冻结的伪随机独立符号实现；不依赖 Python `hash()`、全局 NumPy/Torch RNG、机器端序或读入 batch 次序。测试记录salt0/1各自前32个坐标的已知向量fixture、完整生成版本、schema hash、K、seed、salt 与 projection identity hash。改变 generator/version/schema/salt 即创建新投影身份。

禁止显式创建 `[B,D]` 或 `[pairs,D]` 稠密 one-hot。对 pair 端点去重后，逐字段累加：

```python
# 模型x是[F,B]；values=x[:,unique_endpoint_indices].T，shape[U,F]
# 只含当前pair用到的U个输入行，均来自clean x
out = zeros([U,K], dtype=float64, requires_grad=False)
for field in schema.columns:
    if field.is_sparse:
        col = field.offset + values[:, field.index].to(int64)
        out += projector.sign_columns(col).to(float64) / sqrt(K)
    else:
        out += values[:, field.index, None].to(float64) * projector.column(field.offset)
psi = out[pos_inverse] - out[neg_inverse]           # [M,K]
```

`sign_columns` 可在 CPU 按需生成、缓存 `int8[D,K]` 的部分列，再搬到设备；内存不足时可驱逐缓存，重建结果必须相同。投影缓存是确定性加速结构，不能参与训练。逐字段累加避免 `[U,F,K]` 临时张量；不预计算全 Train 的 `N×K` 投影表作为默认实现。所有投影状态属于 adapter 的非训练 buffer。

## 4. 当前批配对与已存在 PAIR 的边界

### 4.1 CCT 匹配采样器

`cell=2*d+t`。对当前自然 batch 每个 `(d,t)`，建立 `positive=where(domain==d and y[:,t]==1)`、`negative=where(domain==d and y[:,t]==0)`。两边均非空则有效：

```python
pos_idx = positive[rng(context, cell, 'pair_pos').integers(0,len(positive),M)]
neg_idx = negative[rng(context, cell, 'pair_neg').integers(0,len(negative),M)]
margin = logits[pos_idx,t] - logits[neg_idx,t]
```

主配置每格 `M=256`。正负独立、均匀、有放回；当正例或负例只有 1 行也仍抽 M 次；不取 `min(M,n_pos,n_neg)`，不丢弃重复，不做 hard mining，不使用联合标签条件抽样。有效集合 `C_t` 由当批支持决定。缺少任一标签时，该格两项辅助损失为零、四矩与计数不变；不存在有效格时两个辅助项均为零。

对有效格，各项先平均 M 个 pair，再对 `|C_t|` 等权平均。自然 BCE 始终使用所有原始 batch entry 的自然平均。此处没有旧采样器的 `w/q` 因子。

配对 key 固定为 canonical 序列 `(pair_protocol_version,dataset,training_seed,epoch,global_step,cell,stream)`，以 SHA-256 前 8 字节 little-endian 导出 NumPy `PCG64` 的 64 位 seed；正/负 stream 分开。key 中没有 arm/method/control ID。所有匹配方法在相同自然 batch 上产生完全相同的有序 row-ID pair；不同 cell stream 独立，任何额外诊断/对照 RNG 不消耗此 stream。

`PairBatch` 保存 `cell,d,t,pos_idx[M],neg_idx[M],pos_row_ids[M],neg_row_ids[M],n_pos,n_neg,n_cell,M,pair_hash`；pair hash对shape、固定little-endian int64 dtype和C-contiguous交错`[M,2]` row-ID bytes计算，不对set计算。每步记录unique pair / unique endpoint数，重复率用于解释有效支持。

### 4.2 三种 PAIR 身份分别保存

| 实现 | 支持 | 每步采样与权重 | 本计划角色 |
|---|---|---|---|
| 旧 V3 PAIR | 当前 batch 的联合标签池 | 选 1 个 `(d,t,a,b)` 条件；2048 对；条件内独立有放回；`w/q`；`w=n_d/(2B)·n_a/n_+·n_b/n_-` | legacy PAIR 与原 A21 的同协议参照。 |
| EXP083 Macro PAIR | 全 Train 的联合标签池 | 每步选 1 条件；2048 对；importance 校正到六格 Macro | 延续历史结果解释、Gaussian×PAIR 证据来源。 |
| 新 `PAIR_CCT` | 当前 batch 每个有效格的所有正/负行 | 每格 M256；各格均参与；先 pair 平均再格平均 | CCT 的直接配对匹配参照：同 R/抽样身份、同 α、`lambda_cct=0`。 |

旧 V3 的正负有放回规则本身与 PDF 一致，**分组抽样、支持和聚合目标不一致**；EXP083 又改变到 Train-global 支持。新 PAIR_CCT 必须实际实现，历史 PAIR/A21 数值不能直接填入它的结果槽位。原 A21 与 `A21_CCTPAIR_MATCH` 分开标识，后者按 [04](04_EXPERIMENT_MATRIX.md) 的注册身份实施。

## 5. 历史结构、读取与岭求解

### 5.1 state 与 tensor 约定

| 张量 / 状态 | Shape | dtype / device | autograd |
|---|---|---|---|
| `x` 模型输入 | `[F,B]` | FP32 / GPU；类别值使用时转 int64 | 无输入梯度 |
| `y` | `[B,2]` | FP32 / GPU | detached |
| 原概率、raw logits | `[B,2]` | FP32 / GPU | 保留网络图 |
| pair indices / row IDs | `[C_valid,M]` 或 ragged dict | int64；indices GPU、稳定 ID CPU | 无 |
| `margin` | `[M]` / cell | FP32 / GPU | 保留图 |
| `psi` | `[M,K]` / cell | FP64 / GPU，固定输入计算 | `requires_grad=False` |
| `p_hist=sigmoid(m.detach().double())` | `[M]` | FP64 / GPU | detached |
| `q_hist=p_hist-1` | `[M]` | FP64 / GPU | detached |
| `H_psi` | `[G,K]` | FP64 / GPU | 非训练 state |
| `H_q` | `[G]` | FP64 / GPU | 非训练 state |
| `H_psipsi` | `[G,K,K]` | FP64 / GPU | 非训练 state |
| `H_psiq` | `[G,K]` | FP64 / GPU | 非训练 state |
| `valid_count` | `[G]` | int64 | 非训练 state |
| `last_global_step` | `[G]` | int64，初始 -1 | 审计 |
| `mu_psi,C,b,slope` | `[K],[K,K],[K],[K]` | FP64 / GPU | detached 临时读出 |
| `a64` / `a_loss` | `[M]` | FP64 / FP32 | 均 detached |
| loss | scalar | FP32 / GPU | 经当前 margin 回传 |

原始 CCT `G=6`。History 以 `nn.Module` buffers 或显式 tensor dataclass 实现；不得注册为可训练 `Parameter`，不得加入 optimizer。四 raw 矩和 count 从零初始化，不存跨步计算图。

额外审计 state：`seen_pairs,sum_event_unique_endpoints,last_step,beta_h,group_map_hash,projection_hash,event_manifest_version`；`sum_event_unique_endpoints`是逐event独立端点数的和，不得称为跨历史去重行数。用于有效样本量/年龄诊断的 `weight_sq_sum,age_moment` 单独维护，不参与算法；跨历史distinct支持如使用ID cardinality sketch须报告估计误差和额外开销。每个 event 按 **先 pair 均值、再一次 EMA** 更新；不能因 pair 多、域大或全局 step 更快而隐式多更新。

### 5.2 读旧状态

`read(group)` 对当前写入前 raw state 取不可变快照。`k=0` 时返回 `slope=0,has_history=False`；历史均值为零，禁止在当前批完成 fit 后再把它当历史读出。`k>0`：

```python
den = 1.0 if beta_h == 0 else -expm1(k * log(beta_h))
mu = H_psi / den
mu_q = H_q / den
second = H_psipsi / den
cross = H_psiq / den
C = second - outer(mu,mu)
C = .5*(C+C.T)
b = cross - mu*mu_q
slope = ridge_solve(C,b,rho_ridge)
```

只按该组有效 event 的 k 做 bias correction。无效 batch 不衰减矩、不推进 k；`beta_h=0` 保存上一个有效 event。主方法从第一个历史 event 可用后立刻启用，不追加 warmup。历史 target 来自 Online 模型同批**更新前** raw margin，参数 EMA 不参与历史统计生成。

### 5.3 Cholesky 与数值规则

固定 `rho_ridge>0`，直接求解 `(C+rho_ridge I)slope=b`；不显式逆矩阵，不用伪逆/SVD 截断替代原岭回归，不把 slope norm 或 coefficient clip 加入主方法。所有矩运算与求解在 FP64。

默认 `L,info=torch.linalg.cholesky_ex(A)`，`slope=torch.cholesky_solve(b[:,None],L).squeeze(1)`。记录 `solve_status,rho_requested,rho_effective,jitter,||Aβ-b||/(||b||+1e-30),trace(C),||b||,||β||`；残差中的A使用实际加入jitter后的矩阵，同时单列原目标矩阵残差。完整 eigenspectrum/condition number 只在 [06](06_MECHANISM_ANALYSIS.md) 的采样诊断步测量。

Cholesky 失败时先检查所有输入有限并重新对称化。若最小特征值只处在 `[-1e-10*s,0)` 的舍入范围，`s=max(1,abs(trace(C))/K)`，允许依次尝试 `jitter∈{1e-12,1e-11,1e-10}*s` 的最小成功值，写入状态和日志。该修正只服务于浮点求解，不能扩成数据驱动 ridge 搜索。出现更大负特征值、达到上界仍失败、相对残差高于 `1e-8` 或 slope 非有限时记 `TECHNICAL_PAUSE`；保存已验证 RAM 状态与诊断，修复后重放。禁止静默返回旧 slope、零 slope 或自动提高科学超参数 `rho_ridge`。空历史的零 slope 是算法分支，与求解失败不同。

概率和导数等价测试必须使用相同样本、顺序、bias correction、rho 与 solver policy。为避免对“数学等价”提出不可能的 bitwise 要求，FP64 矩/β 用绝对与相对容差联合检查；FP32 的完整训练差异另见第 12 节。

## 6. Loss、detach 与一次训练更新

### 6.1 原始目标

自然项保留现有Clean的 `real=F.binary_cross_entropy(probability,y,reduction='none'); real.mean(1).mean()`。推荐直接调用 `GA31/objectives.py::losses` 并通过其 `forward` callback捕获同次raw logits，沿用原reduction/增强路径。数学目标是 `1/(2B)sum BCE`；旧V3非零PAIR的 `reduction='mean'` 路径在legacy adapter中保留。CCT不改为BCEWithLogits，也不凭数学等价调换reduction顺序，以便 α=λ=0 分支与其Clean/G0参照核对数值身份。

每个有效格：

```python
margin = raw_logits[pos,t] - raw_logits[neg,t]          # FP32, live graph
pair_loss_c = F.softplus(-margin).mean()                # tau=1
psi_center = psi - psi.mean(dim=0, keepdim=True)         # FP64, fixed
a64 = (psi_center @ old.slope).detach()
a_loss = a64.to(dtype=margin.dtype).detach()
cct_loss_c = (a_loss * margin).mean()
```

`L=L_base+alpha_pair*mean_c(pair_loss_c)+lambda_cct*mean_c(cct_loss_c)`。CCT 项允许负值，其大小不能单独代表模型收敛。主方法不使用 abs(a)、softplus(a)、按 RMS 标准化 a、停止正系数、符号翻转或梯度裁剪；这些若被选择，必须是明确注册的独立对照。

`mean(a)` 的数值残差记录但不据此修改数学定义。FP64 系数读出后转 FP32 进入 loss，是统一网络精度边界；所有匹配控制使用相同转换。最终 `.backward()` 只沿 `margin` 对当前模型求导，历史 fit、中心化、ψ、q、R 均没有模型梯度。

### 6.2 Gaussian D0 组合的单一视图定义

主组合采用 `GA31` / EXP083 G0 的 batch-key D0；兩数据 target 都显式设为 0，ML/KR `kappa=.05/.1`，`lambda_aug=.5`。`GA31/protocol.py::view_key` 为 `GA31-R3|dataset|seed|train|global_step|gaussian|1`，没有 row_id；不能写成 EMA02 的 row-key 噪声。

本轮 G+CCT 的 clean forward 提供自然预测、所有 pair margin、p/q、ψ 和历史 snapshot。Gaussian 仅替换 D0 的一半 pointwise BCE 质量：

\[
L_G=\frac{\sum_{i,t}\ell_{it}^{clean}+0.5\sum_{i\in D0,t}(\ell_{it}^{gauss}-\ell_{it}^{clean})}{2B}.
\]

噪声在非 domain 的 sparse embedding 上按字段加入 `kappa*sg(RMS(e_field))*epsilon`，dense 与 domain embedding 保持原值，ID 不变。每步沿用 clean→Gaussian 的 forward 顺序。CCT 从 clean 已有图 gather pair，不额外 forward pair 行。

EXP083 GP0 使用 Train-global pair 和单独 `gaussian_pairwise` stream；其历史作用与本轮 clean-pair CCT 组合分别标识。若 [04](04_EXPERIMENT_MATRIX.md) 注册增强-pair 对照，必须固定 margin 与 q 来自同一增强视图，ψ 仍明确表示原始输入坐标，并和其 PAIR 对照共享增强噪声；不得无说明混合 clean 的 q 与增强的 margin。

### 6.3 完整训练伪代码

以下是原始 CCT 的规范顺序。`pending` 只保存当前 batch 的**更新前**统计，不改变历史。所有对照统一使用该 runner，旧 PAIR/A21 由各自适配器分派。

```python
setup_model_rng(seed)                         # 与 fixed1 原初始化相同
model = make_fixed1(frozen_schema).float().to(device)
ema = deepcopy(model).requires_grad_(False)   # θ_EMA,0 = θ_0
adam = torch.optim.Adam(model.parameters(), lr=.01,
    betas=(.9,.999), eps=1e-8, weight_decay=dataset_wd,
    foreach=False, fused=False, amsgrad=False)
loader_gen = torch.Generator().manual_seed(seed + 11000)
projector = FixedSignProjector(schema, K, projection_seed=seed, projection_salt=0)
history = CCTHistory(groups=6, K=K, beta_h=beta_h, dtype=float64)
selected = init_independent_online_and_ema_selectors()

# 若恢复，完整载入model/Adam/EMA/history/projection/RNG/loader/selected/计数。
# 恢复RNG必须在构造和load_state_dict全部完成后执行。
resume = restore_complete_RAM_state_if_present()  # fresh/epoch/可选step边界

for epoch in range(resume.next_epoch, 51):
    model.train()
    if resume.kind == 'step' and epoch == resume.epoch:
        order, first_offset = resume.permutation, resume.cursor
    else:
        order = torch.randperm(N_train, generator=loader_gen)
        first_offset = 0
    for offset in range(first_offset, N_train, 40960):
        indices = order[offset:offset+40960]      # 保留尾批
        x, y, row_ids = load_train_rows(indices)
        context = frozen_context(seed, epoch, global_step+1)
        adam.zero_grad(set_to_none=True)

        # 1. 一次clean forward同时得到原prob和未截断raw logits。
        prob, logits = forward_with_logits(model, x)
        real = F.binary_cross_entropy(prob, y, reduction='none')
        base = real.mean(dim=1).mean()               # GA31 Clean原reduction顺序
        if gaussian_enabled:
            view = draw_exact_G0_D0_view(model, x, context)
            base = replace_half_D0_pointwise_mass(real, model, x, y, view)  # GA31原sum式

        # 2. 当前batch全部有效格；pair identities在所有匹配臂相同。
        pairs = sample_cell_pairs(x, y, row_ids, context, M)
        projected = projector.project_unique_endpoints(x, pairs)  # no_grad
        pair_terms, cct_terms, pending = {}, {}, {}
        for cell in sorted(pairs):
            pair = pairs[cell]
            psi = projected[pair.pos] - projected[pair.neg]
            margin = logits[pair.pos_idx,pair.task] - logits[pair.neg_idx,pair.task]

            # 3. READ_OLD：仅H_{k},不含当前pending。
            old = history.read(cell, rho_ridge)        # no_grad，k为此前有效event数
            a64 = ((psi-psi.mean(0)) @ old.slope).detach()
            a = a64.to(margin.dtype).detach()
            pair_terms[cell] = F.softplus(-margin).mean()
            cct_terms[cell] = (a*margin).mean()

            # 4. SNAPSHOT_PRE_STEP：来自本次同一clean forward。
            with torch.no_grad():
                p = torch.sigmoid(margin.detach().double())
                q = p - 1.0
                pending[cell] = Event(
                    mean_psi=psi.mean(0).clone(),
                    mean_q=q.mean().clone(),
                    mean_psipsi=(psi.T@psi/len(psi)).clone(),
                    mean_psiq=(psi.T@q/len(psi)).clone(),
                    pair_hash=pair.pair_hash, global_step=context.step,
                    pre_model_step=global_step, M=len(psi))
            record_cheap_diagnostics(old, psi, margin.detach(), p, a64, pair)

        lp = mean_valid_cells(pair_terms) if pairs else detached_zero(device)
        lc = mean_valid_cells(cct_terms) if pairs else detached_zero(device)
        loss = base
        if alpha_pair != 0:
            loss = loss + alpha_pair*lp
        if lambda_cct != 0:
            loss = loss + lambda_cct*lc       # 零系数分支不把零乘项加入训练图

        # 5. 可选observer使用autograd.grad；不得修改.grad、state或随机流。
        # 只在预注册诊断步调用；正常每步只有下面一次backward。
        observer = diagnostics_if_scheduled(base, lp, lc, model, adam, context)
        require_finite(loss)
        loss.backward()
        require_finite_existing_parameter_grads(model)
        pre_step_packet = capture_if_diagnostic_or_checkpoint_boundary()

        # 6. 单次原生Adam，再固定参数EMA。
        adam.step()
        update_ema(ema, model, r_ema)
        global_step += 1

        # 7. WRITE_HISTORY：使用第4步snapshot，不能重新forward计算q。
        with torch.no_grad():
            for cell in sorted(pending):
                assert pending[cell].global_step == global_step
                history.write(cell, pending[cell])
                # H <- beta_h*H+(1-beta_h)*event_mean ; k <- k+1
        record_post_step_diagnostics(observer, model, adam, ema, history)
        commit_step_receipt_after_all_updates()

    # 8. 无梯度、无augmentation、无history读写的验证；独立选点。
    for kind, estimator in [('online',model),('fixed_ema',ema)]:
        metrics = evaluate_validation(estimator)
        if metrics.macro_auc > selected[kind].best_macro_auc:
            selected[kind] = copy_full_selected_model_and_metrics(epoch, estimator, metrics)
    commit_verified_epoch_RAM_checkpoint()    # 完整事务边界

freeze_selected_online_and_ema_receipts()
write_validation_outputs()
# Test不在此训练函数执行；等待最终算法/协议冻结及用户授权。
```

若 α=λ=0，专门的 fast path 直接调用同 base objective + Adam + EMA；观察用 pair/history 可以计算，但须完全 detached，且不能改变模型 RNG、loss 图或 `grad=None` 行为。λ=0 的 PAIR_CCT 与完整 CCT 使用同 α 和 pair 采样器；历史模块是否继续观察不改变训练。

每个 step 是一个事务：forward/snapshot/backward/Adam/EMA/history 全部成功才提交成功计数。Adam 已变更而 EMA/history 未完成的异常 step 不可继续使用，回退到上一个已验证 RAM checkpoint 重放。日志将这种重算计入物理成本，保持科学 global step 一致。

### 6.4 明确 detach 契约

| 对象 | 要求 |
|---|---|
| R、原类别坐标、dense 输入、ψ | 无网络图；不读取 learned embedding；不在优化器中。 |
| 生成历史 q/p | 从 `margin.detach().double()` 计算；不使用 optimizer step 后重新预测。 |
| 旧四矩、bias correction、C、b、β | `torch.no_grad()`；只读旧状态；不跨 step 累积图。 |
| 当前中心化 ψ 与系数 a | stop-gradient；即使未来替换为可导输入，也在该接口显式 detach。 |
| 当前 raw logits、margin、普通 pair loss | 保留图；通过既有 fixed1 Jacobian 更新所有可达参数。 |
| Gaussian RMS/noise | RMS detach，噪声是独立固定抽样；保留原 `apply_view` 到 embedding 的参数梯度路径。 |
| EMA 参数 | `requires_grad=False`；不进入 Adam；buffers 复制。 |
| shadow Adam / 诊断 branch | 原参数和 optimizer 的完整深拷贝；不能回写训练实例。 |

## 7. 对照接入与历史组织接口

原始 CCT 始终保留独立 method ID 和执行槽位。对照只在 `controls.py` 改变明确指定的环节，其他组件共享实现：

| 控制类型 | 接口规范 |
|---|---|
| pointwise / PAIR_CCT / CCT-no-pair | 分别设置 `(α,λ)=(0,0)`、`(α,0)`、`(0,λ)`；后者仍构造同 pair 和历史。 |
| scalar history | 从 old 的 `mu_q` 与当前格平均 margin 构造已注册标量历史项；不能伪装成中心化 scalar（后者恒零）。 |
| current fit | 用当前 event 的 raw moments 解岭回归，再 detach slope；主要匹配控制仅在该格 `k_old>0` 时激活；单独命名，禁止写入原始历史分支。 |
| coefficient shuffle | 在每个 cell 内独立 permutation a；保持 a 的多重集、均值/RMS、current pair 与 group 权重；shuffle RNG 独立；重新测梯度剂量。 |
| current confidence | 从当前 `p.detach()` 构造 `p-p.mean()`；保留同 signed margin loss；主要匹配控制仅在该格 `k_old>0` 时激活。 |
| nonnegative weighting | `s=RMS(a)`；s=0时w=1，否则 `w=M*softmax(-gamma*a/(s+eps_w))`；weight整体detach、均值为1；每格目标为`mean(w*F.softplus(-margin))`再按有效格平均，整体为`L_base+alpha*weighted_pair`、lambda=0；不能给已经求mean的pair scalar乘w。gamma=0显式调用普通PAIR_CCT loss路径确保精确身份，记录有效权重支持。 |
| reverse direction | `-a`；在同 θ 同样本同 λ 的局部诊断中系数与梯度范数完全相同，长期各自轨迹的剂量单列。 |
| natural aggregation | 只替换辅助 group 权重；自然 BCE 保持原样；权重和有效集合按数学规范实现，并与其 PAIR 匹配控制配套。 |
| soft target | 用同 old `mu_p=mu_q+1,mu_psi,slope` 解码 `clip(mu_p+(psi-mu_psi)@slope,0,1)`；target detach；`BCEWithLogits(margin,target)`；没有旧历史时该项为零。 |
| historical replay | RAM 保存历史 event 的训练 row-ID pair；按同 β 的截断几何 event 权重选历史，再在 event 中均匀抽 pair；当前模型额外 forward 旧输入；只有 earlier event 可抽。 |
| score regularizer | `mean((margin-margin.mean())**2)/2`，系数 `eta_var`；保持正常autograd，主要匹配控制仅在该格 `k_old>0` 时激活；保留同 pair、batch、梯度剂量记录。 |

Replay 的 event buffer 默认完整保留已经历的有效 event 至本轨迹结束，保证指数权重精确；如工程容量只能使用有限池，必须把池容量、截断质量和 CCT 同年龄匹配方案注册为独立版本，不能静默把“完整历史”变成有限窗口。memory buffer 不参与主 CCT；主方法只保留四矩，不保存历史输入或预测。

四种历史粒度通过 `group_key(cell)` 配置为 global / domain / task / domain_task。共享组在同一个自然训练 step 合并其有效 cell event 后**最多写一次**，不能遍历 cell 顺序多写并导致同一步中的细胞相互泄漏；loss 仍按当前格中心化与规定权重聚合。组内 event 合并、time-matched clock 与容量/支持匹配使用 [02](02_CCT_MATHEMATICAL_SPECIFICATION.md)、[04](04_EXPERIMENT_MATRIX.md) 的相应 method ID；工程日志同时记录 local valid count、global step、组内有效格数和总 pair 数。改变历史粒度不改变 R、原输入 v 或当前配对身份。

### 7.1 原 A21 的精确复用

原 A21 通过 `history_config('A21',dataset,.05)` 得到 `dynamic=False,mode='collapsed',history_scope='S_dense'`，并使用 `make_history_optimizer`。`S_DENSE={shared_weight,shared_bias,skip_conn.*,star_mlp.*,expert.*}`，排除 Embedding；普通 Adam 处理其余参数。

共享部分保留当前实现：raw pair 梯度 r 对 `S_DENSE` 求取；当前混合梯度加 coupled WD 进入二阶矩 v；去除当前 α·w/q·r 后的自然梯度加 WD 进入 `.9` 一阶矩；单份辅助历史用 `.99` 衰减写入当前 `(w/q)r`，按 pair clock bias-correct 后加入更新分子。此历史先更新再参与当前 A21 步是旧算法事实。CCT 的 read-old/write-after 时序针对它自己的四矩，不能反向修改 A21 成为另一个算法。

### 7.2 C07：`A21_CCTPAIR_MATCH` 的精确适配

C07 是采样与目标适配版 A21。它保留 collapsed history operator 和 `S_DENSE`，将辅助监督输入改为本轮 PAIR_CCT 的同 batch、同六格、同M、同α目标；原 A21/legacy PAIR 另有槽位。它对匹配监督之上的历史载体差异提供比较。

不能伪造一个 `selected condition` 字段传给旧 `HistoryOptimizer`。旧24条件与本轮每步多格不是同一对象。新增 `CollapsedMatchedOptimizer.step(raw_pair_grad,has_pairs)` 或以显式新接口扩展抽出的 collapsed 核心；旧函数行为保持不变。

记 `L_0=L_base`，`L_P=mean_c mean_j softplus(-m_cj)`，对共享参数集合 S_DENSE 定义 `g0=∇L_0`、`r=∇L_P`。辅助权重记 α；没有 `w/q`。每个自然step先取当前混合数据梯度 `g=g0+αr`，全局pair时钟推进一次，再对每个共享参数按原 A21 执行：

```python
if has_pairs:
    pair_clock += 1                          # 全局一次；不得按cell或参数推进
for theta, g, r, state in shared_parameters_and_gradients:
    assert g is not None                     # 保留原A21对S_DENSE的可达性断言
    mixed = g + weight_decay*theta           # 当前pair也进入Adam二阶矩
    real = mixed - alpha*r if has_pairs else mixed
    if has_pairs:
        state.h.mul_(.99).add_(r, alpha=.01) # 当前pair先进入collapsed历史
    state.m.mul_(.9).add_(real, alpha=.1)     # 主一阶矩排除当前pair项
    state.v.mul_(.999).addcmul_(mixed, mixed, value=.001)
    state.step += 1                          # 参数自身Adam时钟
    numerator = state.m/(1-.9**state.step)
    if has_pairs:
        numerator.add_(state.h, alpha=alpha/(1-.99**pair_clock))
    theta.addcdiv_(numerator, sqrt(state.v/(1-.999**state.step))+1e-8, value=-lr)
```

这里 `h,m,v` 均与相应参数同shape、FP32；空历史从0初始化。β1=.9、β2=.999、辅助历史衰减固定.99是原 A21 身份，不与 CCT `beta_h` 的搜索绑定。无有效pair时，h及pair_clock不更新，按旧A21语义该步不加入历史分子；自然BCE仍更新m/v与参数。所有参数只更新一次：普通原生Adam仅拥有S_DENSE以外参数，正常使用完整 `L_base+αL_P` 梯度、原coupled WD；S_DENSE由上述核心拥有。EMA在两部分参数更新完成后统一更新。

若需来源格shadow，使用 `r=sum_c r_c` 的实际六格loss分量；shadow只观察，不驱动主更新。保存 matched loss定义、raw r hash、active cell set、alpha、历史scope、h/m/v/clock。验证两件事：新核心在人工单一legacy输入和ratio=1条件下逐tensor复现原collapsed公式；C07真实raw r等于独立PAIRCCT reference梯度。不得把C07标记成原历史A21的exact reuse。

CCT 主方法始终使用原生 Adam；上述优化器只属于已注册的 A21 比较臂。

## 8. RNG、状态恢复与可追溯性

### 8.1 随机流隔离

1. 原模型初始化使用原 `setup(seed)`，初始化完成后 copy EMA；R、pair、诊断代码不消费该全局 RNG。
2. loader 使用原 CPU Generator `seed+11000`，每 epoch `randperm`；不能因有效格少而重新采样自然 batch。
3. CCT pair 正/负、shuffle、replay、诊断 panel 分别 keyed；key 版本与字段顺序写入 manifest。相同角色的匹配 arm 不把 arm ID 编入 key。
4. Gaussian 使用既有 GA31-R3 独立 device Generator；保持字段顺序与噪声 shape；新诊断不得改变该 generator 的消耗。
5. 保存 Python、NumPy、Torch CPU、使用的全部 CUDA device RNG，以及有状态显式 Generator。keyed RNG 保存其完整 derivation 规范、基础 seed 和上下文计数；必要时保存正在进行的 event key。

### 8.2 完整逻辑 checkpoint

遵循 [start.md](../../start.md) 的模型/checkpoint 本地落盘限制：完整训练状态保存在现有RAM state store；磁盘保留代码、配置、指标、receipt、哈希和分析。具体沿用`THREE/ram_state.py`的**named `/dev/shm` SharedMemory packets + 原子metadata journal**，并增加CCT状态schema。其`_opened`使用`SharedMemory(...,track=False)`，`close()`只关闭handle而不unlink segment；`_publish`通过唯一名称、generation/attempt绑定、字节hash和解码后digest支持独立于writer进程寿命的恢复。正常writer退出不代表RAM状态丢失，结项无需保活guardian或detached AI。训练checkpoint是完整的可恢复逻辑对象，不因驻RAM而省略状态；不得重启已退休的autonomous driver。

每份 checkpoint 必须包括：

- online 全部参数、buffers、train/eval mode；EMA 全部参数、buffers、mode。
- Adam parameter groups、逐参数 step、exp_avg、exp_avg_sq、None-gradient 身份契约；A21 额外包含其历史、shadow、demand、clock。
- CCT 四 raw 矩、各组 valid_count、有效时间/支持诊断、beta_h、group_map、读写 schema version；不能只保存已解 slope。
- R 生成算法版本、projection seed/salt、K、schema/encoder/scaler hash、列偏移、projection identity hash。缓存可重建；重建前后 hash 一致。
- Python/NumPy/Torch CPU/CUDA RNG；loader RNG；当前 epoch 的 permutation 与下一 row cursor；global_step、epoch、batch、是否刚完成 history write。
- Online/EMA 各自 selected 模型、selected epoch、完整 Validation metrics、best score；必要的 E1/E5/E10/E20/E35/E50 诊断锚点按 runbook 保留。
- 完整 RunSpec、源码/配置/数据/参数组身份、RAM owner generation、attempt、已提交日志位置、实际/逻辑训练成本计数。
- 对照私有状态：replay event buffer 和 clocks、soft-target 读出、控制 RNG、预注册固定诊断面板及其 ID/hash。

默认提交边界为 epoch 完成且 Validation/selected 更新之后，与现有 journal 一致；安全停止时可在完整 step 边界追加同 schema 的 RAM checkpoint，记录 `resume_boundary='step'` 与 cursor。若只实现 epoch boundary，停止时回滚该 epoch 并重放，日志单列重算工作。不得从“Adam 已做、history 未写”的半步快照恢复。

现有`Journal.commit_epoch`及`_read_packet(kind='epoch')`要求完整epoch游标，不能直接冒用它们保存半轮。若实现可选step恢复，必须新增显式`commit_step`/`kind='step'`分支，验证permutation、cursor、successful global_step以及该步EMA/history均已完成，再发布同类原子packet；否则入口明确只支持epoch恢复，并在验收中按epoch重放验证。

恢复顺序：核对 owner、source/config/data/group/projection identity→构造同架构及 optimizer→deepcopy load model/optimizer/EMA/adapter→恢复 permutation/cursor/selection/log计数→最后恢复全部 RNG→读回 hash 验证→从下一未提交操作继续。`optimizer.load_state_dict` 前对 packet 深拷贝，避免复用 CPU step tensor 导致 checkpoint 被后续更新污染。

选点使用严格 `>`，不四舍五入比较，也不加容忍带；undefined六格Macro AUC是数据/评价技术错误，不可把缺格剔除后另取均值。运行中保留最近完整epoch事务及必要回退边界；成功结项复用`Journal.complete`的行为：先验证`online-selected`与`fixed_ema-selected` compact packets及预注册required模型，再删除epoch训练状态segments，保留选中compact packets、required模型和metadata。完整训练checkpoint用于恢复未完成轨迹；结项后的compact model用于已冻结权重的后续评估，两者schema明确区分。

下一次授权Test时，通过`read_model`/`_read_packet`实际打开named segment并核验size、payload SHA-256、packet digest、model hash和冻结identity，然后加载权重；不能仅查看receipt就声称模型仍可用。只有segment确实缺失或损坏、且没有可验证副本时，才按冻结身份恢复/重训并验收。主机重启或外部清理造成的segment消失在receipt标注实际原因，不归因于正常writer退出。清理只unlink本run journal明确拥有且已不再required的segment。`/dev/shm`保留packet、发布时新旧副本和序列化临时buffer都计入host RAM实测。

## 9. 参数分组与可观测更新

沿用 `HISTORY/b_virtual.py::registry` 的**互斥坐标**划分：

| 组 | 实际参数 |
|---|---|
| `EMBED` | 所有非 domain-indicator embedding table。 |
| `STAR_SKIP` | `shared_weight,shared_bias,skip_conn.*,star_mlp.*`。 |
| `EXPERT` | `expert.*` 共享专家，包括名字中出现 `domain_specific` 的内部 MLP 层。 |
| `D_d` | `slot_weight.d,slot_bias.d,domain_expert.d.*`，加 domain embedding 的第 d 行。 |
| `T_t` | `task_expert.t.*`。 |
| `DT_dt` | `gate.(t*3+d).*` 与 `tower.(t*3+d).*`。 |

domain embedding 参数名按 `embedding.embed_dict.{columns.index('domain_indicator')}.weight` 生成，shape `[3,16]`，逐行归 D，不能把整张表同时计入 shared EMBED。若诊断单列 gate/tower，拆成互斥 `GATE_dt` 和 `TOWER_dt` 后再聚合回 DT，避免双计数。gate 输入 detach 保留。

当前来源模型总参数数为 ML 773,470 / KR 1,614,254；共享 `EMBED+STAR_SKIP+EXPERT` 为 483,152 / 661,920。执行时用实际 manifest 验证；变化必须由结构或 schema 差异解释。

CCT 标准训练对所有可达参数回传，参数分组只用于诊断。由同 θ、同完整 Adam 状态构造 `ON` / `lambda_cct=0` 分支，给原生 `torch.optim.Adam.step()` 输入各自数据梯度，含原 WD、m/v/step/eps、None mask；比较真实参数增量。不能仅用 `−lr*g` 或 `g/sqrt(v)` 代替 Adam 更新。逐来源格移除一个 CCT gradient 只在诊断 clone 内执行；含非线性 Adam 时，各来源边际更新不必可加，需报告 closure residual。诊断输出频率、目标格 JVP/margin 变化及关联性能方式见 [06](06_MECHANISM_ANALYSIS.md)。

`gate(emb.detach())` 使训练autograd Jacobian与完整前向函数对embedding的数学导数不同。因此原图JVP命名为 `jvp_training_graph`；真实shadow参数更新后的forward差命名为 `actual_margin_change`，二者差值不能全部归于Taylor高阶余项。若计算前向有限差分，命名 `forward_directional_difference` 并分列；不恢复gate输入梯度、不替换CCT训练Jacobian。

### 9.1 已注册参数作用域臂 P01–P05

这些臂只限制 CCT 辅助梯度，BCE和普通PAIR完整保留。参数mask按上表实际坐标构造：P01=`EMBED+STAR_SKIP+EXPERT`，P02=`EMBED`，P03=`STAR_SKIP+EXPERT`（S_DENSE），P04=`D0+D1+D2`（含domain embedding各行），P05=`T0+T1+全部DT_dt`，包括两个`task_expert.t.*`及六格全部gate/tower。fixed1的`exp_t=bal_t=1`实际接入任务专家，不能省略task-only坐标。固定域任务专家可达范围以manifest为准，mask不是通过参数名字含`domain`来猜测。

执行顺序使用一次CCT VJP加一次base backward，之后仍为原生Adam：

```python
g_cct = (autograd.grad(L_cct, params, retain_graph=True, allow_unused=True)
         if lambda_cct != 0 and L_cct.requires_grad
         else [None] * len(params))          # 无有效pair也走base路径
(L_base + alpha*L_pair).backward()             # 本step唯一backward
with no_grad():
    for p,g,mask in zip(params,g_cct,coordinate_masks):
        if g is None or not mask.has_any_allowed_coordinate:
            continue                         # 保留base原有grad=None/零tensor身份
        addition = lambda_cct * mask.apply(g.detach())
        if p.grad is None:
            p.grad = addition.clone()
        else:
            p.grad.add_(addition)
adam.step()
update_ema(...)
history.write(pre_step_pending)
```

λ=0走base fast path，不执行额外VJP。所有保留/屏蔽的是数据CCT梯度；coupled WD、Adam历史状态和参数EMA仍按原优化器作用于其参数，不对它们做mask。验收all-mask输出与完整CCT在FP32容差内一致、zero-mask与PAIR_CCT状态完全相同、mask外当前CCT增量为零，以及domain embedding的行坐标没有错配。记录增加的VJP和内存成本。这些是作用域实验，不在原始完整CCT中默认启用。

## 10. 显存、时间与推理开销

主 CCT 不增加网络 forward 次数，也不保存旧样本；增加 pair gather、固定投影、矩统计与最多 6 次 K 维求解。每步主要增量复杂度为 `O(C*M*K²+C*K³+U*F*K)`，状态为 `O(C*K²)`；R 缓存另计。K64/M256、C6 时：

- 四 raw 矩共有 `6*(64²+2*64+1)=25,350` 个 FP64 数，202,800 bytes（约198 KiB），另有少量 int64 计数。
- ψ 全部保存时 `6*256*64*8=786,432` bytes（768 KiB）。
- 最多3072个独立端点的 `[U,64]` FP64 投影约1.5 MiB；顺序处理每格还可降低临时峰值。
- R 全量 `int8[D,K]` 缓存为 `D*K` bytes；本配置按需缓存并记录真实峰值，不能只报告四矩容量。
- 网络激活、Adam m/v、EMA、独立选点 RAM 模型通常仍是主要状态成本；诊断 clone 的峰值显存与常规训练分别报告。

上述是张量容量与计算阶数，不作为 GPU 时间预测。实际成本按同硬件、同 seed、同原 batch 和相同测量窗口进行成对测量：

1. 进程级 wall clock 覆盖训练、Validation、诊断、RAM copy/commit；分项归档，排除项明确。
2. CUDA events 测量正常 step；计时边界 synchronize；首步初始化/分配成本单列，稳定窗口至少包含一个完整 epoch 与尾批。
3. 记录 `max_memory_allocated`、`max_memory_reserved` 与 NVML 全进程 residency；训练峰值、observer/clone 峰值、CPU RSS/RAM state store 各自记录。
4. 记录 base forward rows、pair forward rows、extra view rows、backward 次数、诊断 VJP 次数、矩写入与 solver 次数、成功/失败求解、GPU-hours、optimizer updates/s。
5. 全训练时间按实际完成成本汇总；若复用历史轨迹，历史耗时与本次新增成本分别列出。
6. Replay/soft target 的实际额外 forward、buffer bytes 和历史读写成本单列，不用“同一 backward”推断等计算量。

选中 Online 或 EMA 部署时只需原 M3oE；CCT 的 R/历史矩只用于训练。推理测量使用相同 batch、device、精度与评估入口，验证选中模型 forward 路径与参数量一致，报告实测 latency/throughput。若选择 EMA 仅替换权重，不把训练期 shadow、投影或 replay 存储算作推理模型参数。

## 11. 日志与机器验收字段

运行产物放在 `artifacts/cct_20261130_v3/`，报告放在 `research_reports/cct_20261130_v3/`。每次逻辑运行保留：

| 文件 | 内容 |
|---|---|
| `MANIFEST.json` / `IDENTITY.json` | 源码、模型/data/encoder/scaler、超参数、所有 RNG/key 版本、projection、pair/view/selection 身份。 |
| `batches.jsonl` | epoch/step/row hash、base/pair/CCT loss、有效格、pair hash、支持与重复率、raw/weighted 辅助质量、有限数状态、cheap diagnostics。 |
| `history_events.jsonl` | 每格 old k→new k、read/write step、pre-model step、four-moment hash、solver/residual/jitter、有效支持与年龄。 |
| `mechanism.jsonl` / 小型 CSV | 按 [06](06_MECHANISM_ANALYSIS.md) 的 β/a/predictive skill/梯度/Adam/JVP指标；数组量化汇总与必要小矩阵，不落盘模型。 |
| `epoch_XX.json` | Online/EMA 六格及全部聚合、独立 best、LogLoss 同选点、耗时/显存、完整 RAM receipt。 |
| `SELECTED.csv`, `SIX_CELL.csv` | 每 method×dataset×seed×readout 的唯一选点、同轮 LL、身份链接；与 E10/E50 表分开。 |
| `RESOURCE.csv` | 常规训练、diagnostic、Validation、replay与推理真实成本。 |
| `CHECK_RESULTS.json` | 单元/等价/端到端验收逐项结果、最大误差、测试来源与环境。 |
| `REVIEW.md`, `RUN_RECEIPT.json` | 独立实现审查、阻断问题关闭、执行状态、完成数与 Test 访问计数。 |

`mean_a,rms_a,min/max_a,positive_fraction,aux_direction_reversal_fraction` 必须按格记录。`history_predictive_skill` 在 write 前 old history 预测当前批，与同 old 历史均值预测作配对评估；当前批参与拟合后的 in-sample R² 另名记录。损失与参数更新剂量同时保留，不用负 CCT loss 作为训练失败或性能成功判断。

## 12. 正确性测试与放行标准

只保留会改变公式、训练路径、数据/选点身份或最终结论的测试。测试结束后进入完整训练；不追加与当前结果无关的工程验证。

### 12.1 单元与数值测试

| 测试 | 输入与断言 | 失败影响 |
|---|---|---|
| 原 logits | tiny fixed1 + 真实 Train batch；`sigmoid(raw_logits)` 与原概率一致；参数梯度与原前向相合；hook 在异常后删除；每次仅一个 forward | margin/Jacobian 身份错误，阻断。 |
| 固定投影 | tiny vocab 构造显式 one-hot oracle，与 lookup 加法/差分比较；字段碰巧同ID不能共享列；OOV、dense、domain块零差 | 坐标机制错误，阻断。 |
| R 重建 | 同seed不同访问顺序/缓存驱逐/恢复产生相同符号；K32/64/128前缀符号一致；不同stream不改loader/model RNG | 随机性或坐标漂移，阻断。 |
| 配对 | toy不平衡标签；每格恰M、正负均同域同任务、允许重复，单正/单负有效，缺标签跳过；同key两臂pair hash一致 | 对照或统计支持错误，阻断。 |
| 配对均匀性 | 小toy池固定多个key抽样，按预定宽容差检查频率；独立enumeration核验期望pair loss；一次测试即可 | 仅用于抓索引/抽样偏差。 |
| 有效事件 EMA | 3个手工event，中间插入无效global step；四矩对归一化指数加权oracle，k只在有效时增；β=0和接近1 | 年龄/bias correction错误，阻断。 |
| 读旧写新 | 修改当前q不能改变当前旧slope；当前write只影响下一有效batch；snapshot与pre-step logits一致；EMA/Adam后重新forward值不能混入 | 因果时序错误，阻断。 |
| 中心化与梯度 | `sum(a)≈0`；M1、常量ψ时a=0；两pair不同Jacobian示例梯度非零；手工`sum(a*J)/M`对autograd | signed方向或detach错误，阻断。 |
| 符号/反转 | 对叶margin，`dLaux/dm=alpha*(p-1)+lambda*a`（含固定聚合因子）；正a CCT使gradient-descent margin减小；验证反转判据 | 算法符号错误，阻断。 |
| Cholesky | full-rank/rank-deficient/零协方差、ρ正；对 `torch.linalg.solve` oracle；有限值、残差、PSD与jitter记录 | 核心拟合错误，阻断。 |
| 域任务映射 | raw tower索引`t*3+d`与日志cell索引`2*d+t`明确转换；同任务/同域聚合与分组manifest覆盖所有坐标 | 对错任务/域训练，阻断。 |
| Gaussian | 同G0 key/noise/fields、自然总质量；clean pair路径hash保持；κ0基线路径恢复 | 组合交互混淆，阻断。 |

FP64 oracle 默认 `atol=1e-10,rtol=1e-8`；FP32 forward/gradient 默认 `atol=1e-6,rtol=1e-5`，实际 near-zero 项同时报告绝对误差。每项记录最大误差和参考尺度；因不合理相对误差在近零处失败时先修正测试量度，不能放宽到掩盖梯度符号或状态误差。

### 12.2 概率 / 配对导数等价性

独立维护 p-target 与 q-target 两套四矩，初始化、β、event pair、q=p−1、ρ完全相同。逐步检查：

- bias-correct 后 `mu_p-mu_q≈1`，`Cov(psi,p)≈Cov(psi,q)`；raw scalar EMA 之差应是 `1-beta_h^k`，不是恒1。
- slope、a、CCT loss、历史项梯度、完整混合梯度相同至指定精度。
- 从同模型/Adam/EMA/RNG 做32个相同有效/无效batch更新，比较每参数 Adam step/m/v、参数、EMA和Online/EMA预测；无NaN、没有不同的skip分支。
- 同数学因子也实现一个 canonical shared code path，保证正式主方法没有人为分叉；等价性测试不新增“概率版算法”性能 arm。

长程 FP32 非结合性可能放大独立实现的微小舍入差异；验收以32步同状态的数值界、首个偏离位置和规范 canonical 路径为依据。不能把几轮后 AUC 的微小差别宣传成两个等价算法的科学差异。

### 12.3 与强控制的一致性

1. `alpha_pair=lambda_cct=0` 对原 Clean，同种子小批与完整一个 Train epoch 的模型/Adam/EMA/loader状态比较；完全相同的代码路径要求 bitwise 一致。观测日志开关不改变轨迹。
2. `lambda_cct=0` 对独立 PAIR_CCT reference，保留同 pair α、聚合与logit图；一batch和32步检查参数/m/v/EMA。
3. Gaussian+CCT 的 α=λ=0 对 G0，比较噪声key/hash、全部forward次数、loss、梯度、Adam、EMA；不增加额外pair网络forward。
4. 原 A21 adapter 对已冻结 `history_config/make_history_optimizer/train_step`，验证legacy pair身份、S_DENSE清单、history/pair_clock与一批真实更新。C07 `A21_CCTPAIR_MATCH` 单独验收，不要求等于legacy。
5. scalar/current/shuffle/nonnegative/reverse/soft-target/replay 单批梯度直接对应数学式；shuffle不改变a多重集，reverse同状态梯度取负，soft-target不反向穿target，replay不抽当前event。

### 12.4 恢复与端到端测试

- 同seed短序列连续训练，与第5步完整RAM commit→退出writer进程→新进程按journal恢复→继续到第12步比较：model/Adam/EMA/四矩/k/RNG/pair hash/选择器/日志计数；同后端确定性设置应 bitwise 一致。默认将第5步设为toy完整epoch边界；若实现可选step checkpoint，再加半轮cursor恢复。另测无效cell时钟、结项后epoch packet已清而selected compact packet仍能由新进程读回。
- 两数据各执行一个完整 Train epoch+完整 Validation 的 correctness run，seed2022；验证实际shape、自然尾批、20/49步数、finite梯度、六格指标、checkpoint receipt、同批配对与历史序列。该 correctness run只作执行验收，不据其AUC做算法决策。
- 零机制开关的基线复现通过后，完整 CCT 非零 α/λ 至少有第二个有效event产生可检测a及真实参数增量；loss finite、history只更新Train；Evaluation重复运行不改变任何history/RNG。
- 对人工metrics序列测试Online与EMA不同best epoch、精确并列保留最早、LogLoss随AUC选点一并保存、missing cell报错；不会用E50覆盖selected。
- 在Test读取函数置spy/门禁，整个audit/check/train/validation均为零调用；最终Test入口只接受runbook授权与冻结receipt。

### 12.5 执行命令接口

Coder 完成以下 CLI，使 reviewer/runner 可直接执行；命令在下一执行阶段调用，不在本次设计交付运行训练：

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli audit --plan research_plans/26-11-30_v3 --output artifacts/cct_20261130_v3
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --unit-only
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --dataset movielens --seed 2022 --train-epochs 1 --validation-only
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --dataset kuairand --seed 2022 --train-epochs 1 --validation-only
```

全部外部命令仅使用`python -m experiments.cct_20261130_v3.cli`统一入口，子命令为`audit|check|roster|run|select-hparams|analyze|evaluate-test`；内部函数可拆分成模块，runbook不直接执行这些内部模块。`check --unit-only`内部调用pytest合成/单元组，不启动真实数据训练；完整epoch检查另带上表明确参数。`roster`产出冻结作业清单，`run`接收 [07](07_EXECUTION_RUNBOOK.md) 冻结的roster/job ID并连接既有RAM store，`select-hparams`只读Validation产物按 [05](05_HYPERPARAMETER_PROTOCOL.md) 的冻结规则选择；`analyze`只读数值产物。`evaluate-test`必须校验本轮Test授权、冻结配置与已选Online/EMA收据；缺少任一条件就不打开Test数据。资源调度遵循当前测量GPU显存与功耗均低于85%、host RAM低于90%的独立逐卡准入及既有OOM物理容量规则，不以预测峰值另加85%门槛，也不默默减小batch。

## 13. 代码交接验收

Coder 先提交实际文件/函数映射、实现与公式逐条对应表、语法与合成/单元测试结果、Train/Validation数据身份验收和未解决阻断项。Reviewer 独立检查原始算法的四矩/偏差修正、正负配对、signed符号、detach、read-old/pre-step snapshot/Adam/EMA/write顺序、强控制匹配及选点协议，给出明确PASS后，runner执行第一完整epoch检查、RAM恢复检查与实际资源测量，并回填运行收据。需要修改算法或训练路径时，修改交由coder，复审通过后runner继续；coder不先行训练。

阻断项修复后进入已规定的完整训练矩阵。纯代码风格或未启用模块问题记录即可，不扩成训练前置项目。原始 CCT 的完整性能训练按 [04](04_EXPERIMENT_MATRIX.md) 执行，数值正确性通过不等于性能门通过，前几个epoch的性能也不作为停止原始算法的理由。
