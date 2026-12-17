# MMoE、PLE、STAR 与 MultiFS 共用设计规格

当前交付范围为设计、代码实现和独立审查。收到用户批准后才进入 RUN，读取真实数据、启动 CUDA 训练、搜索或评价。当前阶段的执行性检查限于小型 CPU 张量和模拟门控。

## 1. 研究问题

在 EXP088 的人口、特征和评价协议下，MMoE-MTL、PLE-MTL、STAR、MultiFS–DeepFM 各自达到怎样的六格与宏性能？哪些论文中的相对排序能在同协议五种子下复现，哪些差异随域、任务、训练预算或本地适配而变化？

## 2. 假设

- M3oE 表 2 的 MMoE-MTL 高于 PLE-MTL 的整体 AUC 顺序，在两个数据集各自的 Test Macro AUC 上仍成立。STAR 与两种 MTL 的排序按数据集检验，LogLoss 单独判断。
- 按架构保留原机制与足够预算后，各基线有机会达到现有同协议参照。评估相对 EXP068 的 MovieLens M3oE、KuaiRand HyperGate，以及 EXP088 兼容端点的配对差值。保留所有负向和相反方向。MultiFS 的场景筛选假设及诊断见子设计。[M3oE 表 2](https://arxiv.org/pdf/2404.18465v3) · [EXP068](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP068.md) · [EXP088](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP088.md)

## 3. 改变的变量

| 模型 | 路由 | 每数据集候选 | 变化项 |
| --- | --- | ---: | --- |
| MMoE | `mtl`，每域一个独立双任务成员 | 4 | `lr` × `num_experts` |
| PLE | `mtl`，每域一个独立双任务成员 | 4 | `lr` × `experts_per_group` |
| STAR | `mdr`，每任务一个独立三域成员 | 2 | `lr` |
| MultiFS–DeepFM | `mdr`，每任务一个独立三域成员 | 3 | `lr`、`search_epochs`，其中一组延长搜索 |

每候选以 `2022 2023 2024 2025 2026` 全部训练，计划 130 条候选 seed 轨迹。每模型与数据集选一个五种子组，最终共 40 个 Test 端点。胜者直接使用搜索中保留的选点。具体架构、配置与公式见 [MTL](MTL_DESIGN.md)、[STAR](STAR_DESIGN.md) 和 [MultiFS](MULTIFS_DESIGN.md) 子设计。

## 4. 固定的变量

沿用 EXP068／EXP088 的 `FULLTRAIN_NATURAL80_10_10` 和 `AUC_SELECTED_V1`，使用原行序 80/10/10、自然人口、原始行键、Train 拟合的词表和 MovieLens 年龄缩放、OOV=0、原 `FeatureSchema`。输入域为 `0,1,2`。保留每个尾批。各模型训练目标依子设计，正式状态使用原生在线模型，不加入 EMA、HA-VAT、增强或分域重采样。

| 数据集 | d0 / d1 / d2 | t0 / t1 | Train / Validation / Test | 各域 Train 行数 |
| --- | --- | --- | --- | --- |
| MovieLens-1M | 年龄 `{1,18}` / `{25}` / `{35,45,50,56}` | `rating>3` / `rating>4` | 800167 / 100021 / 100021 | 155949 / 318599 / 325619 |
| KuaiRand-Pure | `tab=0` / `tab=1` / `tab=4` | `is_click` / `long_view` | 2006132 / 250767 / 250767 | 172782 / 1743898 / 89452 |

## 5. 训练、选点与预算

一个前台受监督的 CUDA FP32 进程处理一个模型和一个数据集。候选按配置顺序、候选内按 seed 顺序执行。每个 route 的 seed 为 `seed + 100_000 * route_id`，按 d0/d1/d2 或 t0/t1 编号，独立构建参数、Adam 和持久 CPU 排列生成器，初始化并隔离 Python、NumPy、PyTorch CPU/CUDA 随机流。训练每轮无放回打乱，STAR 按子设计逐域切批后打乱批顺序。MultiFS 每个阶段逐轮重新排列。MTL 每行提供两个标签，MDR 全部成员合计每行也提供两个标签。每轮顺序完成所有成员训练，再用该轮成员状态联合评价。

读出按原行位置与任务列回填 `[N,2]`，每个位置恰好写入一次。评价用 `eval/no_grad` 与一次 FP32 sigmoid，调用 `exp068.metrics` 得到六格 AUC、LogLoss 和支持量。两项 Macro 均为六格等权平均，选点 AUC 用 `math.fsum(aucs)/6`。任何格缺定义或结果非有限时，停止该组。MultiFS Search Validation 逐轮记为诊断。正式选点仅看 hard ticket 后从 1 编号的 final 轮次。

对候选 $c$ 和 seed $s$，选 $e^*_{c,s}=\min\arg\max_e A_{c,s,e}^{\mathrm{val}}$。候选得分是五个选中 AUC 的 `math.fsum(scores)/5`，完全并列取较早候选。两层比较用未舍入浮点值与严格 `>`。LogLoss 取同一轮的结果。

通常训练最多 50 个正式轮次。至少完成 20 轮，连续 10 个正式轮次未严格刷新峰值时早停。若严格最高点恰在第 50 轮，沿用当前参数、优化器、随机流和选点累积再训练，仍可按相同 patience 停止，上限为第 75 轮。记录每条轨迹的末轮、峰值轮、峰末差、停止原因及是否延长。任一候选有至少两个 seed 的选点恰在第 75 轮，则记录该候选和五条曲线，封存该组 Test，交由 Validation-only 预算复核。该条件在所有候选完成后检查，无自动重放或新增候选。

## 6. 文件与复用

- 共用 coder 负责本目录 `runner.py`、`examples/train.py`、`tests/test_runner.py`。直接复用 EXP088 的 `Population`、`Packed`、`Batch`、`write_json` 和 `Member`、`route_keys`、`batches`、`evaluate`、`Clock`、`backend`。由新 runner 实现候选循环、STAR 训练批、MultiFS 阶段、预算与整组 Test 门。复用 `exp068.cpu_copy/state_digest/rng_state/restore_rng`。历史文件保持只读。EXP088 的 2022 单种子 LR 晋升及逐 seed Test 入口属于历史协议。[数据接口](../published_models_20261215/data.py) · [评价接口](../published_models_20261215/runner.py) · [冻结协议](../mdmt_history_information_20261103/protocol.py)
- 模型 coder 各自负责 `{MMoE,PLE,STAR,MultiFS}/{__init__.py,model.py,config.json}` 及模型小张量测试。各包 `__init__.py` 导出 `ROUTING`、`build_model`。STAR 另导出 `iter_train_positions`。每个 config 使用 `{"base": {...}, "candidates": [...]}`。模型 coder 填好 `base` 中的模型键、`batch_size`、`adam_betas`、`adam_eps`、`adam_weight_decay` 以及共用 `max_epochs=50,min_epochs=20,patience=10`，再按子设计填有序候选。共用 runner 一次加载显式 config，逐个浅合并 base 与候选，检查候选数、覆盖键、正值及共用预算。`lr` 可由候选提供。模型若导出 `CONFIG`，以同目录 JSON 为唯一默认源。

## 7. 实现合同

- `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)` 返回成员模块。`feature_specs` 为现有 schema 字典。MTL 形状为 `(1,2)`，MDR 为 `(3,1)`。`config` 另含 `seed,route_id,route_seed,dataset`。`train_data` 为该成员受限的 CPU Train `Batch`。四个构造器均按 schema 初始化，不能读取数据路径或其它分割。`forward(batch)` 产出 `[B,T]` logits 或含 `logits` 的字典，评价支持 `batch.y=None`。默认用平均 `BCEWithLogits`。模型可实现 `training_loss(batch, output, *, epoch, batch_index)` 返回标量或含 `loss` 的标量字典。轮次从 1、批次号从 0 开始。Adam 常数 LR，按配置用耦合 weight decay。
- STAR 的 `iter_train_positions(domain_ids,batch_size,generator)` 只用于 Train，返回相对于整个 Train 的一维 CPU LongTensor 批位置。Batch 根据对应任务切列。Validation/Test 沿用 EXP088 顺序混域分批。
- MultiFS 成员按 `make_optimizer(*,stage,lr)` 建立 `search` optimizer。每轮开始调用 `begin_search_epoch(epoch)`。该轮更新完成后调用 `search_diagnostics()`，返回 `{"temperature": float, "threshold": float}`。记录 Search Validation 以及 `training_loss` 的 `loss,domain_bce,shared_bce,sparse_penalty,overlap_penalty`，后两项为已加权贡献，final 可省略。末轮完整训练后调用 `finish_search()` 执行硬化与回绕，接收仅含标量的审计数据，然后调用 `make_optimizer(stage="final",lr=...)` 新建 optimizer。首轮 final 的每个常规 Train 批次调用 `final_batch_coverage(batch)`，返回键为 `masked_fields` 和 `total_fields` 的字典。每个值为同设备的 `int64[3]` 张量，按 d0/d1/d2 排列。分母是样本×字段位置数，分子是实际域硬掩码为零的位置数，包含用于定位掩码的 OOV 和连续零值字段。trainer 在设备上累计后仅落盘计数。hard ticket、PN 统计及其余读出缓冲一并保存于模型 `state_dict`。
- 每次严格刷新时，用 `cpu_copy` 保存同一轮所有成员的完整模型 `state_dict`。活跃轨迹持有训练所需 optimizer/RNG，已完成轨迹只留推理状态。CPU RAM 最多保留当前候选五 seed 的选点及目前胜者五 seed 的选点。比较完释放劣势组。磁盘只保留标量、摘要、源与身份收据。Test 可从同配置重建成员并严格加载 RAM 状态，逐 seed 评分。加载后验证各成员 digest。
- `Population.fit_arrays()` 向训练流程提供 Train/Validation。EXP088 全表预处理可生成隔离的 Test 缓存并计算指纹。实际 Test 数组由唯一端点分支在授权收据后打开，模型与 fit 只接收训练或验证的数据对象。全部候选和五种子完成后，冻结候选顺序及得分、胜者配置、成员与数据身份、五个 seed 对应的选点/Validation、成员状态摘要和预算判定。仅在预算门通过且指定 `--authorize-test` 时启用端点分支，重新校验冻结文件、源码、配置、人口、五种子以及 RAM 状态摘要，写唯一整组 Test 授权凭证，绑定五个 seed 和 Test 行指纹。每个 seed 从同一次 Test 推理获得 AUC 与 LogLoss。缺旗标时写 Validation-only 记录并释放状态。预算触发或校验失败时 Test 保持封存。保留失败和已授权记录，授权后的读出异常交由监督者核对已有端点。

从 `examples/` 启动，使用仓库指定隔离环境，数据、配置、输出与缓存为绝对路径。KuaiRand 使用 `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`。以下为待用户批准的运行示例。仅当批准范围包含正式 Test 时使用 `--authorize-test`。

```bash
conda run --no-capture-output -n phase0-3-env python train.py \
  --model MMoE --dataset movielens --data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --config "$(realpath ../MMoE/config.json)" --seeds 2022 2023 2024 2025 2026 \
  --device cuda:0 --threads 1 --output "$PWD/output" \
  --cache-dir "/tmp/published_models_20261217-${UID}/cache" --authorize-test
```

输出位于 `--output/<model>/<dataset>/`，每组使用新目录。正式 CLI 验证固定 seeds 与可用 CUDA，禁用 AMP 和 TF32。RUN 前核对 NVIDIA 与 PyTorch/CUDA。监督者分别核对每张卡当前显存及功耗低于各自上限的 85%、主机 RAM 低于 90%。本会话同卡当前训练进程显存合计低于 8 GB 才准入额外进程，启动分配后重测。发生 OOM 保留记录和原 batch，按实际容量安排后续执行。正式入口在当前会话内受监督运行。

## 8. 必要比较

正式训练矩阵为 §3 完整模型候选。原机制与易混淆实现用子设计的小型张量对照核验。批准执行后的分析按相同 seed 和协议与 EXP068、EXP088 配对。用论文同名模型的逐格 AUC 与总体 AUC/LogLoss 衡量公开差距。

| M3oE 表 2 | MovieLens AUC / LogLoss | KuaiRand AUC / LogLoss |
| --- | --- | --- |
| MMoE-MTL | .7590 / .5127 | .6505 / .4407 |
| PLE-MTL | .7518 / .5649 | .6274 / .5405 |
| STAR | .7608 / .5111 | .6472 / .4468 |

M3oE 表 1 的全人口域行数为 MovieLens `210747/395556/393906`、KuaiRand `178087/2236414/93165`，与 EXP088 相同。官方 MovieLens 脚本先编码类别与拟合年龄缩放再做 80/10/10，单域设置还在过滤后划分。其 trainer 的逐格读出与另外返回的 `total_auc/total_logloss` 有各自聚合口径。本地采用 EXP088 先划分、Train 上拟合和六格 Macro。MultiFS 的论文参照来自作者单任务数据集，具体数值与读出见子设计。[M3oE v3](https://arxiv.org/pdf/2404.18465v3) · [M3oE 官方代码 `1b30217`](https://github.com/Applied-Machine-Learning-Lab/M3oE/tree/1b30217477836cac8f9bb68329a91e1c805aa4f5) · [MultiFS](MULTIFS_DESIGN.md#8-必要比较与公开参考)

## 9. 日志

- 写 `SOURCE.json`、`POPULATION.json`、`events.jsonl`、`CONFIGURATION_FROZEN.json`。门控成功后写 `TEST_AUTHORIZED.json`、五个 `seed_<seed>.json` 端点及 `TEST_SUMMARY.json` 的整组均值和样本 SD。源码收据包含实际执行源码及配置、依赖的 EXP088 接口和 EXP068 冻结协议/度量的仓库路径与 SHA-256、运行仓库版本及子设计中的上游来源。人口收据沿用 `Population.identity` 的原始文件、分割数组/行键、词表和缩放指纹。记录 argv、环境版本、硬件与 dtype。
- 每候选、seed、阶段与成员记录有效配置、几何结构和参数量、route seed、每轮目标分项、样本/标签/更新步、每轮六格 AUC/LogLoss、支持与正负例、宏值、选点与预算。按模型记录 PN 域批次/尾批与 MultiFS 搜索及掩码审计。分开记录预处理、搜索、正式训练、Validation 和 Test 成本、CUDA 时间、显存与 RAM 峰值，并保留落选候选的成本。
- Test 按种子保存同一冻结端点的六格 AUC/LogLoss、支持/基率和 Macro，按指标算五 seed 平均与分母为 $n-1$ 的样本 SD。后续报告用兼容参照的逐 seed 差、胜平负与描述性区间，核对域规模、基线表现、难度、基率、模型与阶段，按 **STRONG / MEDIUM / WEAK** 标证据。正式分析和上下文更新依赖批准后的端点。

## 10. 独立审查验收

- 对照四个模型的三个子设计和源码差异，检查参数注册、梯度、路由隔离、STAR PN 与 MultiFS 硬掩码/空状态 final Adam。CPU 小张量验证原行顺序回填、每标签一次、自然尾批、一次 sigmoid 和状态恢复后一致的 logits。
- 用模拟轨迹覆盖早停、候选与轮次严格并列、非首 seed 改变候选排序、E50 连续续训、两个 seed 选 E75 封存以及 MultiFS search 高分无法入选。验证 RAM 深拷贝和可完整恢复的同轮状态。
- 用伪 Population/Test 计数验证缺授权 flags、预算未过或冻结数据/配置/源码/权重不一致时，Test 数组访问次数为 0。有效冻结完成后只读取一次 Test 分割，恰好生成五个同状态双指标端点。检查 CLI 与源码没有实际数据读取或训练的导入副作用，以及没有权重写入路径。本阶段只运行小型 CPU/模拟单测，Review 通过并取得批准才启动真实执行。

## 11. 可证伪条件

在每个数据集独立计算 `MMoE − PLE` 的五种子 Test Macro AUC 配对差值。均差为正且至少四个种子差值为正，支持论文方向。均差非正且至少四个种子差值非正，反驳该数据集的方向复现。种子方向分裂或数据集结论不同时，记录配对均差、区间与六格差值。相对主参照的稳定负差反对达到参照的假设。主张实质 AUC 优势须同时满足配对宏均差至少 `+0.003` 和六格均差各不低于 `−0.001`，独立报告 LogLoss。持续预算边界触发使预算充分性待复核。可疑差距排查实现、梯度、路由、预处理、训练预算与评价。记录已证实的根因或未解差距。论文数值用于解释，以冻结协议和实现正确性验收代码。
