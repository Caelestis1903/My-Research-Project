# 独立实现复审报告

## 1. 裁定

**PASS**。审查对象为隔离工作树 HEAD `422565f1b`，批准的 DESIGN.md SHA-256 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6` 已重新核对。独立检查了补充实验目录实际实现、各 CODER 报告、首次 FAIL 报告、原模型及原训练和选择接口。首次审查的五项阻塞与第六项字段、覆盖问题均已修复。本次复审准许进入 RUN 阶段的全量清点和训练前认证，实际实验完成条件见第 5 节。

## 2. 设计要求逐项核验

| 设计要求 | 裁定及依据 |
|---|---|
| §3/§5 P/V/F、+50、重复直到最佳选点早于实际末轮 | 通过。`inventory.needs_extension` 只纳入 P 且 b=L=C，V 全审计，F 固定语义。13 正式、3 探索、8 域诊断（含1原曲线复用）按模型、数据集、seed、LR、角色和域身份逐键比对。selection.next_cap 与 dispatch.promote 对每次完整末轮峰值推进50，保持原初态复跑且无累计预算限制。 |
| §4/§7 B MPT-Rec、HiNet、原模型和梯度 | 通过。baseline_worker 的 cap 只控制外层循环，原 config 保留 max_epochs、原初始化和 route_seed、原 Adam、step、专用随机流及原 train_epoch/evaluate/Selection/decay_lr。MPT-Rec 原 GRL 分母仍为10×batch_size，原 train_epoch 记录首末 GRL，原 loss.backward 与原梯度反转路径均复用。训练路由覆盖全部自然标签并保留尾批。原 r.backend 设置实际 threads，关闭 cuBLAS/cuDNN TF32 与 cuDNN benchmark，环境包及 CUDA FP32 身份核验保留。 |
| §7 B SDSP | 通过。原 native.build_members、quota、prototype、train_epoch、after_validation 原顺序一致，scored_mask 在评价后保持到 tracker 保存后，下一轮才实施 pending_mask。RAM 保存原 state、优化器和 continuation 证据，评价恢复核验原 scoring mask、route order 和非持久 buffer。 |
| §7 B AREAD | 通过。setup_aread 用原 Train item/graph identity，native Dispatch、augmentation、native warmup、候选适应/评分、mask 更新及原 masked fit。另做实际 CPU 合成 wrapper 端到端检查，原 cap1、扩展 cap51，patience 于 E2 终止，覆盖 native warmup、初始 mask refresh、两 route 训练，原 prefix 逐字段及 state hash 相等，RAM payload 通过核验。数据事件在 installed(session) 进入之前写出，随后的原 native identity stage 与完整成本汇总保留。 |
| §7 B Train/Validation 数据身份 | 通过。data_adapter 原 fingerprint 与 feature/schema、raw SHA、row-id、标签、array hash 校验；FitPopulation 只读取 Train/Validation。Test 角色入口在独立授权和实际选点恢复处。逐域复用原只读 Population metadata 和 packed_domain 的 train/validation 路由限制。 |
| §5/§7 A 逐域规则 | 通过。DomainStop 初始 B=0、严格两任务均值、10轮 patience、patience 优先、cap 返回末轮；原 longer curve 充分覆盖时直接复用，原初态独立域重放核验 member、state、generator、optimizer 与每轮完整可用原前缀。b/H/r 与返回分支保留。 |
| §6/§7 A 历史来源身份和真实 L | 通过。EXP068 原已登记330个端点（110 selected、220 E10/E50），真实50轮来自原成本/配置或完整 DONE 与 epoch receipt，完整 Validation 曲线与原归档 CSV/JSON 对账。稀疏参照连接真实完成证据及 trajectory/config/source/data/readout/state，EXP080 检查原 result、COMPLETE_VERIFIED、owner generation 与逐轮 RAM 元数据。各组预期计数进入 certification。实际完整 roster 留在 RUN 全量核验。 |
| §6 R10/本轮独立读出 | 通过。原 epoch receipt、manifest、source、row order digest、独立 selector、所有 R10 MH 逐轮按 (Fast, Slow) 有序组合 hash 重算。R10 聚合表与原逐轮和选择 receipt 对账。VA-HAT 完成/待完成195×3 coverage 检查。 |
| §7.1 资源准入与主195隔离 | 通过。current_ok 逐卡当前显存、功耗 <85%，host RAM <90%，Capacity.fit 另查实测进程物理容量与 CUDA usable memory。pending allocation 保护和域模型未知驻留的实际测量保留。无固定 GPU worker 数或8GiB上限。代码使用主195完整结束及 release 后的互斥准入路径，属设计允许的运行时序。 |
| §7.2 独立 Test 与 RAM | 通过。选择完成、证据 hash、实际 RAM payload/readback、独立授权和主195释放全部通过后才进入评价。历史 exact state/data/config/source/epoch/mask 身份和同状态 alias 可复用。单端点 marker 移到准备、恢复、Test Packed 校验成功之后、实际原 evaluator 调用之前。pre-inference 失败保留 RAM 和故障凭证，可恢复。实际评分开始后的不确定故障进入独立裁定。 |
| §8–§9 表、统计及覆盖 | 通过。六格等权 Macro、样本数加权 Traffic、原 native Pooled、逐域/任务和 support/positive/negative 保留。五 seed 样本标准差，配对 t 区间 t=2.776445105197799、df=4，AUC/LL 胜负方向正确。旧／prefix／扩展后端点、完整正式 EXP088/EXP068 panel 和 registered pairs 保留；合法编号故障凭证与成功结果按精确 roster 关联。 |
| §10 轻量检查、角色和最终科学 gate | 通过。独立运行四组轻量检查全部通过；全量 inventory、实际 CUDA 及 Test 授权/评价由 RUN 验收。 |

## 3. 首次审查问题复核

| 编号及原严重度 | 复审证据 | 状态 |
|---|---|---|
| 1 CRITICAL — EXP068 Gaussian | inventory.historical_curve_key 明确规范 Gaussian/fixed_ema → GAUSSIAN_A1/fixed_ema，源曲线与原已登记端点逐行认证。另独立抽取 ML2026、KR2026 各11个真实读出及对应33个端点，两组无错误。 | 已修复 |
| 2 MAJOR — 稀疏参照真实 L 与复用身份 | authenticate_exp080、sparse_ref、historical_exp068 连接完成证据与 trajectory identity。R7 实际 ML2026 M3OE_FIXED1_ADAPTED 稀疏 selected/E10/E50 与已认证唯一轨迹固定端点匹配。KR2026 A00、A_HISTORY、AUTOIFS、A22 样例均通过。R5/R9 各抽一原完整曲线与其聚合曲线比对通过。 | 已修复 |
| 3 MAJOR — R10 MH 组合 | verify_components 取同轮 Fast/Slow 按原固定顺序重算，并检查单状态角色；错误组合合成检查通过。另抽取 KR2026 实际1条轨迹50轮5读出，含 MH，完整验证通过。本轮一个冻结完成凭证3读出检查通过。 | 已修复 |
| 4 MAJOR — Test marker 时序 | baseline_worker.evaluate_test 中 callback 紧邻原 r.evaluate，准备、原状态恢复与 Test Packed 校验在前。check_ops 的 mock pre-inference 失败断言 marker 缺失/RAM 保留/评分0调用，恢复后恰一次评分并禁止重复。 | 已修复 |
| 5 MAJOR — 合法恢复后 Test 表 | build_tables.test_result_files 认证精确正式 endpoint 文件名、对应 freeze/session 的编号失败及最终 disposition，未决 post-claim 拒绝。check_tables 的编号 pre-inference 故障恢复、已发布后故障、无完整结果和未决 marker 检查通过。 | 已修复 |
| 6 MINOR — 审计角色和支持字段 | 固定 reference 优先于 R9 screen，R9 140新读出+6参照 gate；S5 support/positive 与源指标认证；原 legacy HyperGate/AutoIFS 的嵌套 cells 展开。两个模型分别以实际 Validation schema 试算，六格 AUC/LL/count/positive/negative 齐全。 | 已修复 |

本次复审未确认新的阻塞缺陷。审查过程曾根据单独强制安装 AREAD 数据 hook 的合成调用判断 total_seconds 字段错误，经核对实际 with context 边界，该调用在实际 wrapper 路径中未发生。随后以真实 wrapper 的完整合成 native lifecycle 验证成功，撤销该项判断。

## 4. 验证记录与修改

指定独立 Conda 环境，补充 examples 工作目录，禁用 bytecode，线程环境按交接要求。独立运行：

- check_inventory.py — 7/7 PASS。
- check_models.py — PASS。16个 canonical 归档身份、合成数据角色守卫、prefix、CPU 模型 state round trip。
- python -B -m experiments.va_hat_epoch_20261221.check_ops — PASS。+50、逐卡准入及物理 fit、pipe typed RAM、receipt/prefix、one-shot。
- check_tables.py — PASS。标量、配对、五 seed roster、重复 cap、合成授权和故障恢复。
- 其他独立只读 schema 抽查见第3节。以真实 EXP088 MPT-Rec ML2022、SDSP KR2022、AREAD KR2026 的 inventory job 元数据调用原 archive，三者 Validation event prefix hash 完全一致。
- AREAD 独立原生合成端到端检查使用实际 b.run wrapper，模拟归档、微型 Train/Validation、CPU backend、身份 projection 及固定 Validation score。真实 native 训练子函数、候选 mask 搜索、原 tracker、完整事件写出、前缀及 RAM state 校验均执行。合成 donor support 校准独立于正式数据；无真实训练或 Test。

本次仅写入本审查报告，未调整补充实验源代码。

## 5. 剩余运行验收

RUN 首先全量核对所有原 Validation 与训练 metadata、正式覆盖和准确24个触发键，完整 current 195 完成后认证 final inventory。通过实际 Train/Validation 数据身份、真实 GPU backend 和源 closure 检验后，按独立 P roster 执行。实际 CUDA prefix、RNG、route、SDSP mask、AREAD Train item projection 及原始比较的覆盖度仍需由 runner 记录，发生真实差异时按设计提交独立裁定。逐域首轮驻留测量应覆盖 Train 与 Validation 两阶段，原 score_domain 在开始评价时重置 allocator peak，runner 使用全进程 NVML 样本及原几何核实物理 fit；保留独立真实容量检查。

完成以所有合资格轨迹最佳点早于实际末轮、原未触发五 seed 端点连接、全部表及正式对照覆盖为准。补充 Test 须待主195完整 release、补充 roster 全冻结、真实 selected RAM readback 与独立 one-shot claim 后进行。实际评价次数、历史精确复用与 Validation-only 的 Test 访问0次均属于 RUN 最终验收。复审期间没有发起全量 inventory、正式训练或打开真实 Test 数组，没有获取旧 Test 评分或生成模型 checkpoint。

**RUN 准入裁定为 PASS。** 原195继续由当前正式监督者管理，补充任务采用代码现有完整 release 后准入方式。
