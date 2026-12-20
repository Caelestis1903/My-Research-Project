# EXP094 epoch extension 实现审查报告

## 1. 裁定

**FAIL — 返回 CODER 修复，随后独立复审。**

审查对象为 W/experiments/va_hat_epoch_20261221 的实际代码、四份 CODER 报告及批准的 DESIGN.md。设计 SHA-256 核对为 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`。本次审查通过源码、原训练及 Validation 元数据的局部 schema 核对、合成 CPU 检查完成。EXP068 Gaussian 曲线键存在确定的实际 schema 不匹配，稀疏参照终止证据和 Test 技术恢复还有需要修正的实现问题。

设计范围冻结为 P、V 全审计。预期 roster 为13条正式 EXP088、3条探索 EXP088、8条逐域诊断（7条实际复跑及1条原长曲线复用）。本次实施审查先于 runner 全量盘点，实际 roster 和完整性由修复复审通过后的 runner CPU inventory 认证。

## 2. 逐项核对

| DESIGN | 核对结果 | 实现依据 |
|---|---|---|
| §3、§5、§10 P/V/F 与范围 | 部分通过 | inventory.py:84–85、118–136、872–905 将原四轮和本轮归 V，F 保留固定端点，P 按 b=L=C 触发。R9 的部分历史参照 role 与稀疏终止证明待修。|
| §5 严格选点与预算循环 | 通过 | baseline_worker.py:410–454 采用原 Selection，仅外层 range 使用 cap。selection.py:123–130 与 dispatch.py:476–492 支持 +50 重复至 b<L，无 revision cap。 |
| §6 原轮次完整性 | 部分通过 | inventory.py:533–748 对原轮次全曲线、实际 _SUCCESS/validation_frozen、epoch SHA、完整 E1–E50 及每读出选点作核对。本轮195×3、R10 35×5 的目标明确。稀疏历史及 R10 组合状态认证需完善，R10 汇总曲线与原逐 epoch 证据还应逐键对账。|
| §6 EXP088/091/092/093 | 静态通过，实际盘点待执行 | EXP088 canonical publication、fit/selection/source/backend、两 LR、选点及完整曲线；EXP091/092 candidate pool 及 EXP093 同步和逐域组有独立 reader 和所需完成数。EXP088 封存旧 backend variant 单列。 |
| §6 EXP068、EXP080、直接参照与旧 SOTA | 需修复 | Gaussian 曲线 alias 使完整原曲线无法连接。稀疏 S5 参照依赖 E50 行及原 arm 字符串 fallback。真正源轨迹、选择和完成证据的连接需要落实。 |
| §4、§7 B 训练数学与梯度 | 通过 | 原 MPT-Rec 的 GRL 公式使用 config.max_epochs=10，外 cap 保持独立；原 build_members 逐 route seed、shuffle generator、原 batch/尾批、自然标签覆盖、原 train_epoch/optimizer/decay_lr 保留。原模型 loss.backward/optimizer.step 核仍被调用。 |
| §7 B SDSP | 通过 | 原 NativeMember、train_epoch、after_validation 被复用，先全 route train，再 score，再更新 continuation 后快照。评分 mask 来自选中 epoch，snapshot 和恢复均校验评分 mask。 |
| §7 B AREAD | 通过 | 保持原 Train item projection、Dispatch/installed hook、native train_epoch、warmup/候选/增强/适应/mask 刷新；主状态哈希包含 committed mask，load_state_dict 原后置 hook 恢复 dispatch。 |
| §7 B 数据身份与隔离 | 静态及合成检查通过 | data_adapter.py:28–92 原 raw SHA、完整 identity/features、Train/Val 顺序 row ids 和 X/Y 指纹校验；训练仅 mmap 六个 Train/Val 数组。逐域原 Population constructor 使用元数据，packed_domain 只取 Train/Validation。原 Test 标量的使用集中在冻结后评价及汇总入口。 |
| §5 逐域 b/H/r 与前缀 | 静态通过，实际前缀待核验 | domain_worker.py:8–47 保留严格 domain 两任务 AUC、patience=10、patience 分支先于 cap。118–145 保留原 50-cap 触发及完整原长曲线复用，149–220 从原初态独立 replay 并核对原 prefix。若发生真实前缀差异，停止并交独立 review 查证可归因性；§5 要求完整原前缀核验。|
| §7 C 选点/重放/RAM | 静态及合成检查通过 | 保存完整事件、prefix 及 state hash，baseline 前缀差异有独立 reviewer receipt 绑定才可继续；未达终止条件进入下一个 cap。匿名 pipe 的 typed CPU payload 在 deposit/readback、freeze/authorize 与实际 evaluator 恢复处核验。 |
| §7.1 资源及主195保护 | 静态通过，实际驻留待核验 | dispatch.py:69–72、233–244 按每张卡当前显存和功耗85%、host RAM90%、实测物理容量独立准入。无固定 worker 数、预计功率加入85%或8GiB cap。主195完整评测与 RAM 释放后通过相同 runs flock 独占；这是设计允许的启动方式。实际 domain S 几何在首个合格任务测量。 |
| §7.2 独立 Test 授权/历史复用/一次评价 | 正常成功路径通过，技术恢复待修 | 独立 freeze、RAM readback、独立 claim、原主195 release 校验、原70正式 scalar 认证；按 state+epoch+source+population+config/scoring mask 做历史复用及 alias。Test 数组入口受本版 claim 约束。单端点 claim 的时机和失败文件汇总需要修正。|
| §8–§9 表与统计 | 核心公式通过，覆盖待修 | build_tables.py 使用六格等权 Macro、实际样本数加权 Traffic、原 native Pooled，严格五 seed、样本 SD 和 2.776445105197799×SD/√5 双侧 t 区间。AUC 正向胜、LL 负向胜。保留历史／新 prefix／新终点及域 b/H/r。旧 SOTA 的 nested cells、S5 支持数和技术恢复后的 Test 表需补全。|

## 3. 问题与最小修复

### CRITICAL 1 — EXP068 Gaussian 曲线无法认证

`inventory.py:816,829,853–859` 使用原 arm 字符串索引曲线。局部 schema 核对证实实际归档 VALIDATION_CURVES.csv.zst 的 Gaussian 行键为 arm=`Gaussian`、estimator 空、model_kind=`fixed_ema`；ENDPOINTS.csv 的注册 selected 键使用 arm=`GAUSSIAN_A1`、estimator=`fixed_ema`。前者进入 curves 字典的 Gaussian 键，后者查询 GAUSSIAN_A1 键会取得空列表，consecutive(curve,50) 报错。最终 manifest 无法通过认证，正式110个固定 EXP068 参照的比较 panel 也无法齐全。

修复时按原源结果/证据身份认证并规范化这一明确的历史 arm alias，然后核对原完整曲线、实际 L 与选点。加入 Gaussian 真实 schema 结构的轻量合成检查。

### MAJOR 2 — 稀疏参照的真实末轮与复用身份认证不足

`inventory.py:627–662` 通过 S5 或 A_HISTORY 的 E50 endpoint 行确定 last=50，并可退回 overnight_AB ENDPOINTS 的 E50 行。最后只检查 E50 epoch=50 和 selected 的 epoch/model_hash。缺少同轨迹真实完成 receipt、配置/数据/源/trajectory identity 和所引用末轮证据间的连接。设计 §5 明确要求 sparse endpoint 的 L 来源于真实终止依据。

一个局部真实身份检查表明 S5 A00 ML seed2022 fixed_ema 与 EXP068 A0 对应 reference 的 trajectory_id 一致，验证了该 alias 的合理性。实现仍需逐 key 认证。已登记的 five-seed completion reference 可按其 key/model_kind 与 overnight_AB trajectory_id/estimator 连接，结合合法原完整曲线和训练完成证据。EXP080 A21/A22 应核对其历史原始完成证据。实际存在精确共享源时共用唯一键和角色 alias。原完整曲线来源也需将聚合行与实际 pinned source CSV 对账，避免仅凭选点一致认证整段曲线。

### MAJOR 3 — R10 MH-logit 组合身份认证缺失

`inventory.py:695–708` 核对 selected_model_hash 与同读出的 epoch hash 后原样复制 component_hashes、component_roles。原 `experiments/m3oe_havat_hpo_test_r10_20261216/selection.py:16,35–36,62–71` 明确使用 ordered (Fast, Slow) 的同 epoch state hashes，组合 hash 为 digest(list(components))。当前盘点无法发现两状态角色错序、取自不同 epoch 或组合记录与 component_hashes 不一致的情况。

在每个 R10 MH selected epoch 从该 epoch Fast、Slow 曲线取得两个哈希，按原规定顺序核对 components、roles 及组合 hash；单状态读出亦核对单 component。保留原本独立选点，无需训练 V。

### MAJOR 4 — 单端点评价 claim 早于实际评分前认证

`test_evaluation.py:250–257` 在调用 evaluate_test 前写入不可重复 endpoint claim。后者在 `baseline_worker.py:619–632` 还需完成归档/后端/feature/数组身份校验、FitPopulation、重新建模、restore 和 state hash 核验，之后633行才调用原 evaluator。当前若其中任一准备步骤发生可恢复技术失败，已存在永久 claim，下一次 `test_evaluation.py:248–249` 阻断评分，即便实际推理次数为0。需保留真实一次性评价语义，使可明确证实的 pre-inference 故障仍能恢复。

将独立端点 claim 放在准备和恢复验证完成后、实际原 evaluator 调用前；已开始的评分保留 one-shot marker，不自动二次推理。实际评分期间或评分后异常继续保留现场交独立裁定。全局 freeze/claim 和实际读回门继续有效。

### MAJOR 5 — 合法恢复后 Test 表仍因历史失败文件被拒绝

`test_evaluation.py:275–279` 写入 `<key>.failure_1.json` 等编号失败凭证。随后若在尚未实际 claim/inference 的准备阶段成功恢复，合法70个 endpoint result 可完整生成。 `build_tables.py:593–595` 的 glob 排除条件仅识别 `.failure.json` 结尾，会把编号失败凭证算成正式 Test result 键，最终表失败。应按精确正式结果文件名核验 roster，保留编号故障凭证并核对其最终 disposition；失败或未决 endpoint 不能被冒充完整成功结果。

### MINOR 6 — 原审计 role 与支持字段保存不完整

`inventory.py:589` 将 R9 的完整冻结参照统一标成 screen。应根据冻结参照／本轮实际筛查角色记录，R9 新配置单 seed 为 screen。 `inventory.py:762–768` S5 直接参照只投影两项 cell 指标，原表具 support/positive。 `inventory.py:771–796` legacy-SOTA selected_validation 具嵌套 cells，`build_tables.py:69–74` 最终只保留平面指标，导致可取得的旧每格及支持字段丢失。按原协议投影已存在标量，并保留原协议语义。最终 inventory 需要直接认证各组预期键、R9 新配置与历史参照数量、正式 EXP068 110端点及 R10/本轮完整 epochs/readouts，确保覆盖报告可独立追溯。

## 4. 验证记录

在设计指定独立 Conda 环境下，从补充 examples 目录执行项目 Python，禁用 bytecode 写入。实际结果如下。

- check_inventory.py — 5 项全部通过，包括严格并列、loss tie tolerance、稀疏判定合成例、域分支、冻结事件流边界。
- check_models.py — 16 个 canonical archive metadata identity 及微型合成数据角色守卫、前缀比对、MPT/HiNet/SDSP/AREAD CPU 机制与 RAM state round trip 通过。
- `python -B -m experiments.va_hat_epoch_20261221.check_ops` — +50 重复、GPU 独立准入和物理 fit、typed RAM pipe、receipt/prefix、one-shot gate 通过。该检查为 package-relative imports，使用模块调用。
- check_tables.py — 标量归一化、配对统计、五 seed roster、重试路径及合成授权门通过。

额外局部 schema 核验包括实际 EXP068 曲线 arm/estimator 与归档完成字段、S5 一条 A00→A0 轨迹身份、R10 与本轮一次完成凭证结构、EXP091/092/093 冻结 candidate/source 结构、原资源观测字段。上述已确认的 Gaussian 真实 schema 及故障恢复缺口未被现有合成测试覆盖。审查员仅写入本报告，代码修复由后续新 CODER 完成。

## 5. 剩余实际运行检查

修复并独立复审通过后，当前会话 runner 执行 full CPU inventory 与实际 source closure/数据认证，确认完整覆盖及精确八域映射。实际 CUDA 重放的全精度 prefix、selected state/Mask、RNG、AREAD Train projection、域 S 真实 full-process residency 及每卡可用容量须由 runner 记录。原 GPU OOM 已发生过，物理 fit 继续使用实测全进程显存、分配 overhead 和真实 usable memory。逐域训练 peak 观测应覆盖 Train 与 Validation 两阶段，原 score_domain 进入评价时会 reset allocator peak。首次训练完整 epoch 的实际 telemetry 据此认证测量覆盖。

如果实际域 prefix 发生差异，必须先独立定位数据、配置、RNG、source/backend 或数值原因，再根据 §5 的完整前缀要求形成科学裁定。若普通 baseline 出现已证实 CUDA 数值非确定性，现有 baseline prefix disposition 机制可绑定完整差异与真实新的选点状态。真正的 Test 开放仍依赖主195完整 release、全部补充选点冻结、实际 CPU RAM readback 和独立 one-shot claim。

## 6. RUN 准入

当前实现 **不具备 RUN 准入资格**。先修复上述阻塞并独立复审；全量 inventory、GPU 训练、Test 推理和科学结果分析留在批准后的相应阶段。
