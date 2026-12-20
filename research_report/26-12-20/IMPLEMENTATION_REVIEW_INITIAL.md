# VA-HAT 第一阶段实现独立审查（初审）

2026-12-20，审查工作区 `/home_new/xzf/va_hat_20261220`。依据 DESIGN.md、g_start.md 和三份 CODER 报告，逐项检查实际 Python 源码及 R5、7R、R10 的原生实现接口。审查时本轮源映射 digest 为 `b81a0beae9ebb1f8709a4094f24512146939aa1211f49a566ac1fe9eb81c9834`。

## 1. 结论

**FAIL（阻塞项待修复）**。训练算法、对照臂、原生 R10 重放数值检查、选点及配对统计实现通过。全局冻结前需要核实诊断和剂量完整性、Teacher warmup 与 A8 共享状态。现有最终汇总器在 Test 后才执行其中部分核验。由于 Test 为唯一一次读取，须完成预冻结验收后才启动正式实验。

## 2. 按规范核验

| 规范 | 核验结果与实际代码证据 |
|---|---|
| §3、§5 固定协议与矩阵 | 通过。`provenance.roster/config` 注册 KR_R5 85、ML_A00 85、ML_7R 25 条，合计 195 个唯一键。各配置含 2022–2026 五 seed；默认/单轴搜索半径与权重、50 epochs、batch、尾批、原 Adam、Fast/Teacher rho 与设计一致。逐配置 JSON 往返一致。 |
| 数据和初始化/顺序锁 | 通过。`provenance.load_inputs` 调用 R7 显式白名单 mmap Train/Validation；数据 manifests、15 个历史 Validation 选点和三协议 15 个初始化/750 次 epoch 顺序锁实际检查通过。历史依赖及本轮源码身份可追溯。ML_A00 原无 Dropout，KR 和 ML_7R 使用小批量模型；R10 构建器检查参数数与保护片段。 |
| §4 A0–A8 | 通过。`models.loss_terms/probe_direction` 实施真实标签 BCE、A1 私有高斯单位方向、A2/A3 local（p）、A4 Teacher 在 Student 相同 embedding 上的 clean/probe、A5/A6/A8 HA（q）、A7 共享 Jacobian 的 `(p-q)/(2B)` VJP。A2/A6 最终监督 p，其余增强臂 q，A0 省略一致性。两任务均值 BCE 与联合方向一致。 |
| 梯度、保护片段、EMA 与 RNG | 通过。probe base 与保护片段 detach，delta 可微，autograd.grad 仅取 delta 梯度。Teacher 冻结，最终 adv 在仍有梯度的 Student embedding 上加入 detach 方向，domain/ML dense age 保持逐位相同。KR 与 ML 各自继承原私有 stream 和扰动 Dropout 隔离；A8 的 Teacher/Fast 为单一 Shadow 对象，每 step 只更新一次。固定半径规则保留 mean-gradient clamp。 |
| A5 原核、warmup 与实际训练入口 | 单步数值通过。`worker.training_epoch` 对 KR E1–3 调用原 R5 probability-BCE clean epoch，E1/E3 WD 实际运行 parity 检查已接入；其后使用 R5 路由 logit 核。ML 全程 R7 routed logit 核，A5/A6/A8 调用原 incumbent probe。梯度、loss、Online/Fast/Teacher、optimizer、RNG 的 15/15 小样本原生一步比对通过。完整 50 轮历史重放 parity 为后续运行验收项。 |
| §6 方向诊断与训练剂量 | 诊断公式与日志生成通过。SHA256 三域 panel、固定私有 generator、每任务与 joint VJP、共同非零支持等半径重归一化、KL/BCE、cos/norm 分布和 undefined 计数齐全。诊断 on/off 同状态后续真训练一步 15/15 精确一致。训练 dose 覆盖全部 batch 和三域，零范数/clamp/半径分布有独立字段。冻结前的完整性验证见阻塞项 M1。 |
| §7 评价、统计与输出 | 通过。`models.evaluate` 复用 R10 完整自然 Validation 双标签指标，独立三读出。`BestStates.update` 严格大于替换且保存同 epoch 指标。`build_tables` 中配对 seed 差、样本 SD、t CI、LL 负向 wins、三 profile 完整 2×2、HPO 的五 seed AUC/LL/设定序并列规则均正确。指标和 count 字段集合与历史核完全一致。原始长表、阶段表、计算开销和大文件无损分片具备源码链接/hash。 |
| §8 RAM、source、调度 | 通过。匿名 FIFO 传输有元数据/FP32 tensor 数量界限、完整消息检查、state digest 和选点身份验证；冻结前全 roster 实际读回并重新计算 strict-max。两个 GPU 独立判断当前显存/功耗 <85% 与 host RAM <90%，已启动进程分配/驻留可见后复采样。无 8 GiB 限额、固定 worker 数或预测功耗限制。实际 OOM 后加入 CUDA usable 容量及测量进程驻留物理约束，同配置重排。事件日志记录配置、GPU、采样、驻留与 RAM。 |
| §8 一次性 Test | 主授权链正确，预冻结验收存在 M1/M2 缺口。`dispatch.main` 依次完成 195 条轨迹、freeze、authorize、独占全局 claim、历史 scalar join、每数据集一次 cache claim、每端点一次 claim。`test_evaluation` 认证原始 cache 路径/SHA、训练预处理与完整 split fingerprints，A5 完全同状态重放才复用 R10，A8 同 epoch/hash 读取 Fast 结果，不额外推理。结果 schema 和最终表读取字段相容。 |

## 3. 问题及必要修复

**MAJOR（M1，阻塞）：诊断及实际剂量覆盖须在全局冻结前验收。** `selection.py:173–188` 检查 50 轮 hash、行数、评估字段和训练步数，但检查诊断仅限四个数组均非空。缺失一个方向、域任务格、剂量口径或不一致的 panel 时，仍可进入一次性 Test。`build_tables.py:544–555` 已实现完整剂量 bins/行数以及 `validate_diagnostics` 网格/支持检查，但 `dispatch.py:510–525` 会先冻结并打开 Test。冻结时应复用这些校验，在全 roster 范围共享 dataset panel identity，验证每个 BASE 的 50 轮诊断与全部 active epoch 的 dose 覆盖、所有六格指标及明确的零值/undefined 计数。采用现有检查函数即可，训练机制保持原设计。

**MAJOR（M2，阻塞）：warmup Teacher 与 A8 共享身份验收不完整。** `selection.py:255–265` 仅验证 Online/Fast 的 E1–3 同 seed 状态/指标。按设计 §3，A8 之外的 Teacher 同样应一致；A8 每轮 Teacher=Fast，且两个读出独立最早峰选点必须一致。现有 `build_tables.py:539–540` 在最终统计时才验证逐 epoch alias，`test_evaluation.evaluate_dataset` 在端点 claim 后才检查选中 alias。应在 `verify_clean_warmup` 对独立 Teacher 做同 profile/seed/epoch 比对，并将 A8 每轮共享状态/指标及选点身份检查移到 freeze 前。这样发现控制变量偏差时可在 Test 前重跑受影响轨迹。

**MINOR（m1）：记录字段的最终审计。** `availability.json` 的 `test_cache_claims` 当前在 final 模式固定为 2；实际 cache receipt 已逐数据集验证，建议最终统计同时校验独占 cache claim 文件及 `TEST_COMPLETION.json` 的实际计数。成功路径的推理逻辑已经从 585 个 endpoint receipts 逐项计算，不影响训练参数和指标。

## 4. 本次独立检查

在设计指定的 examples 目录及独立 Conda 环境复跑下列三个检查（均 exit 0），对实际实现及历史原核逐项交叉检查。

- `check_algorithm --device cuda:0`：15/15 初始化与完整 row-order hash 匹配、原生 A5 一步一致、diagnostic on/off 一步一致、九臂 warmup 一步一致、Teacher 冻结及 A8 单次更新。两个任务梯度求和与 HA=local+history 的误差满足设计阈值；实际 40,960×96 代表性张量检查得到零方向 1 行、clamp 2 行、最大相对半径 1.0000001192092896。
- `check_tables`：合成诊断面板、同图分解、等半径、缺格拒绝、独立选点最早并列、五 seed 统计、HPO 排名、2×2、完整字段与 CSV 序列化通过。
- `check_ops`：CPU 匿名 RAM 管道、state hash、截断/篡改拒绝、当前独立资源阈值、OOM 后物理容量、合成 195 键全局冻结、stop/未冻结/缺失 RAM/伪造授权/重复 claim 拒绝及 mock cache 一次性读取通过。

运行环境实测 Python 3.13.5、PyTorch 2.9.0+cu126、CUDA 12.6、cuDNN 91002、driver 570.144，锁文件 SHA256 `5ca1c78d5a1f58636eb3a23b51fd2dbd550c9b2619b9fd918882d622070ebb13`。检查范围为合成输入及认证 Train/Validation，未读取 Test 数据或历史 Test 数值表。审查前检查 stop controls 无标记。

## 5. 修复与剩余风险

本次审查未修改任何实现源码。M1、M2 已向 orchestrator 提交修复要求，修复后需独立复核新版源码与预冻结负例检查。运行中的 15 条 A5 完整历史 replay、195 条完整训练及实际显存/功耗采样仍须按设计确认。A5 若发生非逐位差异，须查明原因并经独立审查 disposition；不得依据指标相近复用历史 Test。Test cache 编码与 585 条 logical 读出的真实 receipt 仅在全局冻结及独占 claim 后产生；完全匹配时应有 45 历史复用、10 A8 alias、530 实际新单模型推理。

## 6. 是否可以开始正式运行

当前未通过独立实现审查。M1/M2 修复并复核通过后，按当前会话前台 runner 执行完整注册矩阵，保持原生 batch size、实时资源条件及一次性 Test 门。
