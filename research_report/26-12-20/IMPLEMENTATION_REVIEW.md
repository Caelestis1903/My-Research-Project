# VA-HAT 第一阶段实现独立复核

2026-12-20。审查对象为工作区 `/home_new/xzf/va_hat_20261220`，源码提交 `be620d5e4cce44b70f76bf818a1904be35653baa`。依据 DESIGN.md §1–10、g_start.md、四份 CODER 报告及 IMPLEMENTATION_REVIEW_INITIAL.md，核对实际实现、历史原生接口和修复差异。115 项实际源码认证后的 source-map digest 为 `4afa699302aacd241ee134ecffbfca64cbb6783515822692b2cc42114e025c0f`。

## 1. Verdict

**PASS。可以启动本会话前台监督 RUN。** 初审的两个 MAJOR 阻塞项 M1、M2 及 MINOR 项 m1 均已修复。复核确认训练算法、诊断公式、原始协议、实验矩阵以及一次冻结后 Test 的授权顺序符合 DESIGN。当前无未修复的阻塞问题。

## 2. 按规范逐项核验

| 规范 | 结果 | 代码及验证依据 |
|---|---|---|
| §3、§5 注册矩阵与固定数据 | PASS | provenance.roster/config 注册 195 个唯一键，KR_R5/ML_A00/ML_7R 分别为 85/85/25；每个配置恰含五 seed。模型、参数数量、Adam、Dropout、半径、权重、50 epoch、短尾及更新预算符合设计。R7 实际数据入口逐项检查 pinned manifest、Train/Validation x/y/row_ids、read-only mmap、数据行数、positives 和 fingerprint。15 种 profile/seed 初始化与 750 个 epoch 顺序锁全部复现。 |
| §4 方向及数学实现 | PASS | models.loss_terms/probe_direction 对应九臂。A0 真实标签监督，A1 随机方向与 q，A2 local 与 p，A3 local 与 q，A4 教师同 Student embedding 的 clean/probe 与教师自身 embedding 的 q，A5 HA 与 q，A6 HA 与 p，A7 以 (p−q)/(2B) 做 logit VJP 与 q，A8 HA 与共享 Fast 的 q。BCE mean 对应两个任务和 B 行。A3/A6/A7 的计算方向及监督目标逐项符合设计。 |
| §3、§4 历史原生训练核 | PASS | KR E1–3 进入 R5 train_clean_fixed1，E4 以后使用 R5 routed logits；WD E1/E3 的实际历史 parity 接入 worker。ML 继承 R10 builder、R7 routed logits 及原生 vat_direction，A00 无额外 Dropout。A5 KR 探测的随机流、detach、梯度归一化、扰动运算顺序与 R5 原核一致。15/15 原生单步 loss、Online/Fast/Teacher、Adam、ambient RNG 逐位一致。 |
| §4 梯度、掩码、EMA 与 RNG | PASS | 原 z_sup 和 adv 保持 Student embedding 的训练梯度，probe 仅微分 delta，target、方向、尺度 detach；domain 与 ML dense age 的保护片段逐位不受扰动，保留原生 gate detach。Teacher 冻结，optimizer.step 后更新历史 Shadow，A8 共用同一个 Shadow 且更新一次。原生 1e-8 norm clamp 保留，真实 A00 张量形状的零/小梯度剂量检查通过。九臂 ambient RNG、Teacher 梯度和 mode 检查均通过。 |
| §6 诊断 | PASS | 同一 Student probe graph 上计算 local、history、HA 及 per-task VJP；两任务之和与 joint、HA 分解满足设计容差。私有 diagnostic seed、确定性 row-id panel、各方向共同非零支持、等半径核及 undefined 统计符合设计。15/15 同状态诊断 on/off 后实际单步 loss、模型、EMA、optimizer、RNG 完全一致。新增冻结前网格与 panel 认证详见 M1。 |
| §7 选点、配对、统计、表 | PASS | selection.BestStates 严格大于更新，保留 earliest tie 和同轮指标；三读出独立。build_tables 的五 seed LL 负方向 wins、paired sample SD/t CI、2×2 主效应/交互项、原始阶段/域/任务表与 BASE/EPS_UP/LAM_UP HPO 并列规则一致。raw table 保留 epoch 路径与 hash，gzip/分片及 undefined 处理经实际统计入口检查通过。 |
| §8 全局冻结与 RAM | PASS | selection.freeze 对完整 195 键再调用 verify_trajectory，重算 50 epoch 的每读出最早峰、完整顺序和冻结 receipt，验证 RAM state SHA 与全部身份、历史 replay disposition。匿名管道限长、FP32 tensor 数量界限、截断/篡改拒绝、状态读回完整性均有检查；独占冻结包含 585 选点、HPO ranking/winners、源/数据/设计/运行时/授权身份。 |
| §8 实时资源与调度 | PASS | dispatch.current_ok 使用各 GPU 当下显存和功耗均 <85%、主机 RAM <90%。choose 逐张卡独立判断，每次 startup/readiness 后重新采样。8 GiB 会话 cap 在本轮按 DESIGN §8 取消。源代码无固定 worker cap 或追加预测功耗限制；实际 OOM 后 Capacity.fit 增加 CUDA usable capacity 和全进程驻留测量，仍保留当前 85%/90% 谓词。相同配置重排并记录实际采样、安全释放和失败。 |
| §8 一次性 Test | PASS | dispatch 顺序为全注册 Validation、freeze、authorize、独占全局 claim、历史 scalar join、每数据集一次 cache claim、每端点独占 claim。test_evaluation 在 claim 后才导入 Test 编码器，认证原始路径/SHA、原始 split、train-only preprocessing、全部数据身份；精确 A5 才允许复用旧冻结 Test，A8 Fast/Teacher alias 共享一次推理。最终 build_tables 校验实际 claim 数与 endpoint receipt。未冻结、stop、RAM 缺失、伪造授权、重复 claim 的 mock 负例通过。 |

## 3. 初审问题及修复复核

- **MAJOR M1（已关闭）**。selection.py:152–216 中 verify_trajectory 在轨迹验收和全局冻结两处执行共同的 validate_metrics、validate_dose、validate_diagnostics。build_tables.py:260–369 核验完整四组剂量、原生 bins、训练行数、域合计、梯度零数/clamp 数及 A1 undefined 字段，诊断四个数组按完整三域双任务/五方向/两尺度网格验证，每个 metric 的有效、undefined、zero 样本计数并校验分解和共同支持。验证 dataset panel 来自认证 Validation 输入，freeze（selection.py:283）共享 panel registry，跨两 ML profile、全部 seed/臂/epoch 固定同一面板。probe_key 与 seed/epoch 对齐。原生 dose 和诊断 worker 字段与新增验收函数实际相容。
- **MAJOR M2（已关闭）**。selection.py:269–280 在全局冻结前对同 profile/seed/epoch 的 E1–3 Online、Fast 及独立 Teacher 完整记录和 hash 比较。A8 Teacher 由同一 Fast 提供，verify_trajectory 逐 epoch 要求两者 metrics/hash 完全相同，独立选点重建后还核对 epoch/model/component hash 和 metrics，同时保留各自 readout role。A8 与独立 Teacher 的对照身份符合设计。
- **MINOR m1（已关闭）**。build_tables.py:441–461 对实际两个 cache marker 的文件集合、session、freeze hash、dataset 和状态逐一核验；将 TEST_COMPLETION.json 的 logical/new inference/new claim/historical reuse/alias/failed 计数与认证 endpoint rows 对齐，确认 remaining_states 为空。最终 availability 从实际已验 cache marker 数计算，Validation-only 为零。

本次检查 `git diff e6a1483e2..be620d5e4 -- experiments/va_hat_20261220`，代码变更范围为 selection.py、build_tables.py 及对应的两个检查模块。训练、诊断、调度及 Test 推理的算法源文件保持原初审版本。没有新的研究变量或实验配置进入注册矩阵。复核未发现 CRITICAL、MAJOR 或 MINOR 新问题。

## 4. 独立运行检查与证据

在批准的独立 Conda 克隆环境、对应 examples 目录和规定 PYTHONPATH 下执行：

- `check_algorithm --device cuda:0`（exit 0）：15/15 初始化、完整 epoch order、原生 A5 单步、九臂 warmup、diagnostic on/off 单步、梯度分解及 mask/RNG/EMA 检查全部通过。CUDA 真实 A00 形状剂量检查通过。
- `check_ops`（exit 0）：真实匿名 RAM 管道、strict tie、当前 GPU admission、OOM 后物理 fit、全 roster mock freeze、授权负例与 mock cache 独占访问通过。新增轨迹负例排除诊断缺方向、缺指标、错误 undefined count、dose bins 合计错误、六格 count 错误、A8 epoch/metric/hash 错误、跨轨迹 panel 差异及独立 Teacher warmup 差异。
- `check_tables`（exit 0）：合成诊断几何、等半径、五种子配对统计、HPO 及真实 Validation-only 汇总入口通过。mock Test completion 的错误计数、错误 claim identity 与缺失 marker 均被拒绝。
- 额外最小实际接口检查（exit 0）：用真实 pinned Validation panel、各 profile 的实际初始化固定模型执行 diagnostics.measure，再交给新 validate_diagnostics；三 profile 全部通过。采用 Train 中每域四条现有记录计算 A1/A2/A5/A8 的实际 loss_terms，使用 worker.DoseAccumulator.records 生成原生 dose 并交给 validate_dose，三个 profile 的全部检查通过。KR panel SHA 为 `86ab8527686327f11de55f921b6a2762d77cde28abf1064c3675f1968129f337`；两 ML profile 共用 `a1b71e5b40b37b8295de00b312f2ff3fc8dfc29052b2d6d5060905f9d51c0db2`。
- `provenance.verify_sources()` 实际验证 115 项源码身份，digest 为本报告所列值。stop marker 检查通过。

以上仅执行设计规定的数值及合成接口检查、认证 Train/Validation 输入检查。真实 Test 读取次数为零，正式训练尚未开始。

## 5. 修复、剩余验收及风险

本次独立复核未修改源代码。M1/M2/m1 修复已纳入所验收的源码提交并通过检查。

完整 50 epoch 的 15 条 A5 历史轨迹精确重放是 RUN 阶段验收项。若 selected epoch/hash/全部 Validation 指标或 kernel 存在差异，按 DESIGN 查明原因并重放，或依硬件/运行库差异的独立审查 disposition 注册为本轮新轨迹；历史 Test 复用要求逐端点精确身份。实际训练吞吐、资源峰值、CUDA OOM 及主机 RAM 压力由前台监督 runner 记录并处理，按 deadline 和 stop 控制完成当前原子操作。

最终须以 195 条完整轨迹、9750 epoch、29250 Validation readout rows、585 selected 及 585 个逻辑 Test readout 的真实完整收据验收。若 15 条历史重放精确，预期 45 历史复用、10 A8 alias、530 实际新单模型推理。实际次数由最终认证的 claims 与 receipts 确定。所有模型状态由当前监督进程 RAM 托管，模型权重落盘数为零。

## 6. RUN 准入决定

**PASS，允许 supervised RUN。** 正式运行按 DESIGN §8 和 §10 验收。全注册 roster 完整、全轨迹及选点认证、RAM readback 与独占授权确认之后，才满足本轮一次性 Test release 条件。
