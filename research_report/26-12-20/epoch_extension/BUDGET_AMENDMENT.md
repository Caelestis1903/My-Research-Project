# DESIGN SPECIFICATION 补充｜EXP094 P 范围 epoch 翻倍延长

2026-12-21 07:14:12 UTC 用户修订训练预算。本文补充原 DESIGN.md（SHA-256 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`）§5、§7–11 的延长规则和执行条件。07:04:02 UTC 确认的 P 范围及各独立选点、07:05:34 UTC 确认的每卡本会话 10 GiB 显存上限一并纳入。此前已派发的 attempt、证据及23个合资格内点选择保留原身份。当前唯一未决项为 ML MPT-Rec 探索候选 seed2022、LR=0.0001、attempt_8、cap=410。

## 1. 研究问题与假设

沿用原 H1（预算是否截断 Validation 峰值）与 H2（补全预算是否改变既有五种子比较）。新增停止条件限制探索成本；在410末轮仍为最佳时，以820预算验证最佳点是否进入曲线内部。该候选属单种子 Validation-only 探索，原正式 LR、HPO 及比较身份继续固定。

## 2. 变量与算法

唯一科学干预变量为可触发的下一轮 loop cap。记完整曲线实际末轮为 `L`，最早严格最佳原 readout 选点为 `b`，当前 cap 为 `C`。逐轮使用原始未舍入指标、严格改善、patience/min_epochs、原生训练、RNG、数据、优化器及调度。MPT-Rec 的 GRL 分母及原 config.max_epochs 恒为10；本次 LR、seed、batch、环境依原配置。

| 完成证据 | 后续决策 |
| --- | --- |
| `1 ≤ b < L ≤ C` | 接受内点，结束延长（含正常 patience）。 |
| `b = L = C ≤ 500` | 原初态重放，下一 cap 为 `2C`。 |
| `b = L = C > 500` | 接受为预算政策终点，记录 `residual_boundary=true`，结束延长。 |
| 缺轮、失败或无效 `b = L < C` | 技术处置；重试保持同 cap，不触发新预算。 |

翻倍依据已验证的当前 cap。300→600、410→820、500→1000；当大于500的完整末轮仍为最佳即终止。410已按旧规则启动，按原 cap 完成。若410是内点，恢复原 supervisor 完成原有流程，新增实现和训练为0。若410为边界且通过 prefix 验证，唯一新增科学 attempt 是820；460属于被取代的旧规则意图。820若以边界结束，保留真实选点、末轮及预算截断标识，正常完成本探索候选的 Validation 交付。

## 3. 实现范围与条件分支

原模块 `experiments/va_hat_epoch_20261221/`、原配置、manifest、审核与全部历史 attempt 原样保存。仅在410确认为完整边界时，依 DESIGN → IMPLEMENT → REVIEW → RUN 建立 `W/experiments/va_hat_epoch_double_20261221/` 的独立版本，使用克隆环境 `/home_new/xzf/envs/va_hat_epoch_double_20261221/phase0-3-env/bin/python -B`（核验原包快照、后端及数据身份）。W 为 `/home_new/xzf/va_hat_20261220`，ER 为 `W/research_report/26-12-20/epoch_extension`。原实现依赖如下。

- `dispatch.py` 的 `promote`、`recover_previous` 和 `validation_phase`；`selection.py` 的 `next_cap`、`verify_attempt`；`baseline_worker.py` 的 `run` cap 检查；`build_tables.py` 的 `load_attempts` 均固化旧 +50 或同余规则。新版本集中以经审核的过渡规则辨别历史合法 cap、同 cap 恢复和唯一授权的410→820。验证820须绑定真实410完成 receipt、独立 prefix 处置、用户修订时间及本设计哈希；任意调用者提供的 cap 无独立授权效力。
- 复用原 `certify_inventory`、Train/Validation adapter、源模型及原训练、`verify_payload`、prefix 处置、域判定、指标与 Test evaluator。新版本对820的训练仅将旧 `run` 入口的 cap 合法性校验替换为上述授权检查；其余训练体逐行比对。原 cap 的恢复调用原 canonical worker。禁止以改动原代码、原 config 或原 cap 同余条件的全局放宽实现分支。
- 选点 verifier、冻结与 Test authorization 使用同一政策函数和真实历史链，识别 `interior`、`budget_exhausted_boundary`，在表中保留状态与实际 `b,L,C`。原 `frozen_selection`、`authorize`、`build_tables.load_attempts/verify_freeze` 的内点检查应用该一致决策。保留各项身份、完整曲线、patience、读回、独占 claim 与完成校验；新政策只放行上述唯一合法残余边界。

## 4. RAM 保护与隔离恢复

现有 supervisor session `787f1f1b7635423097cca4b85af04cfa` 已暂时 SIGSTOP，13个正式 selected payload（约369 MB）仍驻留 CPU RAM。现有 worker 继续执行410。原 `dispatch` 的正式接口只支持同 cap retry、prefix review、freeze/Test 技术重试，RAM 管道只接收新 worker deposit，主流程持有 ER/runs 和原主研究 runs 双锁；当前没有可用的 live 策略变更或 selected RAM 导出接口。

1. 先在现有 runner 监督下等待410真实完成，并以原 screen verifier 核对完整 receipt、events、prefix、严格选点及退出状态。若内点且 prefix 处置完成，检查 stop/gate 后恢复原进程。后续继续原已授权的冻结流程。若边界，将410证据及 23 个既有接受端点哈希锁定。
2. 边界分支由独立 coder 实现、独立 reviewer 审核；启动新 runner 当前会话内的 Validation-only 恢复阶段，原 supervisor 保持暂停。在隔离恢复目录 `ER/budget_recovery/` 使用独占 staging lock、原主研究 release receipt 的只读核验以及经审核、锁定的输入清单。此阶段的全部输出限于隔离恢复目录、无 freeze/Test claim 路径及 Test 数据访问接口；属于验证准备，完整 supervision/正式提交仍须持原双锁。原 process ports、pipe 和内存均不修改、不读取。若存在原实现支持且经独立审核的无重复 RAM 交接方法，优先采用；当前源码未提供此接口。
3. 唯一新科学轨迹采用 cap=820，从同一初态重放，与恢复工作在独立 GPU 准入下并行。对已接受的另外10个 screen/domain 证据进行只读原 verifier 与哈希核对，复用真实 scalar 结果。对13个 primary 在各自已接受 cap 上重放一次，沿用原 worker 的匿名管道传递 typed CPU payload。使用原 `verify_payload(旧receipt, 新payload)` 核验每键 payload digest、全部有序 state digest、epoch、Validation、source/data/config/RNG 身份、route、非持久缓冲、SDSP mask 和 optimizer step；同时独立核对重放的真实新完成 receipt、完整曲线和 prefix disposition。恢复计算的 receipt/成本单列，原已接受选择仍引用旧 receipt。逐键精确恢复即可累积保留 RAM。若任一键摘要不一致，以真实失败证据技术暂停该键，保持旧 RAM 和已恢复的新 RAM，由独立审核决定合法同 cap 重试；不得悄然替换选择或降低验证标准。
4. 新 runner 持有并验证全部13个恢复 payload，820的独立验收也已完成后，发布 staging readiness 标量 receipt，列明本设计、review、新旧源、逐键旧/新 receipt/event/parity SHA、实际 RAM digest、820和全部23项的验证身份。原进程此时以已有的 SIGTERM 停止信号、随后 SIGCONT 走正常 drain/stop 分支，确认无460 worker 启动、原双锁正常释放、原 Test/freeze 仍未提交。若原410完成记录带出 `next_cap=460`，保留该原始记录，将其作为停止时的旧待办意图，由新政策过渡 receipt 取代其后续调度效力。
5. 新 runner 的同一活体 foreground custody 进程随后获取原双锁，重新确认主195 release、stop control、无竞争进程或既有 freeze/Test claim、旧 log/receipt 哈希和 staged payload readback；正式采纳820并以新的独立追加标量账本记录过渡。正式820 attempt 归入 `ER/runs/<screen-key>/attempt_9`（若该编号已有真实失败证据，使用下一个未占用编号）；staging 期间路径不与原 supervisor 竞争，正式迁移保留文件字节、完整哈希与实际路径映射。旧 `ER/runs/extension_path.json` 和所有旧 attempt 原样保存。新的 `ER/runs/extension_path_budget_amendment.json` 以旧 ledger 的最终哈希为锚，记录410→820、旧460意图失效、真实820尝试及验收；合并视图只追加本次真实科学尝试和政策过渡，恢复计算写入单列恢复账本。若旧进程未正常释放或发生任何异常，保留新旧 RAM、核实实况后技术暂停。

恢复阶段与正式阶段由当前会话 runner 持续通信，报告410完成分类、每个恢复键的精确校验、GPU准入、820进度、staging readiness、旧 owner 停止及双锁取得。各阶段状态有可读标量 receipt，原 custody 退出须由 orchestrator 在 readiness 核验后协调。无后台 agent/driver、权重或 optimizer checkpoint 文件、进程内存注入、临时替换源或仿造 receipt。

## 5. 资源、Test 与输出

逐 GPU 独立检查当前总显存与总功耗均低于85%、主机 RAM 低于90%，外部进程计入当前用量及实际 CUDA 可用物理容量。当前会话每 GPU 的全进程 residency 合计上限为10240 MiB，包含本会话训练/评价进程及 CUDA context，按实际测量与待分配任务已实测 full-process peak 保证此额外硬上限。启动和首次 allocation 后重采样，保留 OOM 后物理 fit、pending startup 保护和原 batch，无固定 worker 数。410内点分支由现有 runner 监督原剩余原子操作及串行 Test 资源，确认上述上限。

唯一正式冻结和补充 Test one-shot claim 位于 ER 顶层既有规范路径。新版本在获得原双锁、24项完整有效选择、13份实际 RAM readback、独立审核和原 Test 授权门槛全部满足后才冻结；冻结与 Test 授权同时绑定本补充设计、原 DESIGN、原 reviewed manifest、旧 ledger、过渡及恢复 receipt/source pins。完整正式 70 个 logical Test 端点的既有完全相同 scoring identity 引用、合法新推理各一次、诊断/探索 Test 访问0、原主研究 release 和原 guard 全部适用。旧 supervisor 在内点分支走原授权；边界分支仅新持锁 owner 可进入既有唯一补充 Test gate。

沿用原 AUC、LL、六格、Macro/Traffic/Pooled/domain/task、样本数、原生阶段与五 seed 配对分析。新表将410、820每轮和原E1–E10 GRL剂量完整保存，补充同 cap 恢复成本、逐卡PID residency、实际峰值、elapsed time、transition/provenance SHA、`b_before_L`、`residual_boundary`、`stop_reason`。保留410/820共享前缀差异、原 train/Validation prefix parity 及独立处置。旧全部选择与历史比较继续真实引用；820的单种子探索结果不参与重新 HPO 或正式五 seed 重选。

## 6. 消融、证伪及审核验收

本修订需要的对照为同一探索候选的410 vs 820（仅在触发时）、原 E10 前缀及训练至各真实选点；原23项提供既有对照，恢复重放只验证一致性和 RAM 可重建。H1 在延长无可复现的新峰值或前缀差异解释新增峰值时受到削弱；若820获得更高峰值但仍选末轮，则记录预算截断仍存在，最佳点以后不再改善的条件尚未观察到。H2 沿用原五种子比较、不确定性和方向一致性判据，单一探索候选不足以改变正式模型排序结论。

独立 reviewer 须在运行前核验以下内容。

- 旧代码和既有证据 SHA 均保持原样；新代码和克隆环境差异只涉及上述授权传递、恢复、调度、报告及 gate 兼容。
- CPU 合成检查覆盖410内点无额外工作、300→600、410→820、500→1000、820/1000边界终止、严格 earliest tie、patience、失败/伪末轮、错误 cap/键/源/receipt、拒绝460执行与未授权超限、旧路径保真和重复尝试拒绝。
- 核验13个 primary 的逐键旧 receipt 精确 payload 重建、完整新 receipt、10个 scalar 复用、原 custody 未提前退出、staging 无 Test 路径、双锁交接及新状态 readback 真实性。模拟不一致及停止时保留证据与 RAM。
- 资源测试涵盖本会话10240 MiB 上限与外部当前总用量、逐卡85%/85%、RAM90%、实际物理 fit 和启动保护。真实运行中按实际全进程 residency 记录。
- 24项完成状态允许23个原内点加1个新内点或明确的预算耗尽边界，统计表相应区分。模拟缺少任一 readback、未审定政策或 prefix、旧 owner 未释放、已有 claim、重复端点、探索 Test 请求时拒绝。合成检查不读真实 Test。独立审核 PASS 或 PASS WITH FIXES 且阻塞项全部解决，才运行边界分支。
- 若410内部选择成立，原 supervisor 按原已审方案完成，本补充设计记录新政策未触发。若410边界成立，合法820完成即结束探索扩展；完成全 roster 的实际验证和原独立一次授权后才能进行补充 Test。
