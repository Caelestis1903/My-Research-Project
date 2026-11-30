# 06｜Codex 完整实施规范

## 0. 不可越权
本文件只授权代码审计、实现、测试和本计划规定的 Validation 训练。Test 必须在 Validation 冻结后另行获得明确授权。不得修改历史实验原始数据、不得访问其他研究分支代替 main，不得自动扩展实验网格。

## 1. Source audit（必须先做）
先读取 main：
- `mdmt_research_context/01_AI_EXPERIMENT_INDEX.md`
- `mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md`
- `mdmt_research_context/03_EXPERIMENT_RESULTS.md`

再检查：
- `m3oe/MDMTRec/models/multi_domain/model.py`
- `m3oe/MDMTRec/basic/layers.py`
- `m3oe/MDMTRec/trainers/ctr_trainer.py`（只作为通用旧 trainer，不得假定是 canonical）
- `experiments/conditional_information_momentum_20261102_v3/objectives.py`
- `experiments/conditional_information_momentum_20261102_v3/optimizers.py`
- `experiments/conditional_history_shared_update_20261122/history_controls.py`
- `artifacts/three_directions_20261128/RUN_MANIFEST.json` 及对应 source receipts、runner reports
- `research_plans/26-11-29_gradient_noise_structure/06_CODEX_IMPLEMENTATION_SPEC.md`

定位当前 canonical runner、objective、Sample loss reduction、数据 split/cache、EMA 更新和 checkpoint/resume。输出路径、函数签名、blob SHA、调用链和 source manifest。所有不确定路径先搜索定位，不得编造。

## 2. Gradient decomposition contract
对每个训练 batch：
1. 按 canonical Sample objective 的真实 reduction 计算六个 cell loss。
2. 由实际目标推导 `π_c`，使六格来源梯度加权和等于 canonical shared gradient。
3. 对全部候选共享参数执行每格梯度提取，记录 None、显式零、稀疏梯度、参数 shape、支持频次。
4. 测试：
   `g_canonical ≈ Σ_c π_c g_c`；
   逐参数、逐参数组最大绝对误差/相对误差；
   batch tail、单格缺失、标签组合稀疏条件。
5. 若无法闭合，暂停训练并修正 source decomposition；禁止用不一致的来源梯度运行算法。

共享优化范围 S* 由至少两个 cell 有真实非 None 梯度支持的参数构成。必须报告 Embedding、shared experts、gates、domain/task experts、towers 等参数是否进入 S*，不凭名称预设。若 Embedding 的 sparse gradient 无法无损分解，保留原生 Adam 并明确缩小算法作用域。

## 3. Optimizer state and update
- Global/domain/task/cell 各层均有 m、v、step；按真实支持推进独立时钟。
- 全局分支对 coupled weight decay 只注入一次。
- 来源分支默认只累计数据梯度；不得将同一 WD 重复加到六个来源。
- bias correction 使用各状态私有 step；step=0 不做除零。
- 缺失 cell 不更新状态、不做伪零梯度 step；fallback 只使用已初始化父状态。
- 每个参数每个训练事务只更新一次；global Adam 是共享参数更新的锚点/状态，不得再额外调用 optimizer.step 造成二次更新。
- 非 S* 参数继续使用原生 canonical Adam 完整目标。
- EMA 在整个参数更新事务后按原协议更新一次，独立保存 online 与 EMA。

## 4. 数学退化与测试
必须证明并测试：
- λD=λT=λDT=0 与 canonical Adam one-step / multi-step 对齐；
- λDT=1、λD=λT=0 与 CAA 定义对齐；
- 仅 domain/task 层级配置与各自状态更新一致；
- 来源梯度闭合；
- 权重 π 归一与原目标一致；
- Adam 一阶/二阶矩、bias correction、coupled WD、eps 位置；
- None/zero/sparse support clocks；
- RNG/loader order 不受 instrumentation 影响；
- EMA 与 source optimizer 状态 checkpoint/resume bitwise 或声明容差一致；
- instrumentation ON/OFF 不改变 canonical training；
- 非有限值、state hash mismatch、parameter manifest mismatch 立即 fail-fast。

## 5. 性能与工程公平
- M3oE fixed1；MovieLens-1M、KuaiRand-Pure；seeds 2022–2026；50 epochs；FP32；batch 40960；自然 split/Sample objective。
- 保留原 Adam lr、betas、eps、coupled WD、参数组、自然尾批和 EMA rho。
- 记录每步 active cells、π、梯度 norm/cosine、各层更新 norm/cosine、fallback 次数、state bytes、峰值 GPU/RAM、step latency、epoch wall time。
- 同 seed 不同 arm 使用一致初始化、data order、batch identity、stochastic key；arm 不进入 RNG key。
- 每条轨迹记录 repository HEAD、source SHA、data/split/preprocess hashes、config hash、seed、optimizer/EMA state hash、checkpoint provenance。

## 6. Baseline commands
必须先定位 canonical run command。若历史命令无法可靠恢复，Codex 应在审计报告中列出发现的入口、参数和拟用命令，等待用户确认后再启动正式训练。不得自行猜测路径或参数。

## 7. 交付产物
建议新建本轮专用实现目录，路径由 Codex 在 source audit 后确定并写入本计划目录的 IMPLEMENTATION_MANIFEST。每臂保存 config、seed、日志、逐 epoch 六格 AUC/LL、selected metadata、checkpoint hash、完整 optimizer/EMA state、梯度/更新诊断、性能和资源统计。生成 paired_seed.csv、six_cell.csv、selected_endpoints.csv、run_manifest.json、source_manifest.json、decision.json、FINAL_REPORT.md。

## 8. 独立审查
实现完成后由不同 agent/独立上下文审查：
- 公式与代码一致；
- 每个参数更新一次；
- loss weights / π 与 canonical Sample objective 一致；
- optimizer state 和 EMA 恢复正确；
- 实验臂只改变注册变量；
- RNG、checkpoint、数据和选点身份可审计。
审查未通过不得训练。工程测试通过不代表科学假设成立。
