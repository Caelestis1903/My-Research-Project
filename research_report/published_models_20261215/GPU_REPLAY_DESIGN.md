# EXP088 CUDA 重训设计规范

## 1. 研究问题

将 EXP088 中 34 条正式 CPU 轨迹从头在 CUDA 上训练，并用各自选中的 CUDA Test 端点更新七个公开模型的正式对照。原运行的完整依据固定在 `ab874036811669f5aac74d7270394a726f735d23`，以下称为历史提交。 [复现说明](REPRODUCTION.md) · [历史版本](https://github.com/Caelestis1903/My-Research-Project/tree/ab874036811669f5aac74d7270394a726f735d23/research_report/published_models_20261215)

## 2. 假设

相同的训练与选点协议在 CPU 和 CUDA 上可能得到不同的 Validation 曲线、学习率胜者、选中 epoch 或 Test 指标。替换规则与差异的方向和大小无关。配对差异反映整套 CUDA 重放的变化，学习率胜者变化时应连同调参链解释。

## 3. 变更变量与运行清单

`tables/seed_cost.csv` 的 `device` 列及对应正式端点的 `backend.device` 确定重放清单。

| 模型 | 数据集 | 原 CPU seeds，全部重训 | Seed 2022 学习率，按原顺序 | 原 batch |
| --- | --- | --- | --- | --- |
| MGOE | MovieLens | 2022–2026 | `5e-3`, `1e-3` | 1024 |
| MGOE | KuaiRand | 2022–2025 | `5e-3`, `1e-3` | 1024 |
| MMFI | MovieLens | 2022–2026 | `1e-3`, `3e-4` | 2048 |
| MPT-Rec | MovieLens、KuaiRand | 各 2022–2026 | `1e-4`, `1e-3` | 4000 |
| STEM | MovieLens、KuaiRand | 各 2022–2026 | `1e-3`, `5e-4` | 4096 |

34 条替换轨迹加 7 条 seed 2022 落选候选，合计完成 41 条新 fit。MMFI KuaiRand 和 HiNet、SDSP、AREAD 两套数据的共 35 条 CUDA 轨迹直接保留。剩余 1 条历史 CUDA 轨迹为 MGOE KuaiRand 2026，按第 5 节判定可沿用或追加一次同组 CUDA fit。正式矩阵始终为 70 条。

## 4. 固定变量

保持各公开模型已审查源码、训练目标、路由、预处理、seed 派生和批次顺序、优化器与调度、原生训练回调、早停预算、Batch 及 FP32。保持 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`、固定原始 CSV SHA、Train 拟合的编码及缩放、分割样本与顺序哈希、六格定义与统计口径。MGOE 按冻结协议使用同域 Train 生成的图与历史，KuaiRand 使用已核验的图身份源。EXP068 比较端点沿用固定提交和 blob。 [参数与数据身份](REPRODUCTION.md#数据路由与选点) · [表格重现](REPRODUCTION.md#从官方标量记录重建表格)

## 5. 训练、选择与历史 CUDA 端点沿用规则

1. 每个受影响模型和数据集从空输出启动 seed 2022，两个候选各自按原 seed 重新初始化。对每个候选，按 `math.fsum(六格 Validation AUC) / 6` 最大值选 epoch，同分取最早 epoch。比较两个候选最高分，同分取配置首项。以获胜候选原轨迹作为正式 2022，记录 `LR_SEARCH.json` 和新的 `CONFIGURATION_FROZEN.json`。其余种子在 2022 成功结束后启动，使用新冻结学习率，各自从头训练。每条正式新轨迹沿用 `SELECTION_FROZEN.json` → `TEST_AUTHORIZED.json` → 一次 Test 读出，落选候选只读 Train 与 Validation。
2. MGOE KuaiRand 2026 已在 CUDA 以 `0.005` 完成。新、旧冻结都须通过 `read_matrix`。CUDA seed 2022 仍选 `0.005` 且新旧 2026 `matrix_entry` 逐字段相等时，沿用历史 2026。逐字段相等覆盖源码哈希、完整配置、数据与图来源身份、协议及路由。两次 seed 2022 曲线或选中 epoch 可以不同，新、旧冻结文件的 SHA 分别保留。应固定原冻结和原 2026 端点及尝试凭证的字节来源，见第 7 节。沿用判定只依赖 Validation 选出的学习率和身份字段，旧 CPU 指标及旧 2026 Test 表现均不参与判定。
3. 若 CUDA 胜者或 2026 条目有差异，或原冻结、端点、授权的来源校验失败，将历史 2026 留在历史提交下，在本次 MGOE KuaiRand CUDA 冻结下从头运行 2026。所有新轨迹的 Test 输出都直接进入官方候选结果，统一通过发布前完整性校验。

## 6. 涉及模块与交付路径

- `experiments/published_models_20261215/examples/train.py`、`runner.py` 和 `data.py` 作为冻结运行入口、训练和数据实现。四个重训模型的实现、配置和依赖均以已审查版本执行。历史 `examples/train_recovery.py` 仅支持 CPU。
- `research_report/published_models_20261215/tables.py` 中的 `collect_endpoints`、`read_matrix`、`read_seed` 处理单条历史 CUDA 冻结绑定。其余选择和验证走现有路径。
- `research_report/published_models_20261215/raw/`、`tables/`、`final/` 以及 `REPRODUCTION.md` 和 `FINAL_REPORT.md` 承载更新后的正式结果、成本、复现命令及结论。历史分支报告通过固定提交访问。

## 7. 实现与运行要求

**源码和入口。** 从 `experiments/published_models_20261215/examples/` 用复现说明的独立 `phase0-3-env` 与锁定依赖执行 `train.py --model … --dataset … --data … --config … --seed … --device cuda:0 --threads … --output … --cache-dir …`，KuaiRand MGOE 加原 `--graph-source`。`CUDA_VISIBLE_DEVICES` 映射到准入的单张物理 GPU，沿用既有 CUDA 后端的 FP32、TF32 关闭和 cuDNN benchmark 关闭。按原命令线程配置起步，MGOE MovieLens、MMFI MovieLens、MPT-Rec、STEM 为 1，MGOE KuaiRand 为 2。冻结源码的实际文件摘要应与既有批准来源一致。调度和路径包装置于训练器之外。

**工作区与历史归档。** 从新 staging 根目录训练七个受影响组，先核对每组没有旧冻结、官方完成文件或 Test 授权。现有 `raw/` 在全部验收前继续提供旧版完整数据。构建发布输入时，使用新训练的受影响组、原样拷贝的 35 条独立 CUDA 端点以及按规则处理的 MGOE KuaiRand 2026。旧 CPU 官方端点、候选、选点、授权和成本表在历史提交可按原相对路径恢复。新根的官方 seed 尝试目录最多保留一份 Test 授权。历史 CPU 尝试和被替换的旧 CUDA 尝试留在历史版本，日志可通过源提交和路径定位。保留新运行的可读标量及凭证，权重与优化器快照只在私有 RAM，交付不含模型文件。

**MGOE KuaiRand 2026 的文件绑定。** 沿用时，将历史冻结按原字节拷贝为该数据集下 `CONFIGURATION_FROZEN_2026_ORIGINAL.json`，其 SHA-256 为 `9c958ec11d73189b11a7aec9f33adf7c619f001ed71a19e17e3c814e2e89ab90`。原 `seed_2026.json` 的 SHA-256 为 `54285efc13c6be79450a139aea090dd327bbadd2d2520b570fdf4e03dbec7b93`，原尝试为 `seed_2026_attempts/run_y6f0mg_g`。其 `SOURCE.json`、`POPULATION.json`、`SELECTION_FROZEN.json`、`TEST_AUTHORIZED.json`、`events.jsonl` 直接按历史版本复制并核对摘要。使用 `tables.py` 中仅适用该键的显式分支，以存在上述原冻结为沿用标志。校验固定的历史文件摘要、新旧矩阵的 2026 条目及 `selected_lr` 相等、原结果的 CUDA 后端，随后用原冻结和原冻结路径套用完整 `read_seed` 校验。导出的 `configuration_sha256`、配置路径和授权必须指向原冻结，保留原 endpoint ID。其余 69 个结果以各自正式组冻结通过常规校验。缺少沿用标志时，MGOE KuaiRand 2026 必须绑定新冻结并通过同一组常规校验。校验不匹配时拒绝导出。决策日志记录两份冻结 SHA、学习率、等价性校验和处置理由。

**2026-12-17 05:32:47 UTC 用户资源更新。** 取消下文的功耗准入阈值，功耗与功率上限仅作遥测。当前整卡显存使用率仍须低于 85%，主机 RAM 须低于 90%。CUDA 可用物理容量、本会话每卡 8192 MiB 显存预算及实测 PID 显存和分配器余量继续用于独立准入，每卡进程数由资源条件决定。

**并发与恢复。** 当前会话监督每张物理卡独立准入。卡上当前整卡显存使用率和功耗占功率上限均 `<85%`，当前主机 RAM `<90%`，新进程能放入 CUDA 可用物理容量，本会话 PID 在该卡的实际显存合计 `≤8192 MiB`。用 NVML 完整进程占用核算会话预算，计入上下文和分配器之外的开销。结合实际峰值或经核验的完整进程上界为新进程保留空间，准入后在启动及分配时重采样，每卡的并发数由资源确定。整卡 85% 判据使用当前实测值。若资源不满足则等待，显存不足时用原 Batch 与 FP32 重新测定可用容量并在允许的 CUDA 卡上复试。训练明确指定 CUDA。授权前异常可保留失败尝试并从同 seed 初值重试，已写入但尚无授权的失败 seed 2022 冻结在核验其无下游依赖后随该次尝试存档，再用干净正式目录重启。授权后中断先恢复已有标量凭证并核验原读出，结果无法核实时将该键标记为技术阻塞，避免重复 Test。

## 8. 消融与比较

使用原定的两条学习率候选作为唯一搜索。正式表按五种子汇总六格和 Macro AUC、LogLoss，并沿用选中 Test 的 EXP068 参照配对、现有 2023–2026 敏感性汇总和每模型成本口径。历史 CPU 与新 CUDA 的同模型、同数据集、同 seed 差值可在重训后用于解释差异，报告时标出学习率变化组。此次范围包括 34 条替换及前述唯一的条件性 2026 重训。

## 9. 日志与成本

- 每个启动记录源码提交及 `SOURCE.json`、Python/PyTorch/CUDA、命令和工作目录、模型配置摘要、种子、设备 UUID/型号与可见映射、线程、精度、供给的绝对数据路径和缓存状态。同一 seed 的结束、退出和重试绑定各自尝试目录。
- 保留原有 `POPULATION.json`、每 epoch 的六格 AUC 和 LogLoss、Macro、优化器步数、训练遍历与路由计数、早停、两个候选的选点及胜者、配置与状态哈希、选点和唯一 Test 授权以及正式结果。MGOE 图缓存身份、Train 构建和访问成本分项保留。
- 沿用既有成本表，记录成功轨迹的训练、验证、建图/预处理、搜索落选额外成本、Test、加速器时长、CUDA 已分配与预留峰值、主机峰值 RSS。并发日志记录 UTC 时间、卡 UUID、PID、整卡显存和功耗、CUDA 可用量、本会话进程显存及 RAM。失败与重试的实际资源开销记入尝试台账，正式成本口径按选中轨迹与落选候选各计一次。历史训练与替换运行的成本通过历史提交和当前凭证分别复算。

## 10. 独立审查与验收

1. 运行前核对 34 个 CPU 键、7 个双候选组、冻结的训练与数据依赖、原 batch、FP32、明确 CUDA、资源准入及分割身份。验证现有表格逻辑仍能重建历史提交结果。用标量凭证检查 2026 允许沿用、胜者或身份变化须重训、旧凭证缺失或被篡改须拒绝导出。
2. 运行后检查 70 个正式键均为 CUDA，34 个替换键各有完整新授权和读出，35 个独立历史 CUDA 键的原始端点及凭证逐字节一致。MGOE KuaiRand 2026 按第 5 节记录唯一结论。核对七份新冻结均由两个 CUDA 候选的 Validation 曲线产生，各组选中 epoch、各路由选中状态与授权相互吻合，每条正式轨迹各一份官方 Test 授权。检查资源样本与失败台账符合准入规则。
3. 在 staging 对七模型执行 `tables.py --output-dir` 与 `tables.py --final-dir` 两项重建，生成原有审计表与 5 个最终 CSV。最终 CSV 行数保持 `252 / 180 / 2940 / 588 / 1120`，正式种子表中 EXP088 占 70、EXP068 占 110。核对 14 个模型数据集组的 5 seed 覆盖、六格与 Macro、配对与成本、最终相对凭证路径。校验通过后发布完整的官方结果和派生表，并更新复现说明及结论，附历史版本引用。

## 11. 反证条件

若同键重放保留学习率胜者和选中 epoch，逐 seed 曲线与六格端点在报告精度下也一致，则本次数据不支持设备重放造成可报告的选择或性能变化。若差值双向、集中于单个 seed、任务或域，则收窄结论至有证据的范围。若数据身份、配置、训练预算或授权链失配，相关结果不能用于设备比较，按技术问题处理。符合协议的 CUDA 端点始终作为正式端点。
