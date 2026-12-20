# VA-HAT 实验复现说明

本说明对应主实验的 195 条训练轨迹和独立的 epoch 延长补充实验（EXP094）。两部分均使用 MovieLens-1M 与 KuaiRand-Pure 的原自然划分，正式比较的 seed 为 **2022、2023、2024、2025、2026**。主实验固定 50 轮。补充实验沿用原 patience、选点、学习率及模型配置，对审定的末轮选点触发键从原初态增加 50 轮上限。具体实验矩阵和数学实现见 [DESIGN.md](DESIGN.md) 与 [补充 DESIGN.md](epoch_extension/DESIGN.md)。

## 1. 代码及来源

以下为原研究使用的绝对路径。代码在隔离 Git 工作树 W 中开发和验收，历史依赖分别从 P、S、B 按规定顺序导入。

| 简称 | 路径 | 用途 |
|---|---|---|
| W | `/home_new/xzf/va_hat_20261220` | 本轮工作树及两阶段源码 |
| P | `/home/xzf/Code/phase0-3` | R5/7R/R9/R10 等历史原实现、配置和标量收据 |
| S | `/home_new/xzf/scheme1_decoupled_anchor_20261209` | 原模型及原库依赖，按锁定 source-map 导入 |
| B | `/home/xzf/Code/othermodels/baselines_20261217` | 发表模型原生实现及历史基线标量归档 |
| R | `W/research_report/26-12-20` | 主实验产物 |
| ER | `R/epoch_extension` | 补充清点、运行及表格产物 |

- 原始研究代码的 `origin/main` 为 `228cd7752754f248072c1793a46312aaaebc27e2`。主实验最终实现独立审查对应提交 `be620d5e4cce44b70f76bf818a1904be35653baa`，补充实验独立复审对应工作树 HEAD `422565f1b`，两者的审查裁定均为 PASS。具体审查证据见 [主实验 IMPLEMENTATION_REVIEW.md](IMPLEMENTATION_REVIEW.md) 和 [补充 IMPLEMENTATION_REVIEW.md](epoch_extension/IMPLEMENTATION_REVIEW.md)；实现交接分别见两目录内 `CODER_*.md`。
- B 为 [Caelestis1903/My-Research-Project，分支 26-12-17，提交 f3ad4e2ed3989823446b33e1126f1558d850d036](https://github.com/Caelestis1903/My-Research-Project/tree/f3ad4e2ed3989823446b33e1126f1558d850d036) 的独立工作树。原公开模型源码、适配器及标量产物可按该提交定位。

| 阶段 | 代码目录（相对 W） | 可执行入口与职责 |
|---|---|---|
| 主实验 | `experiments/va_hat_20261220/` | `dispatch.py` 注册并监督；`examples/train.py` → `worker.py` 执行单条轨迹；`models.py`、`diagnostics.py` 实现九臂及方向测量；`provenance.py` 认证身份；`selection.py` 冻结、`test_evaluation.py` 执行一次性评价、`build_tables.py` 导表 |
| epoch 延长 | `experiments/va_hat_epoch_20261221/` | `inventory.py` 清点原轨迹及触发名单；`examples/run.py` → `dispatch.py` 监督；`baseline_worker.py`、`domain_worker.py` 复用原生训练，`data_adapter.py` 认证数据；`selection.py`、`test_evaluation.py`、`build_tables.py` 认证选点及导表 |

### 注册身份

| 文件或身份 | SHA-256 |
|---|---|
| `R/DESIGN.md` | `8578b666f43b2ce529b84be88a393dcac03b8ab16049b93e0b255607730f779f` |
| `R/runs/registered_26c5f658d15a4c268a5521c420ee9885.json` | `7c1a26c94a14459019a7c6ab72bfdb59c91a36f56d29e3d01b991709b84936bd` |
| 主实验注册 `source_hash` | `4afa699302aacd241ee134ecffbfca64cbb6783515822692b2cc42114e025c0f` |
| `R/epoch_extension/DESIGN.md` | `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6` |
| `ER/preliminary/trigger_manifest.json` | `d1a11a23d8182327d8066d1bd7e9f272d38043b3becab10d9dd0a101a469df64` |

主实验注册文件包含 195 个键、完整 config、每键 init/order hash、环境、设计和 115 项源依赖 SHA。115 项预检路径已机械核对，其中 102 项（含本轮新代码）可对应 Git blob，余 13 项为本地依赖元数据、归档、历史提示文件等非代码材料。路径及内容摘要见注册文件的 `sources`，旧自动化提示文件留在原历史归档。复现需要核验这些原文件，历史自动化流程本身无需启动。

补充 preliminary manifest 的 `certified=true`、`current_complete=false` 和 `complete=false` 表示历史清点通过，主实验完成覆盖仍待最终认证。正式补充以 `ER/trigger_manifest.json`、独立 `inventory_review.json` 以及实际启动后 `ER/runs/registered_<session>.json` 为准，后者还绑定主实验 release、原证据哈希、runtime 和资源来源。在第 3 节定义 R、ER 后，可用 `sha256sum "$R"/runs/registered_*.json` 或 `sha256sum "$ER"/runs/registered_*.json` 取得对应原始文件的 SHA。每个新会话生成独立注册文件，最终身份以该会话实际凭证为准。

## 2. 数据及历史归档依赖

两数据集的注册原 CSV 位置及内容 SHA 如下。原始数据由有访问权限的复现者自行取得并核验，报告交付的是标量数据和 provenance。

| 数据 | 原本地路径 | SHA-256 |
|---|---|---|
| MovieLens-1M | `/home_new/xzf/datasets/ml-1m/ml-1m.csv` | `f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4` |
| KuaiRand-Pure | `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv` | `a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f` |

主实验拟合时使用 `P/artifacts/history_information_20261124/train_validation_inputs/{movielens,kuairand}/` 中原备份的 Train/Validation x、y、row_ids、features.json，以及上级 `DATA_MANIFEST.json` 和 `SOURCE_MANIFEST.json`。`provenance.load_inputs` 调原 R7 loader，按 pins 认证行顺序、列定义、split fingerprint、原始内容 hash、Train-only 编码与标签计数，以只读 mmap 打开 fit 角色。原自然划分和数据身份固定，不能使用重新随机划分替代。

补充正式基线从 `/home_new/xzf/ple_protocol_20261218_run/checked_cache/historical_G` 中选择与 canonical EXP088 Population receipt 完全一致的缓存。缓存 `manifest.json` 和 Train/Validation 的 x、y、row_ids 须同时匹配 EXP068 原协议、原 source/feature/array identity。原 EXP093 域 worker 的依赖为 `/home_new/xzf/ple_protocol_20261218_run/checked_cache`（含 `PREPARATION.json`、`AUDIT.json`）和 `/home_new/xzf/ple_protocol_20261218_run/preflight/POPULATION_APPROVED.json`，按 `B/research_report/ple_protocol_20261218/domain_stop/raw/SOURCE.json` 认证。AREAD 另依赖 `/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data` 及原 Train item/graph identity。

从干净 Git checkout 完整重执行还需恢复下列外部标量、原始完成证据和路径。清点程序根据真实 receipt 判断末轮和原选点，表格中的有限端点不足以替代完整原轨迹。

| 原来源 | 原证据位置 |
|---|---|
| R5/7R/R9/R10 | `P/research_report/m3oe_havat_r5_20261215/`、`m3oe_dsmh_cross_r7_20261215/`、`m3oe_hparam_search_r9_20261215/`、`m3oe_havat_hpo_test_r10_20261216/`（均相对 `P/research_report/`），各自的 `tables/`、`runs/`、完成凭证；R10 `r10_plan.json` 和 `VALIDATION_SELECTION_FROZEN.json`。R10 原 freeze hash 为 `ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89`，Validation selected CSV SHA 为 `61e630b9837ee9a32d2a9d9860627c24f3e1623830ed26bb4b5a5b66994b6791` |
| R5 原 WD/历史参照 | `/home_new/xzf/kuairand_diagnosis_20261205/research_report/{kuairand_step2_20261207,kuairand_diagnosis_20261205}/runs/`、`P/research_report/m3oe_hapsc_20261214/runs/` 的原始 run_manifest、Validation epoch CSV、`_SUCCESS.json` |
| EXP068、EXP080、直接参照 | `P/artifacts/conditional_history_shared_update_20261122/S5/endpoints.csv` 及原 trajectory/source 引用、`P/artifacts/conditional_history_shared_update_20261122/tables/A_HISTORY/endpoints.csv`、`P/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv`、`P/research_reports/2026-11-03_mdmt_five_seed_completion/`，历史完成及 RAM 标量证据；原旧 SOTA `P/research_reports/mdmt_baselines_2526/` |
| EXP068 完整原标量归档 | `/home/xzf/Code/phase0-3_overnight_ab/research_reports/2026-11-03_overnight_AB/RAW_ARTIFACTS_MANIFEST.json`、`raw_training_scalars.tar.gz`、`VALIDATION_CURVES.csv.zst`，由 manifest 认证原始表及 archive SHA |
| EXP088 官方 CUDA 基线 | `B/experiments/published_models_20261215/`；`B/research_report/published_models_20261215/REPRODUCTION.md`、`raw/resources/gpu_replay_publication.json`、`raw/<model>/<dataset>/CONFIGURATION_FROZEN.json`、`seed_YYYY.json`、`seed_YYYY_attempts/` 的 source、population、selection、events 和实际 backend；`final/` 为原正式标量表及出处 |
| EXP091、092、093 | `B/research_report/{published_models_20261217,ple_recheck_20261218,ple_protocol_20261218}/raw/` 的完整候选及冻结凭证；`B/research_report/ple_protocol_20261218/domain_stop/` 的原 `analysis/coverage.csv`、`raw/coverage/*/COVERAGE.json`、逐域 `RESULT.json` 和 resources |

补充的 `trigger_manifest.json` 中 `source_sha256`、`rows`、`jobs` 和 `aliases` 能定位精确的原证据文件及其摘要。正式运行使用对应 Git 版本、保留目录层级和实际原路径；仅有公开代码及本报告的 CSV 时，可复核表中统计与端点映射，完整重跑还需上述本地依赖和原数据访问权限。

## 3. 环境准备及运行前检查

实际注册运行时为 Python 3.13.5、PyTorch 2.9.0+cu126、CUDA 12.6、cuDNN 91002，驱动 570.144。`W/requirements-phase0-3.lock` 的 SHA-256 为 `5ca1c78d5a1f58636eb3a23b51fd2dbd550c9b2619b9fd918882d622070ebb13`。主环境和补充环境分别为独立 Conda clone，其历史 `conda-meta/history` 记录了以下创建命令。仅在新的隔离复现环境中、目标 prefix 尚未创建时执行；已有 prefix 直接核验并使用。原运行的两个 clone 已存在。撰写本说明时原主 clone 源路径已不可见；完整重建须恢复同完整锁定包集合的已验证环境。

```bash
CONDA=/home_new/xzf/envs/miniconda3/bin/conda
MA=/home_new/xzf/envs/va_hat_20261220/phase0-3-env
EA=/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env
"$CONDA" create --offline --yes --prefix "$MA" --clone /home_new/xzf/envs/miniconda3/envs/phase0-3-env
"$CONDA" create --offline --yes --prefix "$EA" --clone "$MA"
```

补充基线还核对原 `/home_new/xzf/envs/published_models_20261215/phase0-3-env/lib/python3.13/site-packages` 的 `*.dist-info` 版本全集及原 backend receipt。保留该已认证环境目录供比对。两阶段进入各自 examples 后再启动，避免从 W 根目录导入到历史源码的复制件。以下命令均使用项目环境的显式解释器及 `-B`，也可按 coder 交接使用对应的 `CONDA_ENVS_PATH` 配合 `conda run --no-capture-output -n phase0-3-env python -B`。

主实验环境及批准的检查命令：

```bash
W=/home_new/xzf/va_hat_20261220
P=/home/xzf/Code/phase0-3
S=/home_new/xzf/scheme1_decoupled_anchor_20261209
R="$W/research_report/26-12-20"
cd "$W/experiments/va_hat_20261220/examples"
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_20261220
export PYTHONPATH="$S:$P:$W"
export PYTHONDONTWRITEBYTECODE=1
PY=/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python
nvidia-smi
sha256sum "$W/requirements-phase0-3.lock"
"$PY" -B -c 'from experiments.va_hat_20261220 import provenance as p; print(p.runtime_identity())'
"$PY" -B -m experiments.va_hat_20261220.check_algorithm --only inputs
"$PY" -B -m experiments.va_hat_20261220.check_algorithm --device cuda:0
"$PY" -B -m experiments.va_hat_20261220.check_ops
"$PY" -B -m experiments.va_hat_20261220.check_tables
```

补充使用自己的环境及顺序 `B:W:P`，其 CPU 轻量检查命令如下。

```bash
W=/home_new/xzf/va_hat_20261220
P=/home/xzf/Code/phase0-3
B=/home/xzf/Code/othermodels/baselines_20261217
ER="$W/research_report/26-12-20/epoch_extension"
cd "$W/experiments/va_hat_epoch_20261221/examples"
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_epoch_20261221
export PYTHONPATH="$B:$W:$P"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python
"$PY" -B ../check_inventory.py
"$PY" -B ../check_models.py
"$PY" -B ../check_tables.py
"$PY" -B -m experiments.va_hat_epoch_20261221.check_ops
```

上述检查已有 coder 和独立 reviewer 的 PASS 记录。主实验预检必须完成 115 项源身份认证、两个 fit population 核验及历史 A5/WD 引用核验。正式训练的实际 CUDA 重放、每轮 receipt、RAM 读回和最终覆盖仍由各阶段运行验收。

## 4. 隔离重跑及收据生成

下列命令供独立授权的完整复现环境使用。当前主实验的 run 目录和 live RAM 状态由正式监督者持有，原运行继续使用其已注册会话。实现包含绝对路径和独占 claim，复现应在独立主机或隔离的文件系统路径命名空间恢复相同 W/P/S/B、数据及环境位置。历史依赖按原 SHA 只读提供，新 W 的输出目录从空目录开始，原证据另行保存。主实验与补充均必须通过规定的 independent REVIEW，检查 W、P、原相关工作区 `phase0-3_tvg_rm_20261116` 的 `USER_STOPPED`、`PAUSE_TRAINING`、`STOP_AFTER_CURRENT_REPORT` 以及当前实验 scope 的 stop 控制，原历史作用域的停止记录按原协议保留。

### 主实验

使用 §3 的主实验 shell 设置，启动新的经授权前台监督过程。其注册 roster 为 KR_R5 85、ML_A00 85、ML_7R 25 条，每配置五 seed。设计 §5 与 `provenance.roster/config` 已固定全部参数，dispatcher 自动生成 worker 的 `--profile --arm --seed --data-root --model-config --output --ram-fd --session --gpu-uuid`，不要手工填造 RAM descriptor 或突破监督进程。

```bash
"$PY" -B -m experiments.va_hat_20261220.dispatch
```

该入口支持可选 `--deadline`（带时区的 ISO 8601）；独立复现使用自己的实际授权时间范围。调度器逐卡读取当前显存、功耗和主机 RAM，在各自当前 GPU 显存和功耗均低于 85%、主机 RAM 低于 90% 时独立允许下一 worker，启动及首次 allocation 后重新采样。实际 CUDA OOM 后在当前阈值之外增加物理容量检查，使用实测 CUDA-usable total memory 和全进程 NVML residency，考虑实际增长、allocator/context 与外部进程占用。补充阶段从已发生 OOM 的会话条件继承此物理 fit 检查。这里无 8 GiB 显存上限和固定 worker 数，当前功耗和显存准入不叠加预测的 85% 限制。RAM 压力和 OOM 使用原 batch/seed/config 重新排队并保存失败证据。

监督日志位置为 `R/runs/dispatch.events.jsonl`、`R/runs/supervision_status.json`，各键记录位于 `R/runs/<profile>/<arm_variant>/s<seed>/<attempt>/`。每条完成凭证 `validation_frozen.json` 包含完整 epoch log SHA、`run_manifest.json` 及三 readout 最早严格最高 Validation Macro AUC 的选点身份。主全量 gate 要求 195 完成、9,750 epoch、29,250 个 Validation readout 行、585 个独立选点、诊断/剂量/原 A5 回放及实际 RAM 读回全部认证才能发布 `VALIDATION_SELECTION_FROZEN.json`。Test 授权后由同一 supervisor 独占生成 `TEST_ACCESS.json` 及两个数据集 cache claim，原历史 Test 标量也仅在此后连接。精确 A5 历史身份复用、A8 同状态 Fast/Teacher alias 都由原始 receipt 证明，实际评价次数由最终 claims 统计。

选中 state 经过匿名 pipe 传回前台进程 RAM，训练及评价无模型权重、optimizer checkpoint 或可供独立脚本恢复的模型文件。一次性评价的 claim 和结果收据不可覆盖。发生故障时保留原 attempt 及当前 RAM，技术复核及重试在原 live session 内按 `CODER_OPS.md` 的 retry/disposition 接口处理；已发布 freeze/claim 的会话需要原 RAM custody，前台进程退出可能造成状态丢失。不要重新启动原 dispatcher 或复制原 claim 充当新授权。

### epoch 延长补充

使用 §3 补充 shell 设置。preliminary inventory 可以在主运行期间执行，仅审计已有 Validation 与训练 metadata；最终清点须等 195 条主轨迹的 Validation 完成收据齐全。当前实现的补充 GPU 启动须等主阶段 585 个逻辑 Test readout 完整完成、失败数零、剩余选中状态为空且主 supervisor 已释放运行目录锁。

```bash
"$PY" -B -m experiments.va_hat_epoch_20261221.inventory --output "$ER/preliminary"
# 主实验 Validation 全量完成后
"$PY" -B -m experiments.va_hat_epoch_20261221.inventory --output "$ER" --require-current
# 最终 manifest 已独立认证、主实验已完整 release 后
"$PY" -B -m experiments.va_hat_epoch_20261221.examples.run --manifest "$ER/trigger_manifest.json" --inventory-review "$ER/inventory_review.json"
```

独立审查须生成 `inventory_review.md` 及其 JSON 凭证，后者含 reviewer、verdict（PASS 或 PASS WITH FIXES）、`blocking_issues_resolved=true`、精确 `manifest_sha256`。最终 manifest 应具备 `complete=true` 和全量 195 完成覆盖，触发集合须认证 13 个正式 baseline、3 个探索候选和 8 个逐域触发（其中 1 个完整原曲线复用），以实际审定 `jobs` 为准。只提高合资格原 P 轨迹的 loop cap，原 V 固定预算及 F 固定端点继续盘点和保留，候选 LR 不变。原配置的 schedule horizon 和原生早停始终生效。若最早严格最佳 b 仍等于实际末轮、新 cap，则从原初态再加 50，完整记录各 attempt，接受 b<H 的结果（逐域保留 b/H/r 和原分支）。

每个扩展 attempt 的 `FIT_COMPLETE.json` 或 `RESULT.json`、`events.jsonl`、`prefix_parity.json` 与 `runs/extension_path.json` 记录完整实际 cap、前缀和最终身份。差异需依据实际数据及独立复核处分，精确身份才支持历史 Test 复用。13 条正式端点的状态由 RAM pipe 持有，探索、逐域只提交 Validation 标量。补充独立 freeze、`RAM_READBACK.json`、主实验 release、最终 manifest 和独立授权成立后，才发布补充 `TEST_ACCESS.json`。所有 70 个原正式 EXP088 端点形成完整正式面板，未触发和 exact identity 的端点使用原标量，新的独特状态按端点独占 claim 评价。故障重试等 live 操作见 `epoch_extension/CODER_OPS.md`，已写评分 claim 而未发布成功结果的故障须独立裁定。Test 访问及训练数据的原角色约束在两阶段均由相应 gate 维护。

## 5. 导表与复核端点

表生成与训练入口相互独立。以下命令在各自 §3 的环境与 examples 目录执行，在隔离复现运行内使用实际的已认证 receipt。Validation-only 导表读取现有 Validation 证据，最终导表只在对应正式 freeze、唯一授权及完整评价凭证齐备后进行，复用已保存标量即可。

主实验：

```bash
"$PY" -B -m experiments.va_hat_20261220.build_tables --validation-only
# 全局 freeze 及完整 Test completion 已认证后
"$PY" -B -m experiments.va_hat_20261220.build_tables
```

前者写入 `R/tables/validation_only/`，后者写入 `R/tables/`。`TABLE_MANIFEST.json` 记录列名、行数和 SHA（gzip CSV 或分片同样独立登记）。`availability.json` 与 `TEST_COMPLETION.json` 提供真实完成数、claims、历史复用、alias 与错误覆盖。

| 表格 | 可复核内容 |
|---|---|
| `roster.csv`、`validation_epochs.csv`、`validation_selected.csv`、`test_selected.csv` | 每条注册键、每轮及每读出指标、冻结 epoch/state、正式端点来源 |
| `hpo_ranking.csv`、`selected_summary.csv`、`paired_seed.csv`、`paired_summary.csv`、`factorial_seed.csv`、`factorial_summary.csv` | 各 profile/seed/候选的 Validation 排名，原配对统计和因子效应 |
| `domain_attributes.csv`、`epoch_stage.csv.gz`、`trajectory_costs.csv`、`train_dose.csv.gz` | 域支持、标签数、训练阶段、耗时和实际扰动剂量 |
| `direction_components.csv.gz`、`direction_quality.csv.gz`、`task_direction.csv.gz`、`direction_pairwise.csv.gz`（必要时分片）、`diagnostic_panels.json` | Validation 固定面板身份、方向与任务诊断、原生/等半径口径、原 epoch 证据哈希 |

补充：

```bash
"$PY" -B ../build_tables.py --require-complete
# 补充 freeze、RAM readback、独立 claim 及完整正式评价收据认证后
"$PY" -B ../build_tables.py --include-test --require-complete
```

补充 builder 默认直接在 `ER/` 写入 CSV 和 `availability.json`，支持 `--report` 及 `--manifest` 指定审定副本路径。原 `inventory.csv`、`trigger_manifest.json`、`inventory_review.*` 在 ER 中。最终补充表覆盖下列原始记录，选点表及汇总表保留原 P/V/F scope、历史/新前缀/扩展端点和固定阶段身份。

| 表格 | 可复核内容 |
|---|---|
| `extension_path.csv`、`attempt_cost.csv`、`prefix_parity.csv` | 原 cap、调度 horizon、实际 cap、末轮、选点、重试及前缀比较 |
| `validation_epochs.csv`、`epoch_routes.csv`、`native_stages.csv`、`attempt_events.csv` 及 `historical_` 前缀的四张对应表 | 各次重跑及原前缀逐 epoch/route/native phase/成本及状态身份 |
| `validation_selected.csv`、`selected_summary.csv`、`paired_seed.csv`、`paired_summary.csv`、授权后的 `test_selected.csv` | 原端点、扩展端点、原未触发 seed、正式完整五 seed 面板及原有注册比较 |

五 seed 汇总使用样本标准差和 df=4 的 95% 双侧配对 t 区间。Macro 是六格等权，Traffic 为样本数加权，Pooled 采用实际原 evaluator 的 pooled 指标。配对 AUC 正差、LogLoss 负差为胜。读出的状态、选点和评价核遵循各自原协议，单 seed 探索及域诊断保留原 Validation-only 角色。

对原始表格进行离线核对时，先检查表头（普通 CSV 首行或 gzip 解压后的首行）、文件/分片 SHA 和记录数，再按 profile/model、dataset、config/arm、seed、readout、split、epoch 等实际表头中的键连接对应行。表的 state/source/freeze/receipt 字段连接紧凑注册与冻结收据。主实验以 `VALIDATION_SELECTION_FROZEN.json` 中的 trajectory/receipt hash、所选状态和 readout 核对端点；补充以 final manifest、独立审查、`VALIDATION_SELECTION_FROZEN.json`、`RAM_READBACK.json` 汇合实际接受的 24 键，再以 `TEST_COMPLETION.json` 与各端点收据核查正式评价来源。原基线 `final/test_seed_metrics.csv` 的 `endpoint_id` 和原 canonical receipt 路径提供历史正式端点溯源。所有正式结果表以相应独占评价和完整收据为交付条件，当前运行中的清点覆盖按 availability 记录。

交付的完整标量表与紧凑凭证可独立支持表级复核。逐轮原始 JSON、attempt 证据、历史归档、数据数组及 RAM 状态各由原本地路径和上述注册索引管理。重新生成表需要可读的完整逐轮 receipt、源身份和原历史标量；重新训练还需要已认证的外部数据、原准备缓存及原生环境。这样的复现能区分已发布表的可核查性和实际重执行所需材料。
