# VA-HAT 实验复现说明

本说明覆盖 VA-HAT 主实验及 epoch 延长补充实验 EXP094。主实验在 MovieLens-1M 与 KuaiRand-Pure 的原自然 80/10/10 划分上运行 195 条固定 50 轮训练轨迹，正式比较使用 2022–2026 五个 seed，并分别选择 Online、Fast EMA、Teacher EMA 的最早严格最高 Validation Macro AUC。补充实验审计既有训练端点，对原具有 patience 机制的合资格轨迹延长 loop cap，保持原模型、候选 LR、初态、数据和训练调度。正式结果的复核可使用已交付的标量、原始运行归档及收据，完整环境重跑还需恢复原代码和外部数据依赖。

## 1. 代码身份与原目录

| 简称 | 原绝对路径 | 用途 |
|---|---|---|
| W | `/home_new/xzf/va_hat_20261220` | 本轮隔离工作树 |
| P | `/home/xzf/Code/phase0-3` | 历史 R5/7R/R9/R10 原代码、配置及标量收据 |
| S | `/home_new/xzf/scheme1_decoupled_anchor_20261209` | 原模型及历史库依赖 |
| B | `/home/xzf/Code/othermodels/baselines_20261217` | 发表模型及原正式基线归档 |
| R | `W/research_report/26-12-20` | 主实验报告、收据、表与归档 |
| ER | `R/epoch_extension` | 补充清点、运行及表格 |

原研究代码 `origin/main` 为 `228cd7752754f248072c1793a46312aaaebc27e2`。主实验以审查 PASS 的 `be620d5e4cce44b70f76bf818a1904be35653baa` 启动。补充实验初次实现复审对应 `422565f1b`，清单身份修复复审对应 `d072fdf8727b0c2deafc8c22226b31bf9d1aad2a`，均为 PASS。主实验启动至补充复审版本间的主实验代码无差异。参见 [主实验实现审查](IMPLEMENTATION_REVIEW.md)、[补充实现审查](epoch_extension/IMPLEMENTATION_REVIEW.md) 和 [清单键修复复审](epoch_extension/IMPLEMENTATION_REVIEW_KEY_FIX.md)。B 为 [Caelestis1903/My-Research-Project，分支 26-12-17，提交 f3ad4e2ed3989823446b33e1126f1558d850d036](https://github.com/Caelestis1903/My-Research-Project/tree/f3ad4e2ed3989823446b33e1126f1558d850d036) 的独立工作树。

| 阶段 | W 下代码目录 | 原运行入口及职责 |
|---|---|---|
| 主实验 | `experiments/va_hat_20261220/` | `dispatch.py` 注册及监督，`examples/train.py` 与 `worker.py` 执行单轨迹，`models.py`、`diagnostics.py` 实现九臂及方向测量，`provenance.py` 认证身份，`selection.py` 冻结，`test_evaluation.py` 一次性评价 |
| 补充 | `experiments/va_hat_epoch_20261221/` | `inventory.py` 清点，`examples/run.py` 与 `dispatch.py` 监督，`baseline_worker.py`、`domain_worker.py` 复用原生训练，`data_adapter.py` 认证数据，`selection.py` 与 `test_evaluation.py` 认证选择及评价 |

两阶段的 `build_tables.py` 从现有标量及收据导表。具体算法与矩阵见 [主设计](DESIGN.md)、[补充设计](epoch_extension/DESIGN.md)、[预算修订](epoch_extension/BUDGET_AMENDMENT.md) 与相应 `CODER_*.md`。

### 原注册与冻结文件 SHA-256

| 文件或身份（相对 R） | SHA-256 |
|---|---|
| `DESIGN.md` | `8578b666f43b2ce529b84be88a393dcac03b8ab16049b93e0b255607730f779f` |
| `runs/registered_26c5f658d15a4c268a5521c420ee9885.json` | `7c1a26c94a14459019a7c6ab72bfdb59c91a36f56d29e3d01b991709b84936bd` |
| 主注册 `source_hash` | `4afa699302aacd241ee134ecffbfca64cbb6783515822692b2cc42114e025c0f` |
| `VALIDATION_SELECTION_FROZEN.json` | `dc3fe2a264f7bcdfedf91048640c5af8129978778073a5cb040c05e55ae76247` |
| `epoch_extension/DESIGN.md` | `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6` |
| `epoch_extension/preliminary/trigger_manifest.json` | `d1a11a23d8182327d8066d1bd7e9f272d38043b3becab10d9dd0a101a469df64` |
| `epoch_extension/trigger_manifest.json` | `7f61b973cce4245e7505c811437c3835560ecaa16d78149211953ca282d7c8a9` |
| `epoch_extension/inventory.csv` | `9d3bf68c674f12636ef2d4128d9f7d216301ec303e09cdd39ca0f92328205851` |
| `epoch_extension/inventory_review.json` | `935f7c44b971eba160cea46e8ce426026129f1129eeb23df0e4a8a6e26c8a4cf` |
| `epoch_extension/runs/registered_787f1f1b7635423097cca4b85af04cfa.json` | `dea66934cd1aa1aea5dee81eccdfca7d0197d4c63b942575d1e638297ba53bca` |
| `epoch_extension/BUDGET_AMENDMENT.md` | `c14bde0c9ed9ffed08498f720fcacbe4b56526b0beca845043051e9d93466eac` |
| `epoch_extension/VALIDATION_SELECTION_FROZEN.json` | `b5496f3aa7e82da7dc275d9734b5f5e8984e0c3404c37a13bd2e5d1c14605625` |

主注册包含 195 个键、config、每键 init/order hash、运行环境与 115 项原依赖 SHA。102 项可对应 Git blob，13 项依赖本地元数据、归档或历史提示文件。补充正式注册绑定主实验 release、最终 manifest、runtime 与补充源码及资源证据。按两份注册文件的 `sources` 逐项核验原件。preliminary manifest 记录主实验未完成时的历史清点，正式补充使用第二次独立认证的最终清单，见 [inventory_review.md](epoch_extension/inventory_review.md)。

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
| R5/7R/R9/R10 | `P/research_report/m3oe_havat_r5_20261215/`、`m3oe_dsmh_cross_r7_20261215/`、`m3oe_hparam_search_r9_20261215/`、`m3oe_havat_hpo_test_r10_20261216/`（均相对 `P/research_report/`），各自的 `tables/`、`runs/`、完成凭证。R10 `r10_plan.json` 和 `VALIDATION_SELECTION_FROZEN.json`。R10 原 freeze hash 为 `ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89`，Validation selected CSV SHA 为 `61e630b9837ee9a32d2a9d9860627c24f3e1623830ed26bb4b5a5b66994b6791` |
| R5 原 WD/历史参照 | `/home_new/xzf/kuairand_diagnosis_20261205/research_report/{kuairand_step2_20261207,kuairand_diagnosis_20261205}/runs/`、`P/research_report/m3oe_hapsc_20261214/runs/` 的原始 run_manifest、Validation epoch CSV、`_SUCCESS.json` |
| EXP068、EXP080、直接参照 | `P/artifacts/conditional_history_shared_update_20261122/S5/endpoints.csv` 及原 trajectory/source 引用、`P/artifacts/conditional_history_shared_update_20261122/tables/A_HISTORY/endpoints.csv`、`P/research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv`、`P/research_reports/2026-11-03_mdmt_five_seed_completion/`，历史完成及 RAM 标量证据。原旧 SOTA `P/research_reports/mdmt_baselines_2526/` |
| EXP068 完整原标量归档 | `/home/xzf/Code/phase0-3_overnight_ab/research_reports/2026-11-03_overnight_AB/RAW_ARTIFACTS_MANIFEST.json`、`raw_training_scalars.tar.gz`、`VALIDATION_CURVES.csv.zst`，由 manifest 认证原始表及 archive SHA |
| EXP088 官方 CUDA 基线 | `B/experiments/published_models_20261215/`。`B/research_report/published_models_20261215/REPRODUCTION.md`、`raw/resources/gpu_replay_publication.json`、`raw/<model>/<dataset>/CONFIGURATION_FROZEN.json`、`seed_YYYY.json`、`seed_YYYY_attempts/` 的 source、population、selection、events 和实际 backend。`final/` 为原正式标量表及出处 |
| EXP091、092、093 | `B/research_report/{published_models_20261217,ple_recheck_20261218,ple_protocol_20261218}/raw/` 的完整候选及冻结凭证。`B/research_report/ple_protocol_20261218/domain_stop/` 的原 `analysis/coverage.csv`、`raw/coverage/*/COVERAGE.json`、逐域 `RESULT.json` 和 resources |

补充的 `trigger_manifest.json` 中 `source_sha256`、`rows`、`jobs` 和 `aliases` 能定位精确的原证据文件及其摘要。正式运行使用对应 Git 版本、保留目录层级和实际原路径。本报告的 CSV 与交付归档支持统计与端点映射的离线复核。历史外部原件的逐项验证和完整训练重跑还需上述本地依赖与原数据访问权限。

## 3. 离线复核与归档提取

在独立报告副本中操作，保留正式交付目录与原有 claim 文件。主实验按配置组合分为 39 个 `archives/<profile>__<arm_variant>.tar.zst`，保留所有成功和失败 attempt 的原始标量 JSON 与执行日志。另有 `archives/dispatch.events.jsonl.zst` 保存原调度事件，以及 `archives/rejected_inventory_1.tar.zst` 保存第一次被拒绝的清单 CSV 和 manifest。补充实际运行文件与 CSV 直接位于 `epoch_extension/`。

在完整副本的 R 根目录验证 SHA 后，按需要解压。下例还原 A5 原轨迹、原调度日志与被拒绝清单。提取其它配置归档使用同一方法，提取目标目录须为空或尚未包含相应文件。

```bash
cd /path/to/isolated/report/26-12-20
sha256sum -c archives/SHA256SUMS
zstd -dc archives/KR_R5__A5_BASE.tar.zst | tar -tf -
zstd -dc archives/KR_R5__A5_BASE.tar.zst | tar -xf -
zstd -dc archives/dispatch.events.jsonl.zst > runs/dispatch.events.jsonl
zstd -dc archives/rejected_inventory_1.tar.zst | tar -xf -
```

归档内部保持原相对路径，例如 `runs/KR_R5/A5_BASE/s2022/attempt1/epoch_001.json`。单轨迹收据与完整日志分别对应 `run_manifest.json`、`validation_frozen.json`、逐轮 `epoch_*.json`、`_SUCCESS.json`、`FAILED.json`，以及根目录 `RUNNER_DISPATCH.log` 和 `runs/supervision_status.json`。被拒绝清单恢复至 `epoch_extension/inventory_attempt1/`，供审查原碰撞及修复证据时使用。主调度原始事件解压后的 SHA-256 为 `8db7823ce8037f5c1c248561e786a410e8e68721d27bc7139f8cf824a9a72396`。完整原始执行摘要、其余文件 SHA 与失败重试明细见 [RUNNER_REPORT.md](RUNNER_REPORT.md)。

### 主实验表格、分析与图

所有主表位于 `tables/`。以 `TABLE_MANIFEST.json` 的列名、行数、文件名及 SHA-256 核验表及分片，并核对 `availability.json`、`diagnostic_panels.json`。主运行完成后的 manifest 文件 SHA-256 为 `36ca4ab502ee79f177ba257ba0c41c42d5450d27c86dc670888d54f9db7afce4`。

| 表格 | 核对内容 |
|---|---|
| `roster.csv`、`validation_epochs.csv`、`validation_selected.csv`、`test_selected.csv` | 195 条注册轨迹、29,250 轮次读出、各 585 个冻结选点和正式端点 |
| `hpo_ranking.csv`、`selected_summary.csv`、`paired_seed.csv`、`paired_summary.csv`、`factorial_seed.csv`、`factorial_summary.csv` | Validation 调参排序、逐 seed 配对与因子效应 |
| `domain_attributes.csv`、`epoch_stage.csv.gz`、`trajectory_costs.csv`、`train_dose.csv.gz` | 域支持、标签数、训练阶段、耗时与实际扰动剂量 |
| `direction_components.csv.gz`、`direction_quality.part000.csv.gz` 至 `direction_quality.part003.csv.gz`、`task_direction.csv.gz`、`direction_pairwise.csv.gz` | 5,750 个诊断 epoch 的固定面板、方向与任务诊断、原生及等半径口径 |

在报告副本根目录使用已验证环境的 Python、pandas、NumPy、matplotlib 重算汇总和两张图。两脚本均以自身路径定位输入表，校验相关 SHA 后写入自身目录。绘图需要 `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`。

```bash
PY=/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python
"$PY" -B analysis/summarize.py
"$PY" -B figures/plot_main.py
```

`analysis/` 生成逐 seed、阶段均值、同 epoch 配对变化、方向和剂量的 gzip CSV。`figures/` 生成 `main_macro_validation_test.png` 与 `main_test_cell_traffic.png`。脚本从已有指标导出，评价使用原正式保存的标量。

### 补充表格

| ER 文件 | 核对内容 |
|---|---|
| `inventory.csv`、`trigger_manifest.json`、`inventory_review.*` | 2,778 条原端点记录、2,545 个唯一键、233 条真实引用、24 个合资格任务 |
| `extension_path.csv`、`attempt_cost.csv`、`prefix_parity.csv` | 原 cap、调度 horizon、实际 cap、末轮、选点、复跑成本及原前缀比较 |
| `validation_epochs.csv`、`epoch_routes.csv`、`native_stages.csv`、`attempt_events.csv` 及 `historical_` 前缀的四张对应表 | 原前缀与新 attempt 的逐 epoch、route、原生阶段及实际事件 |
| `validation_selected.csv`、`selected_summary.csv`、`paired_seed.csv`、`paired_summary.csv`、`test_selected.csv` | 原端点、扩展端点、原未触发 seed 及完整正式五 seed 面板 |

补充的逐键原始运行数据位于 `ER/runs/<key>/attempt_<N>/`，包括 `FIT_COMPLETE.json` 或 `RESULT.json`、`prefix_parity.json`、`events.jsonl`。实际路径以 `ER/runs/extension_path.json` 为准。以最终 manifest、独立审查、`VALIDATION_SELECTION_FROZEN.json` 与 `RAM_READBACK.json` 汇合接受的 24 键，以正式评价收据及 availability 核验正式端点。13 条正式扩展与其余 57 个未触发原正式端点组成 EXP088 的 70 端点面板。探索和逐域扩展为 Validation-only。

### 指标口径

按实际表头的 profile/model、dataset、config/arm、seed、readout、split、epoch 等键连接对应行，通过 state/source/freeze/receipt 字段连接注册与选点收据。Macro 是六格等权，Traffic 是按样本数加权的格指标，Pooled 使用原 evaluator 的 pooled 指标。AUC 与 LogLoss 独立比较。五 seed 汇总使用样本标准差与 df=4 的 95% 双侧配对 t 区间（均值 ± 2.7764451051977987 × SD/√5），配对 AUC 正差与 LogLoss 负差为胜。单 seed 探索及域诊断保留原 scope。正式端点身份与每轮原始指标的完整外部溯源还需 §2 的历史证据，`test_seed_metrics.csv` 的 `endpoint_id` 与 canonical receipt 路径用于连接原基线标量。

补充 EXP088 的 70 个正式端点在历史及扩展 Validation/Test 表中，`state_hash` 可表示有序 route SHA 列表，也可表示 `inventory.state_id()` 生成的聚合 SHA。跨表连接时，对 JSON 列表值计算 `hashlib.sha256(json.dumps(json.loads(field), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()`，单一原 SHA 字符串保持原值。按此口径，历史、前缀和扩展的相应身份通过逐阶段 70/70 独立核对。

## 4. 完整环境重跑的依赖与原执行记录

完整重跑应在独立主机或隔离的文件系统路径命名空间恢复 W/P/S/B、数据、环境及原历史只读证据。原入口含绝对路径、运行目录锁和一次性评价门，本报告中的正式冻结、claim 和 RAM 读回记录均为历史证据。新训练必须另行获准，并使用独立空输出目录、注册身份及监督过程。独立重跑的评价权限由相应授权和冻结协议管理。表及图的复核使用 §3，无需启动训练或 Test 推理。

原环境为 Python 3.13.5、PyTorch 2.9.0+cu126、CUDA 12.6、cuDNN 91002、驱动 570.144，FP32。两张 RTX 3090 各有 24,576 MiB 显存、350 W 功耗上限、实测 24,135 MiB CUDA-usable memory。`requirements-phase0-3.lock` SHA-256 为 `5ca1c78d5a1f58636eb3a23b51fd2dbd550c9b2619b9fd918882d622070ebb13`。

| 阶段 | 原 Conda clone 解释器（运行用 `-B`） | 工作目录（相对 W） | PYTHONPATH 顺序 |
|---|---|---|---|
| 主实验 | `/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python` | `experiments/va_hat_20261220/examples` | S:P:W |
| 补充 | `/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python` | `experiments/va_hat_epoch_20261221/examples` | B:W:P |

主 Conda clone 原自 `/home_new/xzf/envs/miniconda3/envs/phase0-3-env`，补充 clone 自主实验环境。原主 clone 源路径在撰写复现初稿时已不可见，完整重建需要恢复相同包集合，并比对原 `conda-meta/history`、lock 与注册 runtime。补充还核对原 `/home_new/xzf/envs/published_models_20261215/phase0-3-env/lib/python3.13/site-packages` 的 `*.dist-info` 版本及原 backend receipt。原运行固定 OPENBLAS、OMP、MKL、NUMEXPR 线程数为 1（主阶段），各自从 examples 目录导入 pin 对应源文件。准备检查及 PASS 记录见两阶段的 coder 报告与独立实现审查，包括主实验 `check_algorithm`、`check_ops`、`check_tables` 和补充 `check_inventory.py`、`check_models.py`、`check_tables.py`、`check_ops`。原 `inventory.py --output ... --require-current` 对主 195 条完成证据、历史来源及真实完成末轮认证，最终独立审查绑定其 SHA。

两阶段导表入口可读取现有标量收据并重建表，需先恢复原路径依赖、完整归档及对应冻结证据。主实验 `build_tables` 的 `--validation-only` 生成 Validation-only 表，完整导表以已存在正式评价收据为输入。补充 `build_tables.py --require-complete` 导出 Validation，`--include-test --require-complete` 使用已存在正式评价标量补全最终表，`--report` 与 `--manifest` 可指定审定副本。导表输出会更新相应文件，因此仅在独立副本中使用。本地完整数据提供原始训练/验证与测试角色的访问能力，离线表复核只使用已交付文件。

### 主实验实际执行

原前台 `experiments.va_hat_20261220.dispatch` 从 2026-12-20 12:29:54 UTC 开始，至 2026-12-21 04:38:33 UTC 完成。具体启动参数、日志与导表命令见 [RUNNER_REPORT.md](RUNNER_REPORT.md)。

| Profile | 配置数/seed | 轨迹数 | Train batch | Eval batch | 每轮更新次数 | LR | WD | Dropout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KR_R5 | 17 | 85 | 1024 | 40960 | 1960 | .001 | .00001 | .3 |
| ML_A00 | 17 | 85 | 40960 | 40960 | 20 | .01 | .0001 | 0 |
| ML_7R | 5 | 25 | 1024 | 40960 | 782 | .001 | .0001 | .3 |

前两个 profile 使用 A0–A8 BASE，另含 A1、A2、A4、A5 各 EPS_UP 与 LAM_UP。ML_7R 使用 A2–A6 BASE。所有配置保持 50 epochs，具体参数、历史核、训练/评价 batch、每 seed 初始化及顺序身份保存在注册文件。206 次启动中有 11 次 OOM 失败、195 条完成轨迹，所有失败键恢复。全量 9,750 轮和 585 选中 RAM 状态通过核验后于 04:32:50 UTC 发布主冻结，规范 hash 为 `e76e7e160a6cd309c335a8b5b89619373713ed8ff68d952fae52862131013d83`。正式一次性评价共 585 个逻辑端点，其中 530 次新推理、45 个 A5 精确历史复用及 10 个 A8 同状态 alias。选中模型在 live supervisor RAM 内，通过匿名管道传输并验证 hash。归档保存标量、日志和 identity，模型权重与 optimizer checkpoint 文件数为 0，RAM 状态无法由标量文件恢复。

### 补充实际范围与预算

原清点通过核对每条完整曲线、最早严格最佳 b、真实末轮 L 与 cap C 区分 P（patience 机制）、V（固定预算内选择最佳点）、F（固定阶段端点）。首次清点的跨模型 key 碰撞经 `d072fdf8727b0c2deafc8c22226b31bf9d1aad2a` 修复及独立复审，14,926 项来源证据保持相同 SHA。最终清单 PASS，覆盖 P 575、V 1291、F 912 条，所有读出按独立身份检查。2026-12-21 07:04:02 UTC 用户确认只对 P 且 b=L=C 的独立选点执行延长，V/F 完整审计并保留原结果。首次预算沿原审核方案增加 50（10→60、20→70、50→100），原初态重放，保留原 patience、min epochs、学习率与调度 horizon（MPT-Rec 的 GRL 分母固定为 10）。24 项包括 13 正式、3 探索、8 逐域，其中 MMoE KR/S/d2 seed2023 直接复用原 64 轮完整曲线（b=r=54，H=64）。其余 23 项实际重放。

两阶段原调度逐卡独立依据当前总显存及总功耗各低于 85%、当前主机 RAM 低于 90% 允许下一 worker，启动和首次 allocation 后重采样。实际 OOM 后额外检查实测 CUDA-usable 物理容量及完整进程 residency，失败重试保持原配置和 batch。此前 8 GiB 上限已取消。自 2026-12-21 07:05:34 UTC 起，各卡增加本会话所属 live PID 的总显存 residency 上限 10 GiB（10240 MiB），由前台监督者实际追踪，外部进程纳入原全卡当前用量和物理容量检查。已 pin 的补充代码早于该资源指令与后续预算修订，新增资源条件由当时的前台监督执行。

2026-12-21 07:14:12 UTC 前瞻性修订下一预算规则：完整末轮仍为最佳且 b=L=C≤500 时，下一 cap 为 2C。若 b=L=C>500，则记录残余边界并结束延长。合法内点 b<L 直接接受，失败按同 cap 技术处置。修订时唯一未决任务为已于 07:12:15 UTC 启动的 ML MPT-Rec 探索 seed2022 / LR=.0001 / cap410。该次运行于 07:29:18 UTC 完成，b=365、L=368（patience），为内点。因此修订的翻倍分支未触发，未发生 820 轮重跑、正式状态重建或新增软件实现。原 pin 的入口仍实现 +50 规则。条件性新实现与过渡审查的设计保存在 [BUDGET_AMENDMENT.md](epoch_extension/BUDGET_AMENDMENT.md)。

补充记录 35 次成功 attempt，其中 34 次实际训练、1 次 CPU 原曲线复用，24 个最终任务均接受内点选择。于 2026-12-21 07:29:21 UTC 发布补充 Validation 冻结（文件 SHA-256 见 §1），正式端点按既有独占授权、RAM 读回与原角色约束使用原一次性评价协议。探索与逐域任务只包含 Validation 过程数据。实际路径、prefix 与停止时点按 `ER/runs/extension_path.json`、各 attempt 原始收据和 `ER/RUNNER_DISPATCH.log` 核对。
