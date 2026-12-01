# 07｜执行、调度与恢复手册（精简版）

## 0. 执行代理（Codex/GPT）工作流与反过度防御约束（硬性规范）

本方案与代码已完成精简与静态校验，交付给执行代理（Codex/GPT）的目标非常明确：**尽快验证 CCT 实现正确性、跑完预注册的 5-seed 实验，并基于真实 AUC/LogLoss 数据撰写清晰结论报告**。为防止执行过程中再次陷入“反复自我审查、不断加锁加测试加诊断”的过度防御陷阱，执行代理必须严格遵守以下工作流：

### 0.1 标准执行路径（直奔运行，禁止开跑前自我加戏）

1. **只读核验 → 直接上机**：按第 2–3 节复制代码包、跑 `audit`、`check --unit-only` 与两数据 1-epoch 冒烟；全部通过后**立即启动 `run --advance`**，不得在开跑前发起额外的“全仓代码审查”“规范加固”或“防御性测试补全”轮次。
2. **分阶段推进**：默认先完成 **S2（主性能 5-seed）** 并向用户汇报核心 AUC/LogLoss 结果，再按指令推进 S3–S6；未获用户明确授权前不触碰 Test。
3. **一次性收口报告**：运行 `analyze` 生成表后直接撰写 `FINAL_REPORT.md`，不自行发明额外表格或审计附录。

### 0.2 改代码前的“三问准入闸门”

运行期间如需修改任何 `.py` / `.json` / `.md` 文件，必须先逐项自检；**只要有一项为“否”，一律禁止修改**：

1. **是否针对已实际复现的报错？**（必须有具体 Traceback、数值异常或错误指标，禁止基于“以防万一 / 理论上可能出现”主动改代码。）
2. **不改是否会阻塞运行或改变 AUC/LogLoss 结论？**（纯粹的代码洁癖、额外溯源字段、跨目录哈希校验或文案一致性调整均不满足。）
3. **能否用最小局部补丁解决？**（优先在报错函数内做局部修复，不新增模块/文件、不新增 CLI 参数、不重构未出错的调用链。）

### 0.3 明确禁止复活的过度防御项（硬红线）

- **禁止扩大训练范围**：不得恢复 `H10–H13/H20`、`P01–P05`、`S06/S07`、基线 16 点技术 HPO；不得为 `M00/M01/M02/M05/M07/M08` 新增 HPO 网格；不得私自增加 seed 数或超参网格点。
- **禁止恢复重型诊断**：不得恢复 L2 Adam shadow counterfactual、参数组 leave-one-out、JVP、`SELECTED_PRESTEP_L2`、`relationship_probe`、奇偶半样本矩、谱分解或 Parquet 机制表（仅保留现有流式标量 + `M02` 5 锚 `autograd.grad` 探针）。
- **禁止加重工程治理锁**：不得给 `selection_hash` 加回 `.py` 源码字节 stale 硬锁，不得给 `execution_source()` 加回历史父目录缺失即崩溃的硬锁，不得新增额外冻结 JSON / 溯源 CSV，也不得向 `validate_plan.py` 追加冗长文案断言。
- **禁止“修一个小错顺手大改”**：真实报错修完后，只跑对应最小验证确认报错消失，立刻恢复训练，不得趁机重写调度、选参或报表模块。

### 0.4 实验报告撰写纪律

- 报告以 **Validation/Test 的 5-seed selected Macro AUC、同点 LogLoss、95% CI 与六格保护**为中心，直接回答“CCT 实现是否正确、相比 `C00/C01/C02/C03/C07/B01/B02` 及 `M03/M04/M06` 是否真的提点、提升来自哪里”。
- 保留真实负结果、零点最优与技术记录；不把篇幅浪费在“工程护栏清单”“审计自证”或假设性风险长篇附录上。

## 1. 执行入口与边界

从 [00_README.md](00_README.md) 与 [implementation/README.md](implementation/README.md) 开始；机器清单为 `protocol.json`、`experiment_matrix.json`、`task_checklist.json`。本轮只研究 CCT 及直接相关对照，由当前会话监督训练。最终 Test 留在 Validation 冻结和用户明确授权之后执行。

## 2. 预检与环境

1. 将 `research_plans/26-11-30_v3/implementation/experiments/cct_20261130_v3` 复制到仓库 `experiments/cct_20261130_v3/`。
2. 核对数据文件：ML `/home_new/xzf/datasets/ml-1m/ml-1m.csv`，KR `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`；正式模型 FP32、无 AMP/TF32。
3. 执行 `audit` 生成 `SOURCE_AUDIT.json`、`DATA_AUDIT.json`、`PARAMETER_MANIFEST.json`、`RNG_MANIFEST.json`。源码身份对实际导入的本地依赖计算内容 SHA-256，并单列 Git HEAD 作溯源；HEAD 不代替工作树内容哈希。

## 3. CLI 命令合同

统一入口为 `python -m experiments.cct_20261130_v3.cli`（需要资源调度时使用 `python -m experiments.cct_20261130_v3.scheduling`）。审核完成后，`run --advance` 从 S2 顺序推进，默认停在 S2；`--through-stage` 允许2至6，后续阶段必须等前置阶段完成。

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli audit --plan research_plans/26-11-30_v3 --output artifacts/cct_20261130_v3

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --unit-only

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --dataset movielens --seed 2022 --train-epochs 1 --validation-only
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --dataset kuairand --seed 2022 --train-epochs 1 --validation-only

# Default: run the sequential plan through S2.
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli run --plan research_plans/26-11-30_v3 --artifacts artifacts/cct_20261130_v3 --advance --supervised

# Full planned run through S6.
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli run --plan research_plans/26-11-30_v3 --artifacts artifacts/cct_20261130_v3 --advance --through-stage 6 --supervised

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli analyze --artifacts artifacts/cct_20261130_v3 --split validation --output research_reports/cct_20261130_v3
```

## 4. 六阶段任务与完成标准

| 阶段 | 本阶段工作 | 完成标准 |
|---|---|---|
| S1 | 数据/投影审计、核心单元测试（含 $p/q$ 等价与读旧写新）、单轮 Validation 冒烟 | `check --unit-only` 与两数据 1-epoch 冒烟全通过 |
| S2 | 分轮 PAIR/CCT 开发冻结；`C00–C07`、`B01/B02` 完整五 seed | 两数据主表、六格与selected指标；S2是主性能决策锚点。命令默认停此，继续阶段由 `--through-stage` 显式指定 |
| S3 | `M00–M10` matched + `C05/C06/M03/M04/M06` 同形状强度搜索与选中项 | 区分历史内容、传输方向与替代用法的 AUC/LogLoss；M02最多5个锚点记录梯度对照 |
| S4 | 原生四粒度 `H01–H03` vs `C05` | 依据 AUC/LogLoss 与成本选择最优粒度 |
| S5 | `G00/G01` 组合与交互；条件修订 `F00/F01` | 产出最终候选结构与因子表 |
| S6 | `S01–S05` 敏感性、条件跨骨干与最终冻结 | 输出 Validation 报告与可执行 Test 清单 |

## 5. Named RAM 断点恢复

遵循不落盘模型权重规则，沿用 `multiprocessing.shared_memory.SharedMemory(track=False)`（位于 `/dev/shm`）按 epoch 提交状态快照，校验字节 hash 与解码 digest；磁盘仅存指标、配置和元数据。训练完成后自动释放各 epoch 中间快照，仅保留 Online/EMA 各自选中的 compact 模型用于最终 Test 评价。

`selection_hash` 仅作为已注册选参配置的溯源摘要写入冻结与 roster，不因选参代码微调强制判旧冻结 stale。`RUN_INDEX.json` 与旧轨迹保留，只要训练来源内容、数据及物理配置身份（`source_hash/run_id`）完全相同即可复用；实际训练源码变化会自然产生新的 `source_hash/run_id`。

## 6. 调度与精简预算核算

每张 GPU 独立准入：当前实测显存占用 `<85%`、功率 `<85%`、host RAM `<90%`、单卡学习进程驻留 `<8 GiB`（`scheduling` 入口同时限制每卡最多 3 个 worker）。发生真实 OOM 后自动进入隔离容量测量，不私自减小 batch。

计划预算（均为名义上限；精确别名只减少物理训练成本，不减少逻辑配对槽）：
- 核心 31 版本（29 个 M3oE 变体 + 2 个发表基线）= **310 正式槽**（M3oE 共 500,250 次更新）；
- 原始 PAIR/CCT 开发上限 **84 槽**；
- 五个竞争家族（`C05/C06/M03/M04/M06`）单维强度扫描开发上限 **120 槽**，正式上限 **50 槽**；
- 条件正式扩展（`G10/G11`、`S03/S04_PAIR`、`F00/F01`、`X00–X07`）上限 **140 槽**，修订开发上限 **32 槽**。
- 基础上限 **564 槽** = 核心310 + 原始开发84 + 竞争开发120 + 竞争正式50；条件正式和修订开发另计。精确相同身份按 `run_id` 复用，但每个方法/家族/配置逻辑槽、别名和配对均保留；实际完成数与耗时写入 `BUDGET_LEDGER.json`。

## 7. Test 执行关口

Test 默认封存；Validation 冻结并写入 `VALIDATION_FREEZE.json`、`FINAL_TEST_ROSTER.json`，且收到用户明确授权（生成 `TEST_AUTHORIZATION.json`，含 `study_id`、`freeze_hash`、`authorization_id`、`test_authorized: true`）后，一次性执行：

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli evaluate-test --artifacts artifacts/cct_20261130_v3 --roster artifacts/cct_20261130_v3/FINAL_TEST_ROSTER.json --freeze artifacts/cct_20261130_v3/VALIDATION_FREEZE.json --authorization artifacts/cct_20261130_v3/TEST_AUTHORIZATION.json --output research_reports/cct_20261130_v3
```
