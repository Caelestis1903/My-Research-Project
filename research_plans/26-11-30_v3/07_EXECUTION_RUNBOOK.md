# 07｜Codex执行、调度与恢复

## 1. 执行入口与工作边界

从 [00_README.md](00_README.md) 开始，按01→02→03→04→05→06→08→09读取；机器清单为 `protocol.json`、`experiment_matrix.json`、`task_checklist.json`。本次交付是规划包；当用户在Codex中要求执行本方案后，连续完成设计落实、实现、独立审查、规定训练、分析、报告及上下文更新。最终Test依用户上传提示词的明确要求，留在freeze和授权之后。除此之外，正常可逆实现和已列实验不逐阶段重复请求确认。

本轮只研究CCT及直接相关对照，不启动旧11月循环计划、不复活已停止的后台driver、不继承旧Cycle编号。当前会话的主agent负责调控；实现与review由不同的新子agent完成，RUN为本会话监督的机械训练进程。代码实现者不能自批PASS。所有非机械子agent按仓库当前要求使用与主agent一致的模型、独立上下文和明确文件交接。

## 2. 预检与来源锁定

本包基于main `c438e2153d057f233d04a5ebe236ef861f7a0219`。执行时读取当前main的01、02及必要03，比较本包的source lock。只将会改变协议、模型计算图或数据身份的变化列入 `SOURCE_DELTA_REVIEW.md`；普通其他文档更新不阻塞。

预检依次完成：

1. 读取当前 `AGENTS.md`、`start.md`；以用户本轮CCT指令为当前任务，旧停止/循环指令按原历史范围解释。保持04人类综述文件的AI禁止读取规则。
2. 使用 `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python`，核验Python/PyTorch/CUDA和 `requirements-phase0-3.lock`。不更换全局环境；正式模型FP32、无AMP/TF32。
3. 核对GPU实时可见性、显存/功率、host RAM和现有stop控制。新建独立run namespace，不覆盖已有训练与日志。
4. 核对原CSV与train/validation cache身份；ML `/home_new/xzf/datasets/ml-1m/ml-1m.csv`，KR `/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv`。缓存缺失则按已核验train-only流程重建，不以旧失效路径替代。
5. 冻结raw logits、自然BCE、R schema、pair stream、参数manifest与EMA规则。输出 `SOURCE_AUDIT.json`、`DATA_AUDIT.json`、`PARAMETER_MANIFEST.json`、`RNG_MANIFEST.json`。
6. 恢复正式基线adapter。当前main的统一基线报告明确仅归档文字，HG/AutoIFS历史实现没有随报告一并归档；先核对当前服务器已存在的原实现与manifest，缺失则按10锁定的官方源码和03的adapter要求恢复。用当前人口重建并重新训练时标 `RECONSTRUCTION_NOT_EXACT`，旧Test值只作历史参考。此项与CCT实现并行，不阻塞可独立运行的CCT核心臂。

## 3. 必须实现的CLI契约

以下命令是本轮新模块必须提供的接口；本计划交付时不宣称这些runner已经存在。实现者在S1把接口连到当前训练框架，reviewer核对其行为与03/04一致。所有产物路径由study_id固定，不要求执行者临场设计命令。

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli audit --plan research_plans/26-11-30_v3 --output artifacts/cct_20261130_v3

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli check --unit-only

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli roster --plan research_plans/26-11-30_v3 --mode dev --output artifacts/cct_20261130_v3/DEV_ROSTER.json

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli run --artifacts artifacts/cct_20261130_v3 --roster artifacts/cct_20261130_v3/DEV_ROSTER.json --supervised

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli select-hparams --artifacts artifacts/cct_20261130_v3

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli roster --plan research_plans/26-11-30_v3 --mode formal --output artifacts/cct_20261130_v3/FORMAL_ROSTER.json

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli run --artifacts artifacts/cct_20261130_v3 --roster artifacts/cct_20261130_v3/FORMAL_ROSTER.json --supervised

/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli analyze --artifacts artifacts/cct_20261130_v3 --split validation --output research_reports/cct_20261130_v3
```

`roster`自动按05的依赖分批展开；尚未产生HPO_SELECTION时不能把selector当字符串传训练。每次只派发已具备source/data/config/review/RAM命名空间与容量条件的job。review通过后可无人工确认推进阶段。禁止 `tmux/nohup/systemd` 或独立 `codex exec` 建立无人监督的AI研究会话。

## 4. 六阶段任务和完成标准

| 阶段 | 本阶段工作 | 完成标准 | 结果不佳时如何处理 |
|---|---|---|---|
| S1 | 原始CCT、严格PAIR、历史control、数据/状态接口，独立review | 公式1–6逐项对照、03关键测试全通过、review阻塞项清零 | 修数学/实现错误，不用预训练性能作为放行条件 |
| S2 | 开发冻结；C00–C07/B01/B02完整五seed | 两数据主表、六格与selected状态收据、完整50轮 | 完成核心，不因单seed或E10不佳取消其他seed |
| S3 | M00–M10和competitive臂 | 历史信息/形式分别有匹配表、成本和剂量 | 按08选择更合理历史用法，保留原法完整结果 |
| S4 | H01–H03、H10–H13、P01–P05 | 粒度、来源池和参数作用结果，H20门判定 | 若共享细粒度无益则选简单组织，不否定已完成其他层证据 |
| S5 | G00/G01，必要G10/G11，最多8种已支持F组合 | 完整因子表、明确final candidate/hash | 未达候选门则结束方法扩张并写完整结果 |
| S6 | S01–S07，必要matched-M和跨骨干；最终freeze | 原始方案全表、最终候选/消融清单、权限状态 | Test未授权时交付Validation完整报告及可执行Test清单 |

所有必做版本与按门已触发扩展进入task ledger。只允许三种提前中止：用户stop、具体技术故障、已明确条件扩展未触发。技术故障是PAUSED/FAILED_TECHNICAL，不能写成科学NO_GO。逐seed缺项必须补齐或明确无法执行的实质原因，不用剩余seed平均冒充五seed。

## 5. RAM checkpoint与长任务恢复

当前 `start.md` 第14条禁止落盘模型/检查点；本方案沿用EXP083的named RAM journal：`multiprocessing.shared_memory.SharedMemory(track=False)` 位于 `/dev/shm`，通过名称、generation、attempt、字节hash和解码state hash验收。训练快照包括model/Adam/EMA、CCT四矩/计数、replay bank、projection identity、RNG、data cursor、best-online与best-EMA、统计累积状态。磁盘只写metadata/readback收据、配置、指标、代码、报告，不写模型tensor、optimizer tensor或训练状态pickle。

每epoch结束和用户安全停止边界提交RAM快照、立即读回校验；S1测试在非epoch边界恢复一段连续若干步以验证状态完整性，正式调度可采用已有epoch事务边界。best Online/EMA独立保留；不需要每方法50个模型常驻。原始/主要对照保留06所需的诊断锚及必要前态，重放验证后释放不再需要的中间锚。

writer进程退出不等于named RAM segment丢失；已有journal明确支持与writer寿命独立的恢复。恢复入口实际读 `_read_packet` 并核对hash，从最近有效快照继续，不跳过/重复历史事件。只有segment不存在、损坏或身份不符时，日志才不能恢复训练，需要按冻结协议精确重建。`Journal.complete`完成后删除不需要的epoch包，保留选中Online/EMA compact packets与metadata；等待Test授权无需新启detached AI或永久guardian。每次Test前重新读回验收，不能把freeze时曾通过的收据当作当前可读证明。内存不足先释放已完成非候选诊断状态、降低新worker派发，再考虑精确重建；不偷存磁盘checkpoint。

## 6. 调度与资源账本

每张GPU单独判断：当前实测显存占用<85%、当前实测功率<85%上限，同时host RAM<90%，即可在该卡尝试下一个worker；无需两卡同时满足，也不设固定worker数上限。每次启动/分配后重新采样。真实OOM后按仓库规则额外核实实际CUDA可用容量与完整进程驻留，不能把batch40960悄悄调小。

先为各计算类型在真实完整batch做一段吞吐测量：clean、CCT、replay、Gaussian+CCT、A21、HyperGate、AutoIFS各记录训练、验证、solve、projection、bank和诊断分项秒数；不把这段数据作为选参。投影列缓存和历史矩在CPU/GPU间的安排以03为准，记录固定实现。

42个核心版本中40个为M3oE训练变体：每版本两数据五seed共17,250次更新，合计690,000次。两发表模型采用各自原batch和AutoIFS search阶段，不能套M3oE步数估成本。按已归档配置估算，HG两数据五seed为685,500批次，AutoIFS search10+reuse50为205,800批次，后者search有双optimizer调用。实际采用的baseline roster重新计算并记录。

核心名义最终训练epoch为21,000，AutoIFS额外search为100；不等于所有版本同FLOPs。开发最大基本预算84槽，强替代开发最多752槽，修订开发最多8结构×2数据×2seed=32槽（若追加同等强度搜索按05先登记）。competitive正式最多130槽、条件H20/G10–11/matched-M/跨骨干/F阶段另列。精确复用、K/M敏感性alias与未触发项从实际派发预算扣除。

输出 `BUDGET_LEDGER.json`：planned_slots、unique_config_count、reused_completed、new_started、new_completed、failed_attempts、gpu_hours、cpu_hours、train_eval_seconds、diag_seconds、peak_gpu/host_bytes。根据实测更新预计完成时间，不凭理论矩阵规模给出小时承诺。

## 7. Test执行关口

Test关口来自用户上传提示词第九节“算法、超参数和评价协议冻结并获得授权后进行”。本方案将该要求实现为独立 `evaluate-test` 命令：读取FINAL_TEST_ROSTER、freeze hashes、选中RAM state readback以及用户授权收据；缺一项不创建Test loader。

在用户尚未授权时，状态写 `VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION`，交付完整Validation结论与明确已冻结清单。获得授权只运行该清单，保持同一模型与选点；不能用Test结果重新HPO。模型RAM遗失需在Test访问前先精确重建并核验Validation身份。历史公开Test数值只在历史背景表登记，不计本轮Test访问。

实现以下独立入口；`TEST_AUTHORIZATION.json`仅由实际用户授权生成，保存授权消息引用、时间和绑定的freeze hash，不能由runner自授：

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.cli evaluate-test --artifacts artifacts/cct_20261130_v3 --roster artifacts/cct_20261130_v3/FINAL_TEST_ROSTER.json --freeze artifacts/cct_20261130_v3/VALIDATION_FREEZE.json --authorization artifacts/cct_20261130_v3/TEST_AUTHORIZATION.json --output research_reports/cct_20261130_v3
```

## 8. 最终提交

规划包按用户指定路径保存；未来实验代码、分析与数据日志以本次执行工作分支提交，先明确工作树/分支身份，不覆写别的实验。提交包含完整结果、元数据、表格与源锁；不包含模型权重、raw用户数据、密钥或临时缓存。按09更新当前01/02/03，给人类综述生成追加材料并按只写规则处理。完成后提供真实commit、状态、未触发项和下一步，不将planned条目改写为已成功训练。
