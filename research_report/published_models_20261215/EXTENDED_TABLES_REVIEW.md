# EXP088 扩展基线表 · REVIEW REPORT

**最新结论为 PASS**（2026-12-16）。SDSP 冻结状态缺口已修复。 [复审记录](#7-复审)

## 1. 验收结论

**FAIL**。SDSP 的 seed 2022 端点核验缺少与配置冻结文件中候选模型状态的比对。其余发布、配对和成本核验按设计通过。审查版本的 `tables.py` SHA-256 为 `efebb4519eaf7e522ff65071f174660d4e6a50b0a1df5bbba645011599213924`。

## 2. 逐项核验

| 设计要求 | 独立核验结果 |
| --- | --- |
| §3、§7 名单和覆盖 | 默认顺序为 MGOE、MMFI、MPT-Rec、STEM，扩展顺序固定为 HiNet、SDSP、AREAD。两个 CLI 入口均支持重复指定 `--include-extra`。已开始却省略、显式纳入后仅齐一个数据集均被拒绝。空 attempt 目录和锁文件通过，增加运行凭证后同一目录触发检查。正式目录的缺键错误列出 KuaiRand 的 MGOE seed 2025 和 MMFI seeds 2022–2026，临时发布目录未创建。 [名单与覆盖](tables.py#L685) |
| §4–5 EXP068 固定来源 | 本地历史 CSV 的 Git blob 与固定提交 `c8675ae2923c15b6965884b140b5b646690cd95e` 中的 `a3d7aa3e2035f0b7ff55406e260fc59c880ba254` 一致。两个数据集、11 个组合、五个 seed 的 110 个 `selected/test` 端点均与固定 CSV 的端点 ID 和性能数值一致。 [历史读取](tables.py#L146) |
| §4–5 EXP088 授权与选点 | 逐一核验了当时已有的 34 个正式端点。核对正式 `COMPLETE` 的 `test.metrics`、固定人口、源文件摘要、配置和授权文件哈希、选中 epoch、路由更新步数，以及授权后匹配的完成事件。复现实测拒绝错误角色、改动的授权指纹、重复授权文件和发生在授权后的 Validation。SDSP 冻结候选状态比对见第 3 节。 [端点读取](tables.py#L270) |
| §5、§7 五张性能表 | 四张主表按逐 seed、主表、逐 seed 配对、配对汇总排列，默认模型为 150／210／1,680／336 行，追加 HiNet 为 160／224／2,100／420 行，全量为 180／252／2,940／588 行。五张 CSV 均为 `role=test`。重算六格等权 Macro、全量主表的均值与样本 SD、配对差值和 95% Student t 区间及胜数。逐项回连双方端点 ID，并对固定历史文件重算 MGOE 的全部 1,120 个补充差值，八个参照各 140 行，同一 arm 的两个 estimator 各自对应原始 ID。 [配对与汇总](tables.py#L581) · [最终导出](tables.py#L828) |
| §7、§10 暂存与旧入口 | 临时夹具交换扩展参数顺序后，生成文件逐字节一致。拒绝输入保留已有临时交付。默认四张既有性能 CSV 和十张审计 CSV 与改动前版本逐字节一致。 [暂存及发布](tables.py#L796) |
| §7 SDSP 成本和路由 | 原生 CPU 工程 fixture 生成的真实 runner 凭证通过读取和成本核验。两任务模型分别贡献参数及训练成本。Warmup 与 search 覆盖整个 fit，两组聚合后与 fit 时间、行数、标签数和更新数对账。验证后 refresh 从每路取一次。阶段篡改触发审计拒绝。 [模型计账](../../experiments/published_models_20261215/SDSP/native.py#L225) · [导出计账](tables.py#L462) |
| §7 AREAD 成本和路由 | 原生 CPU 工程 fixture 生成的真实 runner 凭证覆盖六种原生阶段及两个 LR fit。补充账目验证首个实际 fit 胜出和弃用两种情况。共享物品身份工时仅归首个实际 fit，预处理成本使用扣除后的总额，后续 seed 的额外 fit 为零。原生阶段对账使用路由 Validation、fit 和最终三份摘要。外层更新、原生更新及两者合计各有字段。五 seed 阶段时间和计数可加，内存峰值取最大值。 [模型计账](../../experiments/published_models_20261215/AREAD/run.py#L130) · [导出计账](tables.py#L490) |

实现改动集中于已有标量凭证的读取、校验与汇总。训练张量、掩码计算、梯度路径和优化器调用沿用原实现。

## 3. 实现偏差

**MAJOR · SDSP 的 seed 2022 冻结候选状态可以被绕过。** SDSP 将两个候选的 `selected_state_sha256` 写入 `CONFIGURATION_FROZEN.json.candidates`，并在 replay 时按候选顺序比对。导出器只比对配置中的 LR、最好 epoch、Validation 指标，以及后续 fit 与 seal 之间的状态。冻结文件与实际 Test 状态不一致时，后续凭证内部一致就会通过。 [SDSP 配置冻结](../../experiments/published_models_20261215/SDSP/train.py#L175) · [LR 和状态核验](tables.py#L308)

使用 SDSP runner 写出的 CPU 合成凭证复现。保留 `CONFIGURATION_FROZEN.json` 和原始 `fit_complete` 事件。将 `LR_SEARCH.json` 中胜出候选、官方结果及 seal 的两个状态哈希换成其他有效格式的值，再重算授权凭证和对应事件。最终导出调用的 `read_seed(test_only=True)` 接受了端点并返回替换后的哈希。修正应按候选顺序比对 `LR_SEARCH.json` 与冻结文件的两个 LR 候选状态，并拒绝缺失或不一致的状态。

复现脚本为 `/tmp/exp088-native-independent.LLXGza/test_native_receipts.py`，节点为 `test_sdsp_frozen_candidate_crosscheck`。原生 SDSP 和 AREAD 工程 fixture 分别位于同一脚本的 `test_sdsp_runner_receipts` 和 `test_aread_runner_receipts`。凭证保存在 `/tmp/exp088-native-independent.LLXGza/receipts/`。项目根目录可直接重新生成，修正后的验证应断言第三个节点中的读取抛出定位到 SDSP seed 2022 冻结状态的错误。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B -m pytest \
  -q -p no:cacheprovider /tmp/exp088-native-independent.LLXGza/test_native_receipts.py
```

## 4. 代码修正

本轮交付为审查报告。待 coder 修正冻结状态比对后复审。

## 5. 正式验收待完成项

审查快照包含 34 个优先模型端点。扩展模型的完整导出使用标量夹具，SDSP 和 AREAD 的原生账目另用 CPU 合成数据执行各自的 runner 验证。全量发布仍需各纳入模型的两个数据集、五个正式 seed 和相应凭证。审查读取正式标量凭证，工程运行和导出均在 `/tmp`。

## 6. 运行条件

现有正式训练可以继续按已批准的权限和调度执行。正式发布需先通过 SDSP 冻结状态复审，再通过完整正式矩阵校验。

## 7. 复审

**PASS**。原 **MAJOR** 项已关闭。本轮审查的 `tables.py` SHA-256 为 `4bf6353966a6d0215224e1225e36d3b6d3631fce37ecd36fbb83356bfcb65145`。

| 范围 | 核验结果 |
| --- | --- |
| SDSP seed 2022 冻结状态 | 审计与最终导出共用同一检查，按 runner replay 的候选顺序，比对 `LR_SEARCH.json` 和 `CONFIGURATION_FROZEN.json` 中两个 LR 候选的状态。每个候选须具备两条任务路由的状态哈希。使用原生 runner 的 CPU 合成凭证验证通过，替换胜出或弃用候选的状态、交换候选状态顺序、缺失候选状态均被拒绝。 [导出检查](tables.py#L308) · [runner replay](../../experiments/published_models_20261215/SDSP/train.py#L175) |
| Test 授权与发布 | 对照上一轮审查版本确认，代码差异限于 SDSP 冻结核验和路由数量变量的位置。复测确认错误角色、篡改授权指纹、重复授权、授权后的 Validation 和不完整名单均被拒绝，已有临时导出逐字节保留。 [授权和选点](tables.py#L214) · [最终导出](tables.py#L840) |
| 指标、配对及成本 | 将已有正式标量凭证复制至 `/tmp`，复核 110 个固定 EXP068 与 34 个 EXP088 `selected/test` 端点，重算 34 个 EXP088 端点的六格 Macro 和 1,428 个三基准配对差值。默认、追加 HiNet、全量三种临时矩阵通过此前五张表的行数、角色和配对检查。默认旧表逐字节一致。SDSP 两路及 AREAD 原生阶段成本通过 runner 夹具与临时审计对账。 |

本轮仅更新审查报告。核验通过 4 项原生 CPU 工程检查及临时全矩阵检查，工程检查使用合成样本，正式结果检查只读取标量凭证。正式全量发布待收齐 70 个 EXP088 选中 Test 端点及对应凭证。当前快照有 34 个，缺 KuaiRand 的 MGOE seed 2025、MMFI 五个 seed，以及 HiNet、SDSP、AREAD 的双数据集端点。

现有正式任务可按用户已授权的选中 Test 流程继续。每张 GPU 的整卡并发显存上限为 8 GiB，进程数按资源条件调度。正式发布由完整矩阵和凭证校验放行。

2026-12-16 21:12（北京时间）用户修正了上段的整卡上限。每张 GPU 的 8192 MiB 上限只累计本会话启动进程的实测显存，进程数不限。每张 GPU 仍独立核验当前整卡显存和功耗均低于各自上限的 85%，新增进程须满足物理容量，主机 RAM 使用率须低于 90%。 [会话准入记录](raw/resources/session_admission_20261216.jsonl)
