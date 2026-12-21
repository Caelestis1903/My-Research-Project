# 最终 Validation inventory 独立复审报告（第二次）

2026-12-21。审查人 `/root/epoch_roster_second_review`。依据 DESIGN.md、两份独立实现复审、CODER_KEY_FIX.md、CODER_OPS.md、第一次拒绝的 inventory 及新清单，独立核对实际源码、记录和 Validation 原始证据。

## 1. 裁定

**PASS。** 第一次 inventory 的 MAJOR 跨模型身份碰撞全部修复。最终清单包含 2778 条原始端点记录、2545 个唯一 key、233 条真实引用和 24 个合资格延长任务。所有来源证据和原任务身份均通过核验。允许按既定调度条件进入 RUN。

| 绑定文件 | SHA-256 |
|---|---|
| trigger_manifest.json | `7f61b973cce4245e7505c811437c3835560ecaa16d78149211953ca282d7c8a9` |
| inventory.csv | `9d3bf68c674f12636ef2d4128d9f7d216301ec303e09cdd39ca0f92328205851` |
| inventory.log | `53e4c11819720dba084196d94604d80d180ccc5ede3367cda2af1b20c7da64a9` |
| 原主研究 VALIDATION_SELECTION_FROZEN.json | `dc3fe2a264f7bcdfedf91048640c5af8129978778073a5cb040c05e55ae76247` |
| inventory_review.json | `935f7c44b971eba160cea46e8ce426026129f1129eeb23df0e4a8a6e26c8a4cf` |

## 2. 设计要求逐项核验

| 要求 | 结果 |
|---|---|
| §3、§5 P/V/F 与原 cap、真实末轮、严格最早选点 | 通过。P 575、V 1291、F 912 条记录，所有触发均满足 P 且 b=L=C；V 与 F 仅盘点。 |
| §6.1 R5、7R、R9、R10 及直接参照 | 通过。独立重算各完整 Validation 曲线的严格最早选点和 state hash；稀疏引用保留认证完成证据及 L=50，全部与第一次已核对的原始记录一致。 |
| §6.1 当前 VA-HAT | 通过。主 freeze hash 为 `e76e7e160a6cd309c335a8b5b89619373713ed8ff68d952fae52862131013d83`。独立核验195条轨迹的完成凭证、9750个逐轮文件的 SHA-256、六格 Macro AUC 等权公式和585个读出的严格最早选点及 state hash。 |
| §6.2 EXP088 发表基线 | 通过。70个 CUDA 原 attempt 的 Validation 事件前缀、84个 fit 的原选点、真实末轮、patience、cap 及指标匹配。正式70个端点覆盖14组×五种子，探索14个端点均为原 seed2022 losing LR。41条替换后端变体保留历史身份。 |
| §6.2 EXP091/092/093 | 通过。直接复算 EXP091 130、EXP092 20、EXP093 同步120条完整 Validation 曲线，全部 b<L。EXP092 40个历史候选引用精确连接 EXP091 PLE 对应原轨迹。逐域120条含106个 patience、14个 cap，六个 b<H 的 cap-return 保留其原语义。 |
| §6.3 独立训练身份及真实引用 | 通过。新旧2778行除身份 key 外逐字段相等，CSV 的全部2778×53字段与新 JSON 相等。新 key 完整映射模型维度；200个多成员组全部通过身份检查。 |
| §10 新 roster 与实际准入 | 通过。24个触发键及每个 job 的全部原训练字段逐一等于第一次独立审查的有效任务。最终清单 certified、complete、current_complete、require_current 均为 true，errors/pending 为空，test_access_count=0。 |

### 原固定预算审计覆盖

| 来源 | 完整曲线 | 稀疏读出 | Validation 行 | 末轮最优读出 |
|---|---:|---:|---:|---:|
| R5 | 60 | 0 | 3000 | 4 |
| 7R | 135 | 20 | 6780 | 4 |
| R9 | 144 | 2 | 7206 | 24 |
| R10 | 175 | 0 | 8750 | 26 |

本轮 VA-HAT 195条完整轨迹共585个独立选点，原末轮命中分布如下。

| Profile | Online | Fast | Teacher | 合计 |
|---|---:|---:|---:|---:|
| KR_R5 | 7 | 14 | 14 | 35 |
| ML_A00 | 11 | 18 | 38 | 67 |
| ML_7R | 0 | 1 | 1 | 2 |
| 合计 | 18 | 33 | 53 | 104 |

EXP068 110条 selected、220条固定端点、40条直接引用，EXP080 20条参照，legacy-SOTA 20条旧协议均保留原证据和协议身份。EXP068、R5、7R、R9 的固定 E10/E50 共912条。EXP088-archive 的11个原 CPU MPT-Rec 边界命中分别对应现行 CUDA 的9个正式与2个探索触发，model/dataset/seed/LR/config hash/data hash/source hash/cap 全部匹配，因而由现行发表配置对应任务覆盖。

### 合资格 +50 roster

| 模型 | 数据集 | Seed | 角色 | 原 LR | 首次 cap |
|---|---|---|---|---:|---|
| MPT-Rec | ML | 2022–2026 | 正式 | .001 | 10→60 |
| MPT-Rec | KR | 2022/23/25/26 | 正式 | .001 | 10→60 |
| SDSP | KR | 2022/24/25 | 正式 | .001 | 20→70 |
| AREAD | KR | 2026 | 正式 | .0005 | 20→70 |
| MPT-Rec | ML、KR | 2022 | 探索 | .0001 | 10→60 |
| HiNet | KR | 2022 | 探索 | .0001 | 20→70 |
| PLE | KR/S/d2 | 2022/23/25/26 | 逐域 | 原配置 | 50→100 |
| MMoE | KR/S/d2 | 2022/23/24/26 | 逐域 | 原配置 | 50→100 |

逐域8个任务的原较长同步 Validation 曲线重新按两任务等权 AUC、严格刷新与10轮 patience 计算。MMoE seed2023 在 H=64、b=r=54 已覆盖首次 patience，直接复用原完整曲线。其余7域原曲线尚未覆盖该停止条件，按设计重放。合计13正式、3探索、8逐域，其中23条需实际初始延长训练、1条直接复用。

## 3. 缺陷及修复验证

第一次审查的 MAJOR 问题已修复，原106个错误跨模型合并组消失。

| 来源 | 原碰撞组 | 新唯一 key |
|---|---:|---:|
| EXP088-archive | 6 | 41 |
| EXP091 | 40 | 130 |
| EXP093 | 60 | 120 |

独立逐行对比第一次清单，共371行的 key 按批准规则更新，包括上述291行、EXP092 20行、EXP092-reference 40行与 legacy-SOTA 20行。其他所有行字段及全部14926项来源证据 SHA-256 与原清单完全相等。全部24条 job 除 alias 新增 model 字段外逐字段相等。

新清单的233条附加引用包括40条 EXP092→EXP091 PLE 引用及193条原固定预算引用。200个多成员组逐一核验 dataset、seed、readout、policy、cap、实际末轮、选点 epoch、source/config/data/state hash，并检查已有 trajectory/init/completion/domain/组合状态身份。固定预算组保持原 canonical key 与各来源标签，所有 alias 成员含 model。当前不存在 CRITICAL、MAJOR 或 MINOR 阻塞缺陷。

## 4. 审查修改与机器认证

本次只写入 inventory_review.md 与 inventory_review.json。使用指定独立 Conda Python，按正式入口实际调用 selection.certify_inventory，成功验证新 manifest SHA-256、独立审查凭证、批准设计、24个任务及全部14926项来源证据 SHA-256。机器凭证 verdict 为 PASS，blocking_issues_resolved=true，绑定本报告第1节的新 manifest hash。

## 5. 剩余风险及运行资格

实际 CUDA 重放的初态、数据、RNG/route/顺序、前缀、SDSP mask、AREAD Train item/graph 身份、物理容量、原生训练和完整 RAM readback 按设计在运行阶段验收。补充的授权 Test 评价依照原主研究 release、补充选择冻结及实际 RAM 验证条件执行。本审查仅使用 Validation 和训练元数据。

**RUN 准入 PASS。** 新 roster 已通过独立认证，允许在既定主研究释放、前台监督、停止控制及资源条件下启动24个任务。
