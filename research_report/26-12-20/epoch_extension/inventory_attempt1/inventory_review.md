# 最终 Validation inventory 独立审查报告（第一次）

2026-12-21。审查身份为 `/root/epoch_roster_review`。依据 DESIGN.md、IMPLEMENTATION_REVIEW.md、CODER_OPS.md、实际 inventory.py、selection.py、原始 Validation 曲线和训练完成凭证。

## 1. 裁定

**FAIL（MAJOR）**。24 个实际延长任务的触发身份、数目和预算均正确，但 EXP091、EXP093、EXP088-archive 的 endpoint key 存在跨模型冲突，共 106 个错误合并组。设计 §6.3 要求每条独立训练轨迹映射唯一身份，故本次清单需修正并重新认证。

本次审查绑定文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| trigger_manifest.json | b237aa5db003b1a033b603d6b082eeb8b71534f6a8afb4923593181459838590 |
| inventory.csv | 60fc088b27ad757919aa59cc264c9bd944bb058a1633560384a82366090f68c8 |
| 主研究 VALIDATION_SELECTION_FROZEN.json | dc3fe2a264f7bcdfedf91048640c5af8129978778073a5cb040c05e55ae76247 |

主研究 freeze_hash 为 `e76e7e160a6cd309c335a8b5b89619373713ed8ff68d952fae52862131013d83`，195 轨迹完整，Validation-only。清单 require_current=true，certified/complete/current_complete 均为 true，errors/pending 均空，test_access_count=0。独立逐字段比对 CSV 与 JSON 的全部 2778 行、53 列一致。

## 2. 范围及预算边界

| 来源 | 清单行数 | P/V/F | b=L=C 读出 | 触发 |
|---|---:|---|---:|---:|
| EXP088 正式及探索 | 84 | P | 16 | 16 |
| EXP088 旧后端变体 | 41 | P | 11 | 0 |
| EXP091 | 130 | P | 0 | 0 |
| EXP092 | 20 | P | 0 | 0 |
| EXP092 引用 | 40 | P | 0 | 0 |
| EXP093 同步 | 120 | P | 0 | 0 |
| EXP093 逐域 | 120 | P | 8 | 8 |
| EXP068 | 110 | V | 6 | 0 |
| EXP068 E10/E50 | 220 | F | 110 | 0 |
| R5 | 60 | V | 4 | 0 |
| R5 E10/E50 | 120 | F | 60 | 0 |
| 7R | 155 | V | 4 | 0 |
| 7R E10/E50 | 280 | F | 140 | 0 |
| R9 | 146 | V | 24 | 0 |
| R9 E10/E50 | 292 | F | 146 | 0 |
| R10 | 175 | V | 26 | 0 |
| EXP068 直接引用 | 40 | V | 4 | 0 |
| EXP080 | 20 | V | 1 | 0 |
| 旧独立 SOTA 协议 | 20 | P | 0 | 0 |
| 本轮 VA-HAT | 585 | V | 104 | 0 |
| 合计 | 2778 | P 575、V 1291、F 912 | | 24 |

实际 worker 训练循环与 P/V/F 分类一致。P 按原 patience/criteria 提前终止，仅 b=L=C 的合资格正式或探索 readout 延长。V 完整 50 轮独立选点，F 保留固定 E10/E50 的端点语义。EXP092 的 40 个 C1–C4 历史引用及 EXP088 被替换变体单独保留原身份。

独立读取 R5、7R、R9、R10 的 Validation-only 表，重算完整曲线严格最早最大值，核对选点及模型 hash：R5 60 条完整曲线（3000 epoch 行），7R 135 条完整及 20 条稀疏引用（6780 行），R9 144 条完整及 2 条稀疏引用（7206 行），R10 175 条完整（8750 行）。稀疏引用依认证原完成证据判定 L；与原选点一致。R5/7R 同 3 条引用轨迹、4 读出命中；R9 10 条轨迹、24 读出；R10 11 条轨迹、26 读出。EXP068 六个命中位于 KR A0、C_MIX、C_MIX_P01_SERIAL_V1，共 5 条轨迹；S5 EXP068 引用的 4 个命中均为原读出别名。EXP080 命中 A22 KR2024 fixed_ema。旧 HyperGate/AutoIFS 20 条保持原 Macro LogLoss 选择协议，无触发。

本轮独立逐一核对 195 条 frozen 轨迹、195 个 completion receipt hash、9750 个 epoch 文件 hash、585 个选点的 epoch、state hash 和完整 Validation metrics。每 epoch 校验六格 Macro AUC 等权均值、选点严格最早最大值，全部一致。

| Profile | 末轮最优 online | Fast | Teacher | 共计读出 | 命中轨迹 |
|---|---:|---:|---:|---:|---:|
| KR_R5 | 7 | 14 | 14 | 35 | 20 |
| ML_A00 | 11 | 18 | 38 | 67 | 40 |
| ML_7R | 0 | 1 | 1 | 2 | 1 |
| 合计 | 18 | 33 | 53 | 104 | 61 |

## 3. 发表基线和逐域触发 roster

独立从 70 个正式 CUDA attempt 的原 Validation/fit_complete 事件前缀重算全部 84 个 fit，核对连续 epoch、选点、终止依据和选点指标。70 个正式端点覆盖 14 模型/数据集组 × 五 seed，14 个 losing LR 只保留 seed2022 探索身份。正式触发如下。

| 模型 | 数据集 | Seed | 冻结 LR | C→C+50 |
|---|---|---|---:|---|
| MPT-Rec | ML | 2022–2026 | .001 | 10→60 |
| MPT-Rec | KR | 2022、2023、2025、2026 | .001 | 10→60 |
| SDSP | KR | 2022、2024、2025 | .001 | 20→70 |
| AREAD | KR | 2026 | .0005 | 20→70 |

额外三个探索触发：MPT-Rec ML/KR seed2022 LR=.0001，10→60；HiNet KR seed2022 LR=.0001，20→70。MGOE、MMFI、STEM、HiNet 正式端点无触发。原冻结 LR 保留。

旧 commit ab874036811669f5aac74d7270394a726f735d23 的 34 个历史 attempt、41 个 fit，独立读取原 Git Validation/fit_complete 事件前缀，重算选点、实际末轮并核对后端。11 个旧末轮命中均为 MPT-Rec 的 CPU 变体，且逐 model/dataset/seed/LR 一一对应现行 CUDA roster 中的 11 个命中（9 个正式、2 个探索）。其旧原始身份与证据留存，CUDA 发表端点替代相应正式/探索比较，不额外重复启动 CPU 变体。

EXP091 独立检查冻结 candidate curves（MMoE40、PLE40、STAR20、MultiFS30），EXP092 PLE20 及 EXP093 PLE60、MMoE60 的完整曲线，全部 b<L。EXP093 120 个逐域记录包括 106 个 patience 与 14 个 cap；14 个 cap 中 8 个 b=H=50，其余 6 个固定返回 H 且 b<H。8 个域均 KR/S/d2，C=50→100。以下逐源 seed 的原同步 Validation 曲线独立重算10轮 patience。

| Model | Seed | 原同步 L | 原同步域 b | 新上限100的停止判定 |
|---|---:|---:|---:|---|
| PLE | 2022 | 50 | 50 | 需重放 |
| PLE | 2023 | 60 | 56 | 需重放 |
| PLE | 2025 | 64 | 62 | 需重放 |
| PLE | 2026 | 60 | 60 | 需重放 |
| MMoE | 2022 | 50 | 50 | 需重放 |
| MMoE | 2023 | 64 | 54 | H=64，b=r=54，patience，精确复用 |
| MMoE | 2024 | 60 | 56 | 需重放 |
| MMoE | 2026 | 50 | 50 | 需重放 |

24 个触发 job 的 key 互异、各与唯一合资格原 row 匹配，13 primary + 3 screen + 8 domain，含 1 个原曲线复用。实际需运行 23 条初始 +50 轨迹。

## 4. 实现偏差与去重

**MAJOR — 非触发清单 endpoint key 缺失模型维度，致跨模型身份碰撞。** inventory.py 的 Inventory.add 默认 key 为 safe_key(source, dataset, config, seed, readout)，archived_exp088、sync_group、protocol_group 均使用该默认值。manifest.aliases 共 2382 个 key。独立按 key 比对 source、config、data、state hash 以及训练/选点 epoch，106 个 key 的成员身份不一致。

| 错误组 | 实际行数 | 当前唯一 key 数 | 具体冲突 |
|---|---:|---:|---|
| EXP088-archive | 41 | 28 | 6 个碰撞组，13 个独立 fit key 丢失 |
| EXP091 | 130 | 40 | 40 个碰撞组，90 个独立候选 key 丢失 |
| EXP093 | 120 | 60 | 60 个碰撞组，60 个独立同步轨迹 key 丢失 |

例如 `EXP091-kuairand-1-2022-selected` 同时指向 MMoE、PLE、STAR、MultiFS，state hash 分别始于 a21b984fa442、2db7f5888e75、678c726fd0ef、e65adcf390d8；`EXP093-kuairand-A-2022-selected` 同时指向 state hash 为 6f62c7f013ad… 的 PLE 与 aff2e372ac61… 的 MMoE；`EXP088-archive-kuairand-0.001-2022-selected` 同时指向 MGOE、MPT-Rec、STEM 三个不同 config hash。EXP092 的 40 条引用加入上述 EXP091 错误 key，当前 aliases 也无法精确表达 PLE C1–C4 的唯一原轨迹匹配。alias 成员本身缺 model 字段，跨模型身份不能从成员独立辨识。

其余 160 个固定预算重复 key 组的 source/config/data/state hash、选点与实际末轮一致，涉及 193 个额外引用行。R5→7R→R9 的复制引用和 EXP068→S5→7R/R9 的认证引用合法。保留 R9/R10/本轮同名配置各自不同 receipt 的身份。修正后若其他映射不变，2778 行应对应 2545 个唯一 endpoint key，233 行为真实引用（193 固定预算引用、40 个 EXP092→EXP091 PLE 引用）。

建议按模型补全上述三种 scope 的 key，并在 alias 成员记录 model；维持已认证的固定预算和 PLE 原轨迹 exact-reference key。在修正后的清单中重新核对全部跨来源 alias 的 hash 身份，确认上述 106 个冲突组消失且24个触发键保持原身份。当前文件不具备完整设计所要求的唯一映射。

## 5. 修正、剩余工作与 RUN 资格

本次审查仅写入审查报告和 FAIL 机器凭证。未修改 inventory 源码或清单。无 CRITICAL 算法错误在本次库存审查中得到证实；MAJOR 去重错误尚未修复。源文件清单包含 14926 个已登记证据 hash，selection.certify_inventory 会再次验证这些证据。实际 CUDA replay、初态/数据/route/顺序/前缀一致性、SDSP mask、AREAD graph/训练 item identity、RAM readback 与授权 Test 评价均仍待其相应阶段验收。本审查仅使用 Validation 与训练 metadata。

**当前禁止 RUN。** 修复去重、重新执行最终 CPU inventory 并由独立 reviewer 绑定新清单 SHA-256 通过审查后，方可按既定调度和释放条件执行 24 个任务。
