# Direction A Phase 1 配对表实施报告

本次新增 `experiments/direction_a_phase1_20261208/build_tables.py`、`check_tables.py` 和本报告目录的 `reference_manifest.json`。代码复用 EXP085 的六格计数、聚合指标和选峰函数，使用 EXP086 的回执与 CSV 结构。

## 历史参照

引用清单覆盖 `S2_M3_WD`、`A2_HG_SHADOW_EMA`、`A1_M3_HG_PROTO` 的五个 seed。每条轨迹比对运行目录中的 manifest、success 和 CSV 与发布提交中对应 blob 的 SHA-256，随后按回执核对预算、输入、配置、源摘要、早峰和 50 轮行序。三个参照的同 seed 行序逐轮相同。清单包含 45 份文件的哈希、15 个原轨迹 ID、每条轨迹的行序哈希和所用读出的选点。清单 SHA-256 为 `ad5257c47dee6eb3229ed8d43f0a41e0b287086131f28eac4e3db439750ec538`。校验过程只读取训练及 Validation 的标量记录、Git blob 与锁定元数据。

## 阶段产物

每条新轨迹须有唯一完成回执。汇总核对注册配置和实际源码摘要、参照身份、Train 与 Validation 人口、轮次、更新、曝光、两读出的模型摘要及训练行序，逐轮核对 JSON 与 CSV。每个 seed 的 Online 和 Fast 独立按未舍入 Macro AUC 选峰，同分取最早轮。各读出同时保留固定 E50。

| 文件 | 内容 |
| --- | --- |
| `endpoints.csv` | 实验臂及三类参照的峰值与 E50。同轮给出六格 AUC、LogLoss、行数、正例数，分域与分任务统计、流量加权和 pooled 指标 |
| `paired.csv` | 同模型主参照、同 seed、同读出、同评价口径配对。保留双方轮次和轨迹 ID |
| `paired_summary.csv` | 每个配对指标的种子数、均差、样本 SD、最小值、最大值及正/负/零数 |
| `fast_gate_summary.csv` | Fast 门槛输入，包括实验臂固定 E50 Macro AUC 均值 |
| `ruling.json` | 各臂门槛失败原因、1A 的补种名单与后续诊断触发标志，或 1B 的五种子确认名单 |
| `additional_seed_pairs.csv` | 1B 中 2025、2026 两个补充 seed 的单独结果 |

输出目录为 `tables/stage1a`、`tables/stage1b`。阶段 1A 先验收注册的全部 15 条轨迹，再一次性生成补种名单。阶段 1B 重验 1A，只对入选臂新增两种子做五种子汇总。两阶段判定依据 Fast 的同种子峰值差。程序按 CSV 原始数值的十进制表示比较预注册边界。在全体近零情况下保留方向、范围并记录模式 4。补种名单以外的细化实验只记录触发条件。

## 运行与检查

在仓库根目录运行以下命令。预审和汇总共用指定实验环境。

```bash
phase_python=/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python
"$phase_python" -B -m experiments.direction_a_phase1_20261208.build_tables --stage references
"$phase_python" -B -m experiments.direction_a_phase1_20261208.check_tables
"$phase_python" -B -m experiments.direction_a_phase1_20261208.build_tables --stage 1a
"$phase_python" -B -m experiments.direction_a_phase1_20261208.build_tables --stage 1b
```

已完成前两项。独立读出并列选峰、固定 E50、参照匹配、缺行、重复、清单篡改、三种子精确边界及五种子 4/5 确认的合成用例全部通过。技术检查使用真实冻结参照及临时合成实验臂，无新训练。最后两项依赖正式阶段回执。历史 EXP085/086 文件均保持其发布内容。
