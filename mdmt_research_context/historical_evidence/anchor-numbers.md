# 6. 关键锚点数字

## 6. 关键锚点数字

只保留会改变研究判断的锚点。除标明外，差值为 AUC 原始比例单位；跨报告的口径、paired n、指标不能互换。

| ID | 条件 | 指标 / 对比 | 核心数字 | 科学意义与边界 | 主要来源 |
|---|---|---|---:|---|---|
| A1 | MovieLens，as-published | 复现 AUC | 0.7686±0.0017；论文 0.7702 | baseline 复现成立；旧协议 | P0_repro.csv |
| A2 | P2，freeze 0.7311 | vs 原版 | +0.0007，p=0.32 | 旧 AutoML 无可测贡献 | P2_baselines.csv |
| A3 | P2，修 B10 | 5-seed SD | 约 0.0017→0.0002 | bug 主要放大 seed 方差 | P2_baselines.csv |
| A4 | P1，MovieLens | 小域/大域 SNR | 0.509/0.558；小 batch 差消失 | 小域更噪声大假设不成立 | p1/D04_grad_stats.csv |
| A5 | ML P5，ratio 30/100 | comp1−baseline | +0.0166 (p=.0002,d=5.80) / +0.0202 (p=.0061,d=2.37) | 旧强效应真实，但该下采样同时减少总 N | results/p5/P5_raw.csv |
| A6 | ML P5，六档 | comp1 差值序列 | +.0064, +.0034, −.0012, +.0053, +.0166, +.0202 | 不单调；3:1 为待复核负凹陷 | ML_P5_REPORT.md |
| A7 | KuaiRand P5，大域 local d1 | baseline Δoracle t0/t1 | −.070659/−.099016 | 严重负迁移基线 | P5_oracle.csv、P5_raw.csv |
| A8 | KuaiRand P5，comp1 vs baseline | 大域收窄 t0/t1 | +.009102 (p=.0228) / +.017077 (p=.369) | 只有 t0 名义显著；均未追平 oracle | KUAI_P5_MAIN_REPORT.md |
| A9 | P0-1，固定 N 角色轮换 | Large-role Δtransfer | −.014557±.007439 | SD 取自 P0-2 同配置；现象随角色移动 | P0_1 raw/review |
| A10 | P0-2，N 固定 ratio=50 | Large-role Δtransfer | −.015545±.010894 | ratio 效应在固定 N 下仍存在 | P0_2 raw/review |
| A11 | P0-4，Equal→Sample | Large loss damage 修复 | 约 92% | 特定分解描述值，不是中介率 | P0_4 headline/review |
| A12 | P0-5，Sample+comp1 | 残余 gain | +.005407±.000620；p=.00041；12/12 配对正 | sample 下还有小增量；69% 是描述性拆分 | P0_5_STAGE_REVIEW、audit_statistics.json |
| A13 | P1-2，forward curriculum | B0−A0 AUC | +.000839±.001018（seed-block n=4）；p=.198；CI 跨 0 | Curriculum 在 sample 口径未通过 KEEP | P1_2_STAGE_REVIEW |
| A14 | E1/E3，Equal→Sample，ML r50 | 六 cell selected AUC（12 blocks） | +.021085±.009768；E3 端点 bit-exact | 强目标差异证据；E1 机制本身仍观察性 | stage_E1/E3_summary.csv |
| A15 | E4，KuaiRand | train-test shift | mixture TV=.112839；d1 click rate .378→.211 | temporal shift 是强竞争解释 | stage_E4_dataset_audit.md |
| A16 | E5，预设 schedule | Forward 相对静态/controls | 对静态 Sample 仅 1/4 seed 正；GO gate 9 项 3 项过 | 所测 schedule STOP，不代表所有时间机制 | stage_E5_go_no_go.md |
| A17 | S0，Sample，comp1 vs C_val | selected macro AUC | −.003033±.000815；0/4 seed 正 | residual 真实，但非 domain-conditioned 独有 | stage_S0 paired/analysis |
| A18 | S1，Sample−SD reference | 组级结果 | 63/72 均值正；0/72 stable practical NT | 普遍 residual NT 主线 STOP | stage_S1_paired_aggregates.csv |
| A19 | S2，KuaiRand tab1 click | Equal−SD selected AUC | −.045006±.000602；4/4 seed 负；5/5 common epochs 负 | 最强条件性 NT 靶点 | stage_S2_paired_results.csv |
| A20 | S2，ML d2_large rating>3 | Equal−SD selected AUC | −.018093±.004687；4/4 seed 负 | 第二靶点；后期反转限制机制外推 | stage_S2_paired_results.csv |
| A21 | S2，全部目标条件 | selected practical NT | Equal 8/24；完整严格 gate 3/24；Sample 0/24 | objective 条件性；不是普遍 NT | stage_S2_analysis/paired_results |
| A22 | S3，KuaiRand Equal tab1 | target-only−FULL AUC | click +.038876±.003950；long-view +.039576±.004107 | 4/4 同向；selected 条件 | stage_S3_aggregates.csv |
| A23 | S3，同条件非目标域 | target-only−FULL AUC | −.017040 平均；14/16 为负 | rescue 是性能搬移风险，不是全局改进 | stage_S3_aggregates.csv |
| A24 | S4，KuaiRand d1 | norm臂 N−FULL | −.004048/−.004873 | raw norm match 未救回目标 | stage_S4_A2_outputs/stage_S4_aggregates.csv |
| A25 | S4，KuaiRand d1 | applied-step 臂 U−FULL | −.000587/−.000942 | 即时 Adam 步长 match 也未救回目标 | 同 A24 |
| A26 | S4，d1 target-only−N/U | selected AUC | +.042924/+.044448 click；+.039463/+.040517 long-view | 方向/组成或 moment history 更符合，但两者未分离 | stage_S4_A2_outputs/stage_S4_aggregates.csv |
| A27 | S4，非目标域 | d0 selected / d2 final | d0 −.031386/−.032142；d2 +.019810/+.036160 | 训练阶段和 domain-specific cost 必须报告 | 同 A24 |
| A28 | P7，D=3 backbone transfer | comp1−none | MMoE +.002978；PLE +.005538；ShareBottom +.004012 | 限 ML；ShareBottom 为本地适配；非 S3/S4 泛化证据 | P7_summary.csv、P7_generalization.md |

---

