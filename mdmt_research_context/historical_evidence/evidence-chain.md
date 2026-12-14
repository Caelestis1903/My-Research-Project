# 5. 关键证据链

## 5. 关键证据链

本章仅作溯源地图；当前结论见 F1–F18，不在此重复完整结果。

### 5.1 P0–P7：复现与早期算法候选

P0/P1 建立 M3oE 复现、代码事实和梯度诊断：baseline 可复现，但“小域低 SNR”设计前提失败（F1–F3）。P2 发现 B10 optimizer grouping bug，P3 重建 KuaiRand 数据切分，P4 实现三个候选组件并验证 all-off 等价；后续使用时须保留 B10/数据拆分边界（第4节）。

P5/P6/P7 先记录了 comp1 在 MovieLens 强失衡档的显著收益、KuaiRand 大域前沿移动、课程无稳定独立增益及有限 backbone 移植；同时暴露非单调 ratio、oracle 混合口径、多重检验、test LogLoss 缺失和不同 backbone fidelity。后续 P0-1–P0-5 与 S0 已重审其主要机制解释。今天仍可用的证据价值是：旧现象确实出现过、comp1 可产生增益、KuaiRand 大域负迁移量级很大；不能继续沿用“单调 size 因果”“真 Pareto”或“domain-conditioned mechanism 已证实”。来源：**P1_diagnosis.md、P2_baselines.md、ML_P5_REPORT.md、KUAI_P5_MAIN_REPORT.md、P6_ablation.md、P7_generalization.md、FINAL_RESEARCH_REPORT.md**。

### 5.2 P x_n：固定 N、域角色、objective 的归因修正

P0-1/2 在固定 N 下操纵大小角色与 imbalance ratio，支持效应位置随 Large 角色移动；P0-3 在 MMoE 复现方向，撤销 M3oE-specific 叙事。P0-4 发现 equal loss weighting 是 Large 牺牲的主要可操纵因素；P0-5 的 2×2 显示 comp1 的大部分旧增益是对等权错配的补偿，sample 下仍有小残余。P1-2 在 sample 目标下 DROP Curriculum。独立审计纠正了逐 seed 全正、完全消失、阈值即显著等过强表述。详见 F6–F8。来源：**P0_1_STAGE_REVIEW.md、P0_2_STAGE_REVIEW.md、P0_3_STAGE_REVIEW.md、P0_4_STAGE_REVIEW.md、P0_5_STAGE_REVIEW.md、P1_2_STAGE_REVIEW.md、research_diagnosis_20260909/**。

### 5.3 E 系列：机制诊断、跨数据集和动态方法淘汰

E1 支持但不确证 shared contribution distortion；E2 未执行，故 E3 响应面缺少系数与 sampling 的因果拆分。E3 不支持稳定优于 Sample 的 interior 权重；E4 在 KuaiRand 重现 Equal/Sample 方向，但 temporal shift 是残余的强竞争解释。E5 STOP 所测时间 schedule；E6 STOP 自适应校准；E7 因 gate 未授权，0 runs。详见 F9–F11。来源：**stage_E1_analysis.md、stage_E3_analysis.md、stage_E4_dataset_audit.md、stage_E4_analysis.md、stage_E5_go_no_go.md、stage_E6_go_no_go.md、stage_E7_gate_stop.md**。

### 5.4 S 系列：当前研究前沿

- **S0**：comp1 的约 +0.0054 残余可新鲜复现，但在 matched uniform-smoothing family 下失败 KEEP gate；STOP domain-conditioned Momentum。见 F12。
- **S1**：Sample+SD reference 下 STOP 普遍 residual NT/Safe-MTL 线；analysis 中“72/72 均正”和“候选在 weaker domain”两句已被审计纠正。见 F13。
- **S2**：Equal 目标下出现 Large 角色条件性 NT，Sample 在 selected 口径缓解；size 仍是关联因素，不是已隔离因果。见 F14–F15。
- **S3**：KuaiRand Equal/tab1 shared-access intervention 大幅救援 d1，但损害其他域；MovieLens selected replication 有 late-stage 反例。见 F16、F18。
- **S4**：fresh run 复现 S3；norm 与 applied-step magnitude 对照失败救援；证据收窄到梯度组成/方向及 Adam history 的联合候选，未拆分。见 F17–F18。

优先溯源：**stage_S0_analysis.md / stage_S0_review.md；stage_S1_analysis.md / stage_S1_review.md / stage_S1_paired_aggregates.csv；stage_S2_analysis.md / stage_S2_review.md / stage_S2_raw_results.csv / stage_S2_paired_results.csv；stage_S3_analysis.md / stage_S3_amendment_review.md / stage_S3_aggregates.csv；stage_S4_analysis.md / stage_S4_A2_review.md / stage_S4_A2_execution_report.md / stage_S4_A2_outputs/**。

---

