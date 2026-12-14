# 7. 结论演化与 Superseded Findings

## 7. 结论演化与 Superseded Findings

| 早期认识 | 后续证据 | 当前裁定 |
|---|---|---|
| 小域梯度噪声更大，因此需用 per-domain EMA 补偿小域 | P1 SNR 在两 batch 条件下无稳定域差；P6 的 SNR 反推 γ 显著差于公式 γ | **SUPERSEDED — 不得用“小域噪声更大”作为当前机制前提。** 组件可能有效的历史事实与原动机需分开。 |
| comp1 在 MovieLens 强不均衡下收益巨大，收益随 ratio 增大 | 六档序列非单调；r30/r100 同时缩小 N；固定 N 的 Px_n 确认 imbalance 有贡献；P0-5 又发现大部分增益补偿 Equal mismatch | **PARTIALLY SUPERSEDED — 强档增益现象保留；单调性和单一 size 机制归因失效。** |
| comp1 是大域保护 / Pareto 改善方法 | KuaiRand 仅名义改善大域 t0，t1 不显著，仍远低于 oracle；固定 N 与 objective 对照改变解释 | **SUPERSEDED — 旧证据为前沿移动，不是真 Pareto 外推，也不是当前保留的方法结论。** |
| M3oE 特有的 Largest-domain sacrifice | 负值随 Large role 移动；MMoE 也复现；Equal/Sample 操纵改变方向 | **SUPERSEDED — 不能称为 M3oE 固有，也不能称为不依赖目标的普遍 trade-off。** |
| comp1 在修正目标后仍是独立的 domain-conditioned 机制 | P0-5 残余 +0.0054 新鲜复现；S0 对均匀平滑 family 的 KEEP gate 失败 | **SUPERSEDED — residual effect 可是真实，但 domain-conditioning 归因已 STOP；普通时序平滑足以解释。** |
| Sample 目标下 residual NT 候选证明 Safe-MTL 仍有广泛问题 | S1 以匹配 SD reference、backbone、数据与 common stage 检验，未达到任何 stable practical NT 门 | **SUPERSEDED — 普遍 residual NT 主线 STOP。** S1 的负候选不得脱离其阈值和 reference 方差单独引用。 |
| “negative transfer 在此任务不存在”可从 S1 推出 | S1 只用 Sample；S2 用相同 exposure 下的 Equal/Sample 对比发现 Equal 特定 Large cell 退化 | **SUPERSEDED — S1 结论限 Sample；S2 证明目标条件化现象，两者不是同条件矛盾。** |
| 负迁移来自域难度，或 Large 受损是普遍“救小牺牲大” | S2 effect 随 size role 关联，难度相关弱；Sample 使多个域同升；AUC/LogLoss 与 stage 有反例 | **DOWNGRADED — size role 是定位标签，独立 size 因果未识别；“小域受益、大域付出”不成立为普遍机制。** |
| Target-only rescue 证明 shared gradient conflict，target-only 可能是方法 | S3/S4 识别 shared-access intervention；非目标域明显受损；norm 与 applied-step 控制失败但 Adam history 未拆 | **PARTIALLY SUPPORTED / DIAGNOSTIC ONLY — access effect 有因果证据；纯几何冲突未证明，target-only 不可作安全方法。** |
| E3 的 early/late α 诊断表示 schedule 会优于 Sample | E5 预注册 forward/reverse/exposure-matched 对照未通过 GO gate | **SUPERSEDED — E3 是诊断性线索，所测 schedule 被 STOP；不得把早晚选择相关直接改写为有效时间干预。** |
| adaptive calibration、EMA 或 curriculum 可补足静态 Sample | P1-2、E5、E6 均未达到预设 KEEP/GO；E7 STOP、0 runs | **STOP / DROP — 这些当前路线不能重新包装成已验证方法或新贡献。** |

### 尚无最终机制裁定的主张

S3/S4 的结果与审查裁定一致。S4 的救援仍有三个竞争解释，即梯度方向或组成、由此诱发的 Adam moment history，以及二者共同作用。域大小与份额、有效权重和多样性共变。E3 的两种 late-phase 切分分别得到 10/12 和 11/12，引用计数时注明切分口径。区分 objective 系数与 sampling exposure 的 E2 未运行。

---



### 现代历史交接与源状态

固定 EMA、PUB、两态读出、NDP-A 与 C01–C05 的当前裁定见对应 EXP 章节。逐项保留历史交接的可定位证据。[原交接与状态](../shared/SOURCES.md#s082) · [C05 研究报告](../shared/SOURCES.md#s079)。

