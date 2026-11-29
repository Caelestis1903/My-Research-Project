# 01｜既有实验排重

**main HEAD：** `ef630c8eee34e3feb508cb8954451bfe90f04929`（2026-11-28，Deliver EXP083 three-direction validation results）。

| 既有实验/材料 | 已回答的问题与干预 | 已知结论 | 本次是否重做 | 本次实质差异 |
|---|---|---|---|---|
| EXP063 | 固定 EMA 参数组、历史窗口、函数级归因 | 收益主要来自共享参数，尤其 embedding；历史窗口互补 | 否 | EMA 仅用于恢复历史状态，不再归因 EMA 收益 |
| EXP069 | Gaussian D0/D2/D02 覆盖 | ML D0 Test AUC 高于 M3oE；KR D0 AUC 较好但未胜 HyperGate | 否 | 不重测 Gaussian 性能 |
| EXP070 | EMA 方向响应、分组时间尺度、漂移协方差增强 | 未稳定超过固定 EMA | 否 | 不做参数响应或时间尺度新机制 |
| EXP071 | EMA 年龄匹配、排序稳定性、收益预测 | 固定 EMA 有稳定收益；预测动作未稳定增益 | 否 | 仅复用合法 optimizer snapshot 做影子更新 |
| EXP072 | DT-PGNA、TGA-Pair、TGA-Example | 投影改变漂移，但 selected AUC 未晋级 | 否 | 不再做 pair/example 视图构造 |
| EXP073 | 零扰动归因、NDP-A 自然权重 | 零扰动复现主要退化；NDP-A 未稳定增益 | 否 | 复用其已存在的目标/实现作为审计参照 |
| EXP074 | TV-GRM 残差历史与 shuffle/instant | 未形成继续信号 | 否 | 不重做梯度历史修正 |
| EXP075 | AXIS-EVEN、AXIS-IID2、ISOTROPIC-EVEN | EVEN 无稳定 selected 增量；KR IID2 弱正向；同范数轴向/各向同性结构无稳定排序收益 | 否 | 唯一新问题是 IID2 梯度残差统计是否可由低复杂度噪声匹配，并经真实 Adam state 验证 |
| EXP076–077 | NQR、Brier/mean-gap、增强时序 | selected AUC 未正向晋级 | 否 | 不再探索增强目标/时机 |
| EXP078–079 | 完成权重与格内类别质量 | LogLoss 局部改善未转成稳定 AUC；六格保护受损 | 否 | 不重做样本权重/质量分配 |
| EXP080 | A21 条件辅助历史、共享更新反事实 | KR 对同 PAIR Adam 有局部增量，但对最强发表模型未晋级；ML无排序增量 | 否 | 不研究历史 PAIR 或共享知识 |
| EXP081 | 强直接头、本地/池化、独立损失 SCALE | ML 简单读出足够；KR 来源增量弱于强参照；SCALE 有独立效应 | 否 | 不做来源读出或损失缩放 |
| EXP083 A1 | clean/Gaussian 配对损失 | E10 正向不延续到 selected；AUC 均值转负，LL多恶化 | 否 | 不再加 pairwise objective |
| EXP083 B1 | A21 PAIR 梯度新鲜度校正 | γ=.5 未过 +.001 门槛，三/四比较破六格保护 | 否 | 不再做梯度新鲜度校正 |
| EXP083 C0/C1 | Train pair 翻转、历史正确 pair bank 与匹配随机 bank | 历史正确筛选未胜匹配随机记忆；E50 的两类记忆共同改善相对持续当前监督 | 否 | 不重做排序关系记忆 |
| EXP075 后续未闭合问题 | 同期报告明确指出 Adam 的独立作用未识别，建议 matched zero-mean gradient noise | 有明确空缺，但尚无噪声统计层级和真实 Adam state 的逐层比较 | 是，本次核心 | 固定状态梯度采样、shadow Adam 反事实、条件触发最小噪声训练 |

## 排重结论

本次与 EXP075 的关系是“沿着报告已明确提出但未完成的梯度噪声问题做下一层诊断”，不是重复 EXP075 的训练矩阵。AXIS-IID2 已有完整五 seed 训练结果，必须复用，不重训 CLEAN、AXIS-EVEN、AXIS-IID2 或 ISOTROPIC-EVEN。

EXP083 的 A/B/C 方向已结项，且没有任何候选进入 Test。不得将 EXP083 的 pair loss、PAIR 历史、正确配对 bank 作为本次噪声结构的替代机制。EXP063/071 的固定 EMA 只作为已有训练状态与读出背景；不能把 Adam 的一阶动量和参数 EMA 混为一谈。

## 文件与版本审计

- `AGENTS.md`：blob `2381a8e27218d8251e7a849888e01997a6539120`
- `01_AI_EXPERIMENT_INDEX.md`：blob `fcaf4be6b525fc43dcad5c5725c696b35e9f8d26`
- `02_AI_EXPERIMENT_DETAILS.md`：blob `72638199cd1ec0061f53fb4be0e0f3e827536679`
- `03_EXPERIMENT_RESULTS.md`：blob `(main 上已读取；本计划不复制历史大表)`
- EXP075 报告：blob `2febf996edb5c0bf0b8ab8626736ca3625cc8bc8`
- EXP083 结项：blob `bafa0431042640845062dd195472d5549b9a846b`

**来源限制：** 只使用 main 分支事实；不读取 `04_HUMAN_RESEARCH_REVIEW.md`；未合并分支不计入已完成证据。数值分析优先使用 EXP075/083 的原始配对 CSV 与 decisions/manifest，不将 seed 以外的 batch、epoch、参数维度当作独立样本。
