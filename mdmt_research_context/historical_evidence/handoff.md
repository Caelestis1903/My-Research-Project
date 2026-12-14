# 历史交接摘录

## 历史交接摘录

早期技术与当前研究的边界见索引。本节为旧根上下文的科研口径、归因、关键判据与数据锚点，研究状态按对应 EXP 章节最新裁定。历史运行会话与 GPU/RAM 编排留在原收据。



### 早期协议、结果与旧结论修订

#### 历史实验协议与数据锚点
### 4.1 先明确比较的实验对象

- P0–P7 的旧 baseline、as-published、修复 B10 的 fixedbug、Px_n 的 equal/sample、S 系列的 FULL/SD reference 是不同条件。写报告时必须把 objective、优化器参数分组、数据、checkpoint 规则写进 arm 定义；不能只用“baseline”一词。
- 原始 M3oE 训练的六项 BCE 是等权求和；后续 Px_n/E/S 对有效目标做过明确操纵。S2 的口径为 Sample：w_d=1、有效系数 a_d=p_d；Equal：w_d=1/(3p_d)、a_d=1/3，目标总体平均权重归一。P0-4/5 报告采用其自身的总尺度归一实现。跨实验不能仅凭“sample”同名就假定逐项损失和尺度完全相同。
- S1/S2 的 single-domain reference 是保留双任务的 D=1,T=2 参考，用来隔离跨域联合训练与独立单域训练的差异；不是 P5 中所有历史 oracle 的同义词。对负迁移只用 Joint−SD 或 Equal−SD / Sample−SD 判断，Equal−Sample 差本身不是负迁移定义。
- S3 的 Equal FULL/Sample FULL 与 target-only 是共享更新访问对照；S4 另含 raw-gradient norm 匹配 N 和 applied-step 匹配 U。S3 的历史 D=1 reference 仅作 legacy context，不是严格因果臂。不要把 target-only、N 或 U 当成 proposed method。

### 4.2 数据、域、任务与目标适用范围

- MovieLens-1M 早期三域按年龄：d0={1,18}、d1={25}、d2={35,45,50,56}；任务分别为 rating>3 和 rating>4。Px_n 固定 N=187,500 并轮换 L/M/S 的物理域身份；ratio、role、域名不可混为一谈。
- KuaiRand-Pure 本地 tab0/tab1/tab4 映射 d0/d1/d2；S/E 系列任务为 is_click / long_view。全量统计占比约 7.10%/89.18%/3.72%，S 系列 train split 实测约 8.6%/86.9%/4.5%；使用哪一组必须注明 split。数据按全局 (date,time_ms) 排序作 8:1:1 时序切分，是论文未公开切分规则下的重建方案，不是官方唯一管线。
- KuaiRand 有明显 train→test domain-mixture 与 label-prior shift；结论不得忽略该竞争解释。MovieLens 人工角色轮换与 KuaiRand natural setting 回答不同问题，不能把“域大小”合并成一个共同操纵变量。
- P7 MMoE/PLE 为 FuxiCTR 层移植；ShareBottom 是本地 4-expert+mean 适配，非逐字移植；STAR 复现失败并排除。P7 组件 1 泛化只到所测结构/ML 条件；D=5 证据只覆盖 T=2。S2–S4 机制结论为 M3OE 的窄范围发现。

### 4.3 配对、统计单位与模型选择

- seed 是重复与配对单位。配对比较按同 seed 对齐；同一实验的域、任务、epoch、probe 不得冒充独立 seed 增大 n。S 系列主要 n=4；旧 P5 有 n=3/n=5 混合，不能直接比较跨档 p 值。新实验若无经审查的其他预注册种子方案，使用 seeds 2022、2023、2024、2025。
- 以验证集作 checkpoint 选择；test 不可见。Selected、fixed-final 与 common epochs 是不同 estimand，分别报告，不可择其有利视图。S1 joint 用六 cell macro val AUC、reference 用双 task macro；S2 selected 用六 cell unweighted macro AUC 和最早并列规则。复用数据/代码须核对初始化、曝光、source identity 和 block validity。
- P5/P6 的 test_auc_mean pooled AUC 与六个 per-(d,t) AUC 再平均不同；P7 pooled 结果也不是 per-cell macro。每个表明确指标、聚合顺序、样本权重、ddof 和 paired n。
- AUC 衡量排序、LogLoss 衡量概率损失；两者不同向时必须保留差异。S2/S3/S4 应并报目标和非目标 cell、全局 macro/worst-domain、LogLoss 与 AUC、selected/final/common-stage。
- 显著性、实用阈值和证据强度分开表述。许多旧比较为名义 p 值且未过多重校正；不显著不等于等效，单次小样本不显著不得当成零效应。S2 的 AUC practical threshold 为 0.003，强效应 0.005；按各阶段预注册门槛，不事后变更。

### 4.4 优化器、RNG、实现与数据记录

- B10 是真实历史 bug：Python 的位取反被误作逻辑非，旧版主 Adam 包含全部参数，architecture scalars 又由第二个 Adam 更新。比较旧结果或复现时必须注明 grouping 版本；不得将含 bug 与修正版结果无标识混合。P2 显示均值影响不显著、方差明显变化。
- 任何额外 DataLoader iterator（即使 num_workers=0）会从全局 RNG 抽取 base seed，可能改变后续 shuffle。若做额外评估/诊断，应保存并恢复 torch RNG state，且验证训练轨迹未漂移。M3oE forward 返回 CPU prediction，调用侧需转到训练 device。KuaiRand 大数据使用 num_workers=0 以避免 Windows spawn pickle 失败。
- 保留训练目标、每步 loss、optimizer state 规则、数据 exposure、初始化映射与源代码身份。因果对照除预注册变量外锁定其余项；target access 的更改不得同时偷偷改变 private 参数或 loss scaling。
- 测试集 LogLoss 没有在 P5/P6/P7 主台账留存；不得从 P0/P2 或验证集 LogLoss 推算旧主矩阵的 test LogLoss。后续报告若声称 test LogLoss，须有本阶段直接评估记录。
- 报告至少保留逐 seed 原始结果、失败/重跑行、执行窗口、对照配对、manifest 与 reviewer 核查路径；failed 行不静默删除。重跑应依项目 AGENTS.md 的 DESIGN→IMPLEMENT→REVIEW→RUN→ANALYZE 顺序；当前证据不授权跳过独立设计/审查直接开跑。

---

### 4.5 项目执行角色

Main agent 只负责 ORCHESTRATOR 与最终科研分析，不直接实现研究算法。新算法实验依次由 designer 给出 DESIGN SPECIFICATION、luna-coder 按该规格实现、reviewer 独立审查、luna-runner 只记录原始结果，最后 main agent 独立分析。Reviewer 未给出 PASS 或 PASS WITH FIXES 且 blocking issues 未修复前不得 RUN。Runner 不作科研结论分析；所有阶段不得跳过。
