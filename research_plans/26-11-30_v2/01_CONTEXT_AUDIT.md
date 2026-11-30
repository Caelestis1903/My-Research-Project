# 01｜已有实验审计与重复实验排除

依据 main 分支 `mdmt_research_context/01_AI_EXPERIMENT_INDEX.md`、`02_AI_EXPERIMENT_DETAILS.md`、`03_EXPERIMENT_RESULTS.md`，并核对 26-11-24 历史信息计划、26-11-28 EXP083 结项报告及相关源码。以下只陈述当前 main 中登记的证据；未触发、未执行和仅 Validation 的实验不改写成 Test 结论。

## 关键实验结论

| 实验 | 已有证据 | 对本轮的决策 |
|---|---|---|
| EXP020–022 | 普通域条件梯度 EMA 的残余优势被匹配 uniform EMA 削弱；Sample 下未见普遍实用 residual transfer loss | 不重做同一梯度的按域 EMA；新方法必须改变预条件更新 |
| EXP023–028 | 部分 KR Equal 条件下持久历史有局部救援；范数匹配不能解释全部现象，ML/Sample 不支持普遍规则 | 不把旧 Equal 人工退化条件作为新算法的研究底座 |
| EXP029–032 | 局部梯度 utility、末轮减损没有稳定转化为正常 selected 模型收益；旧 Test 阳性缺 Validation 支持 | 单步/局部指标仅解释，不作为晋级依据 |
| EXP033–042 | 采样权重可改变轨迹；无动量 SGD 在部分旧设置也可复现变化；阶段/LR/预算影响结果 | 不声称 Adam 历史是普遍必要机制 |
| EXP063–064 | 固定参数 EMA 的收益定位于共享参数且尤其 Embedding；近期与较早历史互补；历史函数读出只覆盖部分收益 | 保留 fixed EMA 强读出；算法作用域应由实际可分离梯度支持决定，不能只盯 S_DENSE |
| EXP070–071 | 方向响应、分组时间尺度和收益预测未稳定超过固定 EMA；年龄匹配支持历史参数组合价值 | 不重做 EMA schedule 或收益预测动作 |
| EXP074 | TV-GRM 任务视图梯度残差历史未建立稳定 selected 增量 | 不复刻 raw task-view residual EMA |
| EXP080 | A21 对匹配 PAIR Adam+EMA：KR Test +.004062、五 seed 全正；ML 约 −.000083；对 HyperGate 仍低 −.001347且逐格保护未过 | A21 是有条件线索，不是通用已验证方法；保留为对照，不把它当作新算法 |
| EXP083 A1 | Pairwise 辅助损失 E10 有早期收益，但 selected EMA AUC 均值未超过父臂，LL 上升 | 不把早期提升当最终方法收益 |
| EXP083 B1 | 同批相邻状态 PAIR 梯度新鲜度校正 B2−B1 未过 +.001 门，若干六格保护失败 | 排除再次扫描 γ 或相同 freshness correction |
| EXP083 C1 | 历史正确 pair 相对匹配随机记忆没有稳定增量；两种记忆在 E50 的局部收益未稳定转化为 selected 优势 | 不重做正确历史筛选和相同记忆机制 |

## 参数历史与梯度历史

- 固定参数 EMA：对已更新参数轨迹做平均，是读出/权重轨迹平滑；已有两数据集积极证据。
- Adam 动量：对梯度做一阶历史；其与参数 EMA 作用对象不同。
- DTH-PU：不是把上述两者混称为“历史”。它改变共享参数更新前的来源分解与非线性预条件过程。
- 固定 EMA 在新方法中是独立读出臂，报告 `online` 与 `fixed_ema`；不能只报 EMA 读出，也不能把 EMA 总收益归因给 DTH-PU。

## 必须从重复研究中排除

1. 同一梯度来源做统一 EMA 后再线性聚合（已知线性等价）。
2. 单纯按域设置不同 β 或不同 EMA 时间尺度。
3. A21 原始辅助梯度历史、低剂量、γ freshness correction 的直接复刻。
4. 历史正确 pair 筛选、随机记忆对照和梯度新鲜度扫描。
5. 只比较单步梯度 cosine、范数、方差或 E10/E50，不做完整训练。
6. 用 Equal 训练、主动劣化模型或事后选点制造收益。
7. 重新证明固定参数 EMA 有效。

## 工程上下文

已核对的路径：
- `m3oe/MDMTRec/models/multi_domain/model.py`
- `m3oe/MDMTRec/basic/layers.py`
- `m3oe/MDMTRec/trainers/ctr_trainer.py`（通用旧 trainer，不是 canonical 实验 runner）
- `experiments/conditional_information_momentum_20261102_v3/optimizers.py`
- `experiments/conditional_history_shared_update_20261122/history_controls.py`
- `research_reports/three_directions_20261128/FINAL_REPORT.md`
- `research_plans/26-11-29_gradient_noise_structure/06_CODEX_IMPLEMENTATION_SPEC.md`

Codex 必须继续从 main 中的 canonical run manifest、source receipt 和原始 runner 定位当前训练入口；不能根据上述通用 trainer 猜测。
