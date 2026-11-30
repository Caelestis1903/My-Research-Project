# 07｜指标、统计与晋级规则

## 指标与选点
- Primary：六格 Macro AUC。
- 每个 arm、每个 seed 独立按 Validation 六格 Macro AUC 选点，严格并列取最早。
- 同一 selected checkpoint 报告六格 AUC、六格 LogLoss、Macro LogLoss、域级/任务级、Traffic 和 Pooled（口径分别保留）。
- LogLoss 独立评价；不能用 LL 改善替代 AUC。
- 训练阶段分析以 selected 为主，E10/E25/E50 和 selected 前曲线用于解释，不以 E10 正向替代 selected 负向。
- Test 只在 Validation 结果和候选身份冻结、用户明确授权后访问。

## 统计
- 配对单位为训练 seed 2022–2026；不把 epoch、cell、checkpoint 当独立样本。
- 每项比较报告五个 seed 原值、均值、样本 SD、配对差、双侧配对 t 95% CI、正向 seed 数。
- 六格逐格报告配对差和保护状态；Macro、Traffic、Pooled 不互相替代。
- 所有超参候选均使用五 seed，不用单 seed 选 λ；避免从同一五 seed 多网格结果中挑选后把普通 CI 当作无偏确认。最佳配置选定后需报告完整候选表及选择过程。

## 门槛
- 新机制相对 Adam+fixed EMA：候选门 ≥ +0.002 AUC（按项目当前新机制门槛）；改进既有优化机制的增量门 ≥ +0.001。
- 本轮 DTH-PU 相对 Adam+EMA 的主晋级门按新机制 +0.002 执行；若最终定位为对已验证 CAA 的改进，则 DTH-PU−CAA 使用 +0.001。
- 六格 Macro 配对保护线：每格平均 ΔAUC ≥ −0.001。
- 强发表模型竞争目标：相对最强匹配发表基线争取 ≥ +0.003；不得以 M3oE 内部比较替代 SOTA。
- LogLoss 不设与 AUC 混合的综合分数；明显恶化必须单独解释并由用户决策。

## 结论类别
- `DTH_METHOD_SUPPORTED`：相对 Adam+EMA ≥+.002，六格保护通过，且相对 CAA ≥+.001。
- `HIERARCHY_INCREMENT_ONLY`：相对 CAA ≥+.001，但相对 global Adam+EMA 未达到新机制门；只能报告为结构增量，不能称完整算法胜出。
- `CAA_SUFFICIENT`：CAA 达到主门且 DTH-PU 无额外层级收益；放弃层级模块，保留 CAA 作为备用方法。
- `GENERAL_OPTIMIZER_EFFECT`：task-only/domain-only 退化结构足以解释增益；贡献收窄为对应的一维更新机制。
- `EMA_DEPENDENT`：只有 EMA readout 增量成立；明确报告优化器与参数轨迹平均的交互。
- `NO_ACTIONABLE_INCREMENT`：所有候选相对 Adam+EMA 均未达到门槛，结束本轮定义，不继续堆叠模块。
