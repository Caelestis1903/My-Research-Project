# 26-11-30_v2｜MDMT 历史信息驱动的分层优化算法

**状态：研究方向已精炼，完整 Codex 实施规划已冻结；仅规划，不实现、不训练、不访问 Test。**

本轮按 research-refine → experiment-plan 顺序完成。核心决策：不继续修补 A21、C1/C2 或梯度新鲜度校正；将候选收敛为 **Domain–Task Hierarchical Preconditioned Update（DTH-PU，域—任务分层预条件更新）**。它保留全局 Adam 作为稳定锚点，在共享参数上分别构造全局、域级、任务级和域任务单元级的 Adam 更新，再以显式两因素交互组合更新。其价值必须由完整训练证明，当前不是已验证有效算法。

## 阅读顺序
1. [00_RESEARCH_DECISION.md](00_RESEARCH_DECISION.md)：研究决策与问题锚点
2. [01_CONTEXT_AUDIT.md](01_CONTEXT_AUDIT.md)：EXP020–083 审计与排重
3. [02_RELATED_WORK.md](02_RELATED_WORK.md)：相关工作和创新边界
4. [03_METHOD_REFINEMENT.md](03_METHOD_REFINEMENT.md)：DTH-PU 数学定义和伪代码
5. [04_HYPOTHESES.md](04_HYPOTHESES.md)：可证伪假设和机制预测
6. [05_EXPERIMENT_PLAN.md](05_EXPERIMENT_PLAN.md)：完整实验矩阵和阶段决策
7. [06_CODEX_EXECUTION_SPEC.md](06_CODEX_EXECUTION_SPEC.md)：工程实现合同
8. [07_METRICS_AND_DECISIONS.md](07_METRICS_AND_DECISIONS.md)：统计、性能门槛和晋级规则
9. [08_EXECUTION_RUNBOOK.md](08_EXECUTION_RUNBOOK.md)：执行顺序、恢复和交付
10. [09_ALTERNATIVES_AND_RISKS.md](09_ALTERNATIVES_AND_RISKS.md)：备选方案、失败解释和停止条件

## 唯一主方法与备选
- 主方法：DTH-PU；唯一主要贡献是把共享参数的域任务来源梯度分别转成预条件更新，并通过全局/域/任务/交互四层结构进行部分共享。
- 备用：Cell-Adam Aggregation（CAA），即只保留全局与六格独立 Adam 更新的加权聚合，不引入域/任务层级。
- 固定参数 EMA 作为独立读出因素，分别报告 online 与 EMA；不预设新算法必须依赖 EMA。

## 执行入口
Codex 从 [06_CODEX_EXECUTION_SPEC.md](06_CODEX_EXECUTION_SPEC.md) 开始。必须先审计真实训练入口和梯度重构，再实现；不得把通用 `CTRTrainer` 当作 canonical runner。正式训练矩阵、命令发现、Test 授权和 main 提交要求见 05–08。
