# 26-11-30_v1｜预测敏感随机梯度结构与 Adam 条件优化研究

**状态：PLAN_READY_FOR_IMPLEMENTATION_REVIEW**

本目录将最终确定的四个研究方向整理为一套可交付 Codex 的完整实验方案。方案以 EXP075、EXP074、EXP070/071、EXP083 和 RV-GNSA 为证据基础，围绕：

1. A：预测敏感的随机梯度残差结构识别（Prediction-sensitive Gradient Residual Geometry）
2. B：跨任务耦合的随机视图增强（Cross-task Coupled Random-view Augmentation）
3. C：Adam 状态条件下的预测敏感更新调节（Adam-conditioned Prediction-sensitive Update Modulation）
4. D：预测敏感梯度残差的时间持续性过滤（Prediction-aligned Temporal Residual Filtering）

本计划不是四个互不相关的噪声扫描。A 建立预测敏感作用对象；B 从输入视图端控制随机梯度联合结构；C 从 Adam 状态端控制残差的有效更新分配；D 检验预测敏感残差是否存在 Adam 与固定参数 EMA 尚未充分利用的时间持续性。

## 文件

- [00_MASTER_PLAN.md](00_MASTER_PLAN.md)：问题锚点、最终四方向、核心方法关系、约束与研究边界。
- [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)：完整实验矩阵、实验问题、对照、运行顺序、判定与阶段出口。
- [CODEX_EXECUTION_SPEC.md](CODEX_EXECUTION_SPEC.md)：代码审查、实现接口、张量/公式、训练执行、测试、产物和报告交付规范。
- [04_METRICS_AND_DECISION_RULES.md](04_METRICS_AND_DECISION_RULES.md)：统一指标、统计单位、性能门槛、机制门槛和多候选决策规则。
- [05_OUTPUT_AND_ARTIFACT_SCHEMA.md](05_OUTPUT_AND_ARTIFACT_SCHEMA.md)：目录建议、原始数据 schema、日志、报告及复现要求。

## 执行边界

- 本次提交仅新增研究规划文件，不修改模型代码、不启动训练、不访问 Validation/Test 数据。
- 后续 Codex 必须先完成源码审计、设计复核、实现复核和 smoke，再按阶段门执行。
- 不得自动启动后台 Agent、无人值守循环或未获授权的 Test 评估。
- 正式性能训练使用 MovieLens-1M、KuaiRand-Pure、M3oE fixed1、自然划分、Sample objective、seeds 2022–2026、50 epochs。
- Test 保持封存，直到用户另行授权并完成 Validation 决策冻结。
