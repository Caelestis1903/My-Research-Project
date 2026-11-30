# 09｜备选算法、风险与停止条件

## 备用算法 CAA
CAA 仅维护六个 cell 的 Adam moments，并按 canonical objective 的 π 加权聚合各 cell 的预条件更新。它移除 domain/task pooled states，是 DTH-PU 最强简单替代。若 CAA 达到主门且 DTH-PU 不超过 CAA，采用 CAA 或收窄结论，不保留层级复杂度。

## 主要风险
1. **梯度来源不可分离**：某些共享参数可能因 sparse embedding、detach gate 或参数支持不同而无法精确重构 canonical gradient。先做 closure；不能闭合的参数保留原生 Adam。
2. **层级状态支持不均**：部分 batch 某些 cell 不出现。使用独立有效时钟和父层级 fallback，禁止空 cell 假更新。
3. **WD 重复注入**：来源状态不得六次重复加入同一 coupled WD；全局锚点只注入一次，差分项使用纯数据梯度状态。
4. **状态显存成本**：global+domain+task+cell 状态在 S* 上增加较多 moment tensors；若无法承受，先评估 CAA，不擅自压缩后称同一算法。
5. **与 PUB/AdaTask 重叠**：若层级 update aggregation 已被现有方法覆盖，创新性需收窄；以准确实现和差异矩阵决定。
6. **选点与多配置偏差**：完整五 seed 网格选择会产生选择偏差；保留所有候选、报告完整区间，并将确认性 Test 与 Validation 探索分离。
7. **AUC/LL 取舍**：可能出现 AUC 提升但 LL 恶化；两者独立报告，不合并分数。
8. **骨干局部性**：只在 M3oE 成立不能宣称 MDMT 通用 SOTA。

## 停止条件
- 梯度 closure 在目标参数上无法可靠成立且无法从原 objective 修复；
- 所有层级配置均不优于 Adam+EMA，或六格保护失败；
- CAA 达标而 DTH-PU 无增量；
- 显存/训练开销不合理且没有低成本等价实现；
- 近邻方法对照显示实质运算等价，且没有可辨识的 MDMT 增量。
停止一个候选不是否定固定 EMA 的既有收益，也不否定历史信息方向的全部价值；结论只针对当前 DTH-PU 定义和已测适用范围。
