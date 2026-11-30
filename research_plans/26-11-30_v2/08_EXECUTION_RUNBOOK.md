# 08｜Codex 执行手册

## 阶段 S0：来源审计和梯度闭合
- 读取三份 main 上下文文件及本目录全部规划。
- 定位 canonical trainer、objective、optimizer、EMA、checkpoint、data loader 和命令。
- 完成六格梯度来源与 canonical gradient 的数值闭合。
- 产出 source audit、parameter support manifest、gradient closure report。
- 任一数据集无法闭合时，先修复定义；不能带着错误来源继续。

## 阶段 S1：实现与数学测试
- 实现 DTH-PU 和 CAA。
- 在 CPU/GPU 小批量完成退化点、one-step/multi-step、WD、None/sparse、RNG、EMA、resume 测试。
- 完成独立 code review。
- 通过后进入完整训练，不以 smoke 结果做研究判断。

## 阶段 S2：完整 M1 训练
- 按 05 中 7 arms × 2 datasets × 5 seeds × 50 epochs 执行。
- 不进行最小 seed 预筛；每个预注册 arm 完整五 seed。
- online/EMA 分别独立选点；同轨迹双读出不计两条训练。
- 每完成一臂，先核验完整收据和结果文件，再进入下一臂；中断恢复必须从验证过的完整 checkpoint 恢复。

## 阶段 S3：分析和冻结
- 生成所有 seed 配对结果、六格保护、LogLoss、资源成本和机制诊断。
- 冻结最佳 DTH-PU 参数及主结论。
- Test 不自动访问；生成申请报告等待明确授权。

## 阶段 S4：近邻算法对照
- 优先实现 PUB、AdaTask、MoCoGrad 中算法与当前模型最适配且可公平复现的至少两项。
- 先做论文/代码级实现对照审查，再启动五 seed完整训练。
- 若只能做近似 adaptation，明确命名，不冒称官方复现。

## 阶段 S5：跨骨干
- 仅在主算法达到晋级门后触发。
- 选一个具备真实可运行代码、自然数据协议和可审计基线的第二骨干。
- 完整五 seed比较 base、base+EMA、DTH-PU、DTH-PU+EMA、CAA+EMA。

## 阶段 S6：报告和提交
- 输出 FINAL_REPORT、run manifest、source manifest、paired CSV、six-cell CSV、selected endpoints、decision JSON。
- 更新 main 的 01/02/03 上下文，追加实验记录，不覆盖旧历史。
- 将实现、报告和上下文更新提交 main；提交前检查 diff，不修改历史原始数据。

## 资源和失败恢复
- 不预估 GPU 小时，直到 Codex 读取当前 GPU 型号、显存、可用性和历史 run cost。
- 每个 run 使用独立 run ID、原子 checkpoint 和收据。
- OOM、NaN、state mismatch、数据身份变化或 RNG drift：立即停止该 run，保留失败日志，不把失败当有效 seed。
- 重跑必须记录 attempt id；同一 seed 的有效轨迹只计一次。
- 禁止后台无限循环和自动增加轮次。
