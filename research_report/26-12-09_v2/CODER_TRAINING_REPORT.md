# CODER IMPLEMENTATION REPORT · 阶段 1.1 训练与模型

## 实现

- 四个 KuaiRand Validation 臂共用 EXP085 A1 模型构造、初始化、Adam、Fast EMA 和自然行序，以及 EXP086 的 WD 训练配置。worker 对每个 seed 核对原生底座完整初值与归档，并记录 gate 替换前后同名底座参数的摘要。
- G-D0 保留全批自然前向，通过 vendored 高斯视图只增强 d0 的 33 个非域稀疏字段。噪声由原始行 ID、seed 和 epoch 决定。增强前向单独播种当前设备的 dropout，再恢复自然训练 RNG。损失替换按全批两任务的元素数归一化。
- ON、EMA 和 CTRL 共享 2,180,266 参数的模型结构。门选取当前域和任务的六项概率，按任务优先顺序调用塔。辅助特征输入、STAR 到门的输入和门中取用的锚表向量在指定位置 detach。CTRL 以零系数包含两个辅助损失，保留锚表的 Adam coupled WD 路径。EMA 训练先读上一步影子，Adam 后更新影子。Validation 的 online 与 ema_fast 按各臂的锚源定义评估。
- Validation 沿用 EXP085 指标，逐轮记录六格、域、任务、Macro、Traffic、Pooled 及机制诊断。门变化对齐冻结的 Validation 行槽位，门向量仅在内存中保留。G-D0 记录逐轮自然与增强 d0 BCE 的损失和、均值及比值，以及首个有效批次的标量摘要。
- CLI 接收四个固定臂、五个 seed、冻结数据根、参照预检收据和显式训练参数。每次运行创建独立 attempt。训练逐轮核对原始行序、暴露、更新和增强计数，增量原子写入 JSON 和 CSV。完成后复核全程预算，并按每个读出的全精度 Macro AUC 独立选峰，同值取最早轮。E10 和 E50 保留在逐轮记录中。模型、优化器和 EMA 状态保留在进程内。

## 检查

- 五个 seed 的初始 M3oE SHA 与 EXP086 WD 归档逐项相等。替换 gate 后的同名参数摘要逐项保持一致。
- 受控 CPU 小批覆盖零干预时的自然 BCE、梯度、Adam 与 EMA 更新；有效 G-D0 的分母、损失与梯度同源校验；逐行噪声、域字段与自然 dropout RNG；路由选择、归一化、辅助与门控梯度隔离、CTRL 的 WD；两步 EMA 更新次序；固定行的相邻轮诊断和峰值选点。
- RTX 3090 上的受控小批检查通过，G-D0 额外前向后 CUDA 与 CPU RNG 状态符合自然路径。
- 使用固定标量模拟 G-D0 和路由臂的完整记录交付。实际 worker 写出的 JSON、CSV、资源与成功收据均通过独立轨迹验收函数。
- 五个训练文件通过语法和行末空格检查，CLI 帮助通过。验证使用仓库已有的 `phase0-3-env`。独立运行环境的复核见主交付。

受控检查命令为 `python -B -m experiments.scheme1_decoupled_anchor_20261209.check_training --cuda 0`，由仓库物理根目录执行。正式 50 轮轨迹属于独立审查之后的运行阶段。
