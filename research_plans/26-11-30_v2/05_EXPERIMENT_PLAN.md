# 05｜完整实验计划（experiment-plan）

## 冻结主张与主要对照

- Primary：DTH-PU 的域—任务分层预条件更新能在同一 M3oE fixed1 训练目标下，超过 global Adam + fixed EMA。
- Supporting：层级共享优于 CAA 六格独立 Adam 更新聚合，说明域/任务结构具有独立作用。
- Alternative：收益仅来自多个 Adam 分支、额外状态/计算、EMA 读出或训练预算变化。
- 最低证据：梯度重构闭合；DTH-PU 与 global Adam+EMA、CAA+EMA 的五 seed 完整训练比较；六格保护通过；AUC 增益达到既定门槛；统计配对与实现身份完整。

## MUST-RUN 矩阵

### M0：基线与实现对齐
- B0：M3oE fixed1 + canonical Adam。
- B1：M3oE fixed1 + canonical Adam + fixed parameter EMA。
- 复用 main 中身份完全匹配且可审计的有效端点；如 source/config/data/split/seed/selection 任一不匹配，补跑。不得为了省成本复用身份不明的历史数字。

### M1：核心算法臂（两数据 × seeds 2022–2026）
| 臂 | λD | λT | λDT | 目的 |
|---|---:|---:|---:|---|
| G-Adam | 0 | 0 | 0 | 全局 Adam 退化端点 |
| D-only | .5 | 0 | 0 | 域级状态 |
| T-only | 0 | .5 | 0 | 任务级状态 |
| D+T | .5 | .5 | 0 | 双主效应 |
| CAA | 0 | 0 | 1 | 六格独立更新的最简单替代 |
| DTH-PU | .25 | .25 | .5 | 主候选初始组合 |
| DTH-PU-strong | .5 | .5 | .5 | 层级共享强度控制 |

以上七臂均跑 online 与 fixed EMA 读出；online/EMA 是同一条训练轨迹，不重复计 seed。每个配置两数据集均完成五 seed、50 epoch。若 M1 选出的 DTH-PU 系数不满足预注册候选的增量门，允许基于完整五 seed Validation 结果选出配置，但不得新增任意网格；最优配置固定后才进入 test 授权流程。

### M2：关键消融与公平成本对照
- 去除域项、去除任务项、去除交互项（与 M1 已有臂复用，不重复训练）。
- matched-compute global Adam：通过不反馈的额外 shadow 计算匹配训练 wall-time，不改变 Adam 参数更新。
- matched-state simple alternative：CAA。
- fixed EMA off/on 的 2×2 读出比较。
- 参数支持/缺失梯度/fallback 的逐组报告。
- 若 M1 已包含完全相同臂和 source identity，复用端点并记录复用来源。

### M3：相关算法对照
MUST-RUN：在相同 M3oE、目标、seed、数据协议中实现最接近且可公平适配的 PUB、AdaTask、MoCoGrad 中至少两种。先核对原论文算法和公开实现；不能准确复现时，标记 adaptation 并说明偏差，不能冒称原作者实现。若有已发表 MDMTRec 模型的正式复现接口，按其自身规范比较，不强行改变骨干。

### M4：跨骨干验证
当且仅当 DTH-PU 在两数据集至少一个数据上超过 Adam+EMA ≥+.001、六格保护通过，且另一数据集没有超过保护线的明显损害，进入第二骨干。优先使用仓库已具备且可审计的 HyperGate/AutoIFS 实现；选一个可复现骨干并保持其原生目标与 optimizer 规范。五 seeds 2022–2026，比较 base、base+EMA、DTH-PU、DTH-PU+EMA、CAA+EMA。

## OPTIONAL
- 低秩压缩状态：仅当实际显存开销阻碍完整训练时启动；先对已记录状态做低秩重建误差和更新误差分析。
- 更大域/任务配置：只有取得可复现数据与模型后才启动。
- 额外鲁棒性/部署开销：主性能通过后执行。

## OMIT
- A21 原始配置重训、γ freshness scan、历史正确 pair bank、动态 EMA ρ、统一 EMA 线性分解、随机输入视图噪声。
- 不做单步诊断后就结束；必须完成完整训练。
- 不以主动劣化基线为参照。

## 运行顺序与决策
1. S0 source audit + gradient closure + 数学退化测试。
2. S1 实现 DTH-PU、CAA 和原生 Adam，完成 CPU/GPU smoke、状态恢复、RNG 和 one-step exact tests。
3. S2 两数据完整 M1 五 seed；每臂独立 validation 选点。
4. S3 统计分析，冻结最佳配置与 Test 申请材料；不得自行访问 Test。
5. S4 PUB/AdaTask/MoCoGrad 对照，若无法公平实现则先完成可复现算法中至少两项。
6. S5 条件触发跨骨干验证。
7. S6 完成论文级报告和 main 上下文更新。

## 预算
M1 上限 7 arms × 2 datasets × 5 seeds = 70 条训练轨迹，每条 50 epochs。B0/B1 可复用身份匹配历史结果，否则最多补 20 条。M3/M4 按实际实现和触发条件单独列预算，不在未检查资源前虚报总 GPU 小时。
