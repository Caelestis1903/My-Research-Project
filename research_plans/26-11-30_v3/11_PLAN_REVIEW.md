# 11｜方案审核修订记录

**状态：本轮方案与代码修订已通过静态校验（`PLAN_VALIDATION.json`），尚未启动实际训练。** 原始 CCT、五个正式 seed 和必要的超参数搜索均保留；并已修复部署路径解析、`SUPERVISION.lock` 路径、`M02` 梯度探针文档口径，以及放松 `selection_hash` 代码字节硬锁与旧依赖目录硬锁。

本轮将旧审阅中发现的实现和证据缺口落实到规范、机器清单和静态检查规则：

| 审核发现 | 本轮规范修订 |
|---|---|
| 分轮选参可能在候选/两个开发seed尚未完成前就排名晋级 | 每轮所有候选都以2022、2023各跑满50 epoch；轮内全部完成后按两seed平均Validation selected EMA AUC排名并冻结，再生成下一轮。正式阶段精确复用已完成的开发轨迹。 |
| M03没有与其他竞争候选同等的强度调参机会 | `C05/C06/M03/M04` 均在同一冻结 $(K,M,\beta_h,\rho,\alpha)$ 形状下扫描六个 $\lambda$；`M06` 扫六个 $\gamma$。5×6×2数据×2开发seed，最多120开发槽；五个winner正式五seed最多50槽。 |
| M02只记录标量损失，无法支持梯度机制描述 | M02最多5个固定锚点记录同状态未置换C05 signed项与M02 coefficient-shuffled项的损失、梯度范数比、余弦、有效格及pair hash。只用 `autograd.grad`，不改训练状态、optimizer或RNG；不恢复L2 Adam shadow、JVP或完整诊断面板。 |
| Test仅按某一个最终指标配对，缺少固定comparison family、B00别名、端点或seed完整性 | Test freeze 显式给出 `{family_id, method:{method_id,role,readout}, references:[{method_id,role,readout}]}`；默认包含 `C05_MAIN`、`C05_ONLINE`、`FINAL_METHOD`，竞争family只有预声明后才纳入Test。每个family须覆盖两数据×五seed并完整配对；B00是C00/online别名。 |
| matched/competitive逻辑槽可能因物理轨迹复用而丢失，运行源码身份可能仅由HEAD代表 | 只对完整物理身份相同的运行复用；逻辑family/method/role/config槽和别名映射仍保留。来源hash覆盖实际导入的本地依赖内容，Git HEAD仅记作溯源。 |
| HyperGate fallback 缺yaml触发并不存在的16点技术HPO门 | 使用03定义的完整重构配置并标记 `RECONSTRUCTION_NOT_EXACT`；固定HyperGate结构、辅助目标和优化配置，不再设技术HPO候选或触发条件。 |

## 预算与推进

核心矩阵仍为31版本、310正式槽。基础上限为：核心310 + 原始开发84 + competitive开发120 + competitive正式50 = **564槽**。条件正式扩展最多140槽，最终修订开发最多32槽，另行计入。物理轨迹精确复用会降低实际训练数，但不减少逻辑比较槽或配对记录。

运行接口按顺序推进Stage 2至Stage 6：`run --advance --through-stage N --supervised`，省略 `--through-stage` 时默认到Stage 2。S2是默认推进边界；要继续到S6需显式指定6。阶段内部执行预注册的分轮选参与阶段完成规则。

## C05 保真

`C05` 仍按 [02_CCT_MATHEMATICAL_SPECIFICATION.md](02_CCT_MATHEMATICAL_SPECIFICATION.md) 实现固定输入投影、格内独立有放回pair、旧历史四矩与偏差修正、正岭解、当前中心化detach系数以及原式正号 `+lambda * mean(a*m)`。其竞争扫描保留非零匹配CCT配置用于主方法报告；若竞争family选中零点，只能按冻结身份报告其退化关系，不能覆盖C05原式结果。

前一轮已删除过度防御性实验臂、参数组mask和重型shadow诊断的记录仍有效。本轮仅增加五个必要竞争family中的两个family、有限M02同状态梯度记录、stage推进和配对完整性规则，不恢复先前删除的防御性设计。
