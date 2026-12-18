# EXP092 · 独立科研证据审查

## 结论

**PASS，研究证据和交付数表通过审查。** 四项复现精度目标仍为 **FAIL**。按预定 ±1.5% 阈值，历史 C3/C4 达标 1/4，本次纸面学习率选择 R1/R1 与统一六候选选择 R1/C4 均达标 0/4。新增实验支持学习率、批量影响统一协议下的优化表现，削弱了测试条件足以解释论文差距的假设。

审查对象为 [DESIGN](../../experiments/ple_recheck_20261218/DESIGN.md)、[实现审查](../../experiments/ple_recheck_20261218/REVIEW.md)、[研究报告](REPORT.md)、[复算说明](README.md)、[原始执行收据](raw/resources/EXPERIMENT_EXECUTION_REPORT.json)、EXP091 归档以及 EXP092 [索引](../../mdmt_research_context/01_AI_EXPERIMENT_INDEX.md)、[方案和证据](../../mdmt_research_context/02_AI_EXPERIMENT_DETAILS/EXP092.md)、[结果](../../mdmt_research_context/03_EXPERIMENT_RESULTS/EXP092.md)。训练提交为 `e42479d328eace4000962af0c3acf83f2f039a09`。

## 独立核验

| 项目 | 核验结果 |
| --- | --- |
| 训练完整性和预算 | MovieLens、KuaiRand 各有 10 条 CUDA fit，分别 218、251 轮。执行收据与日志计数和归档文件 SHA-256 一致。逐轮核验三域行数、标签数、更新步数、路由 seed、实际 optimizer LR 和 WD。R1/R2 唯一差异分别为相对历史控制的 LR、相对 R1 的 batch，所有新轨迹按 patience 停止，最早最高点均早于末轮。 |
| 历史对照与选参 | 独立遍历 40 条 EXP091 和 20 条 EXP092 的逐轮 Validation 六格及曲线，核对严格最早最高点、五峰均值和原精度排序。新组两数据集均选 R1，全部六项分别选 R1、C4。新旧人口的原始文件、各分割行指纹、数组哈希、编码和缩放指纹一致。两份历史 freeze、SOURCE 和当前每组 59 个源文件的摘要均吻合。 |
| Test 授权及端点 | 两数据集各有唯一组授权，冻结前完成全部候选，授权后各读取一次 Test 并产生 5 个 R1 端点。逐 seed 核对冻结配置、选择轮次、三域状态哈希、Test 行指纹、端点与计分日志、组汇总和文件哈希。统一 KuaiRand 结果引用 EXP091 C4 的原冻结端点。 |
| 指标与推断 | 从独立读取的原始收据复算 60 个 Validation 行、12 个候选摘要、20 个 Test 行、56 个论文比较行和 112 个同 seed 配对统计。配对区间使用 df=4 的双侧 95% t 分位数，标准差使用样本 SD。所有比较项吻合。另独立核对 M3oE v3 Table 2 的 PLE-MTL 四项 Overall、十二格 AUC 及 §3.3 学习率。 |
| 聚合及输入诊断 | 复算 24 个 Train 基率参照、4 个 LogLoss 汇总诊断、6 个分域切分交集、6 行 MovieLens 与 8 行 KuaiRand 元数据覆盖率。当前自然人口与 EXP091 一致。输入来源收据中的替换事件数、域计数和摘要关联一致。 |
| 可用性 | 执行 README 的离线复算命令，CSV diff 无输出，3 项复算测试通过。归档联合测试记录为 54/54。训练命令采用独立环境、绝对路径、有序 seeds 与分数据集输出目录，入口支持文档所列参数。 |

论文参照：[M3oE v3 §3.3、Table 2](https://arxiv.org/pdf/2404.18465v3)。完整数值见 [总体偏差](analysis/overall_gaps.csv)、[候选](analysis/validation_candidates.csv)、[配对差](analysis/paired_changes.csv)、[原始执行收据](raw/resources/EXPERIMENT_EXECUTION_REPORT.json)。

## 科研解读核验

- **STRONG**　MovieLens R1 相对 C3 的 Test AUC 增益为 +0.005522，5/5 同向，区间 [+0.004347, +0.006697]。LogLoss 降低 0.005916，5/5 同向，区间略跨零，报告标为 **MEDIUM** 合理。KuaiRand R1 两项差异方向均随种子变化，区间跨零，稳定 Test 改善证据为 **WEAK**。KuaiRand AUC 距论文缩小，其余三项 R1 偏差扩大。性能改善与达到固定复现目标是独立判断。
- **STRONG**　R2 在 10/10 对中降低 Validation 峰值 AUC，更新数从 392/981 降至 20/51。KuaiRand 选中轮 LogLoss 改善，且大域两格 AUC 均值改善，保留了与总体 AUC 方向相反的结果。20/20 新轨迹在选中轮之后训练 BCE 下降且 Validation 两项恶化，支持本地选点后过拟合。训练预算满足预定停止规则。R2 的效果证据范围为 Validation。
- **STRONG**　保持 R1 各域两任务等权，MovieLens 任意非负归一化域权重的 LogLoss 上界为 0.514272，低于 0.5564265 的目标下界。按样本数加权的两数据集偏差均扩大。KuaiRand 域均值范围覆盖目标区间，作者实际汇总方式仍待查。KuaiRand Train 正例率常数参照的六格 Test LogLoss 均值为 0.474370。
- **MEDIUM**　输入收据和诊断表支持行序、先分域与先切分改变成员关系及特征覆盖的具体路径。例如 MovieLens d0 的 Validation 用户覆盖率为 23.05% 与 43.17%，KuaiRand tab 0 的域内八字段组合覆盖率为 13.88% 与 99.41%。替换交互数 355464 为事件键保留重复次数的集合差。作者是否采用早期本地文件的行序尚未知，来源归因和替代划分实际性能效应均为 **WEAK**。报告将这些观测限定为元数据诊断，符合现有证据。
- 域大小使用 Train 自然行数，难度以同协议基线逐域逐任务的 AUC 描述。MovieLens 最大域两任务基线 AUC 均最低，KuaiRand 大域两任务对干预的变化方向相反，当前矩阵缺少一致的小域改善、大域下降模式。报告保留这一结果及相反方向现象。

## 问题、修正和边界

**CRITICAL / MAJOR / MINOR**　未发现需要修正的证据偏差。报告保留论文差距、区间跨零的结果及两套配置选择；数表、索引和方案记录一致。当前审查新增此文。

本次审查核验归档、文件身份、标量计算和公开论文来源。行序及特征覆盖的原始观测依据已归档元数据，完整样本身份比较和模型状态的逐张量验证依赖运行时收据。作者的 PLE 专用脚本、实际分割键、选中轮次及 LogLoss 汇总仍缺直接证据，限制对论文差距的原因归属。下一项有判别力的调查是取得作者分割指纹和训练/计分入口，再按已确认的协议差异设计单因素 Validation 比较；该对照尚未运行。

设计第 11 节的当前有限矩阵已经完成，未定位需要修正重跑的错误。可交付本轮全部记录，保留复现精度未达标结论。

## 事后诊断增量复核

**PASS**　独立复算60条曲线的分域最早AUC峰值、同轮LogLoss及同步峰值差，12组平均ΔLogLoss绝对值最大为0.003497。32行模型间差值、同seed差及方向计数均吻合冻结端点和论文刊出值除以100后的原值。相同加性偏移解释与观测差值不符，具体原因仍待验证。两表均为存档标量的派生统计，分域选点仅描述Validation曲线。[分域峰值](analysis/validation_domain_peaks.csv)、[PLE与MMoE差值](analysis/ple_mmoe_contrast.csv)。
