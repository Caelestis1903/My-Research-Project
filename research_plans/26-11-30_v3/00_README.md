# CCT：完整实现、实验与算法决策方案

**任务状态：`PLANNED_NOT_EXECUTED`。** 本目录是可以交给Codex实施的正式研究规划，核心对象为上传原稿的 **Contrast-Covariance Transport（CCT）**。目标是构建有可靠增量和竞争力的MDMT推荐方法。原始CCT必须完整实现、训练和报告；修订以独立编号比较，最终依据结果选方法。

研究源码基准：`Caelestis1903/My-Research-Project` 的main提交 `c438e2153d057f233d04a5ebe236ef861f7a0219`。任务原文和三页算法PDF保存在 [sources](sources)。本包已完成材料阅读、数学落实、源码对照、实验矩阵、执行与报告合同以及独立方案审阅；算法代码实现和真实训练是下一阶段工作。

## 1. Codex任务入口

执行本包时，从当前仓库的 `AGENTS.md` 和 `start.md` 读取仍适用的环境/执行规则，再按下表读取本规划。以本轮CCT用户任务为研究范围，不恢复旧研究循环或后台driver。保留当前main新增工作；只对会影响模型、人口、协议或对照身份的变化作source delta审查。

| 文件 | 必须落实的内容 |
|---|---|
| [01_RESEARCH_CONTEXT.md](01_RESEARCH_CONTEXT.md) | 完整历史依据、可接受结论、A21/EMA/PAIR/Gaussian继承关系与具体研究问题 |
| [02_CCT_MATHEMATICAL_SPECIFICATION.md](02_CCT_MATHEMATICAL_SPECIFICATION.md) | 固定输入空间、独立配对、四矩历史、岭模型、signed损失/梯度、全部控制的数学定义 |
| [03_IMPLEMENTATION_SPECIFICATION.md](03_IMPLEMENTATION_SPECIFICATION.md) | 实际源码接入、模块/张量/伪代码、detach、RNG、历史时序、数值处理、RAM恢复和测试 |
| [04_EXPERIMENT_MATRIX.md](04_EXPERIMENT_MATRIX.md) | 每个arm的身份、matched对照、42个必做版本、竞争调优、条件扩展和阶段产物 |
| [05_HYPERPARAMETER_PROTOCOL.md](05_HYPERPARAMETER_PROTOCOL.md) | 完整数值范围、确定搜索顺序、同机会预算、开发/正式/最终Test分离与冻结 |
| [06_MECHANISM_ANALYSIS.md](06_MECHANISM_ANALYSIS.md) | 同步诊断、真实Adam反事实、MDMT来源支持匹配、selected之前的证据与决策 |
| [07_EXECUTION_RUNBOOK.md](07_EXECUTION_RUNBOOK.md) | Codex CLI合同、六阶段流程、监督调度、资源账本、恢复、Test关口和提交 |
| [08_EVALUATION_AND_DECISION.md](08_EVALUATION_AND_DECISION.md) | 独立选点、完整指标、五seed配对、阈值、六格保护及不同结果下的算法选择 |
| [09_REPORTING_AND_CONTEXT_UPDATE.md](09_REPORTING_AND_CONTEXT_UPDATE.md) | 精确结果schema、主报告、可复核图表、结论层次和上下文只写更新 |
| [10_SOURCE_AUDIT_AND_REVIEW.md](10_SOURCE_AUDIT_AND_REVIEW.md) | 全文阅读覆盖、关键源码事实、正式基线源码恢复锁及规划验收边界 |
| [11_PLAN_REVIEW.md](11_PLAN_REVIEW.md) | 独立方案审阅、发现问题和最终处理 |

机器入口为 [protocol.json](protocol.json)、[experiment_matrix.json](experiment_matrix.json)、[task_checklist.json](task_checklist.json)、[source_manifest.json](source_manifest.json)。JSON的selector是确定的开发结果引用，须由新 `roster` 实现解析成完整数值配置；不能直接把字符串selector传给训练器。运行本包的静态检查：

```bash
python research_plans/26-11-30_v3/validate_plan.py
```

该脚本只检查规划文件。真正研究CLI由S1实现，统一为 `python -m experiments.cct_20261130_v3.cli`，其子命令和完整项目Python路径见07。本包不把尚不存在的runner描述成可立即训练的既有命令。

独立方案审阅结论为PASS；审阅记录入包后的最终整包校验收据见 [PLAN_VALIDATION.json](PLAN_VALIDATION.json)，包含源文件快照、矩阵、配置、任务依赖和文件引用检查。

## 2. 已冻结的科学与工程选择

1. **保留原始CCT。** C05采用固定随机投影、格内独立均匀有放回pair、旧历史四矩、偏差修正、正岭解、当前中心化及原始正号 `+λ mean(a·m)`。不先改符号、裁剪系数或替换Adam。
2. **严格匹配普通PAIR。** 既有PAIR采样和CCT不同，因此C02单独实现当前自然batch的每有效格M256；C03/C04原样A21系列与C07适配版分开。C05必须同时面对Clean EMA与Gaussian EMA等强参照。
3. **区分信息和用法。** 历史标量、当前拟合、shuffle、等龄replay、同历史soft KD、当前置信度、非负权重、反向传输和简单margin方差各有确定公式与决策用途；p/q等价只作验收。
4. **保留signed数学含义。** 正a对应辅助margin缩小方向，负a对应扩大方向；零和不意味着零参数梯度。真实网络共享和Adam会改变实际更新效果，以同状态诊断和完整selected结果判断。
5. **MDMT细粒度不预设优胜。** 原生GLOBAL/DOMAIN/TASK/CELL决定实际算法；另用六预测器、同历史支持、同公共时钟的H10–H13区分来源混合。更简单组织若更好就采用。
6. **组合视图一致。** 主Gaussian+CCT仍用clean输入的pair margin、q与固定ψ；Gaussian只替换D0点式目标。Online/EMA是同轨迹独立选点的读出因子，保留总套件与历史组件两套因子分析。
7. **公平调优与受控对照分表。** matched继承原始CCT配置，competitive给强替代同等有意义配置机会，允许其自己选历史衰减/岭尺度；不靠给replay/KD冻结不合适参数制造CCT优势。
8. **复用真实fixed1。** 保留现行自然BCE浮点路径、raw-logits同次前向、gate detach和固定EMA；P05包含真实任务专家及DT；CCT使用普通coupled Adam。
9. **状态按现行RAM规则管理。** named shared memory、完整恢复与实际读回；writer退出不等于状态遗失。selected-prestep诊断先完成或独立保留，最终Test只需selected compact模型。
10. **最终以方法收益作决策。** 更准历史预测、更稳定梯度或更少翻转不能替代selected AUC/LL。原始算法、有效修订、简单替代均保留完整结果；没有有价值增量时完成报告并结束扩张。

## 3. 主实验固定协议

| 设置 | MovieLens-1M | KuaiRand-Pure |
|---|---:|---:|
| 主骨干 | M3oE fixed1 | M3oE fixed1 |
| Train行数 | 800167 | 2006132 |
| 数据/任务 | 既有自然80/10/10；rating>3、rating>4 | 既有自然80/10/10；click、long_view；tab0/1/4 |
| 正式seeds | 2022、2023、2024、2025、2026 | 同左 |
| 训练 | 50 epoch；batch40960；自然shuffle、保留尾批 | 同左 |
| Adam | lr .01，betas .9/.999，eps1e−8，coupled WD1e−4 | 同左，WD1e−5 |
| 固定参数EMA | .9828205985452511 | .995 |
| CCT开发起点 | K64，M256，β_h=.99，ρ=.01，α=.05，λ=.2 | 同左 |
| Gaussian D0 | κ=.05、mix=.5 | κ=.1、mix=.5 |
| 主选点 | Online/EMA各自Validation六格Macro AUC严格最大，精确并列最早 | 同左 |

LogLoss绑定各自AUC选择点；其数值处理精确复用现行metrics的两个log项−100截底。新机制候选增量线为+.002、已有效机制改进为+.001、对最强同协议发表模型目标为+.003；逐格五seed平均ΔAUC不得低于−.001。所有阈值带明确参照，稳定小增量保留，LL独立评价。全文、数值和来源以03/05/08为准。

## 4. 完整矩阵和预算

| 阶段 | 必做版本 | 数量 | 两数据×五seed名义槽位 |
|---|---|---:|---:|
| S2 主性能 | C00–C07、B01/B02 | 10 | 100 |
| S3 机制对照 | M00–M10 | 11 | 110 |
| S4 MDMT/参数作用 | H01–H03、H10–H13、P01–P05 | 12 | 120 |
| S5 组合 | G00/G01 | 2 | 20 |
| S6 敏感性 | S01–S07 | 7 | 70 |
| 合计 | 42个必做版本 | **42** | **420** |

420是正式计划槽位，不是已经完成的训练数。Online/EMA不翻倍计数；B00是C00/Online别名。精确相同的开发与正式配置可复用，但须有完整曲线、身份、状态和资源收据。

原始PAIR/CCT开发最多84槽；13个强替代的开发上界752槽，冻参后competitive正式至多130槽；最终修订基础开发至多32槽。H20、增强pair视图、M匹配PAIR、最终组合、两骨干及Gaussian跨骨干组件锚按明确门启动，分别列在机器矩阵；正式基线技术适配所需HPO也单独登记。预算按真实配置去重、实际完成与实测资源报告，不把名义数当计算公平或GPU小时承诺。

## 5. 执行顺序与完成条件

**S1 实现与正确性：** 先source/data/baseline audit，再由独立coder实现03；新reviewer核对数学、时序、match与恢复；完成单元、p/q等价、零机制快路、连续/恢复一致、真实batch测试。正确性通过即进入完整训练，不设置机制预测或早期AUC门。

**S2 主性能：** 两开发seed完整50轮选定并冻结配置，完成主矩阵全部五seed；主结果同时对原模型、EMA、PAIR、A21和发表基线作明确比较。一个seed或E10负向不取消核心。

**S3/S4 机制与MDMT：** 完成matched及competitive对照、四种原生粒度、匹配来源池与参数组；每个结论落到保留/简化/修改哪个算法构成。必要H20按门执行。

**S5 组合与修订：** 先完成原始CCT的Gaussian/EMA交互，再从已支持的组织、传输、聚合构成最终候选；只有直接相关且有决策价值的扩展可以进入。

**S6 最终验证：** 完成全部规定敏感性，满足门后进行MMoE/HyperGate直接迁移和对应消融，冻结最终算法及Test清单。输出完整Validation报告、资源、独立结果review及上下文更新。

最终Test关口来自上传任务的明确要求：**算法、超参数和评价协议冻结并获得用户授权后才能运行**。本规划不访问Test。未来尚无授权时先完成已授权的全部Validation工作和可审核冻结清单，不反复在正常实现/训练阶段请求确认。

## 6. 给执行Codex的直接指令

> 执行 `research_plans/26-11-30_v3/00_README.md` 及关联规划。先读当前AGENTS/start与source audit，按DESIGN→独立IMPLEMENT→独立REVIEW→当前会话监督RUN→ANALYZE推进。忠实保留原始C05，完成42个必做版本、规定竞争调优与已触发扩展；两数据五seed50轮，Online/EMA独立Validation选点，完整报告负结果和成本。按09生成报告与上下文更新。最终Test仅在冻结并有明确授权后运行。不要重新设计核心算法、启动无关机制或旧后台研究循环。

本包中的原始公式、数值候选、匹配关系、判定和产物schema已经确定。执行中发现实质矛盾应记录并修复对应规范/实现，不用临时改变采样、监督质量、历史时钟或选点来使结果通过。
