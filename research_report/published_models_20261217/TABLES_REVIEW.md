# 标量导出独立审查

## 1. 审查结论 · FAIL

MultiFS 导出接受硬掩码与自然 Train 覆盖相互矛盾的收据，可把三域所有槽位都被屏蔽的任务标记为全部字段保留。该标记直接用于判断筛选机制，并随正式表发布。修复范围在离线导出及其夹具。冻结训练版本为 `912c88a9f94437d816093df8d75fd6384565014b`，本次审查的 `tables.py` SHA-256 为 `f934e979a68a9d66d562866134368d9766e6246509b6caf3fc13a98977468b57`。 [导出设计 §3、§5–6](TABLES_DESIGN.md) · [实现报告](TABLES_IMPLEMENTATION.md)

## 2. 逐项验收

| 条款 | 判定与证据 |
| --- | --- |
| §2 固定矩阵、入口与依赖 | 通过。导出从固定 Git 版本读取配置，按原序浅合并 `base` 与候选，检验两数据集的四模型和 2022–2026 共 130 条轨迹。默认路径相对脚本，参数可指向临时目录。实现复用 EXP088 标量 helper，导入测试检查无训练模块。 [导出入口](tables.py#L790) · [配置核验](tables.py#L148) · [导入测试](test_tables.py#L355) |
| §3.1–2 来源、人口和支持量 | 通过。源码收据重算摘要、核对实际路径集合和固定版本字节哈希。组内比较来源、有效配置、人口身份及 schema。人口的原始文件、分割数组、行键、词表、缩放和计数指纹与固定协议一致。逐轮及 Test 六格核验正负例、基率与指标范围，逐数据集和 split 对齐历史支持量。 [源码与指标](tables.py#L120) · [组身份](tables.py#L596) · [runner 收据](../../experiments/published_models_20261217/runner.py#L59) |
| §3.3–4 两层选点和预算 | 通过。按候选、seed、阶段和一基轮次消费事件。成员域或任务、route seed、样本、标签与累计更新同冻结 runner。以 `math.fsum()/6` 重算未舍入的 final AUC，严格刷新并校验对应峰事件与 `fit_complete`。候选以五个峰值均值排序，精确并列保留首项。复算至少 20 轮、10 轮无刷新早停、E50 刷新才延长至 E75，以及任一候选至少两 seed 选中 E75 时封存 Test。 [导出重放](tables.py#L407) · [runner 选点](../../experiments/published_models_20261217/runner.py#L303) · [预算测试](test_tables.py#L304) |
| §3.5–6 授权与端点 | 通过。代码与 runner 的顺序一致，依次为冻结、授权、一次 Test 预处理、五个有序端点和结束。授权绑定冻结文件 SHA-256、来源、候选配置、两个 Test 行指纹和五个状态选点。端点文件、事件及摘要互验，均值、样本 SD 与恢复／评价成本独立重算。缺件、失败、Validation-only、超预算和多余事件会退出，正式生成在八组及参照验收之后。 [导出授权与端点](tables.py#L516) · [冻结和预算门](tables.py#L657) · [runner 正式收据](../../experiments/published_models_20261217/runner.py#L490) |
| §4 历史端点、地区指标与配对 | 通过。两个历史 CSV 的实际 SHA-256 与设计一致。按完整来源、模型、arm、estimator、数据集、split、seed 键核对两表，覆盖 EXP068 三个和 EXP088 七个 online 参照。MGOE KuaiRand 2026 保留端点 ID `14fea292d97547b2b7714e75e32a74c071f35c2d321654f51317eb0d396a4757`。六格 Macro、分域两任务平均和分任务三域平均先按 seed 计算，随后跨五 seed 求均值与样本 SD。每数据集 46 对，差值为前者减后者，AUC 正差、LogLoss 负差计胜，精确零计平，95% t 区间使用自由度 4。夹具核验八表行数、行键及重复导出的字节一致性。 [历史合并](tables.py#L213) · [历史正式端点](../published_models_20261215/final/test_seed_metrics.csv#L96) · [历史核验端点](../published_models_20261215/tables/seed_metrics.csv#L241) · [配对与汇总](tables.py#L699) · [EXP088 统计 helper](../published_models_20261215/tables.py#L676) |
| §4、§6 论文值与比较方向 | 通过。已逐一核对 MMoE-MTL、PLE-MTL、STAR 在原表的 36 个六格 AUC 和 12 个 Overall 值。导出除以 100，使用本地均值减论文值，区分本地六格 Macro 和论文 Overall，保留 MMoE − PLE 及两个数据集各自主参照的判读输入。MultiFS 的公开参照由子设计记录。 [论文常量](tables.py#L71) · [论文差值](tables.py#L736) · [M3oE v3 表 2](https://arxiv.org/pdf/2404.18465v3) · [MultiFS 公开参照](../../experiments/published_models_20261217/MULTIFS_DESIGN.md#8-必要比较与公开参考) |
| §5 阶段成本 | 通过。逐轮对账，硬化转换计入搜索，时长求和、内存峰值取最大。整组调参涵盖落选候选，Test 预处理计一次，恢复和评价分开汇总。样本、标签和更新按 route 消费合计，RSS 记进程累计高水位。 [成本计算](tables.py#L300) · [候选与整组成本](tables.py#L657) |
| §5 MultiFS 筛选 | 部分通过。末 search 温度及阈值、回绕和搜索更新数、hard ticket 与首个 final 的位置和字段匹配真实日志。对称差公式正确，覆盖分母为各域自然 Train 行数乘字段数，字段计数沿用 runner，包含 OOV 与连续零值。极端槽位计数与实际覆盖的交叉核验缺失。 [导出掩码](tables.py#L352) · [冻结模型的掩码与实际覆盖](../../experiments/published_models_20261217/MultiFS/model.py#L189) |

## 3. 阻塞问题与最小修复

**MAJOR · 全零硬掩码收据可生成“全部保留”。** 在临时完整标量组中，将 MultiFS 获选候选的首个 seed、任务 0 的 hard ticket 改为三域各保留 0 个槽位，共享、私有、交集及并集差计数一并归零，保留首轮 final 的实际覆盖记录。调用 `read_group` 仍成功，返回三域 `domain_retained=[0,0,0]`、`masked_fields=0`、`total_fields=1600334` 及 `all_fields_retained=True`。按冻结模型的 `masks.eq(0)` 定义，三域保留槽位均为 0 强制实际覆盖全部屏蔽。该接受路径违反收据不一致即退出的规格，可以改变正式筛选判读。 [接收路径](tables.py#L360) · [runner 覆盖计数定义](../../experiments/published_models_20261217/MultiFS/model.py#L229)

在 `mask_rows` 中按域检查两个可从收据直接推出的边界。实际保留槽位数为 0 时，`masked_fields` 须等于 `total_fields`；槽位全部保留时，`masked_fields` 须为 0。报错沿用现有事件行位置并带任务、域。令夹具的槽位与覆盖一致，并用上述矛盾回归验证整组导出拒绝。一般情况下实际字段覆盖取决于槽位出现频次，沿用首轮 final 的归档计数。

## 4. 修正与复核证据

本次交付为独立审查报告，代码修正交由 coder。指定独立 Conda 环境的标量 pytest 检查 9 项通过。另从真实日志仅复制各组第一条已完成的 Validation fit 到临时目录，MMoE／MovieLens、PLE／MovieLens、PLE／KuaiRand、STAR／MovieLens 和 MultiFS／MovieLens 的源码、人口、事件顺序及成本均通过读取核验。MultiFS 样本实际回放了 search、hard ticket 与 final 三段。 [标量夹具](test_tables.py)

## 5. 剩余风险

授权后顺序及字段由冻结 runner 源码与合成端点夹具核对。实际归档的 40 个 Test 端点与 RAM 摘要一致性仍需在归档齐备后由导出逐组验收。离线脚本可核对摘要在收据间的一致性，原始 RAM 状态的恢复与核验由冻结 runner 完成。

## 6. 是否可执行

当前正式导出及发布暂缓。修复上述收据核验并通过独立复核后，可从合格的完整归档生成正式表。该问题位于离线导出，对在跑训练及既有收据的生成路径无影响。
