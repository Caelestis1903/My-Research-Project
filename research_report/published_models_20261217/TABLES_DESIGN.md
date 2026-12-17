# 归档后标量汇总设计

## 1. 研究问题与假设

按启动规范 `start.md`，从归档的标量收据重建四个模型在 MovieLens-1M 与 KuaiRand-Pure 的论文对比表，保留同口径参照、论文同名值、训练预算和 MultiFS 掩码的证据。按已批准设计逐数据集提供 MMoE 相对 PLE 的排序、与主参照的差值及其种子一致性。复现实验的问题、假设和判据取自共用设计 §8–11 和模型子设计。 [共用设计](../../experiments/published_models_20261217/DESIGN.md) · [MTL](../../experiments/published_models_20261217/MTL_DESIGN.md) · [STAR](../../experiments/published_models_20261217/STAR_DESIGN.md) · [MultiFS](../../experiments/published_models_20261217/MULTIFS_DESIGN.md)

## 2. 固定协议与实现入口

- 正式种子为 2022–2026。四模型按 `MMoE, PLE, STAR, MultiFS` 排列，两数据集目录为 `movielens, kuairand`。协议为 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。模型路由、候选有效配置和有序矩阵来自批准的训练版本 `912c88a9f94437d816093df8d75fd6384565014b`。每个数据集的四模型分别有 4、4、2、3 个候选，共 130 条候选×seed 轨迹和 40 个正式 Test 端点。新增工作为报表导出，必要消融沿用已批准的实验与核验。
- 在本目录新增独立 `tables.py`，默认读取 `raw/<model>/<dataset>/` 并写 `final/`。接受 `--raw-dir`、`--output-dir` 供临时目录验收，默认路径相对脚本。用指定环境的 Python 以 `-B` 执行，导入只定义函数。实现仅依赖标准库及历史标量 helper，读取归档 JSON/JSONL、历史导出 CSV、固定 Git 版本中的源码／配置／人口协议。使用 runner 已写出的标量，数据、缓存、权重、CUDA 和训练器均在其执行路径之外。 [现有 runner](../../experiments/published_models_20261217/runner.py) · [EXP088 表脚本](../published_models_20261215/tables.py)
- 优先复用历史 `PROTOCOL, IDENTITY_FIELDS, REGIONS, SUPPORT, T95` 与 `require, sha, digest, measures, check_support, summary, paired_summary, write_csv`。从六格构造地区宏值再调用 `measures`。对历史记录用 `five_seeds_only=True` 的口径。历史 `pairs` 只索引 EXP068，当前用一个以来源、模型、数据集和 seed 为键的直接配对循环。逐轮细节保留在 `events.jsonl`，表只列追溯路径及必要摘要。

## 3. 归档核验与选点

1. 每组读取 `SOURCE.json`、`POPULATION.json`、`CONFIGURATION_FROZEN.json` 与 `events.jsonl`。核对组身份、种子、路由、协议、源码收据摘要（去掉自身 `sha256` 后沿用历史 JSON digest）、冻结内嵌来源与 `start.source_sha256`。按收据中的仓库相对路径，核对固定 Git 版本中的源码字节 SHA-256，包括训练入口、模型、设计、配置与已列出的依赖。显式配置哈希须匹配该模型的批准配置字节，历史绝对路径只作记录。按固定配置 JSON 有序浅合并 `base` 与每项 `candidates`，逐项核对 `start.candidates`、freeze、`fit_start.config` 和 `candidate_complete.config`。运行设备及 FP32 口径以 `start.hardware` 记载为依据。
2. `POPULATION.json` 的数据集、`features` 和 `IDENTITY_FIELDS` 对应 freeze 中的 dataset、`population.schema`、`population.fingerprint`，`population` 事件身份与 freeze 同值。人口指纹对照 EXP088 helper 指向的固定协议数据集条目，验证原始 SHA-256、分割数组及行键指纹、编码和缩放摘要、分割计数与 Train 各域行数。对每个 Validation 轮及 Test 端点，验证六格指标有限、AUC 在 [0,1]、LogLoss 非负、`count=positive+negative` 且正负例均存在。六格支持量按 dataset/split 与已核验历史表一致，基率用 `positive/count`。
3. 按候选顺序及组内五 seed 顺序核对唯一的 `fit_start`、`fit_complete` 和 `candidate_complete`，齐备每条轨迹一基连续的 `epoch`。MultiFS 的 search 先完成有效配置中的全轮数，随后唯一 `hard_ticket`，再从 final 1 开始。其余模型只有 final。核对成员路由、成员编号及 `route_seed=seed+100000*route` 和收据中的成员身份。以未舍入六格 AUC 的 `math.fsum()/6` 扫描 final，严格大于才刷新，精确并列保留首轮。同步核对原始 macro、每次刷新对应的 `validation_peak`（轮次、指标、更新步、成员状态摘要）与 `fit_complete`、freeze 中的选点和末轮／曲线，不把 LogLoss 或 search Validation 用于选点。派生数值的一致性检查可容许浮点加总尾差，排序、胜负、并列使用未舍入值和严格比较。
4. 用同一曲线重放预算规则。至少 20 轮，此后距上次严格峰值达到 10 轮就停。未早停且第 50 轮刷新时连续延长至最多 75 轮。核对停止原因、末轮、峰末 AUC 差、距峰轮数及扩预算事件。任一候选至少两个 seed 选 E75 时把其编号纳入复核，须与冻结预算门一致。五个 seed 各自的峰值用 `math.fsum()/5` 计算候选分，与候选完成事件和 freeze 核对，同分选更早候选。两层选择都只用 Validation。
5. 正式组须有唯一 `configuration_frozen`、唯一 `TEST_AUTHORIZED.json` 及同值 `test_authorized` 事件、一次 `test_preprocessed`、五个 `seed_<seed>.json` 及对应 `test_endpoint`、`TEST_SUMMARY.json`（`COMPLETE`）及 `test_complete`。事件顺序为冻结、授权、Test 预处理、五端点、结束。核对授权旗标、预算门通过、freeze 文件 SHA-256、source 摘要、胜者及有效配置、Test 行两种指纹、整组 seed 顺序与五个选点。端点必须同一选点、状态摘要、授权文件 SHA-256 且 `role=test`，与事件及整组 summary 的端点对象一致。独立重算 summary 的六格和两项 macro 的均值、样本 SD，以及相关成本。归档所能核验的是 RAM 状态摘要在各收据中的一致性。
6. 缺件、重复、`FAILED`、`VALIDATION_ONLY`、预算未过或收据不一致均退出非零，诊断给出文件、组和适用的候选／seed／轮次。八组以及参照通过后一次生成正式表。原始曲线和失败／预算记录随归档保留。

## 4. 统计与正式表

内部计算与 CSV 使用原始比例（如 .75）、原始 LogLoss 及其有符号差值。展示时再格式化。六格顺序为 `d0t0,d0t1,d1t0,d1t1,d2t0,d2t1`。六格、六格等权 `macro`、每域两任务等权 `domain{0,1,2}_macro`、每任务三域等权 `task{0,1}_macro` 合计 12 个 region。先逐 seed 得到 region 指标，再跨五 seed 计算均值、分母为 4 的样本 SD。逐 seed 表须带六格支持、基率、选点轮、同轮 Validation Macro AUC／LogLoss、胜者编号及完整有效配置，以及归档相对路径、摘要和 Test 行指纹。新端点 ID 可用 `seed_<seed>.json` 文件 SHA-256，历史端点保留自身 `endpoint_id`。

从 [历史正式 Test 导出](../published_models_20261215/final/test_seed_metrics.csv) 选 EXP068 的三个 online 端点族 M3oE（`A0`）、HyperGate（`HYPERGATE`）、AutoIFS（`AUTOIFS`）及 EXP088 的七个 online 模型 MGOE、MMFI、MPT-Rec、STEM、HiNet、SDSP、AREAD（`source=published_models_20261215`）。用 [历史核验导出](../published_models_20261215/tables/seed_metrics.csv) 补支持、Validation 人口及出处，并按完整来源／模型／arm／estimator／数据集／split／seed 键核对这些 Test 行的端点 ID、选点、六格和 macro。两份 CSV 使用固定版本，正式表 SHA-256 为 `08b9a9cadb522a57e899ff548ddad5c50fc367064fd9a2386ab015d75150e9c9`，核验表为 `b14fcd1e7fa43846f1a5a586158a3b908b3d58b95e33c06475dc429dcdb5b805`。EXP088 行带本地人口／Test 行指纹。EXP068 行以审核导出的固定 commit、blob、原行号及六格支持追溯，原表空的行指纹沿用空值。保留既有 MGOE KuaiRand 2026 正式端点身份。

按相同 dataset、Test、seed、region、指标配对。每个新模型对十个历史参照，另比较六种新模型间配对，方向按 `MMoE, PLE, STAR, MultiFS` 从前者减后者。每条 `delta=value-reference_value`，AUC 差为正计胜，LogLoss 差为负计胜，精确零计平，其余计负。汇总给出两端身份、五 seed 列表、均差、样本 SD、胜平负，以及描述性 95% t 区间 `mean_delta ± 2.776445105197799 * sample_sd/sqrt(5)`。保留两端指标、选点和端点 ID 以复核方向。

| `final/` 文件 | 行数（不含表头） | 行键与内容 |
| --- | ---: | --- |
| `test_seed_metrics.csv` | 40 | 模型×数据集×seed，12 个 region 的双指标、支持和凭证；Test restoration／evaluation 成本 |
| `test_performance.csv` | 96 | 新模型×数据集×region，`n`、种子、AUC／LogLoss 的均值与样本 SD，`macro` 可直接用于论文主表 |
| `test_paired_seed.csv` | 11040 | 每数据集 46 个有向模型对×12 region×双指标×五 seed，两个值、`delta`、胜平负、两端出处 |
| `test_paired_summary.csv` | 2208 | 同配对键去掉 seed，五 seed 描述统计 |
| `paper_deltas.csv` | 48 | M3oE 表 2 对应模型×数据集×指标／格，论文值、本地五 seed 均值、差值及口径 |
| `candidate_seed_cost.csv` | 130 | 模型×数据集×候选×seed，配置、选点、预算及各阶段成本 |
| `group_cost.csv` | 8 | 模型×数据集，Train 各域行数、执行设备及精度、预处理、全候选调参、Test 各阶段成本 |
| `multifs_masks.csv` | 60 | 数据集×三候选×seed×两任务，软搜索末值、硬掩码及自然 Train 覆盖 |

### M3oE 表 2 固定参照

| 数据集 | 模型原表行 | 六格 AUC，原表单位 | 原表整体 AUC | 原表整体 LogLoss |
| --- | --- | --- | ---: | ---: |
| MovieLens | MMOE-MTL | 75.35, 76.96, 76.58, 78.73, 73.19, 74.63 | 75.90 | 51.27 |
| MovieLens | PLE-MTL | 75.42, 76.23, 75.87, 78.32, 72.73, 72.49 | 75.18 | 56.49 |
| MovieLens | STAR | 75.89, 76.85, 76.87, 78.47, 73.68, 74.70 | 76.08 | 51.11 |
| KuaiRand | MMOE-MTL | 62.03, 60.19, 68.81, 70.91, 64.08, 64.32 | 65.05 | 44.07 |
| KuaiRand | PLE-MTL | 58.56, 53.48, 68.08, 69.39, 63.63, 63.32 | 62.74 | 54.05 |
| KuaiRand | STAR | 64.12, 62.96, 64.91, 66.32, 65.73, 64.28 | 64.72 | 44.68 |

按 0 起始六格映射，原表所有值除以 100，导出本地五 seed 均值减论文值。整体行标出本地是等权 Macro、论文是所报 Overall。论文未给六格 LogLoss。MultiFS 的公开性能参照为子设计中的 AliExpress-1、AliExpress-2、AliCCP，目标两数据集的差值表只含上面三模型。 [M3oE v3 表 2](https://arxiv.org/pdf/2404.18465v3) · [MultiFS 公开参照](../../experiments/published_models_20261217/MULTIFS_DESIGN.md#8-必要比较与公开参考)

## 5. 预算、成本与掩码

- 候选表列 `config`（完整 JSON）、得分、是否胜者、预算复核编号或标记、search 轮数、final 峰轮与末轮、峰／末 Validation Macro AUC、峰末差、距峰轮数、是否延长、`stop_reason`、成员合计参数量。按搜索和 final 分列各成员合计的样本行、标签、优化步，行数注明按 route 消费，MDR 的两任务各遍历全 Train。成本用 `fit_complete.cost` 的 `setup,search,search_validation,final,final_validation`，按逐轮记录核对加总，`hard_ticket.cost` 并入 search。
- 成本字段按原收据分列 `seconds,accelerator_seconds`（秒）与 `process_peak_rss_bytes,accelerator_peak_allocated_bytes,accelerator_peak_reserved_bytes`（字节）。时长相加，内存峰值取最大值。进程 RSS 记录累计高水位。整组预处理取 `population.cost.preparation`，调参覆盖含落选的所有候选并对照冻结 `tuning_cost`，Test 预处理只记一次，恢复和评价从五个端点汇总并对照 `TEST_SUMMARY.cost`。预处理的内部细项留在原收据。
- MultiFS 每任务取 `hard_ticket.members` 中的 `threshold,total_slots,shared_retained,private_positive,domain_retained,private_only_retained,private_overlap,union_difference,rewind_step,search_steps,hard_ticket_sha256`，以及末 search 轮的温度。按三域导出首轮 final 每成员 `hard_ticket_coverage.masked_fields,total_fields` 与两者之比，分母须匹配各域 Train 行数×字段数，计数包含 OOV 和连续零值。每对实际域集合的对称差大小等于其两个 `private_only_retained` 相加再减两倍 `private_overlap`，因为已选共享部分相同。三对对称差均为零时标记域集合一致。按三域字段总数和被掩码字段总数判定全部保留／全部丢弃，列出每个标记、候选是否胜出及原始事件位置。三种标记为 §11 的获选配置逐任务五种子判读提供直接输入。

## 6. 审查验收与判读

- 用临时目录中的短小标量夹具核对两个顺序规则。安排精确并列、刷新幅度小于展示精度的 final 轮、较高但不可入选的 search 分，以及由后四个 seed 改变的候选胜者。覆盖 patience、E50 延长和同一候选两 seed 在 E75 触发复核。故意删一轮或篡改授权摘要／端点状态，检查导出拒绝并定位该输入。
- 用手算五 seed 差值核对两个指标的胜平负、样本 SD、t 区间、域／任务等权以及论文整体与六格的缩放。用小型掩码计数覆盖相同集合、相同保留总量但不同集合、全部保留和全部丢弃。检查表头、各表行数和唯一行键，重复对相同归档和参照导出时 CSV 字节一致。小测试在临时目录执行，核实无导入副作用和无训练依赖。
- 每数据集独立判读 MMoE − PLE 的 Test Macro AUC。配对均差为正且至少四 seed 为正支持论文方向，均差非正且至少四 seed 非正反驳该数据集的方向复现。其余情况保留逐 seed、区间和六格。主参照为 MovieLens M3oE online、KuaiRand HyperGate online。实质 AUC 优势须同时满足宏均差至少 `+0.003` 与六格均差各不低于 `−0.001`，LogLoss 独立报告。MultiFS 五 seed 的宏 AUC 差均为负且均差为负时反对达到主参照的假设。其获选配置按子设计检查各任务至少三 seed 出现域集合一致或实际 Train 字段全部保留／全部丢弃。持续预算触界交由 Validation-only 复核。域规模、基率、基线表现、训练阶段及疑似异常的解释由研究报告依据这些表和原始收据完成。
