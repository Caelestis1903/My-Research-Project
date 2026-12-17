# 离线数表独立复审

## 1. 审查结论 · PASS

MultiFS 硬掩码的两个极值矛盾已修复。离线导出可用于正式归档重建，八组逐组验收通过后生成正式表。本次复审对象 `tables.py` 的 SHA-256 为 `757c57ce9d79350c67b9c0cd3e39ba4031aaa595f53b10a50c17f387affbe927`。 [离线导出设计](TABLES_DESIGN.md) · [前次审查](TABLES_REVIEW.md) · [修复报告](TABLES_FIX.md)

## 2. 逐项验收

| 条款 | 复审证据 |
| --- | --- |
| 逐任务、逐域核对两个极值 | 冻结模型按每行域和字段索引取固定硬掩码，以 `masks.eq(0)` 计数。导出校验每域分母为自然 Train 行数乘字段数。域的保留槽位为零时，`masked_fields` 必须等于 `total_fields`。域保留全部槽位时，`masked_fields` 必须为零。两项条件均在首轮 final 回放时执行。 [模型计数](../../experiments/published_models_20261217/MultiFS/model.py#L229) · [导出核验](tables.py#L352) |
| 部分槽位保留与正式标记 | 部分保留时沿用首轮 final 实际字段计数，包含 OOV 和连续零值。三域覆盖相加后判定字段全部保留或丢弃，域集合一致性独立取自三对对称差。内存标量对照通过四例，包括合法全零、合法全保留，以及部分槽位保留时实际字段全留和全丢。 [MultiFS 输出约定](../../experiments/published_models_20261217/MULTIFS_DESIGN.md#9-日志) · [标记计算](tables.py#L383) |
| 原收据位置与拒绝路径 | runner 按任务成员顺序写 hard ticket，累加首轮 final 完整 Train 批次的计数。导出按相同顺序消费，按 `d0,d1,d2` 核对。两条回归各篡改单个 `d1` 的槽位计数并保留 final 覆盖，整组读取均拒绝，且定位到 `events.jsonl` 行号、候选、seed、阶段、轮次、任务和域。 [runner 批次累计](../../experiments/published_models_20261217/runner.py#L222) · [runner 写入 ticket](../../experiments/published_models_20261217/runner.py#L324) · [回归测试](test_tables.py#L304) |
| 预算、选点及表结构 | 新条件位于 `mask_rows`，该函数的返回值只进入掩码表。预算、Validation 选点和 Test 端点读取沿用既有路径。runner 和 MultiFS 模型源码字节与冻结版本 `912c88a9f94437d816093df8d75fd6384565014b` 一致。来源、历史表与真实 fit 的兼容性证据见前次审查。 [回放调用](tables.py#L462) · [归档与导出](tables.py#L796) · [前次验收](TABLES_REVIEW.md#2-逐项验收) |

## 3. 缺陷与偏差

前次 **MAJOR** 已关闭。逐域边界校验在生成正式标记前拒绝两种矛盾。指定隔离 Conda 环境的标量套件结果为 `11 passed in 2.54s`。

## 4. 本次修正

本次交付为复审报告。实现采用 coder 已提交复审的修复版本。

## 5. 剩余核验

实际八组归档齐备后，由导出逐组验收授权、40 个 Test 端点和 RAM 状态摘要在收据间的一致性。本次证据来自冻结源码、临时标量归档及内存标量对照。 [端点验收](tables.py#L522)

## 6. 正式执行

合格的完整归档可进入正式表重建。修复位于离线回放路径，当前训练及收据写入沿用冻结 runner。 [正式导出入口](tables.py#L796)
