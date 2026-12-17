# CODER IMPLEMENTATION REPORT

离线导出回放 MultiFS 首轮 final 时逐任务、逐域核对自然 Train 覆盖。保留槽位数为零时，`masked_fields` 须等于 `total_fields`。保留全部槽位时，`masked_fields` 须为零。部分槽位保留时，覆盖判定沿用首轮 final 的字段计数。矛盾收据报错时定位到事件文件、行号、候选、种子、轮次、任务和域。 [离线导出](tables.py#L352) · [独立审查 §3](TABLES_REVIEW.md#3-阻塞问题与最小修复)

回归测试在临时标量归档中分别构造 `d1` 的两种边界矛盾，验证整组读取拒绝收据并定位该任务与域。指定的 `phase0-3-env` pytest 检查通过 11 项，含原有 9 项和新增 2 项。 [回归测试](test_tables.py#L305)

修复交独立审查员复核。正式表由完整归档验收后生成。
