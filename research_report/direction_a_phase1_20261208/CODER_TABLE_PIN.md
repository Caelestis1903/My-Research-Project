# CODER IMPLEMENTATION REPORT · Phase 1 汇总依赖修复

Phase 1 将 EXP085 的 `experiments/kuairand_diagnosis_20261205/build_tables.py` 固定到提交 `ece7133ad3f262d99ea72a8ed3604496dbcdacbb`。Git blob 与当前文件的 SHA-256 均为 `9f23a0576169186c9f9fd6392d82364daf2e5bfdf5c742b2be6ff37acb056c08`。Worker 逐项校验 EXP085 固定源文件，M3oE 与 HyperGate 的 `run_manifest.json` 都将实测摘要写入 `local_sources`，并纳入 `source_hash`。配对验收使用同一源码清单。 [源码校验](../../experiments/direction_a_phase1_20261208/worker.py#L76) · [运行清单](../../experiments/direction_a_phase1_20261208/worker.py#L144)

核对训练、调度与配对汇总的直接项目依赖，其余实际使用的模块均已有记录。版本环境中的 `check_tables` 退出码为 0，覆盖两个模型的源码清单及摘要不匹配拒绝，并通过既有历史参照和合成回执检查。两个修改的 Python 文件均通过语法解析。 [回归检查](../../experiments/direction_a_phase1_20261208/check_tables.py#L168)

实现检查完成，交独立 reviewer 复核。检查使用历史 Validation 参照和临时合成数据，`test_access_count = 0`。
