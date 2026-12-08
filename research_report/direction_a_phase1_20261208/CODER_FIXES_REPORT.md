# CODER IMPLEMENTATION REPORT · Direction A Phase 1 审查修复

## 修改

- M3 和 HyperGate 的运行清单记录新 `dispatch.py` 的实际 SHA-256。源码核验比对复用的 EXP086 调度脚本与基提交 `872037a92ed70f0751736646745cdcf3f79316f0` 的 SHA-256 `b5ff5104f905f837c109edcae6394d3643fd41194c3718ce7b107a540bd30eff`，并将该摘要写入两类运行清单。 [源码核验](../../experiments/direction_a_phase1_20261208/worker.py#L75)
- 阶段汇总逐读出核验 M3 的三个嵌入分组、每组 33 个字段、掩码摘要、计数与范数，以及三个域的域嵌入和 STAR 范数。空组保留零计数与 null 范数。合成回执用例通过完整记录，替换为 33 个空字段对象后被拒绝。 [汇总验收](../../experiments/direction_a_phase1_20261208/build_tables.py#L182) · [回归检查](../../experiments/direction_a_phase1_20261208/check_tables.py#L147)

## 检查与交接

版本环境的 `check_training`、`check_tables` 和 `check_dispatch.py` 均通过。CPU 检查核对两类运行的调度摘要，模拟 EXP086 摘要变化时拒绝通过。D1–D3 在 CPU 上从锁定 Train 数据构造的诊断均通过汇总验收。四个修改文件的语法与空白检查通过，基提交的跟踪文件保持原样。

待独立复核。验证范围为 CPU 检查，`test_access_count = 0`。
