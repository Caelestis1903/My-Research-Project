# 阶段 2.1 制表修订报告

本次修订覆盖审查第 2、3 项及第 4 项的导出入口。统计判据沿用冻结设计的五种子、每种子三个锚点和两侧名义 95% CI。[设计规范](DESIGN_SPEC.md) · [审查意见](REVIEW.md) · [制表实现](../../experiments/scheme2_agnostic_noise_multiscale_20261209/build_tables.py)

## S2 观测与 B 门

原实现把达 K=256 仍未通过 S1 精度要求的锚点直接用于 B 裁定，缺少一个锚点时又会清空全部种子统计。修订后 `anchor_receipts.csv` 记录每个锚点的状态、支持、可计算的 G/P/J/P−.70G 及原始文件位置。`s2_anchor_actions.csv` 保留已观测的动作均值和 draw 数。`s2_seed.csv` 与 `s2_seed_action_deltas.csv` 按种子给出完整 S2 响应所覆盖的轮次、锚点数及等权均值。五个种子各具备三个完整响应时才计算跨种子区间。

| 固定状态证据 | 导出结果 |
| --- | --- |
| 响应或身份、支持文件缺失 | B 为 `MISSING_RESPONSE`。保留已测动作、逐锚点差值与可用种子的描述统计。若仅缺 S1 文件且全部 S2 响应可核验，则仍保留五种子描述区间。 |
| 15 个完整响应中有 S1 精度未达标 | B 为 `PRECISION_PENDING`。保留原始数值与五种子区间，登记对应种子和轮次。 |
| S1 为 `DEGENERATE` | 记录中心方差与支持，保留实测 CLEAN、V-EXACT 及其他动作，按原定零方差语义纳入完整矩阵。 |
| 固定状态证据齐全且精度可裁定 | 五种子统计给出 B 的 `PASS` 或 `FAIL`。 |

原路由在 B 待定时将有效 A 的 MovieLens 矩阵清空。修订后 A 独立过门即可提出 3 臂 × 5 种子的普通 Adam 矩阵，并保留分支冻结与独立复核要求。B 待定期间，显式预调节候选数为 0，联合 STOP 不成立。

## 历史回放与执行身份

原制表入口忽略同型号 GPU 的 UUID 差异，导致 worker 接受的数值回放在导出时被拒。M3 WD 和 HG WD0 的终表现在逐轮调用实际训练使用的 `worker.replay_epoch`，检查 GPU UUID、型号、CUDA、Torch、参数摘要、行顺序、更新计数、训练目标与 Validation 指标容差。制表保留独立峰值轮次、配置及初始化核验。输出记录每个读出的 `EXACT_REPLAY` 或 `NUMERIC_REPLAY` 及具体运行时差异。

原导出只要求各次训练共同声明同一 worker 源摘要。现在导出入口首先调用 `source.verified_run_closure()` 验证已审查的本地实际源码，然后逐一比对完成收据、运行清单、逐轮 JSON 与 CSV 身份。导出的 `manifest.json` 记录本次执行闭包 SHA-256。历史参照继续使用原封存身份。

## CPU 复现

在方案二专用克隆的 `phase0-3-env/bin/python` 中运行 `-B experiments/scheme2_agnostic_noise_multiscale_20261209/check_dispatch_tables.py`，全部通过。[复现夹具](../../experiments/scheme2_agnostic_noise_multiscale_20261209/check_dispatch_tables.py)

- 15 个合成精度通过锚点分别验证了 70% 等号通过和负 G 失败。15 个有利但精度不足的锚点保留全部 75 个动作均值、5 个种子及区间，得到 `PRECISION_PENDING`。15 个零方差锚点保存零支持与实测 P=0，得到 `FAIL`。
- 一个锚点只保留 CLEAN 和两个 TRUE draw 的动作均值时，输出 72 条动作行、14 个完整响应和 5 条带覆盖的种子记录。该锚点保留可计算的 G。进一步移除该种子另外两个响应，输出 4 个种子的记录，B 仍为 `MISSING_RESPONSE`。
- 对 A 独立通过、B 缺失及 B 精度待定分别测试了普通 Adam 的 15 条 MovieLens 资格。对 A 未通过、B 待定测试了联合 STOP 保护。
- 复用种子 2022 的 EXP085/086 专用 Validation 历史曲线，仅改一个 GPU UUID 和一个模型摘要得到 `NUMERIC_REPLAY`。相同运行时下的摘要差异，以及 EMA 更新计数、训练目标、指标容差和峰值轮次的各项偏差均被拒绝。
- 从实际导出入口注入已核验身份，旧闭包与缺闭包的完成收据均在读取曲线前被拒。正式运行清单的批准和 GPU 轨迹属于后续独立审查与 RUN 阶段。本次正式训练和 Test 访问均为 0。

| 文件 | SHA-256 |
| --- | --- |
| `build_tables.py` | `d25c08fcd94c411e3ee80899abbe9d0b8995f2ee91b9bdf3642c45a0d42d210a` |
| `check_dispatch_tables.py` | `fc2df649ac9b1e8737eda26fdc9e7e4e12f0594325c19d5c00ec077b2cca2e75` |
