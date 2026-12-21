# 独立实现复审报告 — Validation inventory 身份修复

2026-12-21，审查对象为隔离工作树 HEAD `d072fdf8727b0c2deafc8c22226b31bf9d1aad2a`。依据批准的 DESIGN.md §6.3、§10、各 CODER 报告、此前 IMPLEMENTATION_REVIEW.md 的 PASS 与 inventory_attempt1/inventory_review.md 的 FAIL，独立核对实际代码及第一次 inventory 的归档记录。

## 1. 裁定

**PASS。** 第一次 inventory 的 MAJOR 身份碰撞已修复。允许 runner 重新执行带 `--require-current` 的完整 CPU inventory。新清单须经独立认证并绑定其 SHA-256，方可依原调度条件启动补充训练。

## 2. 设计要求逐项核验

| 要求 | 裁定及代码依据 |
|---|---|
| §6.3 独立训练和 readout 身份 | 通过。Inventory.add 默认键增加 model，EXP088-archive、EXP091、EXP093 各自使用 source/dataset/model/config/seed/readout。EXP092、legacy-SOTA 同步采用完整默认键。 |
| §6.3 历史真实引用 | 通过。sync_group 保留 EXP092 冻结引用的原 EXP091 PLE row key，并认证历史 freeze SHA；sparse_ref、fixed_round 等固定预算认证路径沿用显式 canonical key。R9/R10/本轮独立 receipt 各自标识轨迹。 |
| §6.3 alias 完整身份 | 通过。Inventory.certify_aliases 从最终 rows 重建所有成员，保留 model 字段，按数据集、seed、readout、策略、原上限、实际末轮、选点 epoch、source/config/data/state hash 校验多成员组；已有 trajectory/init/completion/domain/有序组件证据也逐字段比对。历史来源标签保留各自语义。 |
| §10 清单失配阻断认证 | 通过。冲突或缺失必要身份记录进入 errors，result 随后依据 errors 生成 certified/complete。实际 CLI 非认证返回非零；selection.certify_inventory 仍要求 complete、require_current、独立 review 与来源证据 hash。 |
| §3、§5、§10 P-only roster 与预算边界 | 通过。needs_extension、原 b=L=C 条件、训练 cap 与实际 L 判定保持原算法；baseline 和 domain 使用原显式 key。13 正式、3 探索、8 逐域（含1复用）均逐键核对。 |
| §4、§7、§8、§9、§10 模型训练、原生数学与正式参照 | 通过。相对此前独立 PASS 的 422565f1b，实验目录的变化限于 inventory.py 与 check_inventory.py；原数学、梯度、路由、数据、SDSP/AREAD 状态、MPT-Rec GRL、选择、调度和表模块继承原审查结论。下游使用 key 连接任务与 readout，24 个任务身份与70个正式 EXP088 原端点 key 均保留。 |

## 3. 第一次清单的碰撞与真实引用复算

独立加载第一次被拒绝清单的 Validation/训练 metadata。在内存中对归档各默认键调用现版 Inventory.add，并按实际 sync_group 规则从 EXP091 PLE 原 row 构造 EXP092 引用，保留固定预算 canonical key。调用现版 certify_aliases，检查新旧每行完整字段、每个触发任务的旧 key、组内 alias 字段和身份。

| 来源 | 原错误碰撞组 | 修复后独立 key |
|---|---:|---:|
| EXP088-archive | 6 | 41 |
| EXP091 | 40 | 130 |
| EXP093 | 60 | 120 |
| 合计 | 106 | 291 |

投影结果共 2778 行、2545 个唯一 endpoint key、200 个多成员组、233 条额外真实引用。certify_aliases 返回0条身份错误。233 条引用中，40 条为 EXP092→EXP091 PLE 的 C1–C4 引用，每组恰含原记录与一条引用。193 条为固定预算历史引用，沿用原 canonical key。每条 alias 都含 model 及原来源标签。旧清单 106 个跨模型冲突全部消失。

2778 条记录在归档复算中除默认 key 外逐字段相等，scope_counts 也完全一致。独立比对真实引用的 Validation 数据，219 条附加引用的 Validation 字典完全相等，另14条保有原表字段覆盖差异，共有数值指标最大绝对误差 1.11×10⁻¹⁶，符合既有完整曲线审查中 CSV 序列化精度。原 source/config/data/state 及实际末轮证据全部通过组内身份检查。

24 个 job 对应的触发 rows 全部逐字段等于第一次 inventory。原 job 的 model、dataset、role、seed、source、b、L、C 和 key 逐项相等，alias 附加 model 字段。预算及复用分布如下。

| 类型 | 数量 | 初始预算 |
|---|---:|---|
| MPT-Rec 正式 | 9 | 10→60 |
| SDSP、AREAD 正式 | 4 | 20→70 |
| MPT-Rec 探索 | 2 | 10→60 |
| HiNet 探索 | 1 | 20→70 |
| 逐域实际补跑 | 7 | 50→100 |
| MMoE KR/S/d2 seed2023 原曲线复用 | 1 | 50→100 |

## 4. 缺陷及修正

原 MAJOR 跨模型碰撞已由本次 coder 修复。此次复审确认无尚存的 CRITICAL、MAJOR 或 MINOR 缺陷。审查仅写入本报告。

## 5. 校验记录与来源

在指定独立 Conda 环境、examples 工作目录，禁用 bytecode，按交接指定线程及 PYTHONPATH 执行 `python -B ../check_inventory.py`，9/9 PASS，包括跨模型键、PLE 原记录引用、固定预算跨来源标签、身份冲突及缺失证据拒绝、严格并列、真实末轮、域 patience 优先与 cap 返回、历史曲线对账、有序组件、语法和 Validation 事件边界。归档内存复算通过。git diff --check 通过。

| 文件 | SHA-256 |
|---|---|
| DESIGN.md | `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6` |
| inventory.py | `fded7350faf843adab3d0f123f4dd053537b97c0cc9e5349c07313dccbf0b561` |
| check_inventory.py | `9bc7fe2ab4bcf53fd7e55e841c7e60e97b9f3b9962e764221bb543773b9510f9` |
| inventory_attempt1/trigger_manifest.json | `b237aa5db003b1a033b603d6b082eeb8b71534f6a8afb4923593181459838590` |
| inventory_attempt1/inventory.csv | `60fc088b27ad757919aa59cc264c9bd944bb058a1633560384a82366090f68c8` |

## 6. 剩余验收与 RUN 资格

本次为实现复审，使用代码、合成检查与原已归档的 Validation inventory 复算。正式新 inventory 须验证全部来源、195条 current 完成凭证、2778行及2545个唯一 endpoint key、233条真实引用、24个原触发键，独立审查新清单 SHA-256。新清单通过后方可执行实际训练。GPU、原始前缀、RAM readback 与授权 Test 仍按 DESIGN.md 的相应阶段验收。

**实现复审 PASS，准许 runner 重做 CPU inventory。** 本阶段实际训练及 Test 访问均为0次。
