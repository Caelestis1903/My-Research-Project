# CODER IMPLEMENTATION REPORT — Validation inventory 身份修复

2026-12-21。依据 DESIGN.md §6.3 和第一次 inventory 独立审查 FAIL。

## 实现

- `inventory.py` 的默认 endpoint key 采用 `source/dataset/model/config/seed/readout`，区分 EXP088-archive、EXP091、EXP093 中各模型的独立训练轨迹。EXP092 和 legacy-SOTA 的默认键同步纳入模型维度。显式 canonical key 沿用原值。
- EXP092 C1–C4 的引用沿用 EXP091 PLE 原记录的完整 key。所有 alias 成员统一从最终 inventory rows 生成，增加 `model` 字段。
- 在 `Inventory.result` 认证前检查每个多成员 key 的 dataset、seed、readout、P/V/F、原上限、实际末轮、选点 epoch 以及 source/config/data/state hash。已有 trajectory ID、初始化、完成凭证、物理域与组合状态身份须相符。历史参照可沿用其来源的模型及配置标签。缺失必要身份或成员冲突进入 errors，阻止清单认证。

## 检查

指定独立 Conda 环境执行 `check_inventory.py`，9 项 CPU 检查全部通过（含语法）。新增的两个回归检查覆盖跨模型默认键、EXP092→EXP091 PLE 原轨迹引用、固定预算的历史标签别名、身份缺失及冲突。

仅使用 `inventory_attempt1/trigger_manifest.json` 的归档清单记录，在内存中应用新版默认键与 alias 检查，得到以下结果。

| 项目 | 数量 |
|---|---:|
| 原冲突 key 组 | 106 |
| 修复后冲突 key 组 | 0 |
| endpoint 记录 | 2778 |
| 唯一 endpoint key | 2545 |
| 合法多成员 key 组 | 200 |
| 额外引用记录 | 233 |
| 其中 EXP092→EXP091 PLE 引用 | 40 |
| 触发 key | 24 |

24 个触发 key 及对应完整记录逐一等于第一次清单；全部 2778 条记录除默认 key 外逐字段相等。固定预算的 193 个额外引用保留原 canonical key。归档清单及原始研究证据保持原 hash。

## 源码身份

| 文件 | SHA-256 |
|---|---|
| inventory.py | `fded7350faf843adab3d0f123f4dd053537b97c0cc9e5349c07313dccbf0b561` |
| check_inventory.py | `9bc7fe2ab4bcf53fd7e55e841c7e60e97b9f3b9962e764221bb543773b9510f9` |

`git diff --check` 通过。此次修复限定于库存身份生成及认证和轻量回归检查，训练与预算规则保持原设计。新全量 inventory 及其独立认证尚待新 reviewer、runner 按既定流程完成。本阶段 Test 访问次数为 0，无训练或模型文件生成。
