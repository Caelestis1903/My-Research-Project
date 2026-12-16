# EXP088 最终 Test 表 · CODER IMPLEMENTATION REPORT

## 实现

- `tables.py --final-dir` 从已核验的原始凭证导出最终选点 Test。正式矩阵含两数据集、四个 EXP088 模型、11 个 EXP068 组合和 seeds 2022–2026。端点键集与端点 ID 均核验唯一性。 [设计](FINAL_TABLES_DESIGN.md) · [实现](tables.py)
- EXP088 读取官方 JSON 的 `test.metrics`。在既有配置、选点、路由与人口核验中，新增同一 attempt 日志内的授权顺序检查。`test_authorized` 的 seed、epoch 和状态哈希须与选点一致，其后须有唯一且与官方 JSON 一致的 `complete`。EXP068 沿用固定 blob 校验，并为选中 Test 行生成固定提交链接。
- 输出 README 及性能主表、逐 seed 指标、逐 seed 配对差值、配对汇总四张 CSV，数据行数依次为 210、150、1,680、336。四张 CSV 均使用 `role=test`。凭证路径相对于目标目录解析。发布前在同一父目录写入完整产物，验证通过后替换导出目录。交付入口沿用独立的 `--output-dir` 审计模式。

## 基本检查

- 使用项目 Python 进行语法检查，通过 `git diff --check`。EXP068 从 `c8675ae2923c15b6965884b140b5b646690cd95e` 提取，确认 CSV blob 为 `a3d7aa3e2035f0b7ff55406e260fc59c880ba254`。
- 以 EXP088 提交 `20fa29275f8edb7841331179373656e0e01c124b` 的原始凭证和固定 EXP068 CSV 比较修改前后审计输出。十张审计 CSV 逐字节一致。
- 完整导出检查在 `/tmp` 使用 30 个已提交的 EXP088 端点、110 个固定 EXP068 端点，以及基于同数据集已提交凭证构造的 10 个 KuaiRand 工程检查端点。逐行核对全部 150 个端点的 14 个指标、选中 epoch 和凭证链接，重算主表和配对统计，确认两个配对端点均可回连逐 seed 表。重复导出的五个文件逐字节一致。
- 八个拒绝检查覆盖缺正式 seed、授权文件哈希变化、缺授权事件、重复完成事件、授权 epoch 变化、官方结果与完成事件不同、Validation 角色替代 Test，以及缺六格指标。另用变动后的历史 CSV 验证 blob 校验。各失败用例均保留已有的临时导出。

## 正式发布前待核验

固定 EXP088 快照缺 MGOE 和 MMFI 的 KuaiRand 正式端点。正式矩阵完整后方可运行发布导出。此次交付为生成脚本和工程核验记录。
