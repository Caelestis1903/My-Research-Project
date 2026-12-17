# CODER IMPLEMENTATION REPORT · MultiFS–DeepFM

- `MultiFS/model.py` 按 EXP088 字段顺序分配互斥的值槽位，保留类别 OOV 与连续年龄槽位。三个域头共用嵌入表，每个头在共享视图和域视图中复用同一组 MLP 参数。DeepFM logit 由 MLP 与二阶 FM 相加，按原批次行序采集所属域 logit。
- 搜索按批次实际域占比计全表稀疏与两两重叠正则。共享 BCE 覆盖三个头，LBSign 在按字段值查表后裁剪上游梯度。第一轮末的骨干快照保存在 CPU RAM，末轮按门权重严格大于零及学得的阈值固化硬掩码。硬化后恢复首轮末的骨干参数，创建零矩状态、仅含骨干参数的 Adam。
- `state_dict` 保存末轮门、阈值、固定掩码及阶段标志。私有重叠统计取实际由私有分支保留的槽位交集。`finish_search()` 生成整数计数和 hard ticket 摘要，`final_batch_coverage()` 返回设备上的分域计数，覆盖 OOV 和年龄零值。`MultiFS/config.json` 提供已批准的候选顺序与阶段预算，`MultiFS/__init__.py` 导出统一接口。

## 实现检查

`phase0-3-env` 下运行 `tests/test_multifs.py`，9 项通过。手算对照覆盖字段 offset、OOV 和连续年龄、混合域读出、FM、共享和私有视图、重复值梯度裁剪、缺域批次的 BCE 与正则、阈值边界的硬化计数。微型张量检查覆盖首轮回绕、搜索和 final Adam 参数组、门参数及硬掩码固定、任务成员独立、RAM 状态恢复后逐行 logit 一致。

## 阶段边界

本报告的验证限于 CPU 小张量。真实数据读写、CUDA 训练、调参及正式 Validation/Test 评价待 RUN 批准。共用训练器的整组候选、尾批和 Test 门控由共用实现与独立审查验收。
