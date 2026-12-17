# REVIEW REPORT · EXP088 MMFI KuaiRand 诊断入口复核

## 1. Verdict

**PASS。** 两项 MAJOR 缺陷均已修复。单步诊断可以在目标 GPU1 的正式任务可用窗口登记运行。

## 2. 逐项验收

| 要求 | 核验 |
| --- | --- |
| 固定 Train 特征身份 | 独立重算 cache `4424a20…` 的 `manifest.json` 与 `run_7pl_ykdk`、`run_b8hfalir` 的 `POPULATION.json`，三份完整 `features` 映射经键排序、紧凑 JSON 和 UTF-8 编码后均得到与实现一致的 SHA-256 `7e1bc92cba1415f6f3460ad02ec80e378a38ce6e63d0009ae763ec003a6d3386`。cache manifest 的八个身份字段与 EXP068 冻结来源一致。合成数组按批准列顺序打包，域列和行 ID 对齐。分别改动列顺序、域列、词表大小时，入口在读数组前拒绝。改动合成 Train 数组时，原指纹校验在打包前拒绝。 [缓存校验](probe.py#L43) |
| 资源准入顺序 | 诊断与正式 launcher 共用目标 UUID 的锁。持有排他锁后执行 launcher 的即时准入检查，准入通过后依次校验、打包 Train 和进入 CUDA。临时文件锁与模拟采样验证了三条分支。锁繁忙在采样前返回 75，准入拒绝在读取 Train 前返回 75，准入通过时采样、Train 读取、`Packed` 和模拟 CUDA 入口都持有同一把锁。 [诊断准入](probe.py#L467) · [调用顺序](probe.py#L506) · [正式 launcher](../../../../../research_report/published_models_20261215/recheck/launch.py#L263) |
| 已审查计算与正式路径 | 与 `232a073f7` 的差异限于固定特征摘要、特征检查及锁和准入顺序。此前对正式配置、训练重放、状态与 RNG 恢复、梯度采集、局部 `index_select` 反向、预算和驻留记录的核验继续适用。 [原审查](REVIEW.md#2-逐项验收) · [重放](probe.py#L203) · [局部探针](probe.py#L264) |

## 3. 缺陷与偏差

特征身份校验与 Train 打包前的资源准入两项 MAJOR 缺陷均关闭。本次复核未发现新增缺陷。

## 4. 本次修正

Coder 的修正通过独立复核。本次交付本报告。 [实现修正](PREFLIGHT_FIX.md)

## 5. 待运行核验

本次验证使用隐藏 CUDA 的指定环境、真实元数据、合成 Train 数组和模拟资源采样。由 runner 核验现场准入、实际 Python PID 驻留和真实 CUDA 重放。

## 6. 运行许可

可按设计在 GPU1 的正式任务可用窗口登记运行，执行现有 launcher 准入并使用独立诊断账本。 [运行要求](DESIGN.md#7-实现要求)
