# 证据记录 E001–E078 · 9/9

#### E078 — 当前cell动作策略无未来信号，KD未形成独立AUC晋级
- **Observation:** 四种cell系数规则均NO_FUTURE_SIGNAL；ML蒸馏学生相对父F的AUC +0.00015231但区间跨0，KR蒸馏未触发。
- **Decision:** 停止当前C规则；KD仅为部分教师收益压缩，不晋级为独立排序方法。
- **Strength / Scope:** MEDIUM；KD的ML结果不代表所有历史软标签方法失败。
- **Source:** [11/11 EMA_NEXT](../shared/SOURCES.md#s066)。

**证据范围。** 这些测试多次复用同一历史划分、seed 池及参考轨迹。五个 seed 衡量训练随机性，外部复现需独立样本、用户或时间窗口。未超过强简单对照的版本可按预设门停止，已确认的局部结果按原条件记录。

