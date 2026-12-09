# 方案二阶段 2.1 独立科研复核

**最终审查结论为 PASS。** 方案 A 在 KuaiRand-Pure 三个训练臂均未通过独立择峰的晋级门。方案 B 已取得完整的五种子单步响应，三个锚点触及预设抽样上限且精度不足，正式状态为技术待定。当前计划可启动的新增轨迹为 **0**。定稿已校正有限样本估计式，可以交付。[研究报告](REPORT.md) · [冻结设计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md) · [执行记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/RUNNER_REPORT.md)

## 读出效果与训练阶段

复核定稿的 SHA-256 为 `2655b213d22df9b94f545a113fd3046f88105c47ef2463dbcee41a9afb3cc3ba`。复核从 15 条轨迹的 3,500 行 Validation 读出开始，核对了曲线文件与结果提交的一致性。逐种子重算六格等权 AUC，从 50 轮中为每种读出选最早最大值，在同一轮读取 LogLoss。三臂都使用 2022–2026 的五个训练种子。下表给出等权 MS-Logit 相对 Fast EMA 的配对均差，AUC 和 LogLoss 的单位均为 10⁻³。[逐轨迹原始曲线](https://github.com/Caelestis1903/My-Research-Project/tree/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/runs) · [逐种子端点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_seed.csv)

| 训练臂 | E10 ΔAUC（胜数） | E50 ΔAUC（胜数） | 独立择峰 ΔAUC［95% CI］（胜数） | 独立择峰 ΔLogLoss（下降数） |
|---|---:|---:|---:|---:|
| M3oE WD | −1.274（0/5） | +0.946（4/5） | +0.260［−0.286, +0.806］（3/5） | +0.142（2/5） |
| HyperGate WD0 | −2.121（0/5） | +1.165（4/5） | −0.060［−0.489, +0.369］（1/5） | +0.932（0/5） |
| HyperGate WD1e−5 | −1.357（0/5） | +1.486（5/5） | +0.099［−0.434, +0.631］（3/5） | +0.871（0/5） |

**STRONG。** 三臂的独立择峰增量均低于两个入口的 AUC 要求（+0.0010、+0.0005），平均 LogLoss 也都上升。固定 E50 的 AUC 优势随训练阶段出现。五个 M3oE 种子的 Fast 和 MS 各自选出的轮次逐一相同。MS 在 E50 的增量与独立择峰的增量之差，在该臂可直接归于所比较的训练轮次。相对发表基线 HyperGate Online，HyperGate WD1e−5 的 MS 平均提高 0.002444，3/5 胜，同时低于 +0.0030 和 4/5 的要求。[逐种子配对差](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_seed.csv) · [路由记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)

**MEDIUM。** 与同一对快慢权重的参数空间平均相比，logit 空间集成在 14/15 个臂内配对上提高了独立择峰 AUC。三臂平均 LogLoss 也都下降。跨臂共用种子和 Validation 样本，14/15 描述重复方向，区间按各臂五种子计算。HyperGate 加 WD 后，四种读出的平均 LogLoss 均下降，AUC 均差则随读出改变方向。LogLoss 支持对概率预测损失的比较，区分概率校准与分辨能力还需要单独的校准指标。[原始配对结果](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_seed.csv)

## 域规模、任务与基线难度

d1 占 Validation 的 98.19%，两项任务的 AUC 在三臂均有正的平均变化。d1 的域均增量依次为 +0.000526、+0.001515、+0.001005。三臂的 Traffic 和 Pooled AUC 均提高，按流量汇总的 LogLoss 均上升。最小域 d2 的增量依次为 +0.000405、−0.000756、−0.000077。M3oE WD 三域等权的长观看增量为 +0.000544，两个 HyperGate 臂则为 −0.000151 和 −0.000008。三域 Online 基线中，d1 在两主干上的域均 AUC 均最高，d2 均最低。**MEDIUM** 支持此次五种子、大域平均排序改善的观察。**WEAK** 支持规模作为独立解释，域规模与标签构成、基线难度同时变化。这组数据也未显示小域获益伴随大域排序下降的稳定权衡。[域支持数](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/manifest.json) · [逐种子端点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_seed.csv)

## 单步机制与正式判定

直接由 15 个锚点的 S2 动作重算，每个种子内先等权平均 E5、E15、E30，再以五个种子计算均差和双侧名义 95% t 区间。下表单位为 10⁻⁶ AUC。[逐锚点动作](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/s2_anchor_actions.csv) · [机制逐种子结果](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/s2_seed.csv)

| 五种子统计量 | 均差［95% CI］ | 正值种子数 |
|---|---:|---:|
| G，真实 G-D0 相对 CLEAN 的 Macro AUC | −0.264［−4.474, +3.947］ | 2/5 |
| P，共享分母修正相对 CLEAN 的 Macro AUC | +0.060［−0.169, +0.288］ | 4/5 |
| P−0.70G | +0.245［−2.721, +3.210］ | 3/5 |
| J，共享分母修正相对真实 G-D0 的 d1 AUC | −0.037［−0.674, +0.600］ | 3/5 |

**WEAK。** G 的均值为负，70% 增益保留缺少正参照。J 的胜数与区间下界均低于门槛。ISO 和 DIAG 的 Macro AUC 区间也跨零。完整五种子支持报告对机制充分性的审慎判断。定稿第 4 节已按注册估计式计算共享梯度残差的均值能量占比 `‖μ̂‖² / (‖μ̂‖² + ∑D̂)`，其中 D̂ 为逐坐标无偏中心样本方差。由原始拟合回执重算，15 个值的范围为 0.600859–0.882744。若直接用样本原始二阶能量作分母，范围为 0.602739–0.883148。定稿估计式和数值与原始回执一致。[冻结估计式](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md) · [拟合统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/anchor_receipts.csv)

全部 S1 回执中有 12/15 个锚点通过。其余三个均在种子 2026、K=256 时由单个主要字段超过 10% 精度界限。E5、E15 的字段 7 相对标准误分别为 10.451%、10.985%，E30 的字段 24 为 11.044%。该局部精度与上表的跨种子区间回答两个问题。S2 原始动作完整，正式科学判定仍为 `S2=null / PRECISION_PENDING`。A 的独立阴性结论成立，联合 STOP 所需的 B 科学终判尚缺，整体状态为 `TECHNICAL_PENDING`。[E5 拟合](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e5/s1.json) · [E15 拟合](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e15/s1.json) · [E30 拟合](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e30/s1.json) · [冻结路由](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)

**下一步限于按原计划归档。** K=256 已达到注册上限，15 个锚点及所有要求的动作均有回执。原计划没有追加抽样、替换种子或启动阶段 2.2 的入口，MovieLens 验证未触发，Test 继续封存。正文的共享条件均值配对诊断可作为另行预注册的问题，届时需冻结精度与状态重放规则。当前结果不依赖该新实验。[冻结设计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md) · [路由记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)
