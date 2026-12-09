# 方案二研究报告 · 多尺度历史预测与共享嵌入梯度噪声

2026 年 12 月 9 日，KuaiRand-Pure，阶段 2.1，五种子 Train / Validation 实验。

**三组训练中，等权多尺度 logit 集成均未达到相对 Fast EMA 的晋级门槛。** 在各读出独立选择最佳轮次后，M3oE 加权重衰减、原生 HyperGate、HyperGate 加权重衰减的平均 Macro AUC 增量依次为 +0.000260、−0.000060、+0.000099，三组的平均 Macro LogLoss 均上升。同一对快慢影子在 logit 空间组合时，AUC 均值高于参数空间组合。两项对照合在一起表明，组合空间影响读出质量，但这点优势未转化为超越单尺度读出的实用增量。[配对统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

**共享嵌入 Adam 分母干预处于技术待定。** 15 个固定状态均测得全部动作响应，其中 12 个通过梯度方差估计精度门，种子 2026 的三个锚点在 256 次抽样后仍有一个字段超限。全五种子的真实 G-D0 单步 AUC 增量均值为负，显式分母也未稳定改善 d1。冻结路由给出 `TECHNICAL_PENDING`，当前符合条件的新增训练轨迹为 0。阶段 2.2、MovieLens-1M 新训练及双数据集总门均未触发。本次正式 Test 访问为 0。[路由回执](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)

## 1. 研究问题与配对设计

读出实验 A 检验同一优化轨迹的近期和较长历史能否改善三域两任务预测。每步 Adam 更新后维护 Fast（衰减 .999）和 Slow（.999875）。Online 直接用当前参数，Fast 用单一影子，MS-Param 对两套参数等权平均后前向，MS-Logit 对两套前向的 logit 等权平均后取 sigmoid。四种读出均不向训练反馈。冻结的 .7 敏感性读出给 Fast 权重 .7，仅用于 M3 WD 和 HG WD0。下文 WD 表示耦合权重衰减，HG 表示 HyperGate。[冻结设计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md)

每个臂使用种子 2022、2023、2024、2025、2026 和 50 轮自然序列小批训练。M3oE fixed1 的 WD 为 1e−5，HG 原生 WD 为 0，另一 HG 臂只把 WD 改为 1e−5。每轮 1,960 个 Adam 更新，batch 1,024，尾批 116，学习率 .001。数据为 2,006,132 行 Train 和 250,767 行 Validation。每个种子、每种读出独立取未舍入六格等权 Macro AUC 的最早峰值，并在该轮读取全部其他指标。固定 E10、E50 则直接评估同一轮。区间为五个种子配对差的双侧名义 95% t 区间（df=4），胜数按 AUC 升、LogLoss 降计。[执行记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/RUNNER_REPORT.md) · [逐种子端点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_seed.csv)

A 的两个入口分别要求相对 Fast 的平均 ΔAUC ≥+.0010 且至少 4/5 胜，或平均 ΔAUC ≥+.0005、平均 ΔLogLoss ≤−.0015 且 5/5 降损失。两者都要求同臂 MS-Logit 的平均 AUC 高于 MS-Param。机制实验 B 则在 M3 WD 五条轨迹的 E5、E15、E30 固定真实 Adam 状态，用 Train 批次拟合噪声并用完整 Validation 评估各虚拟单步。种子内三锚点等权，跨种子以五次配对估计均值。A 或 B 通过才打开下一阶段。[冻结设计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md)

## 2. 独立择峰的读出结果

表中 MS 均指注册主读出 MS-Logit（.5）。绝对值为五种子均值。末两列分别检验双尺度相对单尺度的净增量，以及同样两套权重在预测空间相对参数空间的净增量。

| 训练臂 | Online AUC | Fast AUC | MS-Param AUC | MS AUC / LL | MS−Fast ΔAUC［95% CI］，胜数 | MS−Param ΔAUC［95% CI］，胜数 |
|---|---:|---:|---:|---:|---|---|
| M3 WD | .694238 | .697741 | .697773 | .698001 / .426151 | +.000260［−.000286, +.000806］，3/5 | +.000228［+.000021, +.000435］，5/5 |
| HG WD0 | .695600 | .697054 | .696712 | .696994 / .429993 | −.000060［−.000489, +.000369］，1/5 | +.000281［+.000065, +.000497］，5/5 |
| HG WD1e−5 | .694490 | .697946 | .697615 | .698045 / .427015 | +.000099［−.000434, +.000631］，3/5 | +.000430［−.000117, +.000977］，4/5 |

| 训练臂 | MS−Fast ΔLL［95% CI］，降损失数 | MS−Param ΔLL，降损失数 | 固定 E10 的 MS−Fast ΔAUC / ΔLL | 固定 E50 的 MS−Fast ΔAUC / ΔLL |
|---|---|---|---|---|
| M3 WD | +.000142［−.000500, +.000784］，2/5 | −.000399，5/5 | −.001274 / +.003361 | +.000946 / −.000402 |
| HG WD0 | +.000932［−.000085, +.001949］，0/5 | −.000374，4/5 | −.002121 / +.004437 | +.001165 / −.000281 |
| HG WD1e−5 | +.000871［+.000469, +.001273］，0/5 | −.000837，5/5 | −.001357 / +.005988 | +.001486 / +.000443 |

**STRONG，限于本次冻结配方和端点。** A 门三臂均未通过，三臂 MS−Fast 的名义 AUC 区间上界均低于纯 AUC 入口的 +.0010。Fast−Online 却分别为 +.003502、+.001453、+.003456，三臂各 5/5 胜。**MEDIUM。** MS 相对 MS-Param 的 AUC 增量在 14/15 个臂内种子配对上为正，三组平均 LL 也均更低。HG WD1e−5 的 AUC 区间跨零，且三个臂共享种子和验证样本。[端点均值](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_summary.csv) · [配对统计及样本 SD](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

固定 E10 时三臂各 0/5 个种子在 AUC 上胜过 Fast，固定 E50 则各为 4/5、4/5、5/5。历史 E073 的固定面板曾给出相对 Fast 的 +.000666 至 +.002641 AUC 并降低 LL。晚期固定比较保留了这一 AUC 方向，HG WD1e−5 在 E50 的 LL 仍上升。独立择峰进一步改变了比较的训练阶段。M3 的五个 Fast 和 MS 峰值轮次逐种子完全相同（40、26、50、25、50），所以该臂固定 E50 与择峰结果的差别直接来自评估轮次的改变。两个敏感性臂把 Fast 权重从 .5 调到 .7 后，相对 .5 的独立峰 ΔAUC 为 +.000063、+.000144，ΔLL 为 −.000574、−.000436。这两个观察点仅描述预注册敏感性。[逐种子端点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_seed.csv) · [阶段配对](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_seed.csv)

### 权重衰减与实际性能门槛

同读出、同种子比较 HG WD1e−5 与 HG WD0，独立峰 Online 的 ΔAUC 为 −.001111（2/5），Fast 为 +.000892（3/5），MS-Param 为 +.000902（3/5），MS 为 +.001051（3/5）。四个 AUC 区间均跨零。对应平均 ΔLL 为 −.005431、−.002916、−.002514、−.002978，逐种子降损失数为 5、5、4、5。WD 对「MS−Fast」的 AUC 交互为 +.000159［−.000388, +.000706］。固定 E50 的 WD 效应在 MS 上为 +.004728 AUC、−.004681 LL，固定 E10 则为 −.003234、+.001519。**MEDIUM。** WD 对独立峰损失的改善跨读出重复，AUC 的方向和幅度随读出与训练阶段变化。[权重衰减配对](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

三臂主读出中 AUC 最高的 HG WD1e−5 MS 达 .698045。相对同划分历史 HG Online（.6956003222）提高 +.002444［−.001662, +.006551］，3/5 胜，五次留一均差均为正。注册性能门要求均差 ≥+.0030 且至少 4/5 胜，绝对目标为 .698600。换成较弱的同臂 Online 会得到 +.003555，两个基线分别回答相对发表基线的实用增量与同轨迹读出增量。[路由回执](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json) · [完整基线对比](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

## 3. 哪些域、哪些任务贡献了增量

t0 为点击，t1 为长观看。下表每格为独立择峰后 **MS−Fast 的 ΔAUC / ΔLogLoss，单位均为 10⁻³**。行支持数适用于该域的两个任务。Validation 的正例数按任务分别列出。小样本格中，d0 长观看只有 101 个正例。

| 域、任务 | Train 行数 | Validation 行数 / 正例数 | M3 WD | HG WD0 | HG WD1e−5 |
|---|---:|---:|---:|---:|---:|
| d0 点击 | 172,782 | 2,692 / 245 | −0.612 / +0.199 | −0.173 / −0.004 | −0.153 / +0.918 |
| d0 长观看 | 172,782 | 2,692 / 101 | +0.310 / +0.114 | −1.704 / +0.838 | −1.110 / +0.897 |
| d1 点击 | 1,743,898 | 246,232 / 51,644 | +0.529 / +0.196 | +1.488 / +1.019 | +0.972 / +1.929 |
| d1 长观看 | 1,743,898 | 246,232 / 27,460 | +0.524 / +0.366 | +1.542 / +1.373 | +1.037 / +1.667 |
| d2 点击 | 89,452 | 1,843 / 1,063 | +0.011 / +0.318 | −1.221 / +1.536 | −0.202 / +0.173 |
| d2 长观看 | 89,452 | 1,843 / 829 | +0.798 / −0.340 | −0.291 / +0.832 | +0.048 / −0.359 |

| 聚合指标 ΔAUC（10⁻³） | M3 WD | HG WD0 | HG WD1e−5 |
|---|---:|---:|---:|
| d0 / d1 / d2，两任务等权 | −0.151 / +0.526 / +0.405 | −0.939 / +1.515 / −0.756 | −0.631 / +1.005 / −0.077 |
| 点击 / 长观看，三域等权 | −0.024 / +0.544 | +0.031 / −0.151 | +0.206 / −0.008 |
| Traffic / Pooled | +0.518 / +0.506 | +1.472 / +1.482 | +0.979 / +0.994 |

Traffic 按样本量加权格内 AUC，Pooled 先按任务合并各域样本计算 AUC，再对任务等权。d1 占 Validation 的 98.19%，其两任务 AUC 在三个臂的均差都为正，两个流量指标也均上升。相同次序的流量加权与合并 LL 均差为 +.000278、+.001187、+.001775。优化排序与降低概率损失在这里给出了不同的工程判断。[支持数与分割](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/manifest.json) · [六格及各聚合配对结果](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

若用 Online 的域内 AUC 衡量经验难度，M3 WD 的 d0/d1/d2 分别为 .693497/.713515/.675703，原生 HG 为 .690611/.713505/.682685。样本最多的 d1 在两种主干上基线 AUC 最高，最少的 d2 最低。d2 的 MS−Fast 域均差在 M3 为正、在两个 HG 臂为负，d0 两项任务的响应也随主干而变。本次没有稳定的「小域获益、大域受损」权衡。**WEAK**，关于域规模的因果解释：三个自然域的样本量、标签构成和基线难度同时变化，无法从这些配对分离规模的独立作用。[原生对照域端点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/endpoint_summary.csv) · [配对统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv)

## 4. 真实噪声与显式二阶干预

在 M3 WD 的每个锚点，先固定 Train 样本、dropout 和真实 Adam 历史，用 d0 高斯视图拟合梯度残差 δ = g(G-D0) − g(clean)。在 15 个锚点上，共享嵌入残差的均值能量占比估计值 ‖μ̂‖²/(‖μ̂‖² + Σᵢ D̂ᵢ) 为 .601–.883，其中 μ̂ 是各次采样所得残差向量的样本均值，D̂ᵢ 是第 i 个坐标的无偏样本方差。真实扰动包含有方向的均值分量。匹配中心方差只覆盖其一部分。以下四个动作从同一状态独立做一次虚拟更新。所有增量均相对同状态 CLEAN，单位为 10⁻⁶，先在每个种子内平均 E5、E15、E30，再跨种子。该表包括种子 2026 的全部响应。[锚点统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/anchor_receipts.csv) · [动作统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/s2_action_summary.csv)

| 动作 | 干预 | ΔMacro AUC［95% CI］ | ΔMacro LL | Δd1 AUC |
|---|---|---:|---:|---:|
| TRUE | 真实视图，全模型梯度，标准 Adam | −0.264［−4.474, +3.947］ | −0.0705 | +0.0396 |
| ISO | 共享嵌入加等中心残差范数的各向同性噪声 | +0.211［−0.059, +0.481］ | −0.0059 | +0.0023 |
| DIAG | 共享嵌入加逐坐标匹配方差的零均值噪声 | +0.084［−0.381, +0.549］ | −0.0048 | +0.0012 |
| V-EXACT | 保持 clean 梯度，仅在共享 Adam 分母加入估计的中心方差 | +0.060［−0.169, +0.288］ | +0.0034 | +0.0025 |

五种子门要求真实响应 G = TRUE−CLEAN 的均值为正，显式响应 P = V-EXACT−CLEAN 满足 mean(P−.70G) ≥ 0，且 d1 的 J = V-EXACT−TRUE 至少 4/5 胜、区间下界大于零。原尺度上 G 为 −2.638×10⁻⁷（2/5 正），P 为 +5.990×10⁻⁸（4/5 正），J 为 −3.713×10⁻⁸［−6.741×10⁻⁷, +5.999×10⁻⁷］（3/5 正）。真实参照均值为负，70% 收益保留比例缺少正基准。**WEAK。** 在这个单步窗口中，四种动作的 Macro AUC 区间都跨零，数据未建立分母修正对真实收益的充分性，也未辨认出对角噪声独有的优势。条件均值、非共享参数响应和单步 AUC 分辨率都是与现象相容的解释。[机制种子表](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/s2_seed.csv) · [机制路由统计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)

**技术判据决定 B 的正式状态。** S1 要求占共享方差 ≥1% 的字段，其中心能量相对标准误 ≤10%。种子 2026 的 E5、E15 均为字段 7（方差占比 4.316%、1.860%），E30 为字段 24（1.125%）。最终 K=256 时相对标准误依次为 10.451%、10.985%、11.044%。其余 12 个锚点通过，没有缺失或退化锚点。所有 15 个锚点均记录 S2 原始动作，诊断前后训练状态摘要一致。该精度条件优先于科学 STOP。冻结输出为 `S2=null`、`S2_status=PRECISION_PENDING`、全局 `TECHNICAL_PENDING`，B 的科学 FAIL/STOP 尚未裁定。表中保留全部五种子，未以四种子子集替代注册分析。[字段精度与运行记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/RUNNER_REPORT.md) · [完整锚点回执](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/anchor_receipts.csv)

## 5. 解释与最小判别检验

A 的结果支持两种可并存的解释。第一，相同的历史权重在非线性模型的预测空间组合，可保留参数插值丢失的信息。三臂 MS−Param 平均 AUC 和 LL 都朝有利方向变化。第二，Slow 的时间滞后对读出有阶段依赖，三臂的 AUC 增量均从 E10 的负值转为 E50 的正值，独立择峰后增量收缩。B 的较大残差均值分量则提出不同问题。若对角方差仍原样保留，恢复共享条件均值是否能让虚拟更新更接近真实 G-D0？[阶段配对](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/paired_summary.csv) · [机制锚点](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/anchor_receipts.csv)

**一个尚未运行的判别检验。** 若后续单独立项，可在相同五个种子、三个 M3 WD 状态上，用同一组 DIAG 抽样作配对，只为一个虚拟动作加回 Train 估计的共享梯度均值。其余参数梯度、噪声、Adam 历史和 Validation 行序都固定。预先指定结果为每种子三锚点平均的「相对 TRUE 的 Macro LL 绝对误差」，比较加回均值前后。若误差一致缩小，支持遗漏均值的解释。若几乎不变，则削弱该解释。该建议需另行冻结精度标准及状态重放，本次未执行，也不改变当前路由。

## 6. 成本、复核与访问记录

15 条轨迹均在首次尝试到达 E50，共 750 个训练轮次、3,500 行 Validation 读出、147 万次优化更新及相同数量的训练前向和反向。M3 WD 与 HG WD0 各 250 轮的历史 Online/Fast 完成精确重放，HG WD1e−5 的 250 轮完成匹配协议检查。无权重或优化器 checkpoint 落盘。MS 增加影子参数更新和推理成本，新增训练前向及反向均为零。锚点合计 3,584 次拟合抽样、10,782 次全 Validation 虚拟单步读出。13 个锚点用 K=256，另外两个用 K=128。[重放审计](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/replay_audit.csv) · [运行报告](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/RUNNER_REPORT.md)

两张 RTX 3090 的实际调度历时 8 小时 49 分 39 秒。并行 worker 累计训练 203,975.69 秒、常规验证 134,788.37 秒、诊断 12,378.10 秒。HG 沿用原生验证 batch 512，M3 用 40,960。GPU 0/1 的本会话进程驻留总和峰值分别为 4,084 / 5,762 MiB，同期整卡占用峰值为 22,510 / 14,938 MiB，含其他进程。单进程峰值为 1,362 MiB。主机采样的 RAM 占用峰值为 53.60%。执行记录中 CUDA OOM 重试为 0。[逐轨迹成本](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/trajectory_costs.csv) · [调度采样](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/runs/dispatch.events.jsonl)

复核时，从结果提交 `3d5c8af49a790f4a77a4057658a50cb79c2356a7` 的 `stage21/manifest.json` 校验 12 个产物哈希。按 `endpoint_seed.csv` 的 `arm, seed, readout, endpoint` 重建端点，将同种子端点相减，与 `paired_seed.csv` 核对，再计算均值与区间。要检验择峰，按各轨迹 `validation_epochs.csv` 中未舍入的六格 Macro AUC 重选最早最大轮。要检验 B，按 `s2_anchor_actions.csv` 先减 CLEAN，再用 `s2_seed.csv` 和路由回执复算 G、P、J。原始数据、历史曲线、配置及运行源的身份均列入清单，执行代码对应已审查提交 `9e93c7aa3bb86ce66cfe9dd487ba52ad83c122d9`。上述数值复核只需已发布回执。[产物清单](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/manifest.json) · [源文件锁](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/RUN_CLOSURE.json) · [逐锚点响应](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/s2_anchor_actions.csv)

正式 Test 数组、预测、状态及评估的本次访问计数为 **0**。设计阶段另有一次历史资料访问事件。核对历史资料时打开了三个含多种 split 的已发表标量归档，EXP069 的 `MOVIELENS_ENDPOINTS.csv` 结构预览呈现两行历史 AutoIFS Test 标量。EXP068、EXP069 各自的 `ENDPOINTS.csv` 查询只提取 Validation 行。这两行标量用于阈值、配置、选择、比较的次数均为 0。正式汇总的历史输入限定于专用 Validation 曲线。MovieLens 的已发表外部数值与本次同划分效应独立，当前无新增 MovieLens 结果、跨数据集结论或冻结候选。[设计访问记录](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/DESIGN_SPEC.md) · [正式计数与路由](https://github.com/Caelestis1903/My-Research-Project/blob/3d5c8af49a790f4a77a4057658a50cb79c2356a7/research_report/scheme2_agnostic_noise_multiscale_20261209/stage21/routing.json)
