# MMFI 低分复查

**MovieLens-1M 和 KuaiRand-Pure 均保留 EXP088 原版。** KuaiRand 加任务塔 dropout 后，Test 平均 AUC 上升、LogLoss 下降，后期验证性能退化也减轻。Validation 只在三个种子上改善，低于预注册的五种子至少四胜门槛。 [复查方案](../../../experiments/published_models_20261215/recheck/DESIGN.md#候选选择与正式组) · [Validation 决策表](tables/validation_decision.csv)

## 论文结果与本地协议

论文表 3–4 中，硬稀疏 MMFI 相对 HiNet 的 ALL CTR/CTCVR AUC 差在 AliExpress 为 **+.0045 / +.0080**，在 Tenrec 为 **+.0002 / +.0044**。ALL 按任务合并各域样本后计算 AUC。AliExpress 用四国搜索日志，Tenrec 用 QK-Video、QB-Video，采样 QK-Video 并加入用户历史点击字段。本地保留原始行序的 80/10/10 自然划分，使用年龄三域的两档评分阈值和 `tab` 三域的点击、长观看。统一以六格等权 Validation AUC 选点，冻结后在同一状态读取 Test AUC 和 LogLoss。 [原论文 §4.1、表 3–4](https://dl.acm.org/doi/10.1145/3651312) · [本地复现协议](REPRODUCTION.md#数据与选点)

论文控制参照模型的参数量并搜索温度和专家数。本地适配保留按域和任务对特征交互打分的机制，固定四个共享专家、两个局部专家和温度 `1`。论文配置的复查针对训练参数在本地固定模型上的效果，新增 dropout 位于任务塔的隐藏层。 [原论文 §4.1.4](https://dl.acm.org/doi/10.1145/3651312) · [专项设计](../../../experiments/published_models_20261215/recheck/MMFI/DESIGN.md)

**STRONG** · 相对同协议 HiNet，MovieLens 原版和复查版的 Test Macro AUC 分别高 .009524 和 .008756，各胜 5/5。KuaiRand 分别低 .027546 和 .022572，各负 5/5，LogLoss 也各差 5/5。直接用归档中两任务各自合域后的 AUC 再取均值，KuaiRand 仍分别落后 .021641 和 .020133。这个诊断表明六格等权聚合并非排名差异的充分解释。论文与本地的人口、标签和输入同时变化，其各自贡献尚未识别。 [HiNet 端点](../raw/HiNet/) · [原版端点](../raw/MMFI/) · [复查端点](raw/MMFI/)

## Test 配对结果

2022–2026 五个种子的 `±` 为样本 SD。Δ 为复查减原版，区间为配对 95% t 区间。2023–2026 一列去掉了用于筛选候选的 2022。 [Test 逐种子表](final/test_paired_seed.csv) · [配对汇总](final/test_paired_summary.csv)

| 数据集与候选 | 指标 | 原版 → 复查 | Δ [95% CI]，改善种子 | Δ（2023–2026） |
| --- | --- | --- | --- | ---: |
| MovieLens `paper_recipe` | AUC | .763591±.001244 → .762823±.001968 | −.000768 [−.004505, +.002969]，1/5 | −.000062 |
| MovieLens `paper_recipe` | LogLoss | .503061±.002694 → .506869±.004573 | +.003807 [−.004447, +.012062]，1/5 | +.005171 |
| KuaiRand `tower_dropout` | AUC | .651639±.007751 → .656613±.008891 | +.004974 [−.011493, +.021441]，3/5 | +.003682 |
| KuaiRand `tower_dropout` | LogLoss | .473897±.022940 → .459908±.029697 | −.013989 [−.069678, +.041700]，3/5 | −.010081 |

| 数据集 | Δ AUC d0 / d1 / d2 | Δ AUC t0 / t1 |
| --- | --- | --- |
| MovieLens | −.00018 / −.00073 / −.00140 | −.00009 / −.00145 |
| KuaiRand | +.00306 / +.00057 / +.01130 | +.00307 / +.00688 |

**MEDIUM** · KuaiRand 的平均收益在去掉 2022 后仍为正，AUC 改善为 2/4。2025 升 .022859，2026 降 .012586，六格全降。两个小域与最大域的五种子 AUC 均值同升，d0 的点击降 .00696，长观看升 .01307。d0 的 LogLoss 升 .00438，d1/d2 分别降 .01535/.03100。d0/d1/d2 各有 2,613/246,284/1,870 个 Test 样本。HiNet 的 d0 AUC 最低、d2 LogLoss 最高。样本规模不足以解释变化，也没有统一的小域受益、大域受损格局。MovieLens 三个域的 AUC 均值都下降，主要降在高评分阈值任务。 [Test 六格](final/test_seed_metrics.csv) · [HiNet 六格](../final/test_seed_metrics.csv)

## Validation 训练诊断

下表取正式筛选 seed 2022 的最高 Validation AUC 及同轮 LogLoss。原版为硬稀疏、LR `.001`、batch 2048。`soft_pair` 切换论文软读出。`tower_dropout` 在任务塔加 `.2` dropout。`paper_recipe` 在后者基础上将 MovieLens 的 LR 降至 `.0005`，在 KuaiRand 联合改为 `.0001` / 512。 [专项设计](../../../experiments/published_models_20261215/recheck/MMFI/DESIGN.md) · [MovieLens 筛选](raw/MMFI/movielens/seed_2022_attempts/run_216zk7fk/CANDIDATE_SEARCH.json) · [KuaiRand 筛选](raw/MMFI/kuairand/seed_2022_attempts/run_8c1d9cja/CANDIDATE_SEARCH.json)

| 配置 | MovieLens 轮次 / AUC / LogLoss | KuaiRand 轮次 / AUC / LogLoss |
| --- | --- | --- |
| 原版 | 3 / .750748 / .532313 | 5 / .664433 / .456792 |
| `soft_pair` | 3 / .747293 / .530654 | 4 / .672175 / .449098 |
| `tower_dropout` | 3 / .748020 / .531364 | 3 / .674933 / .432376 |
| `paper_recipe` | 4 / .748708 / .535267 | 23 / .667943 / .440238 |

**STRONG** · 两数据集的原版和入围候选均在五个种子上从选点到末轮出现两任务 Train BCE 下降、Validation LogLoss 上升。KuaiRand 原版选在第 4–5 轮，dropout 版在第 3–9 轮，选点至末轮的平均 Validation LogLoss 分别为 .466361→.613698 和 .451086→.542674，AUC 下滑格数从 29/30 降至 25/30。正式五种子 Validation AUC 均差为 MovieLens −.000175（1/5）、KuaiRand +.005044（3/5），两组都保留原版。KuaiRand 的 2023、2026 在 Validation 和 Test 的配对差值均为负。 [原版轨迹](../raw/MMFI/) · [复查轨迹](raw/MMFI/) · [Validation 配对](tables/validation_pairs.csv)

**MEDIUM** · MovieLens 在已有 dropout 的条件下降低 LR，筛选峰值从 .748020 升至 .748708，仍低于原版。KuaiRand `paper_recipe` 在 25 轮上限内第 23 轮达峰，LogLoss 从峰值的 .440238 降至末轮的 .437638，排序峰值仍低于 `tower_dropout`。其每轮更新 3,919 次，dropout 版为 980 次。近似对齐更新数时，`paper_recipe` 第 1 轮 3,919 步的 AUC 为 .606549，dropout 版第 4 轮 3,920 步为 .669355。两点的累计样本曝光相差四倍，LR 与 batch 的独立效应仍待区分。 [MovieLens 筛选](raw/MMFI/movielens/seed_2022_attempts/run_216zk7fk/CANDIDATE_SEARCH.json) · [KuaiRand 候选轨迹](raw/MMFI/kuairand/seed_2022_attempts/run_8c1d9cja/candidates/)

**WEAK** · 528 对字段交互使 KuaiRand 的打分网络占 6,700,320/6,829,558 个参数，MovieLens 的 21 对占 10,962/415,767。KuaiRand `paper_recipe` 峰值的六格硬掩码零值率为 .9431–.9928。旧 LR `.0003` 的 d0t1 零值率由 `.001` 的 .839 升至 .980，AUC 也由 .61679 升至 .64282。正式 `soft_pair` 胜原版 5/6 格且 LogLoss 更低，末轮 LogLoss 升至 .632163。中断尝试的收益主要集中在 d0t1，选点 LogLoss .467683 高于原版 .456792。硬读出会切断非正分数的直接梯度，软读出同时改变梯度、归一化和读出尺度。现有结果对硬稀疏率和打分容量的归因较弱。另有独立的人口变化线索，KuaiRand d1 的两任务正率从 Train 的 .378/.256 降至 Validation 的 .210/.112，d0t1 的 Validation 只有 101 个正例。 [打分器设计](../../../experiments/published_models_20261215/recheck/MMFI/DESIGN.md#2-假设与既有证据) · [原版轨迹和人口](../raw/MMFI/kuairand/seed_2022_attempts/run_4sfyl3bt/) · [中断软读出轨迹](raw/MMFI/kuairand/seed_2022_attempts/run_b8hfalir/candidates/soft_pair/TRAJECTORY.json)

**STRONG（短程）** · 两次同 GPU、同 seed 的中断尝试只作诊断，dropout 轨迹第 3 轮 AUC 相差 .021210。三批重放中，普通模式 3/3 批从成对嵌入反向分叉，严格确定性模式 3/3 批同模式副本逐字节一致。**WEAK（全程归因）** · 下一项对照用同 GPU 和严格模式，固定 `.001`、batch 2048，在五种子上交叉配对硬/软读出和有/无塔 dropout。若软读出的六格增益仍随配对翻转，硬读出主因的解释会减弱。若 dropout 的峰后 LogLoss 优势消失，正则化解释也会减弱。 [数值复现报告](mmfi_repeat/README.md)
