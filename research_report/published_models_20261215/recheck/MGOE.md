# MGOE 低分复查

恢复上游邻居聚合的尺度后，**KuaiRand-Pure 采用复查版，MovieLens-1M 保留 EXP088 原版**。KuaiRand 的排序增益集中在两个域，复查版的概率误差仍高于本地两个参照。

## 论文优势与本地评测

论文 Table 1 中，MGOE 在 Taobao、QB-video、QK-article 的四任务平均 AUC 和 LogLoss 均优于 STEM。下表每格为 AUC / LogLoss。 [论文 Table 1、§4、附录 A](https://arxiv.org/abs/2506.10520v5)

| 论文数据 | STEM | MGOE |
| --- | ---: | ---: |
| Taobao | .5773 / .2229 | .6981 / .2042 |
| QB-video | .7161 / .1296 | .7839 / .1123 |
| QK-article | .7761 / .0565 | .8700 / .0431 |

公开 Taobao 脚本按时间划分历史和预测窗口，筛掉无用户或物品历史的目标行。论文 §4.1 搜索四档学习率和三档正则，本次轻量搜索固定学习率 `.005`。本地按自然原行序 80/10/10 保留全人口，每域独立训练双任务模型，按六格等权 Validation AUC 选点。MovieLens 的年龄域预测两档评分阈值，KuaiRand 的 `tab` 域预测点击和长观看。四行为改成两任务后，构图使用的标签共现、历史覆盖与正率都变了。论文与本地各自用同人口参照判断相对优势。 [论文 §4.1](https://arxiv.org/abs/2506.10520v5) · [公开预处理](https://github.com/RainmannnnN/MGOE/blob/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28/data/taobao/data_process.py#L356) · [本地协议](REPRODUCTION.md#数据与选点)

公开代码在长度为 1 的轴做 softmax，宏邻居实际为结构加权和，微观历史为掩码求和。原适配注册 Q/K/V 与级联系数，并沿邻居轴归一化。复查的 `source_scale` 保留可学习注意力，乘回有效邻居数，在均匀权重下达到上游求和尺度。 [公开模型](https://github.com/RainmannnnN/MGOE/blob/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28/code/model.py#L22) · [专项设计](../../../experiments/published_models_20261215/recheck/MGOE/DESIGN.md)

## Test 配对结果

五个种子均为 2022–2026，表内 `±` 为样本 SD，区间为配对 AUC 差的 95% t 区间。每个模型状态均在 Validation 选点冻结后评估一次完整 Test。 [公共设计](../../../experiments/published_models_20261215/recheck/DESIGN.md) · [原版端点](../raw/MGOE/) · [复查端点](raw/MGOE/)

| 数据集 | Test AUC 原版 → 复查 | Δ AUC [95% CI]，改善 | Test LogLoss 原版 → 复查 | 推荐版本 |
| --- | --- | --- | --- | --- |
| MovieLens | .746166±.001850 → .741400±.002352 | −.004766 [−.007919, −.001613]，0/5 | .564258±.007888 → .560088±.004981 | 原版 |
| KuaiRand | .684688±.002053 → .688125±.003757 | +.003437 [−.002062, +.008935]，4/5 | .465299±.007442 → .461706±.006665 | 复查版 |

| 同协议 Test 参照 | STEM AUC / LogLoss | HyperGate AUC / LogLoss | 原版 → 复查对参照的配对 AUC 均差（STEM / HyperGate） |
| --- | ---: | ---: | --- |
| MovieLens | .762962 / .507202 | .771412 / .498554 | −.016796 → −.021562 / −.025246 → −.030012 |
| KuaiRand | .655197 / .443550 | .682113 / .440590 | +.029491 → +.032927 / +.002575 → +.006012 |

**STRONG** · MovieLens 六格 Test AUC 均值全降，d2 降幅最大（−.00882），两任务分别降 .00690 和 .00263。**MEDIUM** · KuaiRand 排序均差在 2023–2026 仍为 +.003847，五种子区间跨零。d0/d1/d2 分别变动 +.00841、+.00576、−.00386，两任务均值分别升 .00154 和 .00533。复查版五次均胜两个参照的 Macro AUC，五次的 LogLoss 均比两者高。d0/d1/d2 的 Test 行数为 2,613、246,284、1,870，两个小域方向相反，最大域也改善。d2 的低历史 AUC 与高 LogLoss 提供独立的难度线索，域大小解释力有限。STEM 的 Test 行指纹可直接核对，HyperGate 为 EXP068 同协议的配对归档参照。 [参照逐种子表](../final/test_seed_metrics.csv) · [复查端点](raw/MGOE/)

## Validation 机制证据

五种子推荐规则要求配对 Validation AUC 均差为正且至少四次严格改善。MovieLens 均差为 −.004597，改善 0/5。KuaiRand 均差为 +.005455，改善 4/5。 [推荐规则](REPRODUCTION.md#数据与选点) · [原版选点](../raw/MGOE/) · [复查选点](raw/MGOE/)

seed 2022 各候选在自身最高 Validation AUC 轮读出。表中数值为 AUC / LogLoss（轮数）。 [MovieLens 搜索](raw/MGOE/movielens/seed_2022_attempts/run_u9k0_paz/CANDIDATE_SEARCH.json) · [KuaiRand 搜索](raw/MGOE/kuairand/seed_2022_attempts/run_joyabiq1/CANDIDATE_SEARCH.json)

| 数据集 | 原版 | `source_scale` | 组合候选 | 单改冷嵌入或 L2 |
| --- | ---: | ---: | ---: | ---: |
| MovieLens | .739986 / .551008（5） | .735254 / .555050（5） | `source_scale_cold` .724126 / .544710（4） | `cold_only` .728262 / .541911（5） |
| KuaiRand | .700276 / .447491（1） | .704498 / .456503（2） | `source_scale_l2` .697821 / .449866（1） | `l2_only` .690376 / .459112（1） |

**MEDIUM** · 两种尺度对照方向一致。恢复尺度在 MovieLens 的两种用户嵌入设定均降 AUC，在 KuaiRand 的两种 L2 设定均升 AUC。MovieLens Train 三域按查询前缀未见用户比例约 95%–97%，Validation 使用完整 Train 图时仍约 76%–77%。引入由自然冷行训练的共享嵌入后，`source_scale` → `source_scale_cold` 的六个组内格等权结果中，冷用户 AUC .72005→.72067，LogLoss .56853→.55143，已见用户 AUC .77866→.73384，LogLoss .51241→.52350。原版缺少同口径分组日志。Train 前缀严格早于查询行，Validation 无早于本域 Train 末时刻的行，只有 MovieLens d2 一行与末时刻并列，离线读出使用完整 Train 图。 [尺度组诊断](raw/MGOE/movielens/seed_2022_attempts/run_u9k0_paz/candidates/source_scale/VALIDATION_DIAGNOSTICS.json) · [冷嵌入组诊断](raw/MGOE/movielens/seed_2022_attempts/run_u9k0_paz/candidates/source_scale_cold/VALIDATION_DIAGNOSTICS.json)

**MEDIUM** · 在获选状态固定权重，应用任务 1 的历史频数校正后，MovieLens 三域平均 AUC .73850→.73667、LogLoss .84289→.49751，KuaiRand 为 .70671→.70010、.63465→.43190。零频将预测减半，上限 .5。KuaiRand d2 零频组有 373/774 正例，d0 只有 60/1748，概率约束的影响随支持量和正率而变。这是同状态读出，也检验了原适配已保留的校正机制。 [MovieLens 频数诊断](raw/MGOE/movielens/seed_2022_attempts/run_u9k0_paz/candidates/source_scale/VALIDATION_DIAGNOSTICS.json) · [KuaiRand 频数诊断](raw/MGOE/kuairand/seed_2022_attempts/run_joyabiq1/candidates/source_scale/VALIDATION_DIAGNOSTICS.json)

**MEDIUM** · KuaiRand 增强 L2 在同一第 6 轮把 Validation LogLoss 从 .517577 降至 .488489，恢复尺度时从 .503224 降至 .486260，两组最高 AUC 均下降。原版第 1→6 轮 d2 的两项 Train BCE 由 .619/.688 降到 .430/.553，同时整体 Validation AUC .70028→.67743。过拟合和阶段漂移都有路径，d1 长观看正率从 Train 的 .256 降至 Validation 的 .112。 [原版轨迹](../raw/MGOE/kuairand/seed_2022_attempts/run_bpdwj4qe/events.jsonl) · [复查轨迹](raw/MGOE/kuairand/seed_2022_attempts/run_joyabiq1/candidates/)

**WEAK** · KuaiRand d0 的 6200 个 Train 物品中有 6181 个进同一簇，提示宏图辨识度有限。下一项可在同人口、同种子下单独切换宏图与微观历史的计数尺度，按同轮和各自选点报告六格、历史覆盖和频数组。若只恢复微观尺度已复现增益，宏图尺度是主因的解释就会减弱。 [专项设计与图证据](../../../experiments/published_models_20261215/recheck/MGOE/DESIGN.md)
