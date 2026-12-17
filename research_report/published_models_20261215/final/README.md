# 最终选点 Test 性能

**2026-12-17 三模型复查。** MPT-Rec 两组及 MGOE 的 KuaiRand-Pure 组推荐采用复查版。 [复查 Test 表](../recheck/final/README.md) · [推荐版本表](../recheck/final/test_recommendation.csv)

- [性能主表](test_performance.csv)
- [逐 seed 指标与凭证](test_seed_metrics.csv)
- [逐 seed 配对差值](test_paired_seed.csv)
- [配对汇总](test_paired_summary.csv)
- [MGOE 对 EXP068 八组自研变体的逐 seed 配对差值](test_mgoe_variant_pairs.csv)

`movielens` 为 MovieLens-1M，`kuairand` 为 KuaiRand-Pure。六格 `d0t0` 至 `d2t1`
对应三个域和两个任务。MovieLens 的域按年龄 `{1,18}`、`{25}`、`{35,45,50,56}` 排列，
两个任务为 `rating > 3` 与 `rating > 4`。KuaiRand 的域为 `tab=0`、`tab=1`、`tab=4`，
两个任务为 `is_click` 与 `long_view`。 [数据、路由与选点](../REPRODUCTION.md#数据路由与选点)

端点采用 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`。每个 seed 的 Macro 对六格取
等权均值。主表与配对汇总使用 seeds 2022–2026，样本 SD 的
分母为 4。配对差值为模型减参照，正 AUC 差值和负 LogLoss 差值计为胜，零差值计为平。
配对区间采用双侧 95% Student t 区间。

逐 seed 表的 `endpoint_id` 连接配对表两端。`published_models_20261215` 指 EXP088，
凭证路径相对于本目录，官方结果的 `test.metrics` 对应逐 seed 指标。EXP068 使用
`historical_csv_url` 定位固定提交的 CSV 行，历史结果路径相对于该历史仓库根目录。
