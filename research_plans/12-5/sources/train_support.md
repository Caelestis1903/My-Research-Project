# 自然 Train 的反馈与类别支持

使用项目 Python `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python`，只读加载 `artifacts/history_information_20261124/train_validation_inputs/<dataset>/` 下的 `features.json`、`train_x.npy`、`train_y.npy` 和 `train_row_ids.npy`。既有审计确认原始 CSV 行数为 1,000,209 和 2,507,666，按原行序 `int(0.8 × N)` 得到 MovieLens `[0, 800167)`、KuaiRand `[0, 2006132)`。实际原始行号逐值匹配该前缀。两份 CSV 的现址和字节数与审计一致，原始 SHA-256 沿用既有收据。本次从 Train 数组重算 `x`、`y`、行号和有序 split 指纹，全部匹配冻结清单。 [原始数据审计](audit_data_26-10-27_v2.json#L3) · [冻结 Train 身份](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/research_plans/26-11-30_v3/source_manifest.json#L393) · [Train 人口协议](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/research_plans/26-11-30_v3/03_IMPLEMENTATION_SPECIFICATION.md)

## 两种反馈的联合计数

每行计一个 `(t0,t1)`。MovieLens 使用 `rating > 3` 和 `rating > 4`，KuaiRand 使用存储的 `is_click` 和 `long_view`。域总数及两任务正例边际与既有审计一致。 [canonical 划分与 MovieLens 标签](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py#L400) · [canonical KuaiRand 标签](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py#L494) · [Train 统计收据](data_verification_2026-11-02.json)

| 数据集 | 域（原值） | 00 | 01 | 10 | 11 | Train 行数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens-1M | d0（age 1、18） | 68,455 | 0 | 50,879 | 36,615 | 155,949 |
| MovieLens-1M | d1（age 25） | 139,144 | 0 | 109,297 | 70,158 | 318,599 |
| MovieLens-1M | d2（age 35、45、50、56） | 129,548 | 0 | 118,064 | 78,007 | 325,619 |
| KuaiRand-Pure | d0（tab 0） | 157,078 | 0 | 8,583 | 7,121 | 172,782 |
| KuaiRand-Pure | d1（tab 1） | 1,084,301 | 696 | 213,014 | 445,887 | 1,743,898 |
| KuaiRand-Pure | d2（tab 4） | 34,195 | 77 | 11,890 | 43,290 | 89,452 |

MovieLens 的阈值定义使 `01` 恒为零。KuaiRand 的 `01` 共 773 行，见于 d1 和 d2，其 `11` 域内占比依次为 4.12%、25.57%、48.39%。

## 实际输入的类别支持

按 canonical Train 编码逐字段计数。观测类别为编码 `1..V−1`，embedding 表另外保留 `0` 给 OOV。频数的中位数在类别间计算，三域共有指同一个编码在三个域中均有至少一条 Train 记录。MovieLens 的 `cate_id` 取 `genres` 的首项，KuaiRand 的 `tag` 是输入字段的单个编码。 [类别字段定义](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py#L33) · [词表编码](https://github.com/Caelestis1903/My-Research-Project/blob/c2d8248e11757b938bec37f1815359a04f079b67/experiments/conditional_information_momentum_20261102_v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py#L125)

| 数据集 | 字段 | 观测类别 / 表行数 | 只出现一次的类别 | 类别频数最小 / 中位 / 最大 | d0 / d1 / d2 类别数 | 三域共有 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens-1M | `movie_id` | 3,662 / 3,663 | 139 | 1 / 98 / 2,902 | 3,336 / 3,448 / 3,524 | 3,188 |
| MovieLens-1M | `cate_id` | 18 / 19 | 0 | 667 / 11,559 / 219,079 | 18 / 18 / 18 | 18 |
| KuaiRand-Pure | `tag` | 111 / 112 | 0 | 94 / 1,762 / 339,208 | 108 / 111 / 84 | 83 |
| KuaiRand-Pure | `onehot_feat0` | 2 / 3 | 0 | 941,020 / 1,003,066 / 1,065,112 | 2 / 2 / 2 | 2 |

复核时以 `features.json` 的 `columns` 定位域 `d` 和字段编码 `c`，并将它们和 `train_y` 转为整数。按标签原列序用 `np.bincount(4*d + 2*y0 + y1, minlength=12).reshape(3, 4)` 计算联合计数。字段取 `V = vocab_sizes[field]`，用 `np.bincount(V*d + c, minlength=3*V).reshape(3, V)[:, 1:]` 得到各域的类别频数。
