# Validation 表与路由实现报告

[build_tables.py](../../experiments/kuairand_step2_20261207/build_tables.py) 使用 EXP085 的指标校验、峰值选点和阶段汇总函数。它核对两份历史 CSV 的设计 SHA-256，读取 A1 Fast、A2 Online 和 A2 Fast 的 750 条 Validation 记录，以及 A1、A2 各五条轨迹的实测耗时。历史基线重训数为 0。

新臂按种子从成功 attempt 读取清单、完成收据和 100 条 Validation 标量。汇总检查两读出的共享训练身份、相应 A1/A2 初始化、每轮样本顺序、50 轮覆盖、更新数、曝光数和实测训练/验证时间。工作进程的 CSV 已包含六格 AUC、LL、人数、正例数、域/任务指标、模型状态摘要和 epoch 耗时。

## 表与执行入口

从工作树根目录按阶段分别运行下列命令。四个基础臂完整后运行第一条，其中的门决定是否追加五条 M3 DOMBAL_PERTURB。完成应跑的全部 M3 轨迹后运行第二条。主 agent 发布该阶段的表与路由后，启动列入名单的 HyperGate 臂。其余轨迹完成后运行第三条。

```bash
PYTHON=/home_new/xzf/envs/kuairand_step2_20261207/phase0-3-env/bin/python
"$PYTHON" -B experiments/kuairand_step2_20261207/build_tables.py --stage preoptional
"$PYTHON" -B experiments/kuairand_step2_20261207/build_tables.py --stage stage21
"$PYTHON" -B experiments/kuairand_step2_20261207/build_tables.py --stage final
```

默认读取本报告目录的 `runs/`。前三步的产品位置依次为本目录的 `preoptional/`、`stage21/` 和本目录。最终汇总核对先前公布的 `stage21/routing.json`。

| 文件 | 内容 |
| --- | --- |
| `selected_summary.csv`、`selected_seed.csv` | 每臂/读出五种子峰值主表和逐种子选点。汇总含选点轮次均值和范围、全部指标与实测耗时均值。Traffic AUC 列为 `sample_weighted_cell_auc`，Pooled AUC 列为 `pooled_task_mean_auc`。 |
| `validation_epochs.csv`、`stage_seed.csv`、`stage_summary.csv` | 每轮完整指标与源身份，以及 E10、独立选点、E50 的逐种子记录和均值。 |
| `trajectory_costs.csv` | 每条训练轨迹一行，共享读出按同一 trajectory_id 追溯。历史与新轨迹的实测时间分别覆盖三次、两次每轮验证。 |
| `paired_seed.csv`、`paired_summary.csv` | 候选减参照的逐种子差，以及每组比较的 Macro AUC 均差、样本 SD、配对 95% t 区间、严格正差胜数和六格等指标的均差。 |
| `routing.json` | 正则选择、实测配对、阈值裁决、路线赢家。预选和完整阶段均输出布尔值 `run_dombal_perturb`。完整 2.1 还输出 `regularizer`、`run_hg_dombal` 和 `stage22_arms`。最终版加上路线 A 相对 A2 Online 和 Fast 的实测差。 |

在各自 50 个 epoch 中独立选择六格等权 Macro AUC 最高点，精确并列取最早。路由使用未舍入 CSV 数值的十进制差。配对 95% 区间用五个同种子差值的样本 SD 和系数 2.776445105。Perturb 与 Trust 对 WD 增量相等时移交 Trust。路线内若有同高 Fast 配置，路由列出每个并列臂。路线 B 的反超要求相对 A2 Online 严格大于零，路线 A 的目标包含恰好 +0.003。JSON 分别记录均值和区间下界是否达到目标。

## 验证结果

项目 Python 3.13.5 使用临时标量收据执行 `check_tables.py`，结果为 PASS。用例覆盖独立选点的精确并列、配对区间和胜数、+0.0015 与 +0.0010 的边界、Perturb 优势未触发补跑时使用 Trust 的配对、两种正则都低于 WD 时的移交、两条路线各自的等号规则、2.1 快照保留，以及每条轨迹只计费一次。检查仅使用临时标量和锁定的历史 Validation 表，正式训练次数和 Test 访问数均为 0。
