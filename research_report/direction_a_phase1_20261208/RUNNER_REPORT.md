# EXPERIMENT EXECUTION REPORT

## 1. 实验 ID

Direction A Phase 1，KuaiRand-Pure 冻结 Validation，2026-12-08。Stage 1A 完成 15 条轨迹。Stage 1B 的登记名单为空，阶段表已生成。

## 2. Git 与工作区

工作区 `/home_new/xzf/kuairand_diagnosis_20261205`，分支 `26-12-05`。首轮调度使用经审查的 `5ba645fcf`。15 份完成回执均来自按会话显存计量的 `6ceb49857` 版本。两阶段汇总使用经复审的 `02f3f244`，校验各完成回执的原始源码和轨迹摘要。 [运行复审](REVIEW_R1.md) · [按会话显存复审](BUDGET_REVIEW.md) · [取消固定显存上限复审](UNCAP_REVIEW.md)

## 3. 配置

使用两张 RTX 3090、PyTorch `2.9.0+cu126`、CUDA 12.6。每条轨迹采用 FP32、训练批 1,024、1,960 次更新每轮、50 轮、98,000 次更新和 100,306,600 次样本曝光。Adam 学习率 0.001，`betas=(0.9, 0.999)`，`eps=1e-8`，dropout 0.3，Fast EMA 的 `rho=0.999`。每轮评估 Online 和 Fast，M3oE 验证批为 40,960，HyperGate 为 512。 [固定配置与数据](DESIGN_SPECIFICATION.md) · [历史参照清单](reference_manifest.json)

| 臂 | 注册配置 |
| --- | --- |
| D1 `D1_M3_NO_EMB_WD` | M3oE 嵌入参数 WD 为 0，其余可训练参数 WD 为 1e-5 |
| D2 `D2_M3_LOWRANK_STAR` | M3oE STAR 秩 16 残差调制，STAR ReLU 后 dropout 0.3，WD 为 1e-5 |
| D3 `D3_M3_SHARED_HEAD` | M3oE 双共享任务塔，域 FiLM，`bal_d=0.5`，WD 为 1e-5 |
| D4 `D4_HG_NO_AUX` | HyperGate 三门开启，两项辅助损失系数为 0，WD 为 0 |
| D5 `D5_HG_FUSION_ONLY` | HyperGate 旁路嵌入门与偏置门，融合门开启，两项辅助损失系数为 0.1，WD 为 0 |

## 4. 种子

Stage 1A 的五个臂均完成 2022、2023、2024。Stage 1B 预注册补充种子为 2025、2026，本次补跑数为 0。

## 5. 运行状态

复审后的 Stage 1A 于 19:48:00 启动，22:58:37 完成，UTC+8，调度器退出码为 0。D4 和 D5 的 2022 完成于 `attempt3`，其余 13 条完成于 `attempt2`。每条回执有 50 轮、100 条 Validation 指标行。该轮调度实测 GPU 0/1 会话峰值为 5,142 / 6,132 MiB，主机 RAM 实测峰值为 42.96%。

`build_tables --stage 1a` 与 `--stage 1b` 均退出 0。Stage 1A 输出 `no_arm_qualifies`，`eligible_arms=[]`，`mode4=false`。Stage 1B 输出 `no_screened_arms`，补充配对表有 0 条数据行。 [Stage 1A 路由](tables/stage1a/ruling.json) · [Stage 1B 路由](tables/stage1b/ruling.json) · [补充配对表](tables/stage1b/additional_seed_pairs.csv)

## 6. 原始指标

以下是每条轨迹 Fast Validation 的 Macro AUC 峰值轮、同轮指标和第 50 轮 Macro AUC，显示至六位小数。完整表保留浮点原始精度、Online 与 Fast 的峰值及第 50 轮、六个域任务格和分任务 AUC/LogLoss、样本及正例数。各轨迹的 `validation_epochs.csv` 及逐轮 JSON 另含训练目标值和诊断。 [Validation 原始端点](tables/stage1a/endpoints.csv) · [同种子配对](tables/stage1a/paired.csv) · [配对汇总](tables/stage1a/paired_summary.csv) · [Fast 门槛输入](tables/stage1a/fast_gate_summary.csv)

| 臂 | 种子 | 峰值轮 | Macro AUC | Macro LogLoss | d0 AUC | d1 AUC | d2 AUC | E50 Macro AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 2022 | 9 | 0.695432 | 0.424260 | 0.691762 | 0.709715 | 0.684821 | 0.683047 |
| D1 | 2023 | 41 | 0.691037 | 0.429293 | 0.679406 | 0.714149 | 0.679557 | 0.686806 |
| D1 | 2024 | 19 | 0.698350 | 0.423656 | 0.693479 | 0.714339 | 0.687231 | 0.687389 |
| D2 | 2022 | 50 | 0.690568 | 0.427455 | 0.671517 | 0.718409 | 0.681777 | 0.690568 |
| D2 | 2023 | 31 | 0.698897 | 0.422648 | 0.684602 | 0.718488 | 0.693600 | 0.696761 |
| D2 | 2024 | 20 | 0.694729 | 0.425310 | 0.684346 | 0.717097 | 0.682745 | 0.685421 |
| D3 | 2022 | 47 | 0.692408 | 0.427134 | 0.679077 | 0.718527 | 0.679621 | 0.690527 |
| D3 | 2023 | 14 | 0.701645 | 0.423258 | 0.700368 | 0.715909 | 0.688658 | 0.700022 |
| D3 | 2024 | 7 | 0.685060 | 0.428190 | 0.673698 | 0.707075 | 0.674408 | 0.681426 |
| D4 | 2022 | 17 | 0.697071 | 0.430090 | 0.691447 | 0.713756 | 0.686011 | 0.690169 |
| D4 | 2023 | 9 | 0.693471 | 0.434405 | 0.694769 | 0.706106 | 0.679538 | 0.686651 |
| D4 | 2024 | 11 | 0.688562 | 0.433144 | 0.677549 | 0.709248 | 0.678890 | 0.683887 |
| D5 | 2022 | 50 | 0.699231 | 0.436115 | 0.697675 | 0.715841 | 0.684178 | 0.699231 |
| D5 | 2023 | 46 | 0.695151 | 0.434305 | 0.682579 | 0.714081 | 0.688793 | 0.688821 |
| D5 | 2024 | 39 | 0.695457 | 0.433842 | 0.678627 | 0.714814 | 0.692930 | 0.689230 |

## 7. 日志

每个 attempt 目录保存配置清单、逐轮标量及回执。同级 `attemptN.execution.log` 保存启动命令与完整进程输出。32 份运行清单、15 份完成回执及两份阶段路由的 `test_access_count` 均为 0。实验代码和产物目录中模型权重与 checkpoint 文件数为 0，`examples/model_para/` 与 `examples/output/` 为空。 [尝试记录目录](runs/) · [调度事件](runs/dispatch.events.jsonl) · [短时接管遥测](runs/session_budget_samples.jsonl) · [重试调度输出](runs/dispatch.stage1a.retry1.execution.log) · [Stage 1A 汇总输出](runs/build_tables.stage1a.execution.log) · [Stage 1B 汇总输出](runs/build_tables.stage1b.execution.log)

## 8. 运行中断

原调度器依据当时的整卡 8 GiB 规则，在 17:16:39 和 17:17:03 分别释放 D4、D5 的 2022 `attempt1`。限额口径改为仅计算本会话占用后，19:42:09 暂停原调度器并接管 15 个 worker 的资源采样。原调度器于 19:44:29 消失，退出状态与触发原因未取得。15 条在跑轨迹均写出信号 15 的 `INTERRUPTED.json`，最后一条于 19:45:48 退出。重新启动沿用全部原始配置及种子。重试调度记录 15 次完成、0 次进程失败、0 次资源释放。 [调度事件](runs/dispatch.events.jsonl) · [接管事件](runs/session_budget_samples.jsonl)

## 9. 缺失运行

Stage 1A 缺失 0/15。Stage 1B 登记 0 条，缺失 0 条。
