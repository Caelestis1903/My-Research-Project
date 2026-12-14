# 方案三实验协议与执行清单

方案三在 KuaiRand-Pure（KR）和 MovieLens-1M（ML）上比较两种排序模型。主模型 `S3_RANK_CAL_DECOUPLED` 用成对排序损失训练骨干，概率校准损失只更新校准器。匹配对照 `S3_RANK_CAL_COUPLED_GRAD` 使用相同架构、训练样本和损失，允许校准梯度回传骨干。两者的排序分支均按训练域占比的三倍缩放传至共享骨干的梯度。[执行设计](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/scheme_3/DESIGN_SPECIFICATION.md)

## 正式预算与比较口径

| 第一阶段数据 | 拟合行 | 验证行 | 有效域×任务格 | 本次训练 | 复用基线 |
|---|---:|---:|---|---:|---:|
| KR，训练集内留出 | 1,905,825 | 100,307 | 00、01、10、11、20、21 | 10 | 10 |
| ML，官方验证集 | 800,167 | 100,021 | 00、10、11、20、21 | 10 | 10 |

格编号依次为域和任务。ML 按共用协议屏蔽 d0t1。每组每个数据集均使用种子 2022、2023、2024、2025、2026，每条训练 50 轮。正式比较先按种子配对，再对五个差值等权平均。共享基线 `BASE_M3_WD` 和 `BASE_HYPERGATE_WD` 的 20 条轨迹已核验原方案一来源、方案二归档、数据划分和逐轮文件。每个数据集以五种子所选轮次 online Macro AUC 均值最高者作为同协议基线，固定用于该数据集全部比较。[运行矩阵](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [筛选门槛](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/tournament/tournament_routing.json)

## 训练与验证

自然批大小为 1,024，保留尾批（KR 161 行，ML 423 行）。每个有效格从拟合集正、负样本池各抽 16 个位置，同一标签的自然样本共用对侧池。共享骨干合并计算自然行与所需池样本，格内塔分别对自然行、每个 16 行的正池或负池计算分数。空格使用 16×16 个正负配对。各格排序损失等权，单步最多额外打分 KR 192 行、ML 160 行。[采样与分块实现复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/scheme_3/REVIEW_FIXES.md)

校准器从同一自然批独立无放回抽取最多 128 行，在关闭 dropout、绕过梯度缩放的打分路径上计算每个有效标签的二元交叉熵。每轮 KR 有 1,862 步、238,336 行校准样本，ML 有 782 步、100,096 行。两组均用 FP32、确定性计算、dropout 0.3、Adam 固定学习率 0.001、梯度范数上限 5。嵌入与稠密权重的权重衰减为 KR 1e−5、ML 1e−4，校准器、偏置及归一化参数的衰减为零。每次 Adam 更新后以 0.999 衰减率更新 EMA。[训练配置](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/experiments/mdmt_architecture_tournament/scheme_3/config.yaml) · [训练计数](stage_1_screening_summary.json)

每条轨迹取验证集未舍入 online Macro AUC 首次达到最大值的轮次为 selected。各组使用自己的 selected，EMA 读取同轮 EMA 排序器和校准器。第 10、50 轮（E10、E50）同样记录 online 和 EMA。正式 AUC 和 LogLoss 使用校准概率，raw AUC 使用同次前向的原始排序分数。晋级依据为 selected online AUC。

| 指标 | 聚合方法 |
|---|---|
| Macro、分域、分任务 | 先算每个有效格的 AUC、LogLoss，再在全部、同域或同任务的有效格内等权平均 |
| Traffic | 按各有效格的验证样本数加权平均格内 AUC、LogLoss |
| Pooled | 每个任务合并跨域有效样本后计算 AUC、LogLoss。总体 AUC 等权平均两项任务 AUC，总体 LogLoss 按有效标签数加权 |

## 阶段执行

Stage 0 完成 66 项 CPU 检查、三组模型在两数据集上各一次 CUDA 单批检查，以及主模型在两数据集上各 200 步测速和双视图验证。正式轨迹数为 0，预检状态为 `READY`，独立复核为 `PASS`。测得主模型训练吞吐为 KR 31,107 行/秒、ML 32,968 行/秒，由此估算 Stage 1 为 12.06 GPU 小时。[预检结果](stage_0_preflight.json) · [预检复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_report/mdmt_architecture_tournament/REVIEW_STAGE0.md)

Stage 1 完成 20 条新训练，共 1,000 轮，另复用 20 条完整基线。按筛选规则停止，Stage 2 正式轨迹数为 0。Test 访问次数为 0，未保存模型权重或训练检查点。[调度回执](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-14/research_report/mdmt_architecture_tournament/dispatch/stage1-pd6ji0mt/dispatch.json) · [决策记录](final_decision.json)
