# Scheme 2 实验协议与运行清单

本次筛选考察条件路由融合的三个成员能否超过单宽模型及同协议基线。筛选单位是数据集，每项差值均先按相同种子配对，再对 2022、2023、2024、2025、2026 等权平均。[设计规格](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/experiments/mdmt_architecture_tournament/scheme_2/DESIGN_SPECIFICATION.md) · [预注册门槛](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/experiments/mdmt_architecture_tournament/tournament/tournament_routing.json)

| Stage 1 验证集 | 训练行 | 验证行 | 有效域×任务格 | 本次训练 | 导入共享基线 |
|---|---:|---:|---|---:|---:|
| KuaiRand-Pure（KR），训练集内留出 | 1,905,825 | 100,307 | 00、01、10、11、20、21 | 10 | 10 |
| MovieLens-1M（ML），官方验证集 | 800,167 | 100,021 | 00、10、11、20、21 | 10 | 10 |

格编号第一位是域、第二位是任务。ML 训练和验证均按共用五格协议排除 01 格（d0t1）。共计 40 条正式轨迹，每条 50 轮。20 条本次轨迹来自主模型 `S2_FUNCTION_ENSEMBLE` 和容量对照 `S2_EQUAL_CAPACITY_SINGLE_WIDE`。20 条共享轨迹来自 Scheme 1 的 `BASE_M3_WD` 和 `BASE_HYPERGATE_WD`，按来源、划分、种子及逐轮哈希核验后导入。每个数据集固定选用所选轮次 online Macro AUC 五种子均值最高的共享基线。[正式运行矩阵](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/experiments/mdmt_architecture_tournament/tournament/run_matrix.json)

## 模型、轮次与指标

主模型用条件路由器对三个成员的 logit 加权。每四次更新中，前三次将每行分给一个成员，第四次联合更新。单宽模型使用相同词表参数量，KR 和 ML 的非词表参数量分别比主模型多 1.21% 和 1.23%。两组均采用自然批次（1,024 行，保留尾批）、FP32 和 Adam（学习率 0.001）。EMA 在每次优化器更新后以 0.999 衰减率更新。[模型与训练定义](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/experiments/mdmt_architecture_tournament/scheme_2/DESIGN_SPECIFICATION.md)

每条轨迹以验证集 online Macro AUC 未舍入值首次达到最大值的轮次为 selected。另读第 10、50 轮（E10、E50）。三个轮次均读取 online 与同轮 EMA。融合模型和成员使用同一次验证前向，成员的 selected 与融合模型对齐。晋级使用 selected online AUC。[选择与评估代码](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12_v2/experiments/mdmt_architecture_tournament/common)

| 指标 | 计算方式 |
|---|---|
| Macro、分域、分任务 | 先算每个有效格的 AUC 和 LogLoss，再在全部有效格、该域有效格或该任务有效格中等权平均 |
| Traffic | 以各有效格的验证样本数加权平均格内 AUC 和 LogLoss |
| Pooled | 对每个任务合并跨域的有效样本，重新计算 AUC 和 LogLoss。总体 AUC 等权平均两个任务的 Pooled AUC，总体 LogLoss 按各任务有效样本数加权 |

## 执行记录

Stage 0 完成 68 项 CPU 测试、两数据集各三个实验组的 CUDA 单批检查，以及主模型在两数据集上各 200 步的测速。预检状态为 `READY`，复核为 `PASS`。[预检结果](stage_0_preflight.json) · [预检复核](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/research_report/mdmt_architecture_tournament/REVIEW_STAGE0.md)

Stage 1 首次调度触发主机 RAM 保护后暂停，已启动的 20 个进程全部回收。第二次调度从头运行全部 20 条本次轨迹，批大小仍为 1,024，每条完整训练 50 轮。汇总只采用完整记录，Test 访问计数为 0。[首次调度](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/research_report/mdmt_architecture_tournament/dispatch/stage1-12z0t7h8/dispatch.json) · [重跑回执](https://github.com/Caelestis1903/My-Research-Project/blob/26-12-12_v2/research_report/mdmt_architecture_tournament/dispatch/stage1-w5dw5lm3/dispatch.json) · [逐轮记录](https://github.com/Caelestis1903/My-Research-Project/tree/26-12-12_v2/experiments/mdmt_architecture_tournament/scheme_2/runs)
