# KuaiRand Step 2 训练实现

`experiments/kuairand_step2_20261207/worker.py` 实现单条训练轨迹，正常入口为同目录的 `examples/train.py`。保留 EXP085 的模型构造、初始化、无放回行序、Adam、Fast EMA、自然 Validation 评估、逐读出选点与原子标量写入函数。数据入口校验绝对路径；正式轨迹通过 EXP085 的 `load_inputs()` 核验冻结 Train 与 Validation。实现阶段使用 CPU 核对，两种模型各执行一次小批更新。正式轨迹数为 0，Test 访问数为 0。

## 目标函数

| 路径 | 实现 |
| --- | --- |
| M3 WD | 直接调用 A1 的概率 BCE，Adam 耦合权重衰减为 1e−5。 |
| M3 与 HyperGate 自然主项 | M3 逐行取两个概率 BCE 的均值，HyperGate 逐行取两个 BCEWithLogits 的和，DOMBAL 在批均值前逐行乘权重。HyperGate 的域、任务辅助项来自原 adapter 的自然前向，各计入一次。 |
| Trust | 自然前向捕获整个共享拼接，使用同批同字段直接查更新前 Fast 共享表。逐行计算由教师平方范数归一化的平方距离，乘训练域 α 及 .05。 |
| Perturb | 在停止梯度的区域计算逐行漂移方向、尺度与确定性噪声；将扰动加到可微的自然嵌入。第二次预测通过同一主干，逐行 α 加权，系数 .5。噪声 key 为固定研究名、seed 与从 1 开始的全局步数。 |
| Fast | 初始模型深拷贝冻结。每个自然批执行一次 backward、一次 Adam、一次原生 Fast update；每轮用自然输入评估 Online 和 Fast。 |

## 运行接口

以下命令从版本的 `examples/` 执行，输出目录为单次 attempt。完整命令规定了模型、臂、种子及冻结超参数；入口检查臂与正则及平衡标记一致。

```bash
cd /home_new/xzf/kuairand_diagnosis_20261205/experiments/kuairand_step2_20261207/examples
mkdir -p output model_para
CUDA_VISIBLE_DEVICES=0 /home_new/xzf/envs/kuairand_step2_20261207/phase0-3-env/bin/python train.py \
  --data-root /home/xzf/Code/phase0-3/artifacts/history_information_20261124 \
  --arm S2_M3_TRUST --model m3oe-fixed1-a1 --seed 2022 --device cuda:0 \
  --epochs 50 --batch-size 1024 --eval-batch-size 40960 --lr 0.001 \
  --weight-decay 0.00001 --dropout 0.3 --rho 0.999 --regularizer trust --lambda-tr 0.05 \
  --output /home_new/xzf/kuairand_diagnosis_20261205/research_report/kuairand_step2_20261207/runs/S2_M3_TRUST/s2022/attempt1
```

WD 使用 `--regularizer none`；Perturb 使用 `--regularizer perturb --kappa 0.1 --lambda-p 0.5`；平衡臂增加 `--dombal`。HG 臂采用 `--model hypergate-a2 --weight-decay 0 --eval-batch-size 512`，正则参数据公布的 2.1 路由填写。

## 单次轨迹输出

- `run_manifest.json` 保存 `arm, seed, trajectory_id, init_hash, config_hash, source_hash, data_hash, test_access_count`、SHA 来源、运行配置（含 `regularizer` 和 `dombal`）、实测 Train 域样本数/正例数/α/平衡权重、GPU UUID 与 PID。
- 每轮将两条读出的行记录写入 `epoch_NNN.json` 的 `rows`。字段包括 epoch/readout、六格 AUC/LL/人数/正例、各域与各任务指标、Macro、Traffic (`sample_weighted_cell_auc`)、Pooled (`pooled_task_mean_auc`)、更新计数、行序、模型摘要和时间。
- 完整 `validation_epochs.csv` 为 50×2 行，读出名为 `online`、`ema_fast`。每行增加轨迹总训练秒、该读出选点轮次与选中标记。训练、验证、墙钟的逐轮时间在同轮两行相同。
- `_SUCCESS.json` 保存上述八项身份字段、整条轨迹的 `training_seconds`、`validation_seconds`、`wall_seconds`、更新数、总曝光行数、轮数、读出名列表、总记录数、CSV SHA 和各读出的峰值摘要。停止或失败保留已落盘的轮次，重试使用新目录从 epoch 1 开始。模型与优化器状态只驻内存。

## 行为核对

在工作树根目录用项目解释器执行：

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.kuairand_step2_20261207.check_training
```

CPU 检查通过。通过完整 Train 数据重算三域行数、两任务正例与全 Train 平均平衡权重 1。seed 2022 首轮洗牌前 96 行覆盖三域。两模型初始参数 SHA 均匹配 EXP085 对应种子的收据；自然损失匹配原实现，HyperGate 两项辅助损失分别匹配。Trust 初值为零，一次更新后的正则对共享表产生非零梯度；Fast 参数逐个匹配先完成 Adam 再做 EMA 的表达式。Perturb 预测项在两主干均向共享表传回非零梯度。改变 DOMBAL 仅改变自然主项，同 key 噪声和扰动项可复现，独立噪声流维持全局 RNG 状态。入口帮助与代码编译通过。

| 实现文件 | SHA-256 |
| --- | --- |
| worker.py | b04ddcc78b119632fdeb5368e5e2e767dcffd17d30d46f62bc1ef31b52e10764 |
| examples/train.py | be2c47fb9d1751da1943c5b8dc770b93e23e298cd48ac959cf5966bd83d06b28 |
| check_training.py | a641288a3ebd72d7d4a760c233cb0aff7eb44b7af480484f7dde80b43bc2f6a9 |
