# KuaiRand-Pure Step 2 设计规格

科学问题是两条主干在冻结 Validation 上能达到的六格等权 Macro AUC 峰值。路线 B 在小批 M3oE fixed1 上区分权重衰减、共享嵌入正则和域平衡的增量。路线 A 检验从同一规则选出的正则能否迁移到 HyperGate。新训练只使用自然 Train，评估只使用冻结 Validation，Test 访问数为零。正式种子按 2022、2023、2024、2025、2026 排列。

## 数据、代码和参照

- 基线 worktree 为 `/home_new/xzf/kuairand_diagnosis_20261205`，分支 `26-12-05`，起始提交 `ece7133ad3f262d99ea72a8ed3604496dbcdacbb`。复用 `experiments/kuairand_diagnosis_20261205/` 的 `train.py`（SHA-256 `0b4906768f8fe42b90bdbf5eb36f8d7712b161f82b1c1144717ff696a95dc220`）、`provenance.py`、`sources.py` 和 `SOURCE_LOCK.json`（`8bfe0807f1fdbbec9b133e9abe19bf295822e66288d77b1fded46a1b15180558`）。原文件保持可按上述身份复核。复用其模型构造、输入校验、洗牌、Adam、Fast shadow、指标、选点与标量收据函数。
- 数据根为 `/home/xzf/Code/phase0-3/artifacts/history_information_20261124`。入口显式接收并核对绝对路径，沿用 `provenance.load_inputs()` 打开该根的 `DATA_MANIFEST.json` 和 `train_validation_inputs/kuairand/` 里的 `features.json`、`{train,validation}_{x,y,row_ids}.npy`。保留六数组 SHA、顺序指纹、34 列编码顺序和域映射（原 tab 0、1、4 映射 d0、d1、d2）。共同 `data_hash=d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`。Train 2,006,132 行，Validation 250,767 行，两任务分别为点击、长看。每轮完整无放回遍历自然行，最后短批保留。
- 直接从 `research_report/kuairand_diagnosis_20261205/validation_epochs.csv`（SHA-256 `d5f11d8febb1f0419af2717d2160c801b173b9ef9329ba4d8d8d1ac8d52ae692`）复用 `A1_M3_HG_PROTO/ema_fast`、`A2_HG_SHADOW_EMA/online` 与 `A2_HG_SHADOW_EMA/ema_fast`。按臂、种子、读出、epoch 取满 750 行，保留源 trajectory_id、init_hash、model_hash、行序与来源，按种子逐条配对。复用同目录 `trajectory_costs.csv`（SHA-256 `cf61137ca6f01a91eb77674e09b5c0d1c3a80b22c2ad6333f88e4ef32594a9c4`）中 10 条 A1/A2 历史轨迹的实测时间。A2 两读出来自相同的五条训练轨迹。三组按种子顺序的选点轮次依次为 [11,10,11,13,19]、[21,10,43,28,30]、[23,9,43,28,27]，均值依次为 0.693347726694120、0.695600322239949、0.697053561542072。所有阈值用配对原值计算。基线重训数为零。

## 训练协议与共享嵌入

所有新臂 batch=1024、lr=.001、dropout=.3、50 epochs，FP32，AMP 与 TF32 关闭。按 EXP085 A1/A2 的 seed 初始化、单线程设置、全局 RNG 和 `epoch_order(seed,N,epoch,None)`，即 PCG64(SeedSequence([seed,1,1,1,epoch]))。Adam betas=(.9,.999)、eps=1e−8，用 A1/A2 默认后端和原生耦合权重衰减，不引入 scheduler。每轮 1,960 步，50 轮 98,000 步、100,306,600 自然行曝光，每步一次 backward、一次 Adam、一次 EMA。保持对应种子的初始化与行序；模型参数与优化器状态只驻内存。

M3oE 用 `build_model(bundle,A1)` 的 fixed1，34 个稀疏字段 × 16，隐藏宽 [512,256,256,64]，4 个共享专家、3 个域专家、2 个任务专家，六个塔；九个专家和六个塔各保留原有隐藏 ReLU 后的 dropout。自然主项为两任务概率 BCE 的元素均值。正则作用于 `model.embedding(x.T,model.features,squeeze_dim=True)` 的自然拼接 [B,544]，含该主干拼接内的 domain_indicator 表；路由域 ID 仍来自原始输入。使用本次逐行整向量 RMS。EXP069 的逐字段尺度及仅特定域的视图属于不同目标。Validation 使用原 `evaluate` 路径及 eval_batch=40960。

HyperGate 用 `build_model(bundle,HG)` 的原生初始化、锁定的 RecStudio f08cca607e998e8be4c5e915a393346baffa71f6 和四文件 SHA 校验。16 维嵌入，四专家 [256,256]，门 [256]，塔 [256,128]，aug [64]→16，aug_dropout=0，三门均开、ReLU、无 BN。共享拼接为 `model.network.embedding(batch).flatten(1)`，[B,528]，33 个非域稀疏字段。该层与额外的 domain_embedding、domain/task anchors 位置不同。保留原域 ID 的 +1 映射、原三个门、辅助分支对 emb 的原生 detach、跨熵域辅助与逐任务 BCEWithLogits 辅助。自然行主项是两个任务的 BCEWithLogits **和**，对应原 adapter 的两个 task 均值之和。两项辅助系数各 .1，沿用原归约，只在自然损失中计入一次。Validation 用原前向再 sigmoid，eval_batch=512。

Fast 由初始 Online 深拷贝得到，冻结梯度。步骤 t 的教师为第 t−1 次更新后的影子。在同批、同字段上于 no_grad 内直接查影子共享表。一步 Adam 后按 EXP085 Shadow.update 执行参数先乘 .999 再加 .001×Online，buffer 直接复制。每个 epoch 结束在 eval 模式分别验证 Online 和 Fast，按读出独立选峰；两次评估共用训练轨迹。评估中使用自然嵌入。

## 域权重与两个正则

运行时从 Train 汇总各域行数和两个任务正例并记录。下表是复算校验值，实际权重由未舍入计数求得。

| 域 | 行数 N_d | 点击正例 | 长看正例 | α_d | w_d |
| --- | ---: | ---: | ---: | ---: | ---: |
| d0 | 172782 | 15704 | 7121 | 1.000000 | 2.371248 |
| d1 | 1743898 | 658901 | 446583 | .126276 | .746390 |
| d2 | 89452 | 55180 | 43367 | .405220 | 3.295574 |

令 m_d=min_t N⁺_{dt}，α_d=√(min_j m_j / m_d)。域平衡权重 w_d=N·N_d^(−1/2)/Σ_j√N_j，故 Σ_d N_d w_d/N=1。参数按样本 d_i 查取，按全批 B 归约（尾批按真实 B）；跨任务保持各模型自己的损失尺度。

设 p_i(e) 为上述逐行自然预测项，a 为 HyperGate 自然辅助项之和（M3oE 为零），b_i 在 DOMBAL 臂等于 w_{d_i}，其余等于 1。自然项为 L_nat=mean_i[b_i p_i(e)]+a。DOMBAL 只权重自然主预测 BCE。扰动附加项使用方案指定的 α，Trust、扰动附加项和辅助损失均使用各自原式。

- **WD** 使用 L_nat。
- **Trust** 使用 L_nat + .05·mean_i[α_{d_i}·Σ_j(e_ij−u_ij)² /(Σ_j u_ij²+1e−8)]。u 为停止梯度的教师查表。自然前向取得可微 e，把额外梯度施加到 Online 共享表。此项只增加一次教师查表。
- **Perturb** 令 Δ=|e−u|+1e−6，RMS(v)=√mean_j(v_j²)，h=Δ/(RMS(Δ)+1e−8)。逐行构造 e'=e + .1·α_{d_i}·sg(RMS(e_i))·sg(h_i)⊙ε_i，ε_ij 独立标准正态。L=L_nat+.5·mean_i[α_{d_i}p_i(e')]。计算一个额外的同批训练前向，逐任务归约依主干规则；HyperGate 扰动前向输出只提供预测项，域/任务辅助仍取自然前向。e' 中 e 保持 autograd 连通，共享表和下游预测参数可收到扰动梯度，方向、尺度和教师没有这条梯度。噪声用独立 device generator，由稳定的研究名、seed、全局步数确定，使同种子同主干 Perturb 与 DOMBAL_Perturb 逐步得到同噪声。避免使用 Python 的随机化 hash。额外前向保持原生训练 dropout，两个 Perturb 臂沿用相同的自然前向、噪声采样和额外前向顺序；独立噪声 generator 不推进模型 dropout 的 RNG。

实现可用仅包围自然前向的 embedding hook 取得输出并在 finally 中移除；扰动前向用同一命名模块短期替换其输出（HyperGate 恢复其 [B,F,16] 形状）。教师只需同输入直接调用影子 embedding。也可传入相同形状的预计算嵌入。验证模型走原入口。复用锁定原模块减少复制；每个 seed 记录初始状态及行序以便核对。

## 实验矩阵和移交门槛

| 阶段 | 臂 | 主干 | wd | 正则 | DOMBAL | 轨迹数 |
| --- | --- | --- | ---: | --- | --- | ---: |
| 2.1 | S2_M3_WD | A1 | 1e−5 | 无 | 否 | 5 |
| 2.1 | S2_M3_TRUST | A1 | 1e−5 | Trust | 否 | 5 |
| 2.1 | S2_M3_PERTURB | A1 | 1e−5 | Perturb | 否 | 5 |
| 2.1 | S2_M3_DOMBAL_TRUST | A1 | 1e−5 | Trust | 是 | 5 |
| 条件 2.1 | S2_M3_DOMBAL_PERTURB | A1 | 1e−5 | Perturb | 是 | 5 |
| 2.2 | S2_HG_BEST_REG | A2 | 0 | 胜出正则 | 否 | 5 |
| 条件 2.2 | S2_HG_DOMBAL_BEST | A2 | 0 | 胜出正则 | 是 | 5 |

路由用各 seed **Fast** 的独立峰值，再做五种子均差。记 G(R)=mean_s[peak(M3_R,s)−peak(M3_WD,s)]。Trust 和 Perturb 取 G 较高者，精确相等取计算成本较低的 Trust；若均低于 WD，照常移交两者中数值较高者，同时报告该事实。阶段 2.1 的最高臂含 WD 和 DOMBAL 臂，正则移交的选择集合仅含未加 DOMBAL 的两个正则。

1. 四个基础臂收齐后比较 Perturb−Trust。“显著且 ≥+.0015”预定为均差 ≥.0015 且双侧配对 t 的名义 95% CI 下界 >0。二者同时满足就补跑五个 DOMBAL_PERTURB，否则跳过。
2. DOMBAL 配对必须在相同正则、相同主干、相同读出下完成。有胜出正则的平衡配对时使用该配对；若 Perturb 胜出但未触发补跑，可用唯一实测的 DOMBAL_TRUST−TRUST 判定。后种情形需在阶段表标明从 Trust 观察到的平衡增量，组合与 Perturb 的相互作用由 HyperGate 条件臂直接检验，禁止用 DOMBAL_TRUST−PERTURB 代替配对。以该配对五种子 Fast 均差 ≥.0010 触发 S2_HG_DOMBAL_BEST，报告 CI 与胜数。此门仅要求规定的增幅。
3. 阶段 2.1 全部应跑轨迹结束后，先落盘阶段的主表、配对表与胜出配置，原前台主 agent 向用户输出阶段表、赢家、两项门槛的实测值和 2.2 名单；再创建 HyperGate 训练进程。S2_HG_BEST_REG 必跑。最终报告给出两路线最高 Fast 配置与全臂 Online 数值；路线 B 相对 A2 Online 均差严格 >0 表示均值反超，路线 A 相对 A2 Online ≥.003 为达标（绝对目标约 .698600），另列对 A2 Fast 的净增量。将“均值过线”与“区间支持过线”分别陈述。

## 启动与资源

新代码可置于 `experiments/kuairand_step2_20261207/`，将正常运行入口放在该版本的 `examples/`。本规格约定以下最小命令接口；模型结构和长配置由显式基线模型名解析至上述固定配置并写入清单。示例为一条正式轨迹的参数，阶段 2.2 对应替换为 `--model hypergate-a2 --weight-decay 0 --eval-batch-size 512` 及已公布的胜出臂、正则。只需保留标量、日志、代码与报告。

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

Perturb 显式传 κ=.1、λ_p=.5，DOMBAL 臂显式打开平衡标记。按臂检查参数一致性。版本专用环境从项目环境精确克隆，Python 3.13.5、Torch 2.9.0+cu126。运行前核对 nvidia-smi、Torch CUDA、两处 stop controls 与审查通过记录。examples 的 output、model_para 目录允许为空；严禁落盘模型、参数快照、梯度或优化器 checkpoint。失败或停止保留已经完成的标量；需要重试时使用新 attempt，从 epoch 1 重跑该 seed。

每张卡独立准入。当前整卡显存使用率 <85%、功率/该卡功率上限 <85%、当前主机 RAM <90%、并有待运行轨迹时，积极增加进程。每次只启动一个后在该卡重新采样，启动分配待定时可保护该卡，另一张卡继续独立调度。8 GiB = 8,192 MiB，为单卡并发驻留硬上限。用户已确认此上限仅针对本次会话。按 GPU UUID 将本会话计算 PID 的 NVML/nvidia-smi 实际显存相加，外部进程计入整卡显存、功耗和可用物理容量。保持外部进程运行。日志保存口径、GPU UUID、PID、实际驻留、卡显存/功耗/上限、主机 RAM、时间和启动决策。

为严格守住 8 GiB，当前合计低于上限且可放入一个新进程就继续投放。依据对应模型/臂的完整驱动 PID 驻留实测检查剩余预算与物理可用显存，纳入已启动进程从当前到已知正常峰值的增量，避免相邻启动重复使用同一余量。此 fit 检查独立于上述 **当前** 85% 判据。EXP085 RUNNER_REPORT 的 A1/A2 历史完整 PID 峰值分别为 976/436 MiB；它们是初值，额外扰动前向可提高需求。对新路径，用少量真实 batch 的审查/首次正式进程测训练及原 eval_batch 两阶段的驱动峰值，及时以实测更新，后续继续加到本卡下一轨迹容纳不下或当前资源门关闭。首进程测量可与另一卡独立进行。外部新分配使整卡资源门或物理容量门关闭时暂停该卡新增并记录，优先保护已开始的原子工作。无固定 worker 数，功耗随时重采。CUDA OOM 先减少重叠、核实物理可用容量并在原配置重试，保持原 batch。

## 数据产品、统计与审查条件

`research_report/kuairand_step2_20261207/` 保留每轮 Validation 长表、逐种子选点、5-seed 主表、逐种子配对及其汇总、每轨迹时间与最终 `REPORT.md`。2.1 表和路由保留阶段副本或同目录专名，能复核启动 2.2 当时的决定。每个新臂每种子得到 50×2 条同一身份记录；时间按单条训练轨迹只计一次。新结果数为 25 至 35 条完整训练轨迹，视两个条件门而定。

- 全部 epoch 保存六格 AUC/LL/人数/正例数、Macro AUC/LL、按域与按任务指标、Traffic 与 Pooled AUC、epoch、readout、seed、模型状态摘要、训练更新数、行序、测试访问计数、训练/验证耗时。Traffic 为按 Validation 域人数加权的域内两任务 AUC 均值；Pooled 为各任务跨域合并的 AUC 再平均。
- 每臂/seed/readout 取 1…50 中**未舍入** Macro AUC 最大 epoch，精确并列取最早。Macro 是六格等权；其他指标均取同一 epoch。5-seed 主表给出选点轮次均值与范围，另附每个 seed 的准确轮次、实测训练/验证/墙钟秒及读出数。共享一次轨迹时间；EXP085 历史耗时包含当时三读出，新轨迹两读出。按臂列均值和每个 seed 的原数可相互追溯。
- Fast 配对表覆盖所有 M3 臂对 WD Fast、A1 Fast、A2 Online（WD 自身可列恒零参照）和所有 HG 臂对 A2 Online、A2 Fast。另列 Perturb−Trust、各实测 DOMBAL 增量，触发 HyperGate DOMBAL 时也列该组对 HG_BEST_REG。按 seed 差值候选减参照，均值、样本 SD、95% CI=均值±2.776445105·SD/√5、严格正差胜数 x/5、六格均差；保留全精度 CSV。
- 审查最小检查包括两模型自然损失及原初始化对齐、Fast 更新时序与梯度隔离、Trust 可微且初值项为零、Perturb 的预测梯度能回共享表及同 key 的噪声可复现、DOMBAL 全 Train 均重 1，以及 HG 两任务求和与辅助项仅自然一次。验证选点取最早并列，伪造的门槛边界可作纯标量检查；不增加算法臂。
- 主 agent 以峰值为主解释 AUC/LL，报告六格、每任务、种子一致性和实测门槛。利用现有 E10、selected、E50 检查阶段，并结合 Train 域行数、正例、基线 AUC 和任务难度说明小域/大域取舍是否出现；将重复现象、与假说冲突的结果、竞争解释和可鉴别的后续比较按证据标为 STRONG/MEDIUM/WEAK。后续比较只作科学解释，当前矩阵不据峰后曲线或个别格改结构。完成后独立科研复核。Test 访问数、来源和分支随最终交付记录。
