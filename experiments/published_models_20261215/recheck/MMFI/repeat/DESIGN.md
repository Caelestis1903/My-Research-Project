# DESIGN SPECIFICATION · MMFI KuaiRand 同种子复现诊断

## 1. 研究问题

MMFI `tower_dropout` 的两次同 GPU、同 seed 2022 运行在首个 Validation 点已分叉，Macro AUC 分别为 0.6300388 和 0.6304402。epoch 2 为 0.6466996 和 0.6544855。两次中断尝试具有相同的已记录来源、启动配置、数据身份和 GPU UUID，均未授权 Test。同期 MGOE 和 MPT-Rec 的重复运行有逐点一致的 Validation 记录。用同一批 Train 数据重放，定位 MMFI 最早分叉的计算阶段，并检验严格确定性模式能否稳定该计算。诊断结论限于重放中的数值复现性与运行成本，原批准运行及其结果照常独立交付。 [中断尝试 A](/tmp/exp088-recheck-20261217/raw/MMFI/kuairand/seed_2022_attempts/run_7pl_ykdk/candidates/tower_dropout/events.jsonl) · [中断尝试 B](/tmp/exp088-recheck-20261217/raw/MMFI/kuairand/seed_2022_attempts/run_b8hfalir/candidates/tower_dropout/events.jsonl)

## 2. 假设

重复索引的 CUDA `index_select` 反向可能按不同次序累加浮点梯度，使相同训练输入、dropout 和前向结果产生不同的成对特征梯度，并通过 Adam 传播到模型状态。严格确定性模式应稳定该局部反向以及短步重放。其他解释包括前向算子、dropout 随机流、其他反向算子或优化器。PyTorch 2.9 将 CUDA `index_select` 的反向列入严格模式可切换到确定性实现的操作。 [PyTorch 2.9 文档](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html)

## 3. 变化量

同一进程内对照 `torch.use_deterministic_algorithms(False)` 和 `torch.use_deterministic_algorithms(True, warn_only=False)`，每个模式各重放两次完整训练单步。进程启动前为两种模式共同设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。记录正式命令已知的 workspace 配置，未知时记为未知。局部探针固定 cuBLAS 之外的操作数，仅切换 `index_select` 的反向确定性模式。 [PyTorch 2.9 文档](https://docs.pytorch.org/docs/2.9/generated/torch.use_deterministic_algorithms.html)

## 4. 固定量

固定 KuaiRand、seed 2022、同一物理 GPU UUID `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908`、正式项目环境和 `runner.backend` 的 FP32、禁用 TF32、两线程设置。用 `resolve_group` 取固定候选 `tower_dropout`。保留硬稀疏读出、塔 dropout 0.2、Train 模式 BatchNorm、batch 2048、shuffle、两任务等权 BCE 与 Adam (`lr=1e-3`, `betas=(0.9,0.999)`, `eps=1e-8`, `weight_decay=1e-6`)。重放使用 epoch 1 最先出现的真实满批，保留样本顺序、标签、三个域和两个任务。两种模式的每次重放共用同一单步起始状态。 [候选配置](../../configs.json) · [共享训练执行](../../../runner.py#L114)

## 5. 算法定义

1. 用 `runner.build_members` 构建一个原生 MDMT 成员。沿用独立 shuffle 生成器及 `runner.batches`，取首三个满批。每批只取一次。每个单步开始时保存内存中的模型参数和缓冲（含 BN）、Adam、步数、训练及 shuffle RNG。四次重放前恢复同一个快照和同一已取批，用原 `training_loss` 执行 `zero_grad(set_to_none=True) → forward → backward → optimizer.step`。按原 runner 的 `epoch=1` 和实际 `batch_index` 传参。若推进下一批，采用第一个关闭严格模式的副本的更新后状态和 RNG。三批为上限。
2. 在每次重放记录成对流嵌入 `E`、其梯度 `dL/dE`、成对张量的上游梯度 `G`、各 dropout 的输入及输出、logits、BCE、BN 缓冲、参数梯度和 Adam 更新后状态。用只读 hook 捕获 `model.pairs.embedding` 的输出及 `model.pairs.bottom` 的输入梯度。KuaiRand 没有连续字段，因此前者就是 `index_select` 的输入。记录前后 RNG 摘要和 dropout 非零输入位置的保留模式。比较同一模式的两个副本，按前向、反向、更新报告最早差异。
3. 在出现成对反向差异的首批做一次独立算子探针。若前三批均无该差异，用首批的有限且非零 `G`，缺少有效 `G` 时记录探针条件不足。从首个关闭严格模式的副本冻结真实 `E`、`G`、`pair_scale`、`pair_indices`。令 `L=E.index_select(1,i)`、`R=E.index_select(1,j)`、`P=(L⊙R)⊙pair_scale`。用真实的 `G=dLoss/dP` 计算并冻结 `gL=dLoss/dL` 和 `gR=dLoss/dR`。分别对左右的真实索引和固定余切执行 `autograd.grad(E.index_select(1,index), E, grad_outputs=g)`，每侧每个模式八次，每次独立计算图，保留第一个结果为该模式的字节比较参照。该操作数的数学梯度为 `dE[:,f,:] = Σ_{q:index[q]=f} g[:,q,:]`。记录索引重复次数、局部梯度字节一致性和差值大小，用真实上游梯度独立检验重复索引累加。

## 6. 受影响文件

新增 `recheck/MMFI/repeat/probe.py` 作为唯一诊断 CLI。只读复用 `recheck/run.py` 的配置及来源摘要、`runner.py` 的构建与组批、`data.py` 的 `Packed` 及身份校验工具，以及 `MMFI/model.py:126–134` 的已有运算。实现、审查、运行报告和诊断输出置于诊断专用路径。 [候选构建](../model.py) · [成对流](../../../MMFI/model.py#L126) · [候选解析](../../run.py#L37)

## 7. 实现要求

- 从仓库根目录以 `phase0-3-env` 运行 `python -m experiments.published_models_20261215.recheck.MMFI.repeat.probe --train-cache-dir <现有 KuaiRand cache 目录> --output <新诊断 JSONL>`。固定候选、物理设备和运行预算。只读校验缓存 `manifest.json` 与 `exp068.load_protocol()` 的冻结人口身份，校验 `train_x.npy`、`train_y.npy`、`train_row_ids.npy` 的 Train fingerprint，构建 `Packed`。缓存缺失或身份错误立即退出。入口只打开这三个 Train 数组及元数据，避开 `Population` 的冷缓存构建和 `fit_arrays()`。快照留在内存中，输出只含摘要和日志。
- 独立 reviewer 通过后，由当前会话 runner 在目标 GPU 的正式任务可用窗口调度。沿用当前 launcher 的即时采样、预留和启动账本，将诊断作为独立任务登记，并核对实际 Python PID 的实时驻留和结束状态。正式任务优先，诊断沿用现有 admission 阈值及容量规则。使用不同的诊断任务标签和输出目录，正式 launcher、源收据、配置和运行状态文件保持原样。
- 严格模式算子报错时记录算子、阶段、模式及原始异常，停止该模式的完整重放。如果已取得有效 `G`，仍完成局部探针并保留关闭严格模式的对照。任何配对输入或起始状态不一致令该配对无效。

## 8. 必要对照

完整单步比较关闭严格模式的双副本和开启严格模式的双副本。局部双模式探针分开观测左右索引，冻结两侧各自的真实余切。跨模式用于比较重复稳定性和数值差值，逐字节一致性门槛应用于同模式双副本。两者共同支持定位，不增设模型或超参数候选。

## 9. 日志

记录 PID、GPU UUID、Python/PyTorch/CUDA、workspace 配置与严格标志、源码和候选配置摘要、Train fingerprint、初始状态摘要、每批行 ID 和输入摘要。逐批逐模式记录每任务及总 BCE、各阶段字节一致性、首个差异张量、差异元素数和最大绝对差。Adam 对照包含参数、步数和矩估计。局部记录索引形状和重复度、余切摘要、每次梯度摘要及最大差。记录实际完成步数、异常、wall time、PyTorch 峰值、同 PID 的完整 GPU 驻留和峰值 RSS，诊断成本单列。

## 10. Reviewer 验收

审查入口解析后只访问批准的 Train 数据和固定配置，并核对原 runner 的构建、shuffle、损失和更新顺序。检查每次重放恢复所有起始状态，验证梯度及 RNG 比较基于原始字节，并区分 `grad=None` 和零梯度。检查 hook 保持原张量与返回值，局部左右探针使用同一真实余切和输入，各自重新建图。代码内断言单一目标 GPU、单一 MDMT 成员、有效满批、预期重复索引和配对前状态一致。核对预算上限、独立产物目录、实测 PID 登记以及严格模式错误的可读退出记录。

## 11. 否证与解释

- 若最早可复现差异出现在 RNG、dropout 或其他前向，或 `dL/dE` 一致而差异首先出现在其他反向或 Adam 阶段，则本次观测反对“重复索引是分叉的起点”。若固定上游梯度的局部探针复现差异，且严格模式同时稳定局部反向与完整副本，则支持该算子可造成训练步分叉，并验证短程规避方式。存在其他同时差异时，只归因局部差异。
- 局部八次、完整三批内均未复现差异，记为预算内无复现。两模式均稳定时，保留共同 workspace 设置可能影响完整对照的解释。严格模式仍有同模式差异或因算子报错无法执行，则当前严格配置未达到可用的单步复现。由该诊断评估数值复现性，长期 AUC 效应尚待独立证据。
