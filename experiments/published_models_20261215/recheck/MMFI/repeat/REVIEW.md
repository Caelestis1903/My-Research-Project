# REVIEW REPORT · EXP088 MMFI KuaiRand 单步复现诊断

## 1. Verdict

**FAIL。** 修正诊断入口的缓存特征身份校验与资源准入顺序后，再在 GPU1 运行单步诊断。当前正式训练独立推进。

## 2. 逐项验收

| 要求 | 核验 |
| --- | --- |
| Train 数据边界与固定配置 | 入口只读取缓存 manifest 和 `train_x.npy`、`train_y.npy`、`train_row_ids.npy`。三个数组联合校验有序 Train fingerprint。入口未调用 `Population`、`fit_arrays` 或评分路径。配置由正式 `resolve_group` 解析，固定 seed 2022、KuaiRand、`tower_dropout`、2048、硬稀疏与 Adam 参数。特征元数据校验缺口见下文。 [入口](probe.py#L42) · [固定配置](probe.py#L495) |
| 正式训练语义 | 复用 `runner.backend`、`build_members` 和 `batches`。断言唯一原生 MDMT 成员与指定 CUDA UUID。每个满批只取一次，保持原 shuffle 顺序、三域与两任务。每次执行 Train 模式的 `zero_grad → forward → backward → Adam.step`，使用 `epoch=1` 和原批下标。MMFI 的 BCE 在批内按任务取均值，再对两任务等权取均值。 [重放](probe.py#L202) · [组批](probe.py#L312) · [正式 runner](../../../runner.py#L187) · [BCE](../../../MMFI/model.py#L174) |
| 配对起点与 RNG | 快照包含参数、BN 缓冲、三个非持久缓冲、Adam、步数、独立 shuffle 生成器，以及 Python、NumPy、CPU 和 CUDA RNG。每次先恢复，再用运行时的 RNG 和当前批重算起点摘要。后续批从首个关闭严格模式副本的更新后状态出发，沿用同一个已生成 permutation。dropout 记录输入、输出和非零输入位置的保留情况。 [状态恢复](probe.py#L123) · [起点比对](probe.py#L204) · [状态推进](probe.py#L344) |
| 完整梯度与计算阶段 | 成对 bottom 输入的 tensor hook 获取完整 `G`，包括直接读出和投影分支。嵌入输出的 hook 获取 `dL/dE`。hook 只写观测值并保持原张量和返回值。完整反向逐一复制并比较全部参数梯度，按每元素原始字节识别差异，区分 `None` 与零，保留有符号零的字节差异。前向、反向和更新分别报告首个差异张量、差异个数及最大绝对差。Adam 更新记录参数、步数、矩估计及 RNG。 [梯度 hook](probe.py#L151) · [字节比较](probe.py#L87) · [更新记录](probe.py#L243) · [直接读出](../../../MMFI/model.py#L77) |
| 独立局部反向 | 冻结选定批首个关闭严格模式副本的真实 `E`、`G`、`pair_scale`、`pair_indices`。对乘积计算两套余切，随后左右各在独立图上将各自固定余切按真实重复索引向 `E` 累加。两侧分别验证重复目标，每模式最多八次，均与该模式的首个结果比较原始字节。完整重放上限为三批，每批每模式两次。 [局部探针](probe.py#L263) · [批选择与预算](probe.py#L332) |
| 失败、资源与产物 | 严格模式算子 `RuntimeError` 保留异常原文、阶段和可识别算子，终止该模式的后续完整重放，并继续关闭严格模式的对照和可执行的局部探针。使用正式 GPU1 锁、现有 launcher 的即时和物理容量判据、原生 allocator 上限以及独立 JSONL。NVML 样本按 Python PID 和 UUID 归属，记录诊断驻留及合计预留、采样峰值、PyTorch 峰值、RSS 和退出状态。资源准入顺序见下文。 [严格模式错误](probe.py#L191) · [NVML 账本](probe.py#L401) · [准入](probe.py#L466) · [正式 launcher](../../../../../research_report/published_models_20261215/recheck/launch.py#L49) |

CPU 合成检查通过了字节比较、`None` 与零的区分、参数及 BN／非持久缓冲恢复、训练及 shuffle RNG 恢复、成对张量两个使用路径的完整 `G`、左右独立余切与 32 次局部 VJP。模拟 NVML 检查通过了 PID／UUID 过滤和合计预留计算。

## 3. 缺陷与偏差

- **MAJOR — 特征元数据可以改变已校验 Train 数组的含义。** 当前入口比较 manifest 中复制的 `encoder_hash` 和 `scaler_hash` 字符串，随后直接使用同一 manifest 的列顺序、域列和词表大小。合成检查保留相同的三个 Train 数组和 fingerprint，仅调换特征元数据的前两列，`load_train` 仍通过，并将同名字段的首个编码值从 `1` 变为 `2`。词表大小也决定 MMFI 的嵌入偏移和初始化形状。主会话已独立核对批准缓存的特征与两份正式 `POPULATION.json` 一致。最小修正是在 `Packed` 之前对照该正式特征元数据的固定摘要。 [缓存入口](probe.py#L42) · [字段映射](../../../data.py#L108) · [嵌入构建](../../../MMFI/model.py#L85)
- **MAJOR — 资源准入晚于完整 Train 加载。** `load_train` 在 GPU1 加锁和 launcher 即时准入前读取并校验整个 Train 缓存，并分配约 520 MiB 的 `Packed.sparse`。因此锁忙或主机资源不满足的调用仍会执行这段分配。把既有锁及 admission 移到完整 Train 校验和打包之前，保留 CUDA 初始化前的检查。 [执行顺序](probe.py#L495) · [GPU1 锁和 launcher 准入](probe.py#L466) · [Packed 分配](../../../data.py#L108)
- **MINOR — 设计中的尝试状态表述。** 设计时 `run_7pl_ykdk` 已中断，`run_b8hfalir` 仍在运行。§1 的比较依据是两条在当时可见的 Validation 前缀。设计引用的早期差异和诊断配置继续适用。 [设计 §1](DESIGN.md#1-研究问题) · [时点记录](CODER_IMPLEMENTATION_REPORT.md#实现)

## 4. 本次修正

本次交付独立审查报告。两项诊断入口修正由 coder 完成。正式代码、运行状态和账本未改动。

## 5. 待运行核验

本次使用隐藏 CUDA 的指定 Python 环境和合成张量。真实 CUDA 重放、现场准入与 PID 周期驻留留待 runner 核验。定时采样的 NVML 峰值代表采样点上的最大值。

## 6. 运行许可

正式训练可继续。单步诊断须在两项入口修正复核通过后，于 GPU1 正式任务可用窗口登记运行。
