# CODER IMPLEMENTATION REPORT — EXP094 §7 B

2026-12-21

## 实现范围

依据 `DESIGN.md` §4、§5、§7 B、§7.2，使用归档 EXP088 CUDA 实现扩展符合末轮选点触发条件的 13 条正式轨迹、3 条单种子筛查轨迹。唯一训练干预为外层 loop 的 epoch 上限。原模型、数据人口、冻结 LR、route seed、当前 RNG、patience、评价和严格选点规则由原代码认证。实现位于 `W/experiments/va_hat_epoch_20261221/`。

| 文件 | 职责 | SHA256 |
|---|---|---|
| baseline_worker.py | 原归档认证、训练、前缀比对、CPU RAM 状态、预授权后的评价接口 | ce3c415c81cb8c7e6edb70f9e9617b4916c2b3b8efe0a31082f9ce973fddb1c8 |
| data_adapter.py | EXP068 数据缓存身份与 Train/Validation 数组读取 | 28d0c0c4d60af50c05d1fe6b9a983494ad83648ea6f3fba5eb313ab744fcc5ce |
| check_models.py | 归档 metadata 与微型 CPU 实现检查 | 826aee787b89e91b5e00679a064b88bd2b46bc75ed4c7b79785003e0353b0a5b |

设计文件 SHA256 为 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`。历史源码、原始实验 receipts、主195监督及其状态保持原样。

## 训练与模型

- `archive(job)` 从归档 canonical 完成记录的 fit、backend、attempt 等必要字段定位原 attempt。认证 SOURCE、POPULATION、CONFIGURATION_FROZEN、SELECTION_FROZEN、seed2022 LR_SEARCH、start/data/model_setup/fit_complete 及完整原 Validation 曲线，按第一个 Test 事件停止读取旧 event stream。来源矩阵、Job manifest、配置、实际终止轮和 selection metadata 相互校验。所有 16 个触发键均来自普通 CUDA 模型入口，归档不存在需恢复 recovery journal 的触发轨迹。源文件 SHA 与原 runner.source_receipt 完全相同，AREAD 源闭包含原 graph identity helper。
- 普通模型使用原 `runner.build_members`、`train_epoch`（含原 `batches`）、`evaluate`、`decay_lr`、`Selection`。原每候选的每个 route 都重设 Python、NumPy、Torch seed 为 `seed + 100000 * index`，并独立初始化 dedicated CPU shuffle generator。延长已冻结候选时直接使用该相同独立种子；记录该候选在原 LR 序列中的 index、完整顺序和新 init/RNG digest。原所有 route 顺序训练后统一 Validation。每轮检查 natural label 覆盖、保留完整尾批、按原 min/patience 停止。旧 LR 选择原样引用。
- MPT-Rec `config.max_epochs` 继续等于10。外层 `cap` 独立，E1–E10 的 GRL 分母与原源码一致，额外 epoch 继续使用原公式。原训练记录首末 GRL 剂量、latent label reassignment 以及更新计数。
- SDSP 使用原 `native.build_members`、`train_epoch`、`after_validation`。后者位于同轮 Validation 后、Selection 前，原 mask 仍为 scoring mask，待应用 mask、quota queues、selector、prototypes、geometry、epoch 和 route RNG 通过原 NativeMember.snapshot 保存。RAM 读回及恢复显式校验评分 mask。
- AREAD 使用原 `Dispatch.identity_record`、`Dispatch.epoch`、`installed`（含 Member.snapshot/restore hook）和 `training.train_epoch`。原 Train item raw SHA、projection identity、augmentation、warmup、masked fit、candidate adaptation/scoring、mask refresh、计数及其 journal 由原实现产生。所选 AREAD snapshot 保留 native continuation metadata 及 model state，随后按原推理恢复语义加载 committed masks，原 load_state_dict hook 重建内部 mask dispatch。Native stage 计数与耗时按原 aggregate_stages 记录。
- CUDA 后端设置由原 `runner.backend` 处理。原 MPT-Rec 正式/筛查 threads=1，SDSP、AREAD、HiNet threads=2。正式 worker 检查原 CUDA 设备名、FP32、Python、Torch、CUDA 版本、threads，并比对原环境和新环境的 dist-info 名称/版本集合。

## 数据、选点与前缀

`data_adapter.FitPopulation` 采用已有审计 loader 产生的 EXP068 缓存。

- KR `/home_new/xzf/ple_protocol_20261218_run/checked_cache/historical_G/4424a20a2b8edc3301a32d915c59d538741dc40e798e7219d913cbc4077084d0`
- ML `/home_new/xzf/ple_protocol_20261218_run/checked_cache/historical_G/64a0f00ab1628df5a4aa69e4759e5bba9da43005c2f4b206bc9fb852cd7853e3`

两个缓存 manifest 均与原 EXP088 的对应数据身份字段和完整 feature schema 精确相等。使用前校验原 CSV SHA、原 canonical population/source、缓存 manifest、训练及验证数组 X/Y/row IDs 的独立指纹与联合顺序指纹。只读 mmap Train/Validation 的六个数组，通过原 Packed 构建 route 数据。缓存缺失或任何身份差异触发技术异常。训练期间角色守卫拒绝 held-out 数组访问。AREAD 的 item adapter 只调用原 Train projection，检查实际 projection 整体 identity 等于冻结配置。

`run` 每次从独立初态开始，原 config 保持原 cap，外循环接受大于原 cap 且按50递增的整数上限。每轮保存原生 train/Validation receipt 及全 route 有序模型 SHA、RNG/hash、scoring mask（适用时）、optimizer steps。普通模型的 row order 由独立 shuffle generator 当前状态的副本重建，保持原 generator 不动；SDSP、AREAD 保留其原 native order hash 和阶段序列。原历史前缀逐字段比较可获得的完整训练、指标、更新次数、LR、GRL、mask 和原生阶段记录，成本/资源等随运行负载变化的字段留在原始日志。历史仅持有 selected-state SHA 的轨迹在对应 epoch 核对该 SHA，losing 轨迹缺少历史权重 SHA 时只比较可获得字段。前缀实际覆盖、最早差异和双方全精度字段差异写入 `prefix_parity.json`。重放差异返回 `prefix_verified=false`，供 runner 及独立 reviewer 裁定；原 cap 内新最佳点独立登记。无数值近似等同或预设的容差。

## 接口交接

以下函数是新增 supervisor 的集成入口，均以 `baseline_worker` 模块导入。Job 使用 inventory 的 canonical 字段，至少包含 key/kind/model/dataset/seed/lr/role/original_cap/reuse；其余 source、attempt、原 Validation 及 freeze 字段在提供时逐项核对。

- `archive(job) -> dict` 返回原配置、data_identity、原 population metadata、source closure、CUDA backend、完整 Validation curve、fit、builds、原 selected state SHA（若保存）、原 frozen selection、candidate order/index 和已认证的原 receipt 路径/hash。原事件 SHA 使用 pre-Test event prefix。
- `run(job, cap: int, output: Path, device: torch.device) -> (receipt, payload)`。每次使用新 attempt 目录。写入 `events.jsonl`、`prefix_parity.json` 和 `FIT_COMPLETE.json`。Receipt 包含 key、kind/model/dataset/seed/lr/role、cap、original_cap、schedule_horizon、selected_epoch、last_epoch、validation、last_validation、stop_reason、prefix_verified、prefix_selected、prefix_parity_sha256、state_sha256、selected_masks、selected_steps、routes、nonpersistent_sha256、source_sha256、data_identity、config、backend/cost、historical identity 及 payload_sha256、events_sha256。Payload 仅 primary 返回，screen 返回 None。所有原始 epoch 数据位于 events.jsonl。
- `verify_payload(receipt, payload) -> True` 在 CPU RAM deposit/readback 调用。Payload 是有序 plain Python dict/list/tuple、CPU tensor、NumPy array/标量组成的选点状态，包含原生 Member.snapshot 的模型、优化器、RNG、必要 native continuation 以及非 persistent buffer。原 `exp068.state_digest` 生成有序各模型 state SHA，另有 typed、length-delimited `payload_digest` 覆盖整个 CPU payload，校验 route/selected epoch、config/source/data identity、每个模型状态、selected steps 和 mask。Python pickle 的内存 round trip 已检查；RAM 通道需保留数组、tensor 和元组类型。
- `historical_reuse(receipt) -> dict | None` 只检查原历史选点 metadata，匹配同 model/data/source/config/seed/LR/readout epoch 与有序模型 SHA、SDSP mask。原 selector SHA 和历史完成原 receipt SHA 再验证后提供 `selection_path`、`receipt_path` 及两个 SHA 和 `inference_count=0`，供合法冻结之后连接原标量端点。原非 persistent buffer 由相同 Train identity 与源码确定，并在新训练中校验不变。
- `evaluate_test(job, receipt, payload, arrays, device) -> dict` 在独立 one-shot 授权和实际 RAM readback 验证后由 supervisor 调用。Arrays 是 caller 提供的 numpy tuple `(x, y, row_ids)`，函数内部重新校验 frozen data identity、角色指纹和每数组 hash。Caller 可通过 `data_adapter.find_cache(dataset, receipt["data_identity"], payload["features"])` 找到已认证缓存路径；实际 Test arrays 的唯一打开动作属于 supervisor 的冻结后入口。Worker 按原 build_members 重建、验证非 persistent buffers、加载 original scoring state、验证有序 state SHA，SDSP 检查 scoring mask，AREAD 使用原 model load hook。随后调用原 `runner.evaluate` 一次，返回 `metrics`、cost、epoch、state_sha256、inference_count=1、Test split fingerprint。该函数仅处理已经由 supervisor 授权的 caller 数据。留存的 native continuation 与优化器状态用于 RAM 认证，推理时遵循原 final_evaluate 的 model-only restoration。

## 检查记录

使用指定 `/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env`，从 E/examples 运行 `python -B`，通过 conda run 设置原项目搜索路径。原与新环境的 dist-info 版本集合比较无差异。

- 三个交付代码文件 AST 解析通过。
- 16 个 canonical CUDA archive job 全通过 metadata 检查：源闭包、原 CUDA backend、实际 fit/cap、原始完整 Validation curve、严格选点计数、原冻结 LR 和原缓存身份。两个 cache 的六个必要 Train/Validation 文件存在。
- CPU synthetic 检查通过：角色访问守卫、训练数组篡改拒绝、原前缀逐字段比较及首轮差异检测，MPT GRL 分母10与 E11 延伸、dedicated shuffle generator 副本顺序，MPT/HiNet/SDSP 真实微型 train kernel 调用，SDSP scoring mask 与 continuation 位置、严格并列保留最早点，AREAD native snapshot/restore hook 与 committed-mask dispatch 重建。
- 四模型 provenance-aware selected CPU payload 的 in-memory pickle/readback、模型重建和有序状态 SHA 校验通过，篡改 tensor 被拒绝。真实 wrapper 的微型合成流程通过，旧 loop cap1/新 cap51、保留原 horizon1、合成 Validation 并列选 E1、patience E2，完整 prefix 及 selected payload 认证通过。

最终检查 stdout：

```
AST OK
PASS: 16 canonical archive identities, fit role guard, prefix comparison, CPU model state round trips
```

## 待独立验证

正式 CUDA 重放前缀、真实 Train/Validation array bytes 和 raw CSV/AREAD 实际 Train projection 由正式 worker 在独立审核通过后的启动中认证。此阶段执行的是语法、元数据及微型 CPU 检查，未执行真实数据训练、Test 数组打开或评价、结果分析。完整 RAM transfer/readback、调度循环、one-shot authorization、原标量端点连接属于 C 的 supervisor 集成及独立审查。当前若缓存、源、原后端或数据身份变化，worker 会中止该轨迹并报告实际异常。

