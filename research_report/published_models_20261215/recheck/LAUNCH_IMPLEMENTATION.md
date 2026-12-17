# EXP088 复查启动器实施报告

`launch.py` 为一个正式 seed 启动前台训练进程，`sample` 查看两张卡的准入条件。训练从复查 `examples/` 运行，使用对应数据绝对路径、`configs.json`、独立 `raw/` 和共享 `cache/`。MGOE KuaiRand 使用原 P3 图源。运行前创建 `output/` 和 `model_para/`，并检查已完成或已授权的 seed。seed 2023–2026 等待同组 seed 2022 端点及配置冻结。 [复查设计](../../../experiments/published_models_20261215/recheck/DESIGN.md)

`resources/launches.jsonl` 记录命令、环境、Git HEAD、入口和配置摘要、逐组源码回执、准入样本、CUDA 版本、PID、退出状态及尝试路径。`resources/samples.jsonl` 记录每卡的已用和可用显存、PID 归属、预留、功耗、进程数与主机 RAM。启动器在每卡短时准入锁内采样并登记新 PID，随后从前台每 2 秒观察首个可见显存分配，再每 15 秒采样。完整 UUID 限定子进程只看见一张物理卡，子进程以 `cuda:0` 核验唯一可见卡、CUDA 可用显存及 allocator 上限。 [历史 launcher](../gpu_replay_launch.py)

## 复现命令

在仓库根目录设置参数。首次进入 RUN 时，对会使用的物理卡执行 CUDA 容量与 UUID 预检。记录显示两张 RTX 3090 各有 24,135 MiB CUDA 可用容量，启动器默认使用该值。

```bash
P=/home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env/bin/python
TOOL="$PWD/research_report/published_models_20261215/recheck/launch.py"
STAGE=/tmp/exp088-recheck-20261217
MODEL=MMFI
DATASET=kuairand
SEED=2022
GPU=GPU-2a59fb49-6bef-5320-74ab-ffb24d056908
mkdir -p "$STAGE"/console

CUDA_VISIBLE_DEVICES="$GPU" "$P" -B - <<'PY'
import platform
import torch

assert torch.cuda.is_available() and torch.cuda.device_count() == 1
gpu = torch.cuda.get_device_properties(0)
print(platform.python_version(), torch.__version__, torch.version.cuda,
      gpu.uuid, gpu.name, gpu.total_memory // 1024**2)
PY

"$P" -B "$TOOL" sample --stage "$STAGE" --model "$MODEL" --dataset "$DATASET" --log
LOG=$(mktemp "$STAGE/console/$MODEL-$DATASET-$SEED.XXXXXXXX.log")
set -o pipefail
"$P" -B "$TOOL" run --stage "$STAGE" --model "$MODEL" --dataset "$DATASET" \
  --seed "$SEED" --gpu "$GPU" 2>&1 | tee "$LOG"
```

`run --dry-run` 查看完整命令。正式 `run` 返回 75 表示最新采样未通过该卡准入，重新采样后再发起。`sample` 在主机 RAM 达 90% 或观测到会话显存超过 8192 MiB 时返回 2。OOM 或资源终止后保留退出与尝试记录，核对两张卡的物理余量和训练用量，同配置重试可通过 `--allocator-mib` 和 `--reserve-mib` 调整显存预算。已产生 Test 授权的尝试交由原端点凭证核对。

若 seed 2022 在写入组冻结后、Test 授权前中断，由 runner 对照退出记录确认进程已结束，并检查该组全部 seed 的尝试目录和正式结果。确认全组均无 Test 授权及正式结果，也无仍在运行的后续 seed 后，将组根目录的 `CONFIGURATION_FROZEN.json` 移入该次失败的 `seed_2022_attempts/run_*` 并命名为 `CONFIGURATION_FROZEN.orphaned.json`。随后用同配置重新启动 seed 2022，保留失败日志和旧冻结供核对。

## 显存预算与并发

每张卡的会话实测用量须低于 6,963.2 MiB，主机 RAM 使用率须低于 90%。候选进程、已启动进程尚未占用的预留、以及现有会话实际用量合计须在 8192 MiB 内。物理适配使用整卡实测量与同一批未分配预留，并以 CUDA 可用显存为上限。未出现在 NVML 的会话 PID 计入全部预留。功耗与进程数作为遥测。

会话 PID 超出自身预留时，该卡停止准入并恢复 2 秒采样。会话实测超过 8192 MiB，或该超额使现有实测与未使用预留合计超过 8192 MiB 时，前台监督器在该卡锁内重测。最新的授权前进程由自己的监督器暂停，在暂停状态下核对 Test 授权，再执行资源终止并记录 `reservation_stop`。暂停期间发现授权的进程恢复执行。若只有已授权的进程仍在运行，监督器持续采样，等待其退出及资源恢复。其他会话的显存占用只作用于物理适配。

| 模型 | 数据集 | 历史最高 allocated / reserved MiB | 历史 NVML 采样峰值 MiB | 复查 allocator / 整进程预留 MiB | 线程 |
| --- | --- | ---: | ---: | ---: | ---: |
| MGOE | MovieLens | 245.1 / 294 | 610 | 512 / 1536 | 1 |
| MGOE | KuaiRand | 415.0 / 470 | 786 | 1024 / 2048 | 2 |
| MMFI | MovieLens | 82.5 / 102 | 416 | 512 / 1536 | 1 |
| MMFI | KuaiRand | 1334.1 / 1528 | 1768（历史夹具） | 2304 / 3328 | 2 |
| MPT-Rec | MovieLens | 56.2 / 84 | 398 | 256 / 1280 | 1 |
| MPT-Rec | KuaiRand | 167.7 / 202 | 516 | 512 / 1536 | 1 |

逐组取五个历史 seed 的 allocator 峰值，MMFI KuaiRand 为较重的 2048 批量和复查读出留出 776 MiB allocator 余量。每项另外预留 1024 MiB 给 CUDA 上下文与 allocator 外用量。历史校准中，同组 NVML 与 PyTorch reserved 的差约为 314–316 MiB，MMFI KuaiRand 夹具的差为 1768−1452=316 MiB。1024 MiB 较已观测差值多至少 708 MiB。资源上限以初始预算执行，RUN 根据实际首轮与阶段峰值核对。 [历史五种子成本](../tables/seed_cost.csv) · [历史资源校准](/tmp/exp088-cuda-20261217.0xp0RsVn/resources/memory_calibration.tsv) · [归档校准](../raw/resources/gpu_replay/memory_calibration.tsv) · [MMFI KuaiRand 夹具](../raw/resources/mmfi_kuairand_cuda_fixture_20261216T203942_receipt.json)

2026-12-17 08:31:25 UTC 只读采样中，GPU 0/1 的物理余量分别为 17/4522 MiB，主机 RAM 为 36.4%。该样本容许 GPU 1 上一个 MMFI KuaiRand，或至多三个较轻种子，GPU 0 暂无可用档位。在此前 18,242/19,599 MiB 整卡占用的样本下，GPU 0/1 分别可容纳约 3–4 和 2–3 个较轻种子，GPU 0 可组合 3328 MiB 的 MMFI KuaiRand 与一个 1280–2048 MiB 种子。两卡空闲时，会话预算每卡可容纳两个 3328 MiB 种子、四个 2048 MiB 种子，或五至六个 1280–1536 MiB 种子。按实时样本和候选组合调度，以首轮实测校正。

## 工程验收

专用环境通过 9 个 unittest，覆盖每卡独立准入、实测阈值、跨 PID 和待分配预留、物理余量、RAM、缺失会话读数、命令参数、授权保护、超额后的采样频率以及模拟退出凭证。使用两个临时 CPU 子进程验证实际系统信号，授权前子进程终止，模拟已授权的子进程恢复。六组实际运行环境和源码回执在屏蔽 CUDA 的条件下核对通过。`train.py --help` 确认复查入口接受全部启动参数，`run --dry-run` 验证 MGOE KuaiRand 的命令和图源。`sample` 完成两卡只读 NVML 采样。CUDA 运行预检、复查配置的显存峰值和实际并发由 RUN 核对。
