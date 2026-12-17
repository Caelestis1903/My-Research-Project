# EXP088 CUDA 重训启动与监督

`gpu_replay_launch.py` 在前台启动一个正式 seed，并把命令、环境、准入样本、PID、退出状态、实际运行时长、尝试目录与 Test 授权路径写入 staging。入口为冻结的 `examples/train.py`，固定 `cuda:0`、原 batch、FP32 及原线程数。训练器负责每组 2022 的双候选搜索、评估和冻结。四个模型的实际源码摘要和配置字节在启动前核对历史提交的批准记录。 [设计规范](GPU_REPLAY_DESIGN.md) · [冻结入口](../../experiments/published_models_20261215/examples/train.py)

## 前台启动

在仓库根目录运行以下命令。`STAGE` 在本次会话全部终端共享。已建 staging 使用其绝对路径，新建时使用 `mktemp -d /tmp/exp088-cuda-20261217.XXXXXXXX`。首批训练前确认 `raw/` 为空，七组后续任务均使用同一 `raw/` 和 `cache/`。

```bash
P=/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python
TOOL="$PWD/research_report/published_models_20261215/gpu_replay_launch.py"
STAGE=/tmp/exp088-cuda-20261217.0xp0RsVn
mkdir -p "$STAGE"/{raw,cache,console,resources}

# 现有两张 RTX 3090 的 CUDA 可用容量均为 24135 MiB。
CAPACITY=24135
ALLOCATOR=2048
RESERVE=6144
"$P" -B "$TOOL" sample --stage "$STAGE" --usable-mib "$CAPACITY" \
  --reserve-mib "$RESERVE" --log
```

在当前会话的前台训练终端，设置所选卡在采样中显示的 UUID，并按表设置模型、数据集和 seed。每次手动发起一条命令。`--dry-run` 打印命令、路径与配置摘要，不接触 CUDA。正式启动时子进程核验唯一可见的 CUDA 设备及其可用总量。

```bash
GPU=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
MODEL=MGOE
DATASET=movielens
SEED=2022
LOG=$(mktemp "$STAGE/console/$MODEL-$DATASET-$SEED.XXXXXXXX.log")
set -o pipefail
"$P" -B "$TOOL" run --stage "$STAGE" --usable-mib "$CAPACITY" \
  --reserve-mib "$RESERVE" --allocator-mib "$ALLOCATOR" --gpu "$GPU" \
  --model "$MODEL" --dataset "$DATASET" --seed "$SEED" 2>&1 | tee "$LOG"
```

| 模型 | 数据集 | 新训练 seed | 2022 学习率顺序 | Batch | 线程 |
| --- | --- | --- | --- | ---: | ---: |
| MGOE | `movielens` | 2022–2026 | `5e-3`, `1e-3` | 1024 | 1 |
| MGOE | `kuairand` | 2022–2025 | `5e-3`, `1e-3` | 1024 | 2 |
| MMFI | `movielens` | 2022–2026 | `1e-3`, `3e-4` | 2048 | 1 |
| MPT-Rec | `movielens` | 2022–2026 | `1e-4`, `1e-3` | 4000 | 1 |
| MPT-Rec | `kuairand` | 2022–2026 | `1e-4`, `1e-3` | 4000 | 1 |
| STEM | `movielens` | 2022–2026 | `1e-3`, `5e-4` | 4096 | 1 |
| STEM | `kuairand` | 2022–2026 | `1e-3`, `5e-4` | 4096 | 1 |

各组从 2022 开始。启动同组后续 seed 前，工具要求 staging 内同时存在本次成功的 CUDA 2022 端点与冻结。MGOE KuaiRand 2026 按设计完成历史沿用判定，判定须重训时使用 `--rerun-mgoe-kuairand-2026`。MGOE KuaiRand 自动传入原 P3 图源绝对路径。 [数据、配置和图源](REPRODUCTION.md#数据路由与选点) · [2026 沿用条件](GPU_REPLAY_DESIGN.md#5-训练选择与历史-cuda-端点沿用规则)

## 采样与恢复

启动器在持有该卡短时准入锁期间重新采样。当前整卡显存占用须低于 85%，主机 RAM 须低于 90%。自 2026-12-17 05:32:47 UTC 起，功耗和功率上限仅作遥测，样本以 `power_gate: false` 标明该设置，缺失值记为 `null`。物理适配和本会话预算使用完整进程预留量，已占用的部分只计算一次。本会话 PID 通过同一 staging 的启动台账和该 PID 的 staging 标签确认，按 NVML 的完整进程用量计入每卡 8192 MiB。其他 GPU 进程计入整卡负荷。启动 PID 尚未进入 NVML 时等待该卡重采样。 [历史 CUDA 容量与采样凭证](raw/resources/EXP088_supplement_cuda_20261216_receipt.json)

`run` 必须提供正整数 `--allocator-mib`，且完整进程 `--reserve-mib` 至少等于分配器上限加 1024 MiB。该余量用于 CUDA 上下文与 PyTorch 分配器之外的占用。本机近期同版 CUDA 上四个模型的观测差额约为 300–350 MiB。历史 MMFI KuaiRand 的 NVML 完整进程峰值为 1768 MiB，PyTorch 分配器预留峰值为 1452 MiB。MGOE KuaiRand 同模型、同 batch 的正式任务在 GPU 1 上五次采样的 NVML 峰值为 786 MiB，分配器预留峰值为 470 MiB。 [MMFI 历史采样](raw/resources/mmfi_kuairand_cuda_fixture_20261216T203942_receipt.json) · [MGOE 历史监督记录](raw/resources/supervision_20261216T2010.log)

首轮在两张卡上分别按 `admit` 启动一条正式任务。未校准组可在当前会话独立占用获准卡，运行正式 seed 2022 并校准显存。示例为这类任务设置 2048 MiB 分配器上限和 6144 MiB 完整进程预留，也可使用同后端实测核准的保守预留量。在启动时及观察到首次分配后执行 `sample --log`，运行期间继续前台采样并检查报警。`sample` 在观测到主机 RAM 或本会话实际显存超限时返回状态 2。未校准任务运行期间，取得同组、同后端的 NVML 完整进程峰值证据后再准入同卡的其他本会话任务。后续按实测和余量调整预留，并按该卡的当前显存、CUDA 可用物理余量、会话显存合计不超过 8192 MiB 及主机 RAM 条件决定并发。每卡并发进程数由这些资源条件决定。

OOM 时使用原 batch 和 FP32 重新核验可用条件。授权前失败的 seed 可从初值重试。2022 已冻结时，先确认没有 Test 授权和后续依赖，再归档失败尝试的冻结并重启；启动器会拒绝现存冻结或授权的重复试跑。授权后中断按已有标量凭证核对原读出，无法核实时按该键技术阻塞登记。新尝试保留原训练器的 `SOURCE.json`、事件及选点凭证，`resources/launches.jsonl` 与 `resources/samples.jsonl` 提供启动和资源记录。 [恢复规则](GPU_REPLAY_DESIGN.md#7-实现与运行要求)
