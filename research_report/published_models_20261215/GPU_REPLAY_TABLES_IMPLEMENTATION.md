# EXP088 CUDA 标量发布实现

`tables.py` 仅为 MGOE KuaiRand 2026 接受 `CONFIGURATION_FROZEN_2026_ORIGINAL.json`。沿用时校验固定历史冻结、端点和五份尝试文件的 SHA-256，核对唯一授权、两份冻结的 `selected_lr` 与完整 2026 矩阵条目，再按原冻结执行完整的端点校验。导出保留原冻结 SHA、实际配置路径、原授权及端点 ID。严格 CUDA 导出中，端点 SHA、尝试路径 `seed_2026_attempts/run_y6f0mg_g` 或事件日志 SHA 任一匹配历史凭证，即要求原冻结别名。重训的 2026 走常规冻结绑定，默认模式支持重建历史混合版。

`gpu_replay_publish.py` 从固定提交 `ab874036811669f5aac74d7270394a726f735d23` 获取历史文件，交叉核对历史成本表和端点后端。装配使用七组新冻结、34 个 CUDA 替换端点及 35 个历史 CUDA 端点，MGOE KuaiRand 2026 按决策纳入。历史 CUDA 正式凭证逐字节复制，新尝试按原目录保留标量和授权文件。装配核对 70 个 CUDA 端点，生成 `raw/seed_metrics.csv` 的 1680 行长表、10 个审计 CSV 和 5 个正式 CSV，凭证路径可随发布根整体移动。

对 MGOE KuaiRand，装配以固定提交的 `seed_2022_attempts/run_m0sgyxtu/SELECTION_FROZEN.json` 核对六个批准输入字段。先核对选点凭证的固定 SHA-256，再从 `matrix_entry` 比对 `routing`、`protocol`、`config`、`source_sha256`、`data_identity` 和 `graph_source_receipt`。原冻结缺失或字节校验失败时，装配可用这份独立凭证验收新 2026。决策须成功读取固定提交的归档，归档命令失败时以非零状态退出。

## 运行入口

以下命令从仓库根目录执行。将 `PUB_REPLAY_RAW` 设置为训练 staging 的 `raw/` 绝对路径。MGOE KuaiRand 2022 正式端点完成后执行 `decide`，按 JSON 的 `action` 处理 2026。决策读取冻结和既有标量凭证，输出到标准输出。

```bash
PUB_REPORT=research_report/published_models_20261215
PUB_PYTHON=/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python
PUB_WORK=$(mktemp -d)

"$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_publish.py" decide \
  --replay-raw "$PUB_REPLAY_RAW" > "$PUB_WORK/mgoe_2026_decision.json"
cat "$PUB_WORK/mgoe_2026_decision.json"
```

正式轨迹全部完成后，把固定 EXP068 CSV 交给装配器。发布目录通过完整校验后整体生成，介于训练根与正式目录之间。

```bash
git show c8675ae2923c15b6965884b140b5b646690cd95e:research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv \
  > "$PUB_WORK/ENDPOINTS.csv"
"$PUB_PYTHON" -B "$PUB_REPORT/gpu_replay_publish.py" assemble \
  --replay-raw "$PUB_REPLAY_RAW" --staging-dir "$PUB_WORK/publication" \
  --exp068-endpoints "$PUB_WORK/ENDPOINTS.csv"
```

- `publication/raw/resources/gpu_replay_mgoe_kuairand_2026_decision.json` 记录处置理由、冻结 SHA、学习率和等价性。
- `publication/raw/resources/gpu_replay_publication.json` 记录历史提交、EXP068 固定 blob、各冻结和端点字节摘要及端点来源。
- 运行控制台日志与资源台账由主代理从训练 staging 归档到发布根的 `raw/console/gpu_replay/` 和 `raw/resources/gpu_replay/`。
- 可对 `publication/raw` 分别执行 `tables.py --output-dir` 和 `tables.py --final-dir`，加 `--require-cuda --include-extra HiNet --include-extra SDSP --include-extra AREAD` 及固定 `--exp068-endpoints`。历史重建沿用原命令。

## 基本检查

- 编译两份 Python 脚本。固定历史提交重建的 10 个审计 CSV 和 5 个正式 CSV 与归档逐字节一致。
- 临时标量凭证覆盖 34 个替换键、35 个历史 CUDA 键和 2026 沿用。最终 CSV 行数为 252、180、2940、588、1120，逐 seed 表包含 70 个 EXP088 和 110 个 EXP068 端点。沿用端点的原冻结路径、摘要及端点 ID 通过核对。
- 临时检查覆盖 2026 矩阵身份变化或原凭证缺失触发重训。资格失败后的装配使用新冻结和新端点 ID。新增重复授权或原凭证字节变化均触发导出拒绝。
- 独立临时标量复测通过。原冻结缺失、内容无法解析时，新 2026 均通过 70 键装配并绑定新冻结。修改历史 2022 选点凭证或重放配置均阻止发布。归档命令失败时，决策入口退出码为 1。
- 新旧冻结 SHA 相同的沿用装配保留原冻结别名。临时移除别名后，严格 CUDA 审计表和正式表均拒绝导出，默认模式仍可重建。固定历史提交的 10 个审计 CSV 和 5 个正式 CSV 逐字节一致。
- 临时标量检查覆盖严格 CUDA 审计和正式导出。移除别名并追加空格或重排端点 JSON 后，原尝试身份仍触发拒绝。改名的尝试若保留原事件日志也触发拒绝。新尝试可在冻结与授权字节相同的条件下通过常规校验。
- 实际 CUDA 端点的装配和资源台账验收待正式运行后执行。
