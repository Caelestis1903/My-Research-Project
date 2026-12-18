# PLE-MTL 训练协议复核 · REVIEW REPORT

## 1. 审查结论

**PASS**。R1/R2 配置、复用的 PLE 数学与训练主体、五种子同步选点、双重候选排序、冻结及 Test 门控符合 DESIGN。独立执行 51 项合成与协议测试，全部通过。历史 EXP091 文件保持原状，冻结控制的身份、完整峰值轨迹及实际候选分数核对一致。当前实现可进入受监督的 RUN 阶段。

## 2. 逐项核验

| 设计要求 | 实际实现与独立核验 |
| --- | --- |
| LR、batch 和其余固定变量 | `runner.resolved_configs` 从已验收的 MovieLens C3 与 KuaiRand C4 固定配置提取 base，比较整个配置的规范化摘要，验证 R1/R2 的顺序及全部字段。MovieLens 两候选 LR 均为 0.01，KuaiRand 均为 0.003，batch 分别为 2048、40960。每组两专家、16 维编码、[256,128] 两级 CGC、[64] 塔、Adam betas 0.9/0.999、eps 1e-8、WD 1e-6、两任务权重 0.5、预算 20/50/10 均与控制一致。实际 Adam 从对应有效 config 构建，`fit_start` 会记录真实参数组，`audit_training` 复核这些值。 |
| PLE 数学、路由及梯度 | 原 PLE `ExtractionLayer` 将各组专家堆叠为 `[B,K,H]`，任务 gate 在本任务及共享的 2K 专家上 softmax，第一层共享 gate 在三组 3K 专家上 softmax。第一层输出三流，末层保留共享专家并输出两条任务流。两个塔产生 `[B,2]` logits，BCE 按任务取 batch 均值，再各乘 0.5。专家、gate、塔及编码通过注册模块参与 optimizer；第一层共享流提供跨任务梯度，末层其他任务专属专家及塔按任务隔离。测试覆盖公式、参数注册、共享流梯度和任务隔离。 |
| 原人口及完整训练 | `core.build_members` 为每个域构建独立模型、Adam 和 seed+100000×route 的独立 RNG。`batches` 使用同 seed 的 `randperm` 无放回排列，保留最后不足一批的行，`train_epoch` 校验两列标签全覆盖。`audit_training` 核验三域实际更新、累计步数、行数和标签数。独立按历史人口自然行数复算，MovieLens 两 batch 分别为 77/156/159（392）及 4/8/8（20）步，KuaiRand 为 85/852/44（981）及 5/43/3（51）步，与设计一致。 |
| 联合读出及选点 | 全部三域完成每轮更新后共同计分。原 `evaluate` 逐标签计数要求等于 1，应用一次 FP32 sigmoid。六格 AUC 的 Macro 使用 `math.fsum(aucs)/6`，六格 LogLoss 使用同一顺序的 `float(np.mean(...))`，`validate_scores` 精确复算两式，与实际冻结计分路径一致。`fit` 仅在严格超过既有最高 AUC 时保存三域完整 RAM state，精确并列保持最早轮次；延长至 E75 及 patience 停止规则与历史协议一致。`validate_candidate` 逐条复核曲线、峰值及预算，`audit_training` 将每轮事件与最终摘要、选中和末轮指标核对。 |
| 五种子及候选选择 | `run_candidates` 对每数据集执行两个新候选各五种子 2022–2026，保留候选最高五峰均值的五份三域完整 RAM 状态。`choose` 对 R1/R2 和 C1/C2/C3/C4/R1/R2 分别选择最大分数，精确并列取前一项。两个顺序均有合成测试覆盖。独立核对历史 40 条 Validation 轨迹的最早严格峰值及候选分数（见下表）。 |
| 历史对照与源身份 | `historical_receipt` 校验两份旧冻结文件和两份旧源文件的固定 SHA-256、源收据内容摘要、提交 `912c88a9f94437d816093df8d75fd6384565014b`、复用配置及源文件当前哈希，验证四候选和历史获选配置。新的 `SOURCE.json` 复用原模型、公共 runner、EXP088/068 与依赖源码清单，增加本次两份配置、入口、设计和 runner 的哈希，记录当前 commit、显式配置路径和哈希、环境版本。 |
| 冻结及 Test 授权 | 完整候选训练、日志核验、双重选择之后写冻结收据。`verify_group` 再核验冻结字节摘要和 JSON 内容、协议、配置、五种子、历史收据、源码、人口身份及实际日志，并核对两候选全部成员几何和纸面获选配置每 seed 的三域 RAM state 摘要。缺失候选、预算待审查、未授权、配置、源码、人口或权重不一致均拒绝授权。每 seed 严格加载全状态且复算已加载状态哈希。`TEST_AUTHORIZED.json` 写入后才显式打开 Test 数组，五个获选 seed 各执行一次原计分器，AUC 与 LogLoss 来自同一次预测。 |
| 结果和故障处理 | 新输出组通过 `mkdir(exist_ok=False)` 拒绝陈旧目录，授权或 seed 端点已存在时拒绝再次评价。输出保留完整轨迹、每格指标、基率、更新与成本、选择哈希、单 seed 端点和五 seed 均值与样本 SD；权重及 optimizer 在 RAM 中。异常路径写 `FAILED.json` 和已完成端点清单。两数据集四项有符号相对偏差、配对统计及对应证据分析可以直接由冻结端点、历史控制和设计引用的论文值取得，属于 ANALYZE 阶段。 |
| 入口及数值模式 | CLI 约束模型 PLE、五个有序种子、绝对路径、有效 CUDA 索引、显式授权。沿用关闭 AMP/TF32 的 FP32 设置与 CUDA backend，记录设备 UUID、PID、环境、训练及评价成本。新目录与历史源码隔离。 |

源码定位：本目录 [runner.py](runner.py#L36)、[配置解析](runner.py#L75)、[轨迹核验](runner.py#L107)、[实际日志核验](runner.py#L168)、[冻结检查](runner.py#L216)、[Test 入口](runner.py#L257)；[EXP091 PLE](../published_models_20261217/PLE/model.py)、[原训练与候选循环](../published_models_20261217/runner.py#L133)、[原评价器](../published_models_20261215/runner.py#L263)、[人口加载与访问](../published_models_20261215/data.py#L49)。

### 独立历史 Validation 收据核算

逐曲线遍历，严格大于当前峰值才替换，核对最早最高点、对应选中 Macro AUC，并用独立求和验证五峰均值至 1e-15。项目测试另以相同生产算术精确复算每个分数和六格指标。

| 数据集 | C1 | C2 | C3 | C4 | 获选 |
| --- | ---: | ---: | ---: | ---: | --- |
| MovieLens | 0.7495379866575786 | 0.7488191303741539 | 0.7496501638973877 | 0.7486793199869142 | C3 |
| KuaiRand | 0.6687460553227218 | 0.6687390575575083 | 0.6697445419648902 | 0.6712145970625145 | C4 |

两份旧冻结文件 SHA-256 分别为 `ebcf8b2f27bdd2acd7b6d9949a8b54df5698e7b08b9f95af232a40dae69dcd14`、`d1ed863854527cb1f1663c27331c86cfb5ca0a4ea18004de73afd9c1ef77b29d`，两份旧 SOURCE 文件均为 `c1d2f2f06aa842f3f3e6835dfeb5ea03dba6d2bdb93affdd7e05749ce57ec902`。独立 `sha256sum` 核对与固定身份一致。

## 3. 问题与偏差

- **MINOR**。沿用 EXP091 的 `ru_maxrss` 字段表示整个进程截至当前的累计 RSS 峰值。按训练和评价阶段比较 RAM 时需使用 runner 对应时窗的实测。该日志含义不影响选点、训练或端点评价。
- **CRITICAL / MAJOR**：未发现阻塞性实现问题。

## 4. 修改

新增本报告。

## 5. 可复现验证及剩余风险

在仓库根目录、独立的本次 Conda 环境运行以下检查：

```bash
CUDA_VISIBLE_DEVICES='' CONDA_ENVS_PATH=/home_new/xzf/envs/ple_recheck_20261218 \
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
conda run --no-capture-output -n phase0-3-env python -B -m pytest \
  -p no:cacheprovider -q \
  experiments/ple_recheck_20261218/tests/test_ple_recheck.py \
  experiments/published_models_20261217/tests/test_runner.py \
  experiments/published_models_20261217/tests/test_mtl.py
```

**51 passed in 3.12s**。覆盖真实历史 Validation 收据的身份及配置检查、合成 PLE 张量的实际 Adam/尾批与评价算术、选点与平局、冻结及授权、五 seed 同选点指标、拒绝重复评价，并对源码、配置、人口、状态摘要、几何和日志错误执行门控测试。独立静态核验补足实际 `run_candidates → fit → run_epoch → score_split → audit_training → final_evaluate` 之间的事件字段与数据流。

GPU 实际资源准入、R2 的显存容量、真实数据收敛及四项复现精度均待正式 RUN 确定。实际 E75 预算审查触发时，按设计保留阶段收据，审查曲线并经审核按相同条件补足预算后才能评价；若发生授权后的技术中断，依照原冻结状态完整摘要补齐缺失 seed，保留完成的端点。源收据在训练后再次核对，因此运行期间需保持本次源文件及 Git HEAD 身份稳定。合成检查采用 CPU；真实人口、CUDA 训练和新正式 Test 由 RUN 执行。

## 6. 运行许可

**PASS，允许进入 Stage 4 RUN。** 由当前会话 runner 实施逐卡资源调度，显式授权的纸面 LR 获选配置通过完整冻结门及 RAM 状态检查后方可正式 Test。四项绝对相对偏差是否均 ≤1.5% 由正式五种子结果独立判定。
