# 四个公开基线的独立实现审查

## 1. 结论

**PASS**。四个模型的公式、梯度、路由、五种子选点与整组 Test 授权均符合已审查规格。现有 CPU 测试 49 项通过。另用冻结加载器定义的两套字段顺序构造小张量，验证了四个模型在每套 schema 下的成员构建、FP32 logits 形状和 RAM 状态恢复。发现一项资源日志偏差，对候选选点及性能比较无影响。

## 2. 逐项核验

| 要求 | 实现与证据 |
| --- | --- |
| EXP068／EXP088 数据和字段 | 原行序自然人口 80/10/10、Train 拟合词表及年龄缩放、原行键、两列 FP32 标签和 OOV 0 均继承原加载器。MovieLens 有 8 列，age 为连续字段，标签为 `rating>3` 和 `rating>4`。KuaiRand 有 34 列，全部为类别字段，标签为 `is_click` 和 `long_view`。两套 schema 的域列词表大小均为 3，KuaiRand `tab=0/1/4` 映射至 `0/1/2`。`Packed` 将类别和域转为 int64，保留 FP32 连续列及标签。两种 schema 的检查使用相同列名、数据类型和三域取值，小张量自定普通类别词表大小。[数据接口](../published_models_20261215/data.py#L49) · [冻结加载器](../mdmt_history_information_20261103/vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/audited_data.py#L407) |
| MMoE | 三个独立域成员各训练两个任务。共享专家栈为 `[B,E,256]`，两个无偏置门沿专家轴归一化，各自混合并通过独立塔产生 `[B,2]` logits。单任务损失更新共享专家与本任务门、塔。按 schema 顺序编码所有字段，含可学习 OOV、域 ID 以及 MovieLens 线性年龄投影。四项专家数与 LR 候选顺序正确，公共目标为双任务均值 BCE。[模型](MMoE/model.py#L7) · [字段编码](layers.py#L28) · [公式与梯度测试](tests/test_mtl.py#L92) · [配置](MMoE/config.json) |
| PLE | 三个独立双任务成员各有两层 CGC 抽取。任务门读取本任务和共享专家，第一层共享门读取三组专家，最终层保留共享专家及两个任务门。单任务梯度可经第一层共享流到达另一任务的第一层专属专家，第二层另一任务专属专家和塔保持隔离。任务损失按 `ω₀ × γ^(epoch−1)` 加权求和，正式设置为等权。四项专家组大小与 LR 候选顺序正确。[模型](PLE/model.py#L8) · [公式与梯度测试](tests/test_mtl.py#L154) · [配置](PLE/config.json) |
| STAR | 每任务一个独立三域成员。对照原论文式 (3)–(8)，训练 PN 使用域内总体方差与可微矩，推理读对应域的持久移动统计。`γ × γ_d` 和 `β + β_d` 分别组成 affine。共享及私有 FCN 逐层乘权加偏置，域向量与公共字段表示进入辅助路，两路 logits 相加。单域批与域尾均保留。缺席域的私有参数拥有独立注册对象并跳过前向，梯度保持 `None`，已有 Adam 矩和 PN 缓冲均保持。两个 LR 候选、批大小 2000 及 PN 本地常数与设计一致。[模型](STAR/model.py#L7) · [单域批](STAR/__init__.py#L18) · [Adam 隔离测试](tests/test_star.py#L193) · [配置](STAR/config.json) · [STAR 原文](https://arxiv.org/pdf/2101.11427v5#page=5) |
| MultiFS–DeepFM | 每任务一个独立三域成员。保留共享嵌入、字段值索引段、连续年龄槽和三头 DeepFM。逐行选择域 logit，共享视图对三头全量监督。查表后应用 LBSign，反向对每次出现的梯度裁剪后聚合到门参数。总目标为域 BCE、三倍共享 BCE、全表稀疏项及按域占比和加权的两两重叠项。域缺失时，其与在场域的重叠仍有梯度。三项候选、温度从 1 到 100、阈值 LR 比例及耦合衰减范围均符合设计。[模型](MultiFS/model.py#L42) · [搜索目标](MultiFS/model.py#L137) · [梯度测试](tests/test_multifs.py#L73) · [配置](MultiFS/config.json) · [作者三域实现](https://github.com/dgliu/WSDM24_MultiFS/tree/b9e5c2bd85fa6781afced74f60823f86b62d7969) |
| MultiFS 回绕与读取 | 第二轮入口保留首轮末 backbone，末轮按门权重严格大于 0 取位，再应用已学习阈值决定共享覆盖。只回绕 backbone，新建仅含 backbone 的空状态 Adam。末轮门和阈值、硬掩码及 ticket flag 进入 `state_dict`。首轮 final 的分域 int64 计数按字段位置统计，包含 OOV 和年龄零值，掩码哈希与统计以标量写出。[硬化、恢复与覆盖](MultiFS/model.py#L177) · [阶段切换](runner.py#L315) · [状态恢复测试](tests/test_multifs.py#L195) |
| 路由与联合读出 | MTL 三域各构建一个双任务成员，MDR 两任务各构建一个三域成员。每成员独立建立参数和 Adam，并隔离 Python、NumPy、PyTorch CPU/CUDA RNG 及持久的 CPU 排列生成器。每轮覆盖所有自然行和两列标签，完成全部成员后联合评分。评价用 `eval/no_grad`，按行位置和任务列各写回一次，应用一次 FP32 sigmoid。EXP068 计分输出六格 AUC、LogLoss、支持及基率。Macro 为等权平均，未定义或非有限值中止该组。[构建与训练](runner.py#L133) · [EXP088 读出](../published_models_20261215/runner.py#L262) · [路由和读出测试](tests/test_runner.py#L110) |
| 验证选点和预算 | 四模型候选数依次为 4、4、2、3，两个数据集计划 130 条 seed 轨迹。候选依序以 2022–2026 完整训练，逐 seed 与跨 seed 都按未舍入 AUC 严格比较，并列取最早轮或最早候选。MultiFS 搜索 Validation 只记录诊断。正式最少 20 轮、patience 10；严格峰值在第 50 轮时保留在线参数、Adam 和 RNG 连续训练至多 75 轮。任一候选至少两个 seed 选中第 75 轮即触发组级预算复核，所有候选曲线保留。RAM 只留当前候选与当前胜者的选中完整模型状态。[选点及候选循环](runner.py#L339) · [预算与排序测试](tests/test_runner.py#L221) |
| 冻结、授权和 Test | 核对冻结文件、候选配置及分数、五种子、源码收据、人口标识、模型 state geometry 与摘要。无授权、预算待复核或校验失败时 Test 数组访问为零。通过后先写整组授权收据，再打开一次 Test 分割。逐 seed 严格加载同一选点的全部成员并校验摘要，同一次读出生成六格和两项 Macro。汇总分母为 `n−1` 的样本标准差。文件只保存配置、日志、摘要和收据，实际模型状态驻留 RAM。[冻结和恢复](runner.py#L444) · [授权及输出](runner.py#L490) · [模拟门控测试](tests/test_runner.py#L361) |
| 入口、参数与来源 | 入口以仓库根解析包路径，正式 CLI 要求绝对路径、固定五种子和显式可用 CUDA 设备。显式 JSON 内容与各模型唯一配置来源一致。训练保持 FP32，禁用 AMP 与 TF32。源码收据含 Git HEAD、实际代码和配置摘要、EXP088／EXP068 依赖源码、环境锁和固定的上游来源。现有历史基线及其协议代码保持原状。[入口](examples/train.py) · [源码收据](runner.py#L59) · [CLI](runner.py#L620) · [精度与设备](../published_models_20261215/runner.py#L568) |

## 3. 发现的问题

- **MINOR**。共用设计分别记录各阶段资源成本。事件中的 `process_peak_rss_bytes` 来自 `ru_maxrss`，表示进程启动至采样时的累计 RSS 峰值。后续阶段即使已释放较早峰值占用，仍会继承该值。该字段可用作进程级峰值，阶段级 RAM 比较需要对应时窗的 RSS 采样。此偏差不改变训练、预算门或端点评价。[记录实现](runner.py#L189) · [成本汇总](runner.py#L293)

## 4. 本次修改

新增本审查报告。模型、配置、训练器、测试与历史实验文件均保持审查时的版本。

## 5. 验证范围与剩余风险

- 在 `phase0-3-env` 中执行 `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 conda run --no-capture-output -n phase0-3-env python -m pytest -p no:cacheprovider -q experiments/published_models_20261217/tests`，49 项通过。
- 另用两套冻结字段顺序、各五行 CPU 小张量与正式模型配置，检查 8 个模型与 schema 组合。各组合的成员数量、输出形状和 dtype 均符合规格，重新构造并加载 RAM 状态后逐行 logits 完全一致。MultiFS 检查覆盖硬化后的状态恢复。
- 真实 CSV 和缓存指纹、CUDA 执行及资源峰值、真实数据上的收敛和预算边界、正式 Validation 与 Test 均留待获准的 RUN 阶段验证。

## 6. 运行许可

当前实现可在用户批准后进入受监督的 RUN。正式 Test 另需批准覆盖 Test，并通过代码的组级预算、冻结和授权校验。本次审查停在 RUN 前。
