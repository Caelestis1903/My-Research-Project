# 10｜材料阅读、源码锁定与规划验收

## 1. 本规划的来源身份

项目为 `Caelestis1903/My-Research-Project`，研究源码与历史依据固定在main提交 **`c438e2153d057f233d04a5ebe236ef861f7a0219`**，tree为 `62c9b14faae77bf1d34ec2610000e4d905749acd`。本规划以该版本为设计基准，正式执行时再按07对当前main做有针对性的source delta核对。

上传任务提示词与原始PDF原样保存在 [sources/task_prompt.md](sources/task_prompt.md)、[sources/idea.std.en.pdf](sources/idea.std.en.pdf)。文件SHA-256、来源路径、代码文件列表及上游commit见 [source_manifest.json](source_manifest.json)。原始PDF三页已读完，数学页另经渲染核对；02中的原始公式与推论分开标识。

本次只读取项目main已归档材料，没有转读其他研究分支来补写历史结果。正式基线的公开官方上游是独立来源，以下完整SHA已实际解析核验。`mdmt_research_context/04_HUMAN_RESEARCH_REVIEW.md` 未获取、未读取，也未加入批量加载或源清单。

## 2. 必读材料的完整覆盖

| 材料 | 实际覆盖 | 在本方案中的用途 |
|---|---|---|
| 上传任务提示词 | 全部439行 | 核心原法、六阶段、完整控制、协议、授权与交付要求 |
| 上传CCT PDF | 三页全文；公式页渲染核对 | 固定投影、四矩EMA、岭关联、signed传输、原文控制 |
| `01_AI_EXPERIMENT_INDEX.md` | 全文67行 | 全部历史干预索引、已可接受结论和禁止重复研究的边界 |
| `02_AI_EXPERIMENT_DETAILS.md` | **全文4232行，分工连续覆盖并交叉读关键章节** | 全研究背景，而非只检索A21/EMA关键词 |
| `03_EXPERIMENT_RESULTS.md` | 按具体数值核对EXP063–071、080、083等相关表 | Validation/Test、独立selected、六格、方向与强参照身份 |
| `AGENTS.md`、`start.md` | 全文 | 当前执行环境、独立review、监督调度、RAM状态与上下文规则 |
| 模型、数据、优化、训练、评价、历史及恢复代码 | 03列出的文件逐项核验 | 将公式接入真实fixed1和现行训练身份 |

02的全文阅读覆盖由独立分工组成：数学作者1–1086；工程作者1087–2487；历史与诊断作者2488–3561；主审整合者3562–4232。共同前置1–207及EMA/A21/EXP083关键部分重复核对。各作者均读完整01、提示词和PDF，并以显式文件交接；方案reviewer另行独立检查公式、对照及全文交付的一致性。

报告引用优先指向main中的01/02/03及对应源码。03里进一步列有真实目录、函数和模型路由；`source_manifest.json`逐文件保存SHA-256。没有把历史报告中的链接存在等同于链接目标已在main归档。

## 3. 核验后影响方案的具体事实

| 事实 | 核验来源 | 对本次设计的影响 |
|---|---|---|
| 真正fixed1来自vendored `reference.py`；根目录同名模型含可训练融合系数 | `BACKBONE/reference.py`、根目录model | 使用前者，保留4共享/3域/2任务专家、6gate/tower与gate的embedding detach |
| 原PAIR不是CCT每步六格当前配对 | `V3/boundary_sampler.py`、`THREE/macro_pair_sampler.py` | 建独立PAIR_CCT；C03/C04原样与C07适配明确分开 |
| Clean自然BCE的reduction运算顺序与旧非零PAIR不同 | `GA31/objectives.py`、`V3/objectives.py` | 零机制快路保持原Clean，旧A21保留源语义 |
| Gaussian存在row-key和batch/step-key不同来源 | `GA31/views.py`、EXP083 `a_step.py` | 本轮固定EXP083 G0，不跨噪声身份复用旧指标 |
| A21主要在S_DENSE使用collapsed历史梯度，自定义Adam分子 | `HISTORY/history_controls.py`、`V3/optimizers.py` | CCT保持原生Adam；C07适配同PAIR，P03定位作用范围 |
| 任务专有参数实际存在 | fixed1 `task_expert.t.*`及参数registry | P05包含T0/T1和全部DT，而非仅六格tower |
| fixed1存在stop-gradient路径 | `reference.py` gate输入detach | 分开训练图Jacobian和真实前向变化，不把差都解释成高阶误差 |
| EXP080 A21与EXP083 B1是同身份Validation精确复现 | 02/03中的对应实验和复用记录 | KR Validation负与旧Test正分别成立，不能虚构不同PAIR解释，也不能算十seed |
| 当前LL不是epsilon概率裁剪 | `BACKBONE/metrics.py` | FP64的log/log1p各以−100截底；08已逐式固定 |
| named RAM不依赖writer寿命 | `THREE/ram_state.py` | track=False，实际读回判断；complete保留selected compact，无需新guardian |
| main基线报告未复制原实现 | 2026-11-03 overnight AB报告首段及main文件树 | 先本地manifest恢复，缺失才依官方SHA重构，旧成绩不冒充本轮结果 |

以上均为已核实实现/历史事实。CCT能否取得增益、signed是否优于非负、细格是否优于共享历史以及三机制能否互补，仍是04完整训练要回答的研究问题。

## 4. 正式基线和跨骨干的上游锁

### 4.1 HyperGate

官方仓库：[XuHwang/HyperGate](https://github.com/XuHwang/HyperGate/tree/fdc82e3f3feee23694a8123f91092615f977900e)。完整commit `fdc82e3f3feee23694a8123f91092615f977900e`，tree `1b3b0682acb305008d2155b6bf01bb08349d05e9`。

其RecStudio依赖锁在 [XuHwang/RecStudio](https://github.com/XuHwang/RecStudio/tree/f08cca607e998e8be4c5e915a393346baffa71f6)，commit `f08cca607e998e8be4c5e915a393346baffa71f6`。目标实现 `recstudio/model/multitask/hypergate.py`，blob `6e8b52ba914662c6d40609240a1dee7738661b95`。该文件、根README/main.py已读，所锁tree没有hypergate.yaml；因此03 §2.2明确给出本地完整manifest缺失时的重构fallback及05固定预算，避免隐含默认参数。发表身份沿用已核验归档：[WWW 2025 Companion论文](https://doi.org/10.1145/3701716.3715236)。项目采用的架构/训练参数见03；超参数来源的历史 `UNVERIFIED_PROPOSAL` 标记保留，不能改写为论文原生最优设置。

### 4.2 AutoIFS

官方仓库：[ChaohuaYang/AutoIFS](https://github.com/ChaohuaYang/AutoIFS/tree/65fc27cdfad1eb6d7a4a2cc69cd31f61cc8e3d7e)。完整commit `65fc27cdfad1eb6d7a4a2cc69cd31f61cc8e3d7e`，tree `932b6f319074061c9e09586b604d8abadc83ee58`。

| 官方路径 | blob SHA |
|---|---|
| `autoifs_trainer.py` | `fe6a14508b6b7ab9c55742d033c2afd5e335f87e` |
| `modules/autoifs.py` | `ebf72b8a419fd4ae6aa13fafcaea4c65ad51b715` |
| `modules/layers.py` | `5138e5c3499912a77b84a9fc96515aa29678b667` |
| `utils/trainUtils.py` | `1d56da5214f7b543395f99dc80ec386268ae556a` |

发表身份：[WSDM 2026论文](https://doi.org/10.1145/3773966.3777992)。官方trainer与模型正文已核验，默认embedding/温度/rewind时点、selector的主embedding移植及原生目标已落实03 §2.2；统一runner替换其自动Test、early stop和磁盘权重路径。旧四处bias接口修订只有找到原补丁才能称精确恢复；缺失时按锁定源码作最小接口修复并独立review，完整五seed标为重构。

### 4.3 MMoE条件跨骨干

使用上述RecStudio同一commit的 [mmoe.py](https://github.com/XuHwang/RecStudio/blob/f08cca607e998e8be4c5e915a393346baffa71f6/recstudio/model/multitask/mmoe.py) 与 [mmoe.yaml](https://github.com/XuHwang/RecStudio/blob/f08cca607e998e8be4c5e915a393346baffa71f6/recstudio/model/multitask/config/mmoe.yaml)，blob分别为 `66876c3e1aad2b26b53e1f59cf37cea90f075a62`、`35f5abf51d2b8542c13e91c7228fdc6b1cd815e2`。两文件正文已核验；结构、两任务gate/tower、dropout和训练迁移配置已写入03/05。它是条件扩展的可恢复源码，不是本轮main已完成的历史基线。

### 4.4 来源使用规则

官方上游SHA仅锁定实现起点；本项目adapter、数据schema及修订补丁另有自己的source hash。先查执行服务器现有合法归档，能精确恢复则记录identity；否则使用 `RECONSTRUCTION_NOT_EXACT`，运行新结果。所有已归档历史指标只进入01的背景表。本轮最强发表参照由冻结同协议的M3oE/HyperGate/AutoIFS主表确定，不用不同人口、LL选点或缺少模型状态的旧端点拼接。

## 5. 数学与工程参考

原法来源为上传PDF，方案内的p/q协方差等价、bias correction、当前中心化、signed导数、Jacobian及协方差内积均在02推导。规划阶段用小型NumPy数值例子核对加权EMA、p/q斜率、raw矩平移、零和、协方差恒等式与梯度有限差分；这些只校验数学表达，不替代S1的Torch端到端实现验收。

版本相关API按项目PyTorch 2.9官方文档核验：[Adam](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Adam.html)、[torch.linalg.cholesky_ex](https://docs.pytorch.org/docs/2.9/generated/torch.linalg.cholesky_ex.html)。CCT复用普通coupled Adam；协方差用FP64、对称化及Cholesky solve，不构造显式inverse，不改变优化器基本形式。

## 6. 独立方案审阅

独立reviewer不撰写核心方案，检查上传要求、数学、源码身份、对照、公平预算、选点、RAM与Test边界。完整记录见 [11_PLAN_REVIEW.md](11_PLAN_REVIEW.md)。最终版本已落实的主要修正包括：P05真实任务参数；统一CLI；强替代方法可独立选择历史尺度/岭参数且获得同等配置预算；named RAM与selected-prestep生命周期；精确LL；β/slope与交叉协方差b的区分；谱诊断只在抽样步；NONNEG通过真实loss差定义历史作用。

机器验收由 [validate_plan.py](validate_plan.py) 检查JSON语法、矩阵ID、阶段数量、seeds、核心/competitive计数、引用、来源覆盖和条件定义；该脚本不会访问数据、加载模型或训练。其通过表示交付规划内部一致，正式实现仍须完成03列出的正确性测试和独立代码review。
