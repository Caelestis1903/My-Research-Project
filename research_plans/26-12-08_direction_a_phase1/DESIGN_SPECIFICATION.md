# Direction A · Phase 1 可落地实验设计规格书
## KuaiRand-Pure 上 M3oE 与 HyperGate `d1 / d2` 5/5 结构分裂的最小因果定位

**文档日期**：2026-12-08  
**上游依据**：EXP085（提交 `ece7133`）、EXP086（提交 `872037a92`）、EXP045（CM19）、EXP068  
**适用阶段**：Direction A 第一阶段（Causal Localization / Diagnostic Attribution）  
**Test 权限**：严格封存（`test_access_count = 0`）

---

## 1. 科学问题与实证起点

EXP085 与 EXP086 在 KuaiRand-Pure 冻结 Validation 上排除了优化协议与常规正则差异后，暴露出一个**跨 5 个种子 100% 一致（5/5）的纯结构分裂**：同在 Fast EMA（`ρ=0.999`）读出下，对比 `S2_M3_WD` 与 `A2_HG_SHADOW_EMA`：

| 维度 | `M3 WD Fast` | `HyperGate Fast` | 配对均差 (`M3 − HG`) | 胜数 | 5-seed SD | 含义 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **d1（大域，1.74M 行）** | `0.718951` | `0.714670` | **`+0.004281`** | **5/5** | `0.0043` | M3oE 稳定赢大域 |
| **d2（小域，89k 行，高正例率偏移）** | `0.679435` | `0.684312` | **`−0.004877`** | **0/5** | `0.0040` | HyperGate 稳定赢分布偏移小域 |
| **Macro LogLoss** | `0.426009` | `0.429061` | **`−0.003052`** | **5/5** | `0.0014` | M3oE 校准显著更优（`t = −5.00`） |
| **Macro AUC（六格等权）** | `0.697741` | `0.697054` | `+0.000687` | 3/5 | `0.0057` | 几乎打平，受 `d0t1`（101 正例）高噪声主导 |

### 源码级结构审计发现的核心差异

直接核对 M3oE 源码（`vendor_ga31/reference.py`）与 HyperGate 适配源码（`experiments/kuairand_diagnosis_20261205/_hypergate.py`），两者对小域 `d2` 的参数分配与条件化机制存在极端反差：

1. **M3oE（`fixed1` + EXP086 WD）对 `d2` 分配了约 30.5 万个完全孤立参数（>3.4 参数 / 样本）**：
   - **STAR 层满秩孤立矩阵**：`slot_weight[2]` 尺寸为 `544 × 512 = 278,528` 参数（`xavier_uniform_` 零均值初始化），仅由 `d2` 样本更新，且 EXP085 只在专家与塔中加了 dropout，**STAR 层（`skip_conn` / `shared_weight` / `slot_weight` / `star_mlp`）全程零 dropout**。
   - **上层孤立模块**：`bal_d = 1` 使 `domain_expert[2]` 完全孤立，`gate[2], gate[5]` 与 `tower[2], tower[5]` 亦仅由 `d2` 样本训练。
   - **耦合 WD 副作用**：`torch.optim.Adam(weight_decay=1e-5)` 对稠密 `nn.Embedding` 的所有行在全部 98,000 步施加耦合衰减，低频/小域专属 ID 在未出现步上持续向零收缩。
2. **HyperGate（`A2`）对 `d2` 仅分配了 32 个孤立标量参数**：
   - 除 16 维 `domain_anchor_embedding[3]` 与 16 维 `domain_embedding[3]` 外，全部 4 专家、2 任务塔及三层门控参数**100% 跨域共享**（由 200 万全量样本训练）。
   - 其 `domain_gate`、`biasing_gate`、`fusion_gate` 的控制输入 `domain_control` / `task_control` 由 `emb.detach()` 经显式辅助损失（`domain_aux` + `task_aux`）锚定——这与 EXP045（CM19）中无辅助监督的朴素输入乘性调制失活形成鲜明对比。

**Phase 1 的唯一目标**：在投入开发 Phase 2 论文新架构之前，用**最小数量的受控单变量消融实验**，以强因果证据定位：**究竟是哪一个（或哪两个）具体机制造成了 `d2` 的 `0.005` 鸿沟与 `d1` 的 `0.004` 差距**。

---

## 2. 冻结数据、复用参照与训练协议

### 2.1 数据与零重训参照
- **数据根与哈希**：完全沿用 EXP085 / EXP086 冻结 KuaiRand-Pure 自然划分（Train `2,006,132` 行，Validation `250,767` 行，`data_hash = d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`），**严禁访问 Test**。
- **直接复用零重训参照**（校验 SHA-256，不重复训练）：
  - `REF_M3_WD`：EXP086 `S2_M3_WD`（`online` & `ema_fast`）
  - `REF_HG_A2`：EXP085 `A2_HG_SHADOW_EMA`（`online` & `ema_fast`）
  - `REF_M3_A1`：EXP085 `A1_M3_HG_PROTO`（`ema_fast`，仅作无 WD 过拟合对照）

### 2.2 统一训练协议
- 严格继承 EXP086 `worker.py`：`batch_size = 1024`，`epochs = 50`（98,000 步 / 100,306,600 曝光），`lr = 0.001`，`dropout = 0.3`，`Adam(betas=(0.9, 0.999), eps=1e-8)`，FP32（AMP/TF32 关闭），`PCG64(SeedSequence([seed, 1, 1, 1, epoch]))` 逐轮洗牌，每步一次 Adam 后更新 `Fast EMA (ρ = 0.999)`。
- **两阶段省算力种子安排**：
  - **Stage 1A（快速定位）**：先跑 **3 个固定种子 `2022, 2023, 2024`**。
    - *合理性验证*：在现有 5 种子数据中，`2022–2024` 上 `M3 WD Fast − HG Fast` 的 `d1` 均差为 `+0.005672`（3/3 胜），`d2` 均差为 `−0.005089`（0/3 胜），`Macro LL` 均差为 `−0.003515`（3/3 改善），完美复现 5 种子核心分裂信号，且避开了 seed 2026 的 `d0t1` 极端离群值干扰。
  - **Stage 1B（确认补全）**：仅对在 Stage 1A 触发预设因果门槛的臂，补跑 `2025, 2026` 凑齐正式 5 种子（`2022–2026`）。
- **验证加速核验项（仅针对 HyperGate 臂，不改训练）**：HyperGate 无 BatchNorm，可在启动前用 `seed 2022` 第 1 轮核验 `eval_batch_size = 4096` 与原 `512` 的最大预测绝对误差是否 `< 1e-6`；若通过，验证可改用 `4096`，将 HyperGate 单条轨迹 60 分钟的验证时间压缩至约 5 分钟（若要求 100% 比特级一致则保留 `512`）。

---

## 3. 实验矩阵：5 个核心诊断臂 + 1 个可选控制臂

每个诊断臂相对其主干参照**只改变一个明确的结构或优化因子**，确保归因无混杂。

| 臂 ID | 参照主干 | 单变量改动（精确到模块/参数） | 检验假设 | Stage 1A 轨迹数 |
| --- | --- | --- | --- | ---: |
| **D1_M3_NO_EMB_WD** | `S2_M3_WD` | 优化器分两组：`model.embedding` 参数设 `weight_decay = 0.0`，其余所有参数（STAR / Experts / Gates / Towers）保持 `weight_decay = 1e-5` | **H1（优化混杂）**：`M3 WD` 在 `d2` 落后是否由 coupled Adam 对低频/小域 Embedding 的无差别衰减导致？ | 3 |
| **D2_M3_LOWRANK_STAR** | `S2_M3_WD` | 保持 `shared_weight (544×512)` 不变，将每域满秩 `slot_weight[d] (544×512, 278k)` 替换为**残差低秩调制**：`W_d = shared_weight * (1 + U_d @ V_d)`，其中 `U_d ∈ R^{544×16}`（kaiming 初始化）、`V_d ∈ R^{16×512}`（**全零初始化**，使初始等效于共享矩阵），参数从 `278k/域` 降至 `16.9k/域`；并在 `star_mlp` 的 ReLU 后补齐与专家一致的 `Dropout(0.3)` | **H2（底层孤立过拟合）**：`M3 WD` 在 `d2` 落后是否源于 STAR 层对 8.9 万样本的 `d2` 分配了 278k 无 dropout 满秩孤立参数？ | 3 |
| **D3_M3_SHARED_HEAD** | `S2_M3_WD` | 底层与专家完全不变；仅将上层 `6` 个孤立 `tower[d,t]` 替换为 **`2` 个跨域共享任务塔** `shared_tower[t]`，在塔输入 `64-d` 上加轻量域条件 FiLM 调制 `(1 + γ_d) ⊙ h + β_d`（`γ_d, β_d ∈ R^{64}` 零初始化，每域仅 `128` 参数）；同时 `bal_d = 0.5` 允许域专家跨域部分共享 | **H3（上层孤立塔饥饿）**：`M3 WD` 在 `d2` 落后是否源于孤立 `d2` 塔/域专家仅吃 4.5% 流量、样本不足？ | 3 |
| **D4_HG_NO_AUX** | `A2_HG` | 仅将 `_hypergate.py` 中的 `lambda_d = 0.0, lambda_t = 0.0`（关闭 `domain_aux` 与 `task_aux` 监督），其余架构、三门控、2 共享塔、初始化与 `wd=0` 全部不变 | **H4（语义锚定必要性）**：HyperGate 的 `d2` 优势是否依赖 `detach` 辅助监督防止门控失活（直连 EXP045 CM19 的门控退化现象）？ | 3 |
| **D5_HG_FUSION_ONLY** | `A2_HG` | 关闭 `enable_embedding_gate = False` 与 `enable_biasing_gate = False`，仅保留 `enable_fusion_gate = True`、4 共享专家、2 共享任务塔与原 `aux_domain / aux_task` | **H5（门控机制拆解）**：HyperGate 赢 `d2` 是靠“全共享专家+共享双塔+动态融合”本身，还是靠“Embedding Gate + Biasing Gate”的特征/偏置级调制？ | 3 |
| *(可选)* **D6_HG_WD_CTRL** | `A2_HG` | 仅将 HyperGate 的 `weight_decay` 从 `0` 改为 `1e-5`（与 `M3 WD` 完全对称） | **H6（对称正则对照）**：检验 HyperGate 的 `Macro LL` 与 `d1` 落后是否只是因为没开 `wd=1e-5`；如暂不推进路线 A 可跳过 | 3（可选） |

> **参数与公平性守门检查（编码审查必查）**：
> - `D1` 必须与 `S2_M3_WD` 共享**完全相同的 `init_hash`**（仅 optimizer param_groups 不同）。
> - `D2` 必须验证初始前向与纯共享矩阵等价（`U_d @ V_d == 0`），且 `model.embedding` 保持不动。
> - `D3` 的 `shared_tower[t]` 内部层宽 `[64→64→LN→ReLU→Dropout(0.3)→1]` 与原 M3oE 单塔完全一致，不额外堆深层数。
> - `D4` 与 `A2_HG` 共享**完全相同的 `init_hash`**，仅损失项去掉 `aux`。
> - `D5` 需放宽 `_hypergate.py` 第 208 行 `_validate_hypergate_config` 中强制三门全开的断言（通过显式允许的配置白名单控制，不修改 EXP085 锁定文件，新代码独立置于 `experiments/direction_a_phase1_20261208/`）。

---

## 4. 评价指标与决策规则（预注册，防事后解释）

### 4.1 主观察端点（绕开 `d0t1` 高噪声，盯低方差结构信号）
所有臂按既有规范在 `Fast EMA (ρ=0.999)` 与 `Online` 各自独立按未舍入 `Macro AUC` 选峰（并列取最早），同轮记录全部指标；**额外强制输出**：
1. **分域主指标**（`Fast EMA` 选点）：
   - `d1_auc = (d1t0_auc + d1t1_auc) / 2`（检验大域容量是否保住）
   - `d2_auc = (d2t0_auc + d2t1_auc) / 2`（检验小域分布偏移是否修复）
   - `d0_auc` 与 `Macro AUC`（完整记录，但不作为 Stage 1A 唯一否决指标）
2. **概率校准与流量指标**：`Macro LogLoss`、`Traffic AUC`、`Pooled AUC`。
3. **后期稳定性指标**：固定 `E50` 处的 `Macro AUC`、`d1_auc`、`d2_auc`、`Macro LogLoss`（防止改完后重演 `A1` 后期崩溃）。
4. **轻量诊断标量**（每轮末记录 1 次，零额外前向成本）：
   - `D1 / D2 / D3`：记录 `embedding` 权重 L2 范数（分 `d1` 高频 ID 与 `d2` 独有/低频 ID）及 `slot_weight[d]` / `U_d@V_d` 范数；
   - `D4 / D5`：记录 `domain_gate`、`biasing_gate`、`fusion_gate` 输出在三个域上的均值与标准差（量化门控是否发生类似 CM19 的塌缩/中性化）。

### 4.2 Stage 1A → Stage 1B 与 Phase 2 的硬决策树

所有差值均为 `实验臂 Fast − 其参照主干 Fast`，在 3 种子（`2022–2024`）上判定：

| 实测结果模式 | 因果判定 | Stage 1B 动作 | Phase 2 论文方法直接定型 |
| --- | --- | --- | --- |
| **模式 1**：`D1_M3_NO_EMB_WD` 满足 `Δd2 ≥ +0.0025`（3/3 胜）、`Δd1 ≥ −0.0010` 且 E50 不崩（`E50 Macro AUC ≥ 0.690`） | **坐实 H1**：`d2` 落后主要源于 coupled Adam 对稀疏小域嵌入的非对称过度衰减 | 补齐 `D1` 5 种子，并追加 `AdamW` / 频次感知 WD 细化对照 | **转向稀疏多域优化理论论文**：频率/域支持度解耦嵌入正则（Frequency/Domain-Aware Decoupled Embedding Decay） |
| **模式 2**：`D2_M3_LOWRANK_STAR` 或 `D3_M3_SHARED_HEAD` 满足 `Δd2 ≥ +0.0025`（3/3 胜）且 `Δd1 ≥ −0.0010` | **坐实 H2 / H3**：`d2` 落后源于 M3oE 给小域分配了过参数化的孤立矩阵/孤立塔 | 补齐命中臂的 5 种子；若 D2、D3 均命中，加测 `D2+D3` 组合（5 种子） | **定型架构论文（路径 1）**：**容量自适应共享-残差分解**（高容量共享基座 + 按域有效支持度约束的低秩域条件残差） |
| **模式 3**：`D4_HG_NO_AUX` 或 `D5_HG_FUSION_ONLY` 相对 `A2_HG Fast` 出现 **`Δd2 ≤ −0.0025`（3/3 负）** | **坐实 H4 / H5**：HyperGate 赢 `d2` 明确依赖 `detach` 辅助语义锚定（H4）和/或特征+偏置条件门控（H5） | 补齐显著掉点臂的 5 种子以固化论文 Section 2 归因证据 | **定型架构论文（路径 2）**：**语义锚定的条件残差门控**——把经验证必需的最小门控+`detach` 锚定模块抽象为通用组件，接入高容量 M3oE 底座（并与模式 2 发现结合），目标同时拿下 `d1`（`≥ 0.719`）与 `d2`（`≥ 0.684`） |
| **模式 4**：`D1–D5` 全部满足 `|Δd2| < 0.0015`（均未撬动 `d2` 的 `0.005` 鸿沟） | **排除 H1–H5**，防止无效盲目堆模块 | **立即止损，不启动 Phase 2** | 执行唯一兜底诊断：检验最后两个未拆差异——① 双任务 BCE **求和 vs 平均**（等价有效 lr/梯度尺度差 2×）；② `LayerNorm`（M3oE 有）与 `xavier_normal` 初始化（HG 有）的影响 |

---

## 5. 资源预算、调度与执行规范

- **目录隔离**：
  - 新代码：`experiments/direction_a_phase1_20261208/`（复用 EXP085 的 `provenance.py`、`sources.py`、`SOURCE_LOCK.json`，禁止修改历史目录）。
  - 新报告与原始标量：`research_report/direction_a_phase1_20261208/`。
- **预估计算成本（Stage 1A，双 RTX 3090，沿用 8 GiB/卡上限与 RAM < 90% 门控）**：
  - M3oE 3 臂（`D1 / D2 / D3`）× 3 seeds = 9 条轨迹，单条 ~1.4h，并行总墙钟约 **2.5–3 小时**；
  - HyperGate 2 臂（`D4 / D5`）× 3 seeds = 6 条轨迹，若保持 `eval_batch=512` 单条 ~3.6h（验证通过改 `4096` 后约 ~2.7h），并行总墙钟约 **3.5–4.5 小时**；
  - **Stage 1A 全部 15 条轨迹总墙钟仅约 6–7.5 小时**（不到 EXP086 阶段 2.2 单一臂耗时的 1.3 倍，却能一次回答 5 个决定论文方向的根本问题）。
- **零泄露与审查约束**：
  - 不落盘模型权重与 optimizer checkpoint；仅保留逐轮 JSON、`validation_epochs.csv`、`run_manifest.json`、`_SUCCESS.json` 及自动生成的 `d1/d2/LogLoss` 归因汇总表。
  - 正式训练前完成单批单元测试：校验 `D1/D4` 的 `init_hash` 一致性、`D2` 零初始化恒等性、`D3` 塔结构等价性、`D5` 门控开关生效性及 `test_access_count == 0`。

---

## 6. 衔接 Phase 2（论文方法立项门槛）

只有当 Phase 1 定位出至少一个 **`|Δd2| ≥ 0.0025` 且 5/5（或至少 4/5）种子方向一致**的硬因果机制后，才启动 Phase 2 统一方法构建；Phase 2 方法必须同时满足以下**四项论文级硬门槛**，才允许申请解封 Test：

1. **KuaiRand-Pure（同协议 Fast EMA）**：相对最强内部底座 `M3 WD Fast` 与 `HyperGate Fast`，`d1` 不跌（`≥ −0.0005`）、`d2` 相对 `M3 WD Fast` 显著提升（`≥ +0.003` 且 `≥ 4/5` 胜）、`Macro LogLoss` 优于 `HyperGate Fast`、且剔除单一最高种子后 `Macro AUC` 均差仍稳健为正（目标整体相对 `HyperGate Online ≥ +0.003` 且相对 `HyperGate Fast` 也有清晰净增益）。
2. **MovieLens-1M（跨数据集普适性）**：在同强正则协议下，相对 `M3oE + WD + Fast EMA` 与 `HyperGate + Fast EMA` 不掉点且取得正向增益，证明方法并非 KuaiRand 特化补丁。
3. **极简对照检验**：严格优于“单纯加宽 HyperGate”、“单纯调大 M3oE dropout/WD”以及“无辅助锚定的普通门控（CM19 对照）”。
4. **内部留出稳健性**：在 Train 内部切分留出集复核早停与结构增益一致，确认非冻结 Validation 过拟合后，一次性开放 Test 评估。
