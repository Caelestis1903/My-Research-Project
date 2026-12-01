# 05｜超参数、开发训练与冻结协议（精简版）

## 1. 原则与三个数据角色

Train 用于模型更新、训练集预处理、固定投影；Validation 用于超参数、算法版本和 checkpoint 选择；Test 由独立入口保持关闭，直到最终 freeze 和用户明确授权。

开发 seed 固定 `2022, 2023`，正式五 seed 固定 `2022, 2023, 2024, 2025, 2026`。每个开发候选均跑满50轮，并独立以 selected Validation 六格 Macro AUC 选点。每轮所有预注册候选均须在两个开发seed上完成后，才聚合两个seed排序、冻结该轮唯一选择并生成下一轮；不根据单seed或未完成候选提前晋级。正式阶段中物理身份完全相同的开发轨迹可复用，保留五seed配对统计与逻辑槽记录。

## 2. 固定训练配置

| 项目 | MovieLens-1M | KuaiRand-Pure |
|---|---:|---:|
| 主骨干 | M3oE fixed1 | M3oE fixed1 |
| 自然 Train 行数 | 800,167 | 2,006,132 |
| d0/d1/d2 Train 行数 | 155,949 / 318,599 / 325,619 | 172,782 / 1,743,898 / 89,452 |
| 任务 | rating>3；rating>4 | click；long_view |
| 划分 | 既有自然原行序 80/10/10、train-only 预处理 | 同左；tab 0/1/4 映射 d0/d1/d2 |
| epoch / batch | 50 / 40,960，保留尾批 | 同左 |
| steps/epoch；总更新 | 20；1,000 | 49；2,450 |
| Adam lr / betas / eps | .01 / (.9, .999) / 1e-8 | 同左 |
| coupled weight decay | 1e-4 | 1e-5 |
| 参数 EMA $r_{\text{ema}}$ | .9828205985452511 | .995 |
| dtype | 模型 FP32，历史矩/solve FP64 | 同左 |
| Gaussian D0 | $\kappa=.05$；mix=.5 | $\kappa=.1$；mix=.5 |

Gaussian 沿用 EXP083 G0 批/step-key 及其自然质量目标；CCT 历史特征始终为 clean 原始输入。EMA 从初始化复制，每步 Adam 更新后更新，前向不使用 EMA 反馈。无额外 warmup、LR schedule、梯度裁剪或系数裁剪。

## 3. CCT 参数定义与候选

| 参数 | canonical 初值 | 开发范围 / 正式敏感性 | 依据 |
|---|---:|---|---|
| $K$ | 64 | 主开发固定 64；`S01=32`、`S02=128` | 低维协方差稳定求解；测试压缩维度的性能敏感性 |
| $M$ | 256/有效格/步 | 主开发固定 256；`S03=64`、`S04=1024` | 每格事件支持大于 $K$；独立有放回抽样 |
| $\beta_h$ | .99 | `{.90, .97, .99, .995}`；`S05=0` | 覆盖短到长历史半衰期；0 表示仅上一有效事件 |
| $\rho_{\text{ridge}}$ | .01 | `{.001, .01, .1, 1.0}` | 固定正岭正则化，保证 Cholesky 求解稳定 |
| $\alpha$ | .05 | `{0, .0125, .025, .05, .1}` | 普通 PAIR 权重；允许发现 PAIR 本身无益，同时保留非零匹配定义 |
| $\lambda$ | .2 | `{0, .01, .05, .2, 1, 5}` | 覆盖弱到强的历史传输强度 |
| $\gamma$ (`M06`) | 1 | `{0, .1, .25, .5, 1, 2}` | 非负配对重加权集中度，$\gamma=0$ 精确退化回 `C02` |
| $\varepsilon$ (`M06`) | 1e-12 | 固定 | 仅用于 `M06` 分母防零 |
| projection salt | 0 | 固定为 0（5 个训练 seed 已各自派生独立随机投影） | 不额外浪费 20 槽跑冗余 salt |

## 4. 原始 CCT 的分轮开发顺序（最多 84 槽）

每个数据集单独选超参数。每一搜索轮内部，各配置均使用开发 seed 2022、2023 完整训练50轮，再以两条轨迹各自 selected EMA Macro AUC 的算术平均排序（并列按较小作用强度、较短历史、较大岭、字典序 `config_id`）：

1. **PAIR 强度轮（5 配置）**：在 CCT 匹配采样下完整比较 $\alpha$ 五点，两个seed全完成后保存 `alpha_any` 与非零最优 `alpha_positive`。原始 `C05` 和 `C02` 使用 $\alpha^*=\text{alpha\_positive}$。
2. **传输强度轮（6 配置）**：固定 `K=64, M=256, beta_h=.99, rho=.01, alpha*`，完整比较 $\lambda$ 六点，两个seed齐全后冻结最佳非零值供原始 `C05` 使用，并保留零点结果。$\lambda=0$ 只在完整训练身份相同时复用 `C02`。
3. **历史衰减轮（3 配置）**：固定上述已冻结的 $\alpha$ 和选定非零 $\lambda$，完整比较其余三个 $\beta_h$ 值后冻结选择。
4. **岭系数轮（3 配置）**：固定已冻结的 $\alpha,\lambda,\beta_h$，完整比较其余三个 $\rho$ 值后冻结选择。
5. **相邻强度确认轮（最多4配置）**：在前两 $(\beta_h,\rho)$ 候选上，确认最佳非零 $\lambda$ 两侧相邻的非零点；整轮齐全后才冻结最终 $\theta^*$。

按上述已运行全集确定 $\theta^*$；即使 $\lambda=0$ 总体最优，`C05` 仍以非零最优完成五 seed 验证，同时保留 `C00`/`C02` 强对照。共最多 `(5 + 16) × 2 数据 × 2 seed = 84 槽`（去重后更少）。

## 5. 同形状竞争家族的单维强度扫描（最多120开发槽 + 50正式槽）

建立五个 `competitive` 家族，以同一CCT选择结果为起点公平比较 `C05` 原式、`C06`（无 PAIR CCT）、`M03`（历史pair重放）、`M04`（Soft KD）、`M06`（Nonneg Pair）。

- 五家族均固定同一个 $(K,M,\beta_h,\rho,\alpha)$ 形状（`C06` 用 $\alpha=0$），只搜索预注册强度：`C05/C06/M03/M04` 各扫 $\lambda\in\{0,.01,.05,.2,1,5\}$，`M06` 扫 $\gamma\in\{0,.1,.25,.5,1,2\}$。这确保 M03、C05 与其他竞争家族获得同等的一维强度机会。
- 每个家族的6个候选均使用两个开发seed完整跑满50轮，整组完成后一次性排名冻结。上限为 `5×6×2数据×2seed=120` 开发槽；每家族一个winner各跑两数据×五seed，最多 `5×2×5=50` 正式槽。
- λ=0、γ=0及与 matched 完全相同的配置仅当模型初始化、目标、采样/RNG、状态和全部物理训练身份相同才可物理复用。逻辑槽依然分别登记 family、method、role、config、dataset、seed，并通过 `alias_of` 指向所复用的物理 run；数值上退化不自动等于身份相同。
- `M02 (SHUFFLE)`、`M00 (SCALAR_HIST)`、`M01 (CURRENT_FIT)`、`M05/M07/M08`、`H01–H03` 等不做独立搜索，保留 matched 结果。

## 6. Gaussian 组合、修订与跨骨干冻参

- `G00/G01` 直接继承 clean 选出的 CCT/PAIR 参数，无额外搜索；
- `F00/F01` 从已验证有效的组织、传输、聚合选项中取至多 8 种结构，2 开发 seed 完整 50 轮（基础上限 32 槽），冻结后跑五 seed；
- 跨骨干 `X00–X05`（MMoE `batch=1024, lr=.001, WD=0`；HyperGate 沿用 `B01` 冻结配置）直接迁移 M3oE 最终方法超参数，不重新搜网络结构；若最终方法含 Gaussian，增补同骨干 `X06/X07`（Gaussian+PAIR 锚）。

## 7. 发表基线配置与冻结文件

HyperGate (`B01`) 与 AutoIFS (`B02`) 使用 [baselines/source_lock.json](implementation/experiments/cct_20261130_v3/baselines/source_lock.json) 锁定的上游实现和各自冻结配置。HyperGate 缺少官方 yaml 时使用 03 节完整 fallback 配置并明确标记 `RECONSTRUCTION_NOT_EXACT`；该配置固定使用，不设技术HPO触发门或16点候选。需先解决实现接口兼容性，不能靠改变基线配置搜索来消除技术错误。AutoIFS按上游已定义的search→rewind→reuse程序执行，不引入额外搜索维度。

冻结文件依次写入：`DEV_ROSTER.json`、`DEV_RESULTS.json`、`HPO_SELECTION.json`、`MATCHED_CONFIG_FREEZE.json`、`COMPETITIVE_CONFIG_FREEZE.json`、`REFINEMENT_FREEZE.json`、触发跨骨干转移时的 `FINAL_TRANSFER_FREEZE.json`、`VALIDATION_FREEZE.json`、`FINAL_TEST_ROSTER.json`。Runner 拒绝未解析 selector、重复 `slot_id`、冲突物理 `run_id` owner、缺 seed、NaN/负权重配置及 Test 泄漏；若不同逻辑槽具有相同物理身份，则共享该 run 并保留各自槽位。
