# 稳定事实 SF001–SF056 及后续记录 · 2/3

#### SF022 — N18/N19实质完成，方法增量仍需强对照
- **Finding:** N18完成六方向有界诊断/冻结头；N19完成328正式网络训练与冻结测试，未建立稳定足够强的独立新方法贡献。DATA-BLOCKED/NO_GO仅限各自候选。
- **Evidence IDs:** E044–E045；[N18](../shared/SOURCES.md#s044)、[N19](../shared/SOURCES.md#s045)。
- **Strength:** STRONG执行，MEDIUM条件反例，WEAK通用方法化。

#### SF023 — 共享乘性路径数值中性不等于所有模型共享无效
- **Finding:** CM19 KR fixed M3oE某输入乘性路径selected 24/24 cell中和预测不变；双factor正则/局部AdamW干预恢复响应，STAR等独立架构仍活跃，但selected整体泛化收益不稳定。
- **Evidence IDs:** E046–E047；[CM19](../shared/SOURCES.md#s046)。
- **Strength:** STRONG特定路径数值事实，WEAK普遍性能解释。

#### SF024 — D套件有效但动态样本区分的独立增量未证明
- **Finding:** 10-21 ML D−B test宏AUC +0.006303/LL −0.015962、Dconst01−B AUC +0.005676，均4/4有利。D权重趋向0.1下界；Dconst01对D没有通过正式非劣判定，仍保留复制/噪声与总尺度。
- **Evidence IDs:** E050–E051；[D/G报告](../shared/SOURCES.md#s049)。
- **Strength:** STRONG ML套件效果，WEAK动态权重单独因果；legacy_group_sum不可混作Sample/Equal。

#### SF025 — 当前匹配梯度计算路径的τ调幅没有终点宏AUC优势
- **Finding:** G−Gtau0的ML/KR test宏AUC分别−0.003466/−0.006484，均4/4负，但KR置信区间跨0；KR早期validation更快、部分域或pooled方向可不同。
- **Evidence IDs:** E052；[梯度对照](../shared/SOURCES.md#s049)。
- **Strength:** STRONG ML匹配终点，MEDIUM KR方向，WEAK跨模型推论；G−D非纯τ对照。

#### SF026 — 历史收益控制的末轮减损不同于最佳selected改善
- **Finding:** 10-25 v3 KR RHD HB−BASE正式test LL在selected +0.00074075而e50 −0.00875428；各方法自身e50仍差于合法selected。10-24 I1和10-25 v2没有通过各自selected主优势/晋级门。
- **Evidence IDs:** E053–E055；[v3](../shared/SOURCES.md#s052)。
- **Strength:** MEDIUM阶段性实证，不是可部署最佳性能证明。

#### SF027 — 来源可读、需求可预测与特定来源函数值得形成是不同命题
- **Finding:** v3 LPS有部分foreign读益但L4形成未稳定超过简单对照；DFD ML P1需求选择优于常量，KR P1失败，ML完整方法弱于H_DIRECT/ETA_DIRECT。
- **Evidence IDs:** E056–E057；[v3](../shared/SOURCES.md#s052)、[v4](../shared/SOURCES.md#s053)。
- **Strength:** MEDIUM限定观察，WEAK独有形成机制。非零责任不足以证明原型分工。

#### SF028 — 版本性停止、漏导出与尚未训练不能被误记为阴性实验
- **Finding:** NEXT-v2四seed正式50epoch NO_START；DFD P3/P4 NO_START、184预测/12计时完成但外层refitη/μ分组MISSING/MAJOR；最新RCF-v1仅为研究设计。
- **Evidence IDs:** E054、E057；[DFD-v4](../shared/SOURCES.md#s053)、[RCF方案](../shared/SOURCES.md#s095)。
- **Strength:** STRONG执行/资料状态；不能据此否定全部局部/多原型共享思路。

**最新总体判断：** 优化响应、样本重加权和来源内容的条件收益值得研究，已测动态方案暂未建立普适强增量。研究者从未将“小域=困难域”作为成立先验；后期研究应先区分具体机制和强简单基线，而非反复防御性否定同一命题。

#### 2026-11-02 新增有边界的稳定事实 SF029–SF037

#### SF029 — 所测来源关系与BASP-A原型政策尚未胜强目标直接适配
- **Finding:** 10-27 Relation-Basis v2低秩/全关系在两自然数据四seed的冻结Q决策下没有胜TARGET_ONLY，低秩在历史E宏AUC各4/4负；10-28 BASP-A的CG相对TARGET_MATCH不稳定，留出收益μ与NULL读取记录限制当前政策解释。
- **Evidence IDs:** E058–E059；**Strength:** MEDIUM具体版本停线，STRONG所测机制状态；**Boundary:** 保留历史来源读取与局部群体收益问题，不否定整个共享方向。

#### SF030 — HyperGate与AutoIFS已在当前仓库正式五seed比较
- **Finding:** 10-29两自然数据的HyperGate/AutoIFS相对M3OE_FIXED1宏AUC四组配对均5/5改善；KR AutoIFS macro LL改善而natural LL五seed变差。原论文参数完整核实及同训练预算的架构纯比较并未完成。
- **Evidence IDs:** E060；**Strength:** STRONG本协议实测，不能宣称严格论文复现。

#### SF031 — 统一损失缩放在ML可提升selected AUC，简单L2解释必须优先考虑
- **Finding:** GA31无增强ML c=.1相对c=1 selected AUC+0.003473（4/5）、KR相同缩放方向负；ML普通L2对缩放基线的selected验证差较小。耦合Adam同时改变相对wd和eps，早/末训练时钟与selected结果不等价。
- **Evidence IDs:** E061–E062；**Strength:** STRONG ML条件性效应，MEDIUM控制比较；**Boundary:** 不当成旧D动态权重的独立收益。

#### SF032 — 固定参数EMA在当前协议具有可重复排序收益
- **Finding:** ML两组五seed的EMA−online selected AUC分别+0.004399和+0.003849，均5/5正；KR+0.004616、4/5正。ML LogLoss在两组协议中多数seed恶化。EMA是非反馈shadow，不是对在线Adam动量递推的修改。
- **Evidence IDs:** E064；**Strength:** STRONG ML AUC，MEDIUM KR AUC；**Boundary:** 不是LL一致收益、不是独立新时间窗口。

#### SF033 — 当前增强的局部收益不能代替总体/流量与LL保护
- **Finding:** NR-Gauss在GA31未过主门；KR ANTI2对普通基线有条件test增量但不胜同K IID2；KR Gaussian+EMA的LL五seed改善伴随d1两任务AUC多数seed下降、pooled/traffic整体下降。必须保留六格及主指标口径。
- **Evidence IDs:** E062–E063、E066；**Strength:** STRONG某些域损害，MEDIUM独有性停线。

#### SF034 — 非零差分梯度/动态门不自动增加实用排序
- **Finding:** SAD βδ=.99实际修改Adam更新但两集selected宏AUC未胜普通增强A1；βδ=.9与普通Adam实数代数等价仍可能出现FP32长期轨迹差。AIG-M动态注入不为0而只停于开发门。
- **Evidence IDs:** E065–E066；**Strength:** STRONG实现与代数身份，MEDIUM已测性能停线。

#### SF035 — GATS任务投影B2开发收益真实存在，却未形成稳定强基线增量
- **Finding:** KR B2开发两seed在验证对A1/R2正向，保留seed确认均值大幅缩小；统一test五seed对A1宏AUC+0.000005156（3/5），对A0固定EMA只有2/5正。已完成当前阶段且明确不晋级。
- **Evidence IDs:** E067；**Strength:** MEDIUM当前版本NO_PROMOTION；**Boundary:** 保留任务级/验证期条件性观察。

#### SF036 — GATS难度覆盖、延迟增强与CV自适应EMA当前版本未晋级
- **Finding:** B1/B3/C2各在匹配控制或预定门下未建立独有macro增量，确认门未触发的臂不能声称正式阴性。EMA早期滞后/后期提升的阶段性事实并不证明CV→rho的新机制。
- **Evidence IDs:** E068；**Strength:** MEDIUM当前规则停止，WEAK普遍外推。

#### SF037 — EMA02V2任务梯度视图确实产生不同方向，但不是有益融合证据
- **Finding:** 两自然数据各2开发seed、36训练全部完成；ML F1 test对A0+EMA +0.000359（2/2）但验证均值负、幅度不足晋级；KR TG/AG对A0+EMA test宏AUC约−0.0172/−0.0175并伴随LL恶化，两seed一致。梯度探针与实际扰动正常执行。
- **Evidence IDs:** E069；**Strength:** MEDIUM当前KR退化，WEAK ML F1微增量；**Boundary:** 不是新数据确认、也没有改在线动量公式。

#### 2026-11-08 新增稳定事实（SF038–SF048）

#### SF038 — 完整候选组合的总收益不等于新增组件的独立收益
- **Finding:** 11/03五seed补全中，C/H/P01+固定EMA相对普通M3oE online的Macro AUC增量：ML +0.003253/+0.003059/+0.003225，KR +0.003720/+0.005579/+0.008702，六格保护均满足。相对固定EMA的组件增量则不同：ML三候选均未超过EMA；KR P01虽有+0.004086宏增量，但d1t0/d1t1分别−0.001334/−0.001047，未满足逐格保护。
- **Source:** 11/04 Global Summary；[五seed补全报告](../shared/SOURCES.md#s069)。
- **Strength:** STRONG（完整配置总收益）；MEDIUM（组件增量与逐格取舍）。

#### SF039 — 统一AUC选点后的正式发表模型排序已明确
- **Finding:** 在统一自然人口、validation六格Macro AUC最早严格最大值选点的协议下，ML M3oE/HyperGate/AutoIFS Macro AUC为0.775190/0.771412/0.772425，M3oE最高；KR为0.671907/0.682113/0.678597，HyperGate最高。该排序替代旧V-LogLoss选点结果作为当前同协议参照；不同训练协议的绝对值不跨表排名。
- **Source:** [Overnight A+B报告](../shared/SOURCES.md#s070)。
- **Strength:** STRONG（当前协议内排序）；适用范围限于已运行适配版本和本轮协议。

#### SF040 — Gaussian覆盖的收益具有数据集与指标条件性
- **Finding:** ML Gaussian D0 Macro AUC为0.779357，相对M3oE +0.004167且六格保护通过，Macro LogLoss差+0.000931。KR G-D0/G-D2/G-D02 Macro AUC为0.679180/0.677999/0.674604，均未超过HyperGate 0.682113；KR不同覆盖的AUC与LL排序不一致。
- **Source:** [Gaussian覆盖报告](../shared/SOURCES.md#s071)。
- **Strength:** STRONG（所测配置和协议）；不外推为普遍增强规律。

#### SF041 — CP组合未形成相对P01的加性排序优势
- **Finding:** CP fixedEMA的ML/KR Macro AUC为0.777525/0.678168，相对M3oE总增量+0.002335/+0.006261；但相对单独P01分别−0.000890/−0.002441。KR对M3oE的总收益保留，但当前CP组合不替代P01排序方案。
- **Source:** [Overnight A+B报告](../shared/SOURCES.md#s070)。
- **Strength:** MEDIUM（当前2×2组合和协议）。

#### SF042 — 当前方向响应EMA没有超过固定EMA
- **Finding:** AUG_HISTORY中B方向响应确实执行，但D−F selected Test Macro AUC仅ML +0.000000104、KR −0.000004946；没有实用增量。
- **Source:** [AUG_HISTORY报告](../shared/SOURCES.md#s072)。
- **Strength:** MEDIUM（当前方向定义、模型、候选网格和数据协议）。

#### SF043 — 当前路径/分组时间尺度版本未获得selected收益
- **Finding:** AUG_HISTORY的GROUP/GLOBAL时间尺度相对F，ML Macro AUC分别−0.000750/−0.000728，KR分别−0.000175/−0.000213；部分早期验证优势没有转化为selected Test增益。
- **Source:** [AUG_HISTORY报告](../shared/SOURCES.md#s072)。
- **Strength:** MEDIUM（当前实现和候选范围；不否定其他适应性信号）。

#### SF044 — 当前梯度漂移协方差增强没有超过固定EMA
- **Finding:** MovieLens C_MERGED−F selected Test Macro AUC为−0.000667190、LogLoss差+0.000357811、AUC正向seed为0/5；C3_WEAK与旋转控制的均值也未超过F。当前数据不支持真实方向信息具有独立必要性；KuaiRand C为未运行，不记阴性。
- **Source:** [AUG_HISTORY报告](../shared/SOURCES.md#s072)。
- **Strength:** MEDIUM（MovieLens当前候选）；KuaiRand C为NOT_RUN。

#### SF045 — 固定EMA的selected排序收益超过年龄匹配online对照
- **Finding:** EMA_MECHANISM四组F−online selected Test Macro AUC为ML clean +0.003848845、ML Gaussian +0.003856802、KR clean +0.004616399、KR Gaussian +0.007766927；正向seed分别5/5、5/5、4/5、5/5。晚期Validation年龄匹配online对照仍有+0.002993/+0.003153/+0.004503/+0.003746，四项95%区间下界均大于0。早期F存在明显学习滞后，晚期排序变化率下降。
- **Source:** [EMA_MECHANISM最终报告](../shared/SOURCES.md#s073)。
- **Strength:** STRONG（四个已测条件的同轨迹配对和年龄匹配对照）。

#### SF046 — 常驻时间尺度交叉收益目前只在KuaiRand Gaussian条件下成立
- **Finding:** 逐格常驻时间尺度交叉评价：ML clean −0.000047、ML Gaussian −0.000082、KR clean −0.000152、KR Gaussian +0.000375±0.000331（5/5）。这是条件性局部证据，不支持普遍的分组rho策略。
- **Source:** [EMA_MECHANISM最终报告](../shared/SOURCES.md#s073)。
- **Strength:** MEDIUM（单条件局部交叉收益）。

