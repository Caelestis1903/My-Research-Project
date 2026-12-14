# 证据记录 E001–E078 · 8/9

#### E059 — BASP-A收益预测与动态读取有活动，但未提供独立实用策略收益
- **Observation:** 24正式轨迹，2自然集×2seed；CG−TARGET_MATCH历史E AUC：ML−0.00001955、KR+0.00054782，正向各1/2；Q上μ的留出skill不胜F域常量，soft群组近均匀，CG NULL读取权重约0.99+。部分FIXED_READ状态可检测到来源读依赖。
- **Decision:** 关闭该版本收益μ/关系群组的晋级主张；P2–P5为NOT_TRIGGERED，不是负性能报告。读取价值与完整形成器收益不等价。
- **Strength / Scope:** STRONG记录到的操作状态；MEDIUM条件停线、仅2seed。
- **Source:** [10-28 FINAL_REPORT](../shared/SOURCES.md#s055)；EXP053。

#### E060 — 2025–26 MDMT开源模型强基线在两个自然数据集已有五seed结果
- **Observation:** 30正式训练（M3OE_FIXED1、HyperGate、AutoIFS，ML/KR各五seed）。对M3OE_FIXED1：HyperGate ML/KR Δmacro AUC+0.007379/+0.014412，AutoIFS +0.003551/+0.007308，四组都5/5正。KR AutoIFS Δmacro LL−0.004400（5/5改善）而Δnatural LL+0.006677（5/5恶化）；主要评价域d1占约98.21%，加权反号有算术解释。
- **Decision:** 两者是已完成的实测外部对照，不是仅搜到的名称；HyperGate部分参数UNVERIFIED_PROPOSAL，训练/选点不等于GA31协议、非官方严格复现。
- **Strength / Scope:** STRONG五seed同协议比对及指标算术；WEAK架构纯因果。
- **Source:** [MDMT基线FINAL_REPORT](../shared/SOURCES.md#s056)；EXP054。

#### E061 — 无增强loss统一缩放可改变selected排序与早晚优化轨迹
- **Observation:** GA31-v2四臂、两集×5seed共40训练；ML c=.1−c=1无增强selected test macro AUC+0.003473（4/5），E10−0.004169、E50+0.026978；KR selected−0.006026（1/5）。耦合Adam将相对weight_decay和eps与c耦合。
- **Decision:** 确认ML条件性缩放排序效应与KR反向边界；不是“纯LR减小”或“动态样本权重本身提高AUC”的直接证据。
- **Strength / Scope:** STRONG ML阶段数值，MEDIUM KR版本性反例。
- **Source:** [GA31-v2](../shared/SOURCES.md#s057)；EXP055。

#### E062 — NR-Gauss增强独有增量未过门，ML普通L2与缩放参照接近
- **Observation:** GA31-v2目标域NR-Gauss增量：ML c=1 −0.000267、c=.1 −0.000188；KR c=1 +0.000188（2/5正）、c=.1 −0.004243。KR c=1最差格−0.008536（5/5损害）。GA31-R3在ML采用普通wd1e−4的L2控制，与c=.1缩放基线selected验证AUC差−0.000185、test AUC+0.000197（3/5），LL+0.001519（4/5损害）。
- **Decision:** 停止这版NR-Gauss投入；普通L2是简单强参照，但不宣称完整eps/历史状态代数完全相等。早期10-21 D套件采用不同协议，旧阳性结果仍成立。
- **Strength / Scope:** MEDIUM方法停线，STRONG实测因子对照。
- **Source:** [GA31-v2](../shared/SOURCES.md#s057)、[GA31-R3](../shared/SOURCES.md#s058)；EXP055–EXP056。

#### E063 — 反向配对降低同参数视图方差但不等于比同K IID2更好
- **Observation:** R3同θ反向配对降低条件方差。KR ANTI2−B-KR selected test AUC+0.001202（4/5），LL−0.001709（4/5），但ANTI2−G-IID2 AUC−0.001237；validation相对B仅2/5正、worst平均−0.003056（4/5损害）。ML ANTI2对工作基线−0.000687。
- **Decision:** 保留STRONG方差构造事实及KR局部条件收益；**当前反向配对没有独有selected AUC晋级价值**。
- **Strength / Scope:** STRONG诊断，MEDIUM当前方法选择。
- **Source:** [GA31-R3](../shared/SOURCES.md#s058)；EXP056。

#### E064 — 参数EMA具有明确selected AUC收益，ML LL可能付出代价
- **Observation:** 11-01动量实验中无增强shadow−online，ML selected test AUC+0.004399（5/5，全部30/30 cell×seed正），LL+0.007800（4/5恶化）；KR AUC+0.004616（4/5），LL−0.001225（3/5）。AIGM01调参后的ML AUC+0.003849（5/5，区间[+0.003384,+0.004314]），LL+0.001249（4/5恶化）；KR AUC同为+0.004616。
- **Decision:** **接受固定EMA为当前AUC强参考**；非反馈参数shadow未更改在线Adam，不能混称更新动量公式或LL全面改善；后续同seed重建不作为新人口。
- **Strength / Scope:** STRONG ML排序、MEDIUM KR排序；当前fixed1自然训练人口。
- **Source:** [EMA/SAD REPORT](../shared/SOURCES.md#s059)、[AIGM01](../shared/SOURCES.md#s060)；EXP057–EXP058。

#### E065 — SAD长差分记忆非零且真实改变更新，但未产生实用独有增量
- **Observation:** SAD βδ=.99 A3−普通增强A1 online selected test macro AUC ML−0.000336、KR−0.001554；KR目标域两任务相对A1均5/5下降。差分q/局部实际更新都不为0。βδ=.9 A2与普通Adam在实数代数等价，却可因长期FP32轨迹/选点分离出现差异。
- **Decision:** 停止当前长差分记忆公式独有收益主张，不误判为“差分没有计算”或“所有动量不可用”。
- **Strength / Scope:** STRONG代数/执行，MEDIUM当前版NO_PROMOTION。
- **Source:** [11-01 momentum](../shared/SOURCES.md#s059)；EXP057。

#### E066 — AIGM01再次支持EMA，但Gaussian收益有任务/域交换；创新门仅停于开发
- **Observation:** 56条唯一完整训练，ML Gaussian+EMA−无增强EMA macro AUC+0.000318（2/5），KR +0.001476（3/5），KR macro LL−0.001664（5/5）。KR最大域d1/task0,task1 test AUC分别−0.004654（5/5）/−0.004929（4/5），pooled/traffic均下降；AIG-M动态门q/λ确实非零，但开发两seed未过晋级门，未执行被拒候选五seed正式评价。
- **Decision:** EMA继续作强基线；**KR增强存在真实域任务损害、LL改善与macro增量弱支持并存**；AIG-M版内STOP_AT_DEV而非全预算失败。
- **Strength / Scope:** STRONG KR最大域损害，MEDIUM EMA结果，WEAK创新门独有性。
- **Source:** [AIGM01](../shared/SOURCES.md#s060)；EXP058。

#### E067 — GATS B2任务投影开发阳性未在确认与统一test形成强基线整体收益
- **Observation:** KR B2−A1开发验证mean AUC+0.008183500（2/2），B2−匹配R2+0.006231554；确认n=3对A1 +0.000640287（2/3），合并验证n=5 +0.003657572（4/5）。统一test n=5 B2−A1 macro AUC+0.000005156（3/5）、B2−更强A0固定EMA +0.001481447（仅2/5），pooled/traffic对A0均值负，worst/域任务有损害。
- **Decision:** 已完成实际确认并停止晋级，保留“开发局部有益”的经验事实，不能再用同种子重复包装成新算法稳定成功。
- **Strength / Scope:** STRONG数值/程序记录，MEDIUM停止决策。
- **Source:** [GATS02](../shared/SOURCES.md#s061)；EXP059。

#### E068 — 难度依赖增强、延迟时程与CV→rho当前规则均未过匹配门
- **Observation:** GATS B1在ML/KR不胜A1及已触发匹配R1；B3 delay5不胜固定/随机时程R3；C2以梯度范数CV调rho相对固定EMA或rho均值回放增量很小，未触发确认；EMA早期滞后、后期增益是已知阶段现象，不说明C2成功。
- **Decision:** STOP当前B1、B3、C2设计；没有独立搜索其他所有时程/任务增强规则，未触发阶段不登记为阴性。
- **Strength / Scope:** MEDIUM预注册版本停线，WEAK方法独有价值。
- **Source:** [GATS02](../shared/SOURCES.md#s061)；EXP059。

#### E069 — 教师约束与任务梯度输入视图有真实计算，但未胜固定EMA
- **Observation:** EMA02V2完成36/36正式轨迹、144/144端点，只有开发2seed。ML教师约束字段F1−A0+EMA test宏AUC+0.000358547（2/2）、验证均值−0.000424325，F1−F0 test +0.000969953；KR梯度任务双视图TG/AG−A0+EMA test AUC−0.017173896/−0.017534（两seed负），macro LL分别+0.012519/+0.012365。投影Jacobian秩2、梯度方向cos和扰动记录证明实际执行。
- **Decision:** 停止当前J/F/TG/AG视图版本；F1 ML只是弱条件线索、确认/W1未触发。梯度视图不同不等于真实动量递推被更改。
- **Strength / Scope:** MEDIUM KR版本伤害，WEAK ML F1边际收益；2seed。
- **Source:** [EMA02V2](../shared/SOURCES.md#s062)；EXP060。

#### E070 — EMA_ADAPTIVE A0训练面板方向持续性没有转化为验证动作增量
- **Observation:** 复用20条既有轨迹，0新增训练/Adam/Test。KR-G主面板Fast−Slow方向一致率0.96，验证侧0.60；C_persist的P_B与验证ΔAUC均为负，C_carry相对统一Fast的验证增量约为0，task静态政策退化为统一Fast。
- **Decision:** A0=NO_ACTIONABLE_SIGNAL；A1/B/C未触发。不能写成完整自适应模型Test失败。
- **Strength / Scope:** STRONG（本轮训练面板/动作诊断）；不增加独立seed。
- **Source:** [11/09 EMA_ADAPTIVE](../shared/SOURCES.md#s063)。

#### E071 — PUB-MDMT当前P0/P1/P2原始尺度迁移未胜正常A/F参照
- **Observation:** 70条正式轨迹、五seed；P0/P1/P2相对A的Test Macro AUC均0/5正向，六格均值下降且LogLoss升高。C相对同α G控制有较大差值，但G自身E50宏AUC接近0.5。
- **Decision:** 当前coupled-WD迁移版本不晋级；G退化使C−G不能作为正常性能证据。WD=0后续矩阵未执行。
- **Strength / Scope:** STRONG（当前配置/协议）；不否定其他PUB参数化。
- **Source:** [11/09 PUB-MDMT](../shared/SOURCES.md#s064)。

#### E072 — 固定EMA收益主要由共享参数S承担，N删除效应接近零
- **Observation:** 四条件删除S的晚期验证AUC损失+0.0037572至+0.0043627；删除N为−0.0001632至+0.0001580。S内部EMBED删除损失+0.0018738至+0.0030311，STAR_SKIP次之，EXPERT接近0。
- **Decision:** 当前M3oE fixed1的EMA收益主要定位在共享参数，不能将其归因成专有参数普遍更需要EMA。
- **Strength / Scope:** STRONG（四条件、五seed机制归因）；不自动外推到其他模型。
- **Source:** [11/10 EMA causal attribution](../shared/SOURCES.md#s065)。

#### E073 — recent与old存在正交互，历史预测组合重现部分固定面板排序收益
- **Observation:** 删除recent损失+0.0045636至+0.0049918，删除old损失+0.0007898至+0.0025160；EMBED recent×old交互四条件均正。q_logit/q_probability相对F在固定验证面板提高+0.0006661至+0.0026413 AUC并降低LL。
- **Decision:** 近期历史是主要贡献，较早历史存在组合价值；预测组合是机制解释之一，不是独立Test算法晋级。
- **Strength / Scope:** STRONG（固定面板/窗口归因）；q无独立选点Test。
- **Source:** [11/10 EMA causal attribution](../shared/SOURCES.md#s065)。

#### E074 — Adam坐标预调节影响单步方向收益，不能把结果归结为纯动量
- **Observation:** current-preconditioned同状态同范数干预约+0.0003183至+0.0004076 AUC；momentum_isotropic约−0.0111386至−0.0127663，后者区间均低于0。
- **Decision:** 保留“当前Adam坐标预调节是局部正向作用的重要条件”；单步诊断不等于完整反馈算法。
- **Strength / Scope:** STRONG（当前方向/范数控制）；仅Clean条件触发。
- **Source:** [11/10 EMA causal attribution](../shared/SOURCES.md#s065)。

#### E075 — H1/H2不是当前自适应EMA失败的主解释，H3仅条件性支持
- **Observation:** 机制/rho菜单存在标签侧oracle空间，但可见训练信号未产生可部署动作增量；rho7的static、C_design、C_simple多次退化为单一动作，四条件H2匹配未触发。Gaussian×EMA晚期交互区间跨0。
- **Decision:** 不再扩展同类预测器/动作规则网格；H3仅在当前已测动作空间下条件性支持，不宣称所有自适应空间耗尽。
- **Strength / Scope:** MEDIUM；训练可见信号和动作空间受本轮定义限制。
- **Source:** [11/10 EMA causal attribution](../shared/SOURCES.md#s065)。

#### E076 — A_MATCH单步方向反馈在六轮训练中使F受损
- **Observation:** ML alpha=.5/1.0的F验证ΔAUC为−0.00064031/−0.00177519；KR为−0.00254234/−0.00085929。RAW、完整A续训与AB未触发。
- **Decision:** 停止当前A_MATCH反馈版本；不把未触发分支记为阴性，也不外推为全部方向反馈无效。
- **Strength / Scope:** STRONG（本轮强度、启动点和六轮窗口）。
- **Source:** [11/11 EMA_NEXT](../shared/SOURCES.md#s066)。

#### E077 — 两态B的Test增量表现为数据集/指标条件性结果
- **Observation:** ML两态B−F Test ΔAUC +0.00003113/+0.00009666，区间跨0；LogLoss −0.00375756/−0.00271183，区间低于0。KR B_SHARED−F为−0.00013886/−0.00169040；KR Clean两态B_H277诊断+0.00069911、5/5正向，95%区间下界−0.00000416。
- **Decision:** ML主要保留LogLoss收益；KR H277只保留为中等强度候选。正式发表模型比较中ML通过三基线，KR B_SHARED未通过HyperGate/AutoIFS。
- **Strength / Scope:** STRONG（ML LogLoss和正式基线裁定）；MEDIUM（KR H277小幅诊断AUC）。
- **Source:** [11/11 EMA_NEXT](../shared/SOURCES.md#s066)。

