# 12 月 5 日 MDMT 研究决策

[中文方案](ideaspark/phase4/idea.std.zh.md) · [英文方案](ideaspark/phase4/idea.std.en.md) · [英文技术细节](ideaspark/phase4/idea.detail.en.md) · [项目证据](project_evidence.md) · [Train 审计](sources/train_support.md) · [机制检索](sources/mechanism_search.md) · [相关论文](sources/related_papers.md)

[中文 PDF](ideaspark/phase4/idea.std.zh.pdf) · [英文 PDF](ideaspark/phase4/idea.std.en.pdf)

**复核决定：撤销 CGEU 的正式训练优先级。** 保留原方案作为联合反馈分组的设计记录。项目证据核实了联合反馈的构成、共享嵌入及固定 EMA 的历史收益。CGEU 能在数值例中产生不同的更新，但当前证据不足以支持排序收益或 SOTA 竞争力。[项目证据](project_evidence.md) · [修订后复核](ideaspark/phase3_revise/post_revision_audit.json)

- **搜索范围。** 保持 C02 的采样和损失、只修改一张表、限定一次反传，都是本版为控制成本采用的设计选择。KuaiRand 的 `tag` 有 111 个类别。已有证据说明该字段可用且跨域出现，尚未定位它在强基线的错序中贡献了多少。将这些设计选择提前定为边界，压缩了对排序目标、反馈采样和共享表示的探索。
- **排序方向。** 当前批次的类别计数给出一个行方向，CGEU 再沿该方向放大整张表的混合梯度。以两行、一个嵌入维度为例，令正负分差为 $E_A-E_B$，当前两行参数和 Adam 矩均为零。取 $q=(0.5,-0.5)$、$\rho=0.5$、$\eta=4$，C02 的数据梯度 $(1,0.2)$ 会被改为 $(1.4,-0.2)$。在相同学习率 $0.01$ 下，C02 的首步近似维持分差，CGEU 将分差降低约 $0.02$。这是按定义执行的数值反例，说明即使类别方向与这组分差的导数一致，放大混合梯度也可能加重错序。此前仅报告这种风险，仍给出优先训练判断，证据与决定不匹配。
- **重新设计的起点。** 先定位强参照在哪类实际比较上反复排错，以及哪些反馈和特征能区分这些比较。然后让这种信息直接产生纠正错序的排序监督或更新方向，并检验在实际优化器步长下它是否朝改善分差的方向作用。允许改变损失、采样和多张共享表，按预期排序价值和运行成本选择。与 SEvo 的区别用于界定贡献，训练优先级取决于对强参照的排序改进路径。

MovieLens-1M 以 `rating > 3`、`rating > 4` 为两任务。对第一任务，电影 A 的 4 星与 B 的低分可形成 `10→00`，另一用户给 B 评 5 星、A 评低分可形成 `11→00`。若两组加权行差恰为相反数，先汇总会抵消，分组外积仍保留 A、B 的方向。MovieLens 用 `movie_id`（3,662 类），阈值嵌套使 `01` 为空。KuaiRand-Pure 用 `tag`（111 类），任务为 `is_click`、`long_view`，`10` 只点击，`11` 两者皆有，`01` 只长看，共 773 行，按真实标签单独分组。两表各有一行 OOV。[Train 审计](sources/train_support.md)

沿用 C02 格内采样及 BCE+PAIR。每格按两端完整标签分组 $k$，用 $h_r=\sigma(-m_r)$ 加权汇总两端类别行，得 $p_k^+,p_k^-$，其中 $m_r$ 是正例减负例的 logit 差。任一端为 OOV 的对退出汇总。令 $q_k=(p_k^+-p_k^-)/(\|p_k^+\|_2+\|p_k^-\|_2)$（零分母取零），$\rho_k$ 为合格对的 $h_r$ 之和除以原 C02 的有效格数与格内对数之积。反传一次后，以预先固定的 $\eta>0$ 将单表数据梯度 $G$ 改为 $G+\eta\sum_k\rho_k q_k(q_k^\top G)$，再交给 coupled Adam，随后更新参数 EMA。梯度有相关投影且实际步能提高留出配对的正负分差时，排序有改善机会。投影为零时修正消失。核心消融以同 $\eta$ 汇总为每格一个方向，有方向时等迹，修正范数和 Adam 实际步幅仍可不同。格内方向共线且汇总非零时，两算子等价。[方案](ideaspark/phase4/idea.std.zh.md) · [评审](ideaspark/phase3_critique/phase3_critique_output.json)

SEvo 已用相似度图在 Adam 矩估计后混合类别行。本方案在矩估计前使用当批有符号反馈对比。DTH-PU 分组维护多套 Adam 矩后重组自适应更新，CCT 用历史岭拟合修改配对监督，后者已在 Validation 结项 NO-GO。旧 SCALE 表明简单尺度及有效正则也是 AUC 变化的竞争解释。历史 Test 中，Gaussian D0+EMA 在 MovieLens 对最强发表参照为 +.004167，A21 在 KuaiRand 对原采样匹配的 PAIR+Adam+EMA 为 +.004062（5/5），在 MovieLens 为 −.000083。[机制检索](sources/mechanism_search.md) · [项目证据](project_evidence.md)

用 2022–2026 五种子配对比较候选、EXP084 的 C02+EMA 与汇总消融。Clean+EMA、正确随机键的 D0+EMA、C02 采样匹配的 A21 更新及发表模型用于竞争比较。每模型、种子及 Online/EMA 读出各自选 Validation 六格等权 Macro AUC 最早峰值，报告配对差、六格和同轮 LL，按留出配对支持量分解格内 AUC。对同协议最强发表参照，门槛为 ΔMacro AUC ≥ +.003、各格均值差 ≥ −.001，LL 独立裁定。Test 封存至用户明确停止、最终冻结且通过既有选中 RAM 状态核验。[项目证据](project_evidence.md) · [EXP084](https://github.com/Caelestis1903/My-Research-Project/blob/efe0930af24c20e02115b9e5b9112ed52f265cfd/research_reports/cct_20261130_v3_revised/FINAL_REPORT.md)

计算集中在训练阶段的一张嵌入表。先求 $q_k^\top G$，再沿 $q_k$ 分配回各行，沿用一次常规反传和现有 Adam 状态，推理计算量与 C02 相同。每步额外运算为 $O(M+VKD)$，其中 $M$ 是已有配对数，$V$ 是表行数，$K$ 是分组数，$D$ 是嵌入维度。历史 C02 每条 50 轮轨迹平均训练 399.5 秒（MovieLens）和 1,185.8 秒（KuaiRand）。按此基准速度折算，新方法及核心消融各跑两数据、五种子，共计约 4.40 个训练进程小时；评估耗时、实际算子增量和所需基线重跑另计。[EXP084](https://github.com/Caelestis1903/My-Research-Project/blob/efe0930af24c20e02115b9e5b9112ed52f265cfd/research_reports/cct_20261130_v3_revised/FINAL_REPORT.md) · [成本核对](ideaspark/phase4/work/cost_assessment.json)

新颖性判断限于已核对的原文。常规检索期间 Semantic Scholar、OpenAlex 受到限流，OpenReview 返回访问验证；补充 arXiv 检索和作者原文核对找回了 SEvo。复核后的组合检索保留 124 条记录。[文献覆盖](ideaspark/phase0/retrieval_coverage.json) · [相似方法复核](ideaspark/phase3_revise/novelty_reaudit.json)

实现时以[最终定义](ideaspark/phase3_revise/final_candidate.json)为准。中间机制记录保留了修订前的未知类别措辞。定稿已明确，任一端类别未知时，整对退出类别方向与权重统计，仍参与原 C02 损失，验证 AUC 也保留相应样本。[校验记录](ideaspark/phase4/work/render_status.json)
