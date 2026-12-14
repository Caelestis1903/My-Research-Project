# 快照独有的 C05 记录

## 快照独有的 C05 记录

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

<a id="c05-repeat-01"></a>
10条新U×50epochs已全部完成；复用C/W/S数值30条，共40条唯一轨迹，配对n=5（2022–2026）。selected EMA U−C AUC：ML−0.000221160，CI[−0.000624936,+0.000182617]、1正4负；KR−0.000235705，CI[−0.007145879,+0.006674468]、4正1负。ML/KR LL差+0.000320050/+0.000576420。结论NO_CONTINUATION_SIGNAL：两套AUC均未达+.003，KR d0t0差−0.007526250未通过−.001保护线。Test仍封闭，无champion。

KR4/5 AUC为正而均值为负：seed2024差−0.009762547必须保留；不删异常seed。U−W KR d0t0 LL方向改善而AUC变差，F3不成立。E50小正AUC与selected负并存。KR较小d0与最小d2反向，ML最小域baseline最好，不能小=难或宣称普遍小升大降。

<a id="c05-repeat-02"></a>
完整报告：[C05 REPORT](../shared/SOURCES.md#s079)；方法、逐seed/cell/stage数值附录、成本及失败恢复见同目录。冻结source55=f716b4e3025621f20d10aae4547379b9adafa69f2824af769f4e01aaef1fe59d。父直接验收500ACK/20模型/95508960字节；C04已丢失模型仍不可用，仅复用数值，不重建。按用户最终指令本轮交付后停止，不开C06；未来实验建议不自动执行。

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

在当前λ=.25、源M3OE/Adam/固定EMA/自然划分/50epoch协议下，CELL-MASS-BCE-025不进入候选继续通道。此为限定协议的失败，不是证明所有cell质量方法无效；KR总体AUC效应仍不确定。不得以挑seed、重选终点、自动加lambda搜索来改写结论。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

证据等级：筛选不通过的协议事实STRONG；总体AUC方向WEAK（CI跨零）；移除类内政策损失KR校准收益STRONG，ML幅度MEDIUM；规模主因WEAK。正式物理17333次返回vs17250有用更新；工程33vs32。缺失terminal的PID2982386成本未知仍null，不能以已知pending求和0推断全历史0。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

C05：U唯一新增arm；ML+KR×5seed×50epochs；DESIGN/IMPLEMENT/独立代码REVIEW/工程及资源REVIEW/RUN/主ANALYZE完成。父RAM验收20选中模型/500ACK，18CSV含28900配对seed及5780汇总。报告与归档进入最终证据复审和发布收尾，交付后停止。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

当前最新候选未通过主筛选，不能用E50正点均值或U_ema−C_online优势替换matched EMA selected主终点。当前验收与发布完成后执行约定停止。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

F2方向未通过：U−S selected EMA task1 LL为ML−.000733901、KR+.000712949；仅cell/task质量不足复现W−S双数据校准方向。F3未通过：KR d0t0 U−W AUC−.004384878而LL−.001922553。长期政策差异包括Adam/EMA/轨迹，不能给出中介贡献比例或普遍必要性。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

最有鉴别力的未来实验：同domain内独立操纵类别率与样本量、固定配对seed和训练预算，并预设baseline难度分层；另以全新独立seed检验KR轨迹分叉。共同U状态中S−C梯度共线但Adam更新不同，需独立消融才能区分历史、耦合WD、eps。以上均为建议，本次不执行C06。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

### C05 CELL-MASS-BCE-025 — 2026-11-18 完整五seed证据

[同一原文段落，见 c05-repeat-01](#c05-repeat-01)

STRONG：U在E1两数据AUC均5/5下降且区间全负；U−W的KR Macro/task1 LL均5/5变差且区间全正。两数据U−W task1均5/5变差，但ML区间跨零，ML幅度证据MEDIUM。W−S task1的原有双数据5/5下降保持。

[同一原文段落，见 c05-repeat-02](#c05-repeat-02)

