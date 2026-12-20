# CODER IMPLEMENTATION REPORT — 首次独立审查修复

2026-12-21。对应 `IMPLEMENTATION_REVIEW_INITIAL.md` 的五项阻塞和第六项字段、覆盖修复。批准的 `DESIGN.md` SHA-256 为 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`，基于隔离 worktree HEAD `0906e54ce`。本次改动限于补充实验模块及本报告。

## 实现

| 审查项 | 修复 |
|---|---|
| 1. EXP068 Gaussian | `historical_curve_key` 明确连接曲线历史键 Gaussian/fixed_ema 与登记键 GAUSSIAN_A1/fixed_ema。逐键检查原选点、E10、E50 及完整终止证据。原五种子 Validation CSV 使用标量归档 manifest 固定的 SHA，原新训练轨迹使用 selection_frozen 固定的逐 epoch JSON 和 DONE。逐轮对账汇总与原曲线，并在原完整精度曲线上严格选点。历史 CSV 的 AUC/LL 序列化差异允许绝对误差 1e-15，support 和 epoch/state/trajectory identity 保持精确。局部真实 CSV 检查观察到末位浮点序列化差异，故对账容差限于上述两种浮点指标。 |
| 2. 稀疏参照 | 先认证 EXP068，再处理 R5/7R/R9、S5、A_HISTORY 引用。S5 中 legacy five-seed 行通过 key/model_kind、dataset/seed、原 source result SHA、configuration、selected epoch/state 与 EXP068 trajectory_id/estimator 连接。原 A0/Gaussian 使用相应原50轮训练成本完成记录、resolved_config、原选点/固定端点 CSV、原完整曲线及归档 population identity。A_HISTORY 的适配配置 hash 经原 config 内容与 resolved_config 的原轨迹/config hash 认证，并由 S5 精确轨迹/状态别名绑定 population。EXP080 A21/A22 读取原 result、COMPLETE_VERIFIED、owner-generation、RAM hash metadata 和50轮 Validation，独立核对严格选点与 E50。S5/A_HISTORY 与 EXP068 使用同一实际训练/读出唯一键；角色别名独立保留。R5/7R/R9 完整汇总行逐轮对账 receipt 固定的原 CSV，固定 E10/E50 与对应实际原状态和 cell 指标对账。 |
| 3. R10 MH | 全轮 MH hash 逐 epoch 按 Fast、Slow 的同轮有序 component hash 组合重新计算。各选中读出检查有序 component_roles、component_hashes 和组合/单状态 hash。R10 aggregate Validation CSV 对账原逐 epoch JSON，选点 CSV 对账 receipt 独立读出、指标、组件及 epoch。 |
| 4. Test claim | `baseline_worker.evaluate_test` 接收必须执行的 claim callback；在原 archive/backend/features/arrays、Train population、状态恢复和 state hash 校验成功并完成 Test Packed 构造之后，紧邻原 r.evaluate 前执行。callback 再检查独立授权与 stop 状态并原子独占写入 marker。明确 pre-inference 故障保留 RAM，可技术恢复；已写 marker 的推理不确定故障继续由独立裁定处理。 |
| 5. Test 表 | `test_result_files` 按精确正式 endpoint 文件名认证 roster，接受同 freeze/session 的编号失败凭证，仅认可已有最终成功 result 的 pre-inference 故障或已发布成功结果的后续故障。评分 claim 存在但未发布结果的失败必须保持待裁定。失败记录现在包含 session、inference_claimed、result_published，可追溯恢复状态。 |
| 6. role、support、coverage | R9 frozen reference 优先保留 reference，28个新配置各 seed2022 五读出为 screen；检查140+6 coverage。S5 cell support/positive 认证，并保留完整原端点标量。旧 SOTA 嵌套 cells 投影为六格原 AUC/LL/n/positive/negative 字段，原 native 指标仍在 inventory 中。EXP068 正式110及 E10/E50 220 固定端点逐 key 认证，S5直接参照40、EXP080 20、legacy-SOTA 20、EXP092 40引用计数入覆盖门；R10 35×5×50 与本轮195×3完成/待完成 coverage 入门。13正式、3探索和8逐域触发按设计逐模型/数据/seed/LR/role/域/复用属性比对。 |

用户批准的补充机制仍为 P 且 b=L=C 时从相同初态提高 cap 50，V 全盘点，F 保留原固定端点。原模型与预算调度、数据、源模型代码、主195代码和任务保持原已批准身份。

## 验证

在指定独立项目环境，运行命令如下，所有命令从补充 examples 目录执行。

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_epoch_20261221/examples
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_epoch_20261221 PYTHONPATH=/home/xzf/Code/othermodels/baselines_20261217:/home_new/xzf/va_hat_20261220:/home/xzf/Code/phase0-3 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B ../check_inventory.py
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B ../check_models.py
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B ../check_tables.py
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B -m experiments.va_hat_epoch_20261221.check_ops
/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python -B - <<'PY'
from pathlib import Path
import ast
for path in Path('..').glob('*.py'):
    ast.parse(path.read_text(),filename=str(path))
PY
```

- check_inventory 7/7 PASS，新增 Gaussian 历史键、原 CSV 完整曲线对账（包含末位浮点与错误值拒绝）、R10 组件错序/跨 epoch/错误组合 hash 拒绝；原五项继续通过。
- check_models PASS，16项 canonical archive metadata identity、fit role guard、prefix comparison 和 CPU 合成 state round trip。
- check_tables PASS，新增编号 pre-inference failure 后完整成功、post-claim unresolved 拒绝、成功 result 已发布后的故障恢复、缺失成功 result 拒绝。
- check_ops PASS，新增用合成 payload/mock 原模型恢复与 scorer，恢复准备失败时无 marker、保留 RAM、评分调用数0，恢复后恰一次调用并验证从既有结果恢复不会重复评分。
- 全补充模块 AST 解析 PASS，`git diff --check -- experiments/va_hat_epoch_20261221` PASS。

以下局部真实 Validation/训练元数据检查使用同一环境及 Python `-B -` heredoc；检查仅输出身份、通过/失败与字段差异名，未输出指标或科学比较。最终一次 EXP068 调用限定为 ML2022 的8个 readout/schema 示范，未构建正式 manifest。

```python
from experiments.va_hat_epoch_20261221 import inventory as i
from unittest.mock import patch
x=i.Inventory()
with patch.object(i,"DATASETS",("movielens",)), patch.object(i,"SEEDS",(2022,)), patch.object(i,"EXP068_READOUTS",(("A0","fixed_ema"),("A0","online"),("GAUSSIAN_A1","fixed_ema"),("HYPERGATE","online"),("AUTOIFS","online"),("C_MIX","fixed_ema"),("P01","fixed_ema"),("C_MIX_P01_SERIAL_V1","fixed_ema"))):
    i.historical_exp068(x)
assert not x.errors
for path,arm,readout in ((i.S5,'A00','fixed_ema'),(i.HISTORY,'A00','fixed_ema'),(i.S5,'M3OE_FIXED1_ADAPTED','online'),(i.S5,'HYPERGATE','online'),(i.S5,'A21','fixed_ema')):
    key=('movielens',arm,2022,readout)
    first=i.s5_records(path)[key+('selected',)][0]
    i.sparse_ref(x,'specimen',key,dict(first,source_table=str(path)))
```

这八个 EXP068 样例、五个 sparse linkage 样例均通过。R10 原完整轨迹与 aggregate 源对账的局部验证命令为：

```python
from experiments.va_hat_epoch_20261221 import inventory as i
from pathlib import Path
q=i.P/'research_report'/i.ROUNDS['R10']/'tables'
c=next(i.rows(q/'trajectory_costs.csv'))
k=(c['dataset'],c['arm'],int(c['seed']))
aggregate={(r['readout'],int(r['epoch'])):r for r in i.rows(q/'validation_epochs.csv')
           if r['split']=='validation' and (r['dataset'],r['arm'],int(r['seed']))==k}
x=i.Inventory()
i.fixed_frozen(x,'R10',Path(c['root']),k,('online','ema_fast','ema_slow','ema_teacher','mh_logit'),aggregate)
for row in x.rows:
    ref=next(r for r in i.rows(q/'validation_selected.csv') if r['split']=='validation'
             and (r['dataset'],r['arm'],int(r['seed']),r['readout'])==k+(row['readout'],))
    assert all(i.numeric_metrics(ref).get(key)==v for key,v in i.numeric_metrics(row['validation']).items())
```

该单轨迹50 epoch、五读出整段检查通过。另核对原 R5/7R/R9 各一条 frozen reference 的原 CSV 与 aggregate 首轮字段，指标字段和值一致；原 legacy-SOTA 一个 selected_validation 六格字段投影及表 normalize 成功。原 overnight archive config 中两数据集的 fingerprint 与 canonical S5 population metadata 一致。

## 最终改动文件 SHA-256

```
ba970c20546c0b44ba56696a5d10819bef336516c5703549440a98baa2811a2b  experiments/va_hat_epoch_20261221/inventory.py
cd02dbc3e9d78ebeb5829ce40a350c4a1faccdc201522ae38d71ad288b93e409  experiments/va_hat_epoch_20261221/baseline_worker.py
dd8e24574c5ad2d02ec28484f4f9fbc8ef1f3ed2d436b7360d237958dfec6ac5  experiments/va_hat_epoch_20261221/test_evaluation.py
577b858a1bebbdc3d0cb4ef983f02b3f8fc8ae82ea5f22170c4e4578bda9160a  experiments/va_hat_epoch_20261221/build_tables.py
51f99e5a1abc5b9821dd0e2ae08815599c4f8d2489e19751eafda1260236683d  experiments/va_hat_epoch_20261221/check_inventory.py
5bc1e172837f25a347c4c0538dabc632aef0ef665cc9cd41cfaf51a7ad4d7c7c  experiments/va_hat_epoch_20261221/check_ops.py
e063e7a7ad78c1399016f74ae7fdd6b73069a0d2ec28ef67d8e47a374cdef468  experiments/va_hat_epoch_20261221/check_tables.py
```

## 待独立复审与 RUN 验收

实际全量 CPU inventory、所有原始来源的完整 coverage、主195的最终完成状态、真实 CUDA replay/prefix、实际资源驻留与 RAM readback，以及最终 Test 授权与评分属于之后的独立审查、RUN 阶段。当前只执行上述代码及有限原 Validation/训练元数据检查，未生成正式清点、训练、Test 结果或科学分析，没有读取真实 Test 数组、旧 Test 分数、模型状态文件。提交给新的独立 reviewer 审查实际代码与本报告。
