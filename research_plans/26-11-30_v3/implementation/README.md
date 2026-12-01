# CCT 实验代码

此目录归档 CCT 实验包、正确性检查、发表基线源码锁和监督运行入口。保留必要的原始CCT选参及 `C05/C06/M03/M04/M06` 同形状六点强度搜索；M02仅做最多五个固定锚点的真实梯度比较。没有全轨迹Adam shadow、JVP或Parquet机制导出。

在仓库根目录将代码包还原至实验模块路径：

```bash
cp -a research_plans/26-11-30_v3/implementation/experiments/cct_20261130_v3 experiments/
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.scheduling --help
```

审核通过后用 `python -m experiments.cct_20261130_v3.cli run --plan research_plans/26-11-30_v3 --artifacts artifacts/cct_20261130_v3 --advance --supervised` 顺序推进至S2；默认阶段上限为2，后续可加 `--through-stage 6`。每轮的全部候选和两个开发seed完成后才排序选参。精确相同物理身份允许复用训练轨迹，但保留逻辑family/method/role/config槽和别名映射。运行身份对实际存在的本地训练依赖内容做SHA-256，Git HEAD仅作溯源。HyperGate fallback按冻结配置执行，不触发不存在的技术HPO。协议与执行参数见 [实验入口](../00_README.md) 和 [运行手册](../07_EXECUTION_RUNBOOK.md)。

**执行代理（Codex/GPT）约束**：遵循 [07_EXECUTION_RUNBOOK.md](../07_EXECUTION_RUNBOOK.md) 第 0 节——`check` 冒烟通过后立即运行实验；只对真实复现的报错做最小局部修复；禁止新增防御性校验锁、重型诊断或未注册的实验臂。
