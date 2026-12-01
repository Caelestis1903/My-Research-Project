# CCT 实验代码

此目录归档本次 CCT 实验使用的 Python 包、测试、发表基线源码锁和每卡三进程监督入口。文件保留运行工作树中的原始相对路径和代码字节。

在仓库根目录将代码包还原至实验模块路径。

```bash
cp -a research_plans/26-11-30_v3/implementation/experiments/cct_20261130_v3 experiments/
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.cct_20261130_v3.scheduling --help
```

监督运行使用 `experiments.cct_20261130_v3.scheduling`，参数沿用实验 CLI。恢复现有运行还需要原工作树的审计收据、冻结作业清单、数据缓存和相关 RAM 状态。协议与执行参数见 [实验入口](../00_README.md) 和 [运行手册](../07_EXECUTION_RUNBOOK.md)。
