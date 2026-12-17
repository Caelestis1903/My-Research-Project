# CODER IMPLEMENTATION REPORT

## 规格对应

| 模块 | 实现 |
| --- | --- |
| `layers.py` | 按 EXP088 schema 顺序拼接字段。MMoE 和 PLE 使用 Xavier uniform 初始化的 16 维类别表与连续投影，保留域字段。STAR 使用正态初始化的类别表和连续标量，域向量进入辅助分支。三者的 OOV 表项均参与学习。 |
| `MMoE/` | 单域成员含一个共享 ReLU 专家池、两个无偏置 softmax 门和两个独立任务塔，按 `t0,t1` 返回 logits。 |
| `PLE/` | 第一层含双任务门与共享门，第二层含双任务门和共享专家。两个任务的损失分别以 `ω₀ × γ^(epoch−1)` 加权，钩子返回总损失、两个未加权 BCE 及两个实际权重。 |
| `STAR/` | 每个三域单任务成员使用域内总体方差、独立 PN 统计缓冲、逐层乘权加偏置和显式域向量辅助路。域私有 PN 仿射、FCN 和域向量各自注册为独立参数。批次迭代器逐域无放回切批，保留尾批，并打乱合并后的批次。 |
| 三个 `config.json` | 分别定义 4、4、2 项有序候选及共同的 `max_epochs=50`、`min_epochs=20`、`patience=10`。三包从各自 JSON 导出 `CONFIG`，并公开 `ROUTING` 和 EXP088 构造接口。 |

公式、结构及第三方实现差异见 [MTL 设计](MTL_DESIGN.md) 和 [STAR 设计](STAR_DESIGN.md)。

## 检查

- `tests/test_mtl.py` 和 `tests/test_star.py` 在 `phase0-3-env` 的 CPU 环境中通过 11 项。覆盖手算专家门与混合、任务梯度、PLE 式 (10)、STAR 两次 PN 更新及其梯度、星形主路和辅助路、单例与尾批、推理重排与内存恢复，以及缺席域已有 Adam 动量时的参数、缓冲区和优化器状态。
- 对 9 个 Python 文件完成 AST 解析，并解析 3 个 JSON 文件，核对共同预算与候选数量。

## 交接

成员路由、联合选点与授权门由共用 runner 的实现与测试覆盖。真实数据读取和正式运行待用户授权。
