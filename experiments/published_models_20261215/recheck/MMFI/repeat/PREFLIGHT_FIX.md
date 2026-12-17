# CODER IMPLEMENTATION REPORT · MMFI 诊断入口修正

## 修改

- `load_train` 对完整的 `features` 映射按键排序并紧凑编码为 JSON，校验固定的 SHA-256。缓存 manifest 与两个正式尝试的 `POPULATION.json` 均匹配该摘要。特征校验先于 Train 数组读取与 `Packed` 构造。[代码](probe.py#L43)
- `execute` 先获取共享 GPU1 启动锁并完成 launcher 准入，再加载、校验和打包 Train 缓存，随后初始化 CUDA。锁繁忙或准入拒绝时返回状态码 75。[代码](probe.py#L482)

## 检查

- 指定 Python 环境下通过语法编译。合成 Train 数组通过固定映射校验和打包。仅交换元数据的前两列时，入口在读取数组前拒绝该映射。
- 临时文件锁和模拟资源采样验证了锁繁忙、准入拒绝和准入通过三个分支。前两项直接返回 75。准入通过后，Train 加载先于 CUDA 设备入口，且两处均持有同一把锁。

独立复核通过后，由 runner 核验真实 CUDA 重放、现场准入和 PID 驻留。
