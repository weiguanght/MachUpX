# 发布验收与实现现状：v2.8.0

[报告目录](README.md)

**最近完整验收的代码提交：[`b3b4318`](https://github.com/weiguanght/MachUpX/commit/b3b4318480e18c59bd09275618c7f679185cbbfe)，tag `v2.8.0`。**
本报告同时追溯扫描版本 `942a5d6`。本次补齐文档，不新增数值优化、不重跑性能基准，
也不把历史计时改写成在最新版本或六个平台上的重新测量。

## 1. 完整实施范围

“只有 Jacobian 和尾涡两个 Rust 内核”描述的是 **Rust 迁移边界**，不是整个重构项目的范围。
以下内容在 `942a5d6` 已全部存在，发布版本保留：

| 功能 | 实施层次及行为 | 源码/独立报告 |
|---|---|---|
| Jacobian、尾涡影响矩阵组装 | 两个 Rust float64 内核，经 PyO3/rust-numpy 接入；Python 参考后端保留 | [Rust core](../../rust/machupx-core/src/lib.rs)、[后端适配](../../machupX/_backends.py)、[第一轮](01_rust_kernels_and_airfoil_cache.md) |
| packed 诱导速度收缩 | Python 构造连续 `(3*N, N)` 布局，NumPy `@` 调用 BLAS；不是 Rust 新内核，不是额外 BLAS 多线程 | [布局缓存](../../machupX/_induced_velocity.py)、[第二轮](02_solver_layout_and_early_stop.md) |
| `early_stop` | 残差已满足原阈值时，不再进行最后一次 Jacobian/LU 更新 | [Scene](../../machupX/scene.py)、[第二轮](02_solver_layout_and_early_stop.md) |
| `lazy_jacobian` | 确认需要 Newton 更新后才分配 Jacobian 和准备投影；不跨求解缓存投影 | [Scene](../../machupX/scene.py)、[第三轮](03_lazy_jacobian_and_airfoil_queries.md) |
| `airfoil_cache` | 复用 SciPy 插值结构，不缓存随工况变化的系数结果 | [翼型缓存](../../machupX/_airfoil.py)、[第一轮](01_rust_kernels_and_airfoil_cache.md) |
| `airfoil_batch` | 合并数据库翼型 CL/CLa/CLRe/CLM 查询；保留差分与越界异常语义及参考回退 | [翼型适配](../../machupX/_airfoil.py)、[翼段](../../machupX/wing_segment.py)、[第三轮](03_lazy_jacobian_and_airfoil_queries.md) |
| `airfoil_span_cache` | 只复用固定展向位置的索引/权重；每次仍计算并插值系数 | [翼段](../../machupX/wing_segment.py)、[第三轮](03_lazy_jacobian_and_airfoil_queries.md) |
| `SweepRunner` | 固定几何扫描；每个进程独占并复用 Scene，跨批次保留进程池 | [扫描实现](../../machupX/sweep.py)、[第四轮](04_scene_reuse_and_parallel_sweeps.md) |
| `run_design_sweeps` | 按设计分发任务，每个设计内复用 Scene 扫描工况；没有嵌套进程池 | [扫描实现](../../machupX/sweep.py)、[第四轮](04_scene_reuse_and_parallel_sweeps.md) |

默认使用 `backend="auto"`、`induced_velocity="packed"`，上述五个布尔优化开关均默认启用。
扫描默认 `workers=1`，不是默认开启多进程；并行使用显式 `spawn`，需要 main guard。
每个工况从原始输入重置，不把上一个点的状态或环量当成独立工况的初值。

几何、空气动力学建模、Newton 流程和输入输出仍属于 Python；稠密线性求解仍用 NumPy/LAPACK。
运行依赖仍为 **NumPy、SciPy、matplotlib、numpy-stl、airfoil_db 五项**，pytest 为测试 extra；
`machupx-native` 可选，另要求 NumPy >=1.24 / 常规 CPython >=3.9。

## 2. 测试数量与提交口径

下表为装有扩展时单次全套 pytest 的累计数量，不是把不同配置/平台的重复运行相加：

| 阶段 | 对应实现提交 | 累计 pytest | 历史证据 |
|---|---|---:|---|
| 首轮 Rust 接入、插值缓存 | `96f754a` | 221 | [首轮验收](results/validation.json) |
| 连续布局、收敛提前退出 | `ea21cb9` | 387 | [第二轮验收](results/solve_optimizations/validation/summary.json) |
| 延迟准备、批量查询、展向缓存 | `3c74bcf` | 591 | [第三轮验收](results/query_optimizations/validation.json) |
| Scene 复用与扫描并行 | `942a5d6` | **652** | [第四轮验收](results/sweep_throughput/validation.json) |
| v2.8.0 打包与安装流程 | `b3b4318` | **664 = 652 + 12** | [发布验收记录](results/release_validation.json)、[Linux 完整测试 CI](https://github.com/weiguanght/MachUpX/actions/runs/46214058988/job/141194191471) |

12 项新增测试来自 [打包测试](../../test/release_tests/test_packaging.py)，不代表新增了 12 项数值算法测试。
Rust core **7 项测试另计**；配置矩阵、六平台重复执行和隔离安装检查也不能重复计入 664。
数值对照继续使用各轮原来的断言，没有为了发布而统一放宽误差容限。

因此，**针对 `942a5d6` 应引用 652 项；针对发布版本 `b3b4318` 应引用 664 项。
221 项只能用于首轮历史验收。**

## 3. 发布与跨平台证据

[tag 发布工作流](https://github.com/weiguanght/MachUpX/actions/runs/46214058988) 的 10 个作业全部成功，
工作流验证的提交就是 `b3b4318480e18c59bd09275618c7f679185cbbfe`：

- Linux x86_64 / aarch64、macOS x86_64 / ARM64、Windows x86_64 / ARM64，六种原生 runner 分别编译并运行验证。
- Linux x86_64 跑完整 **664 项**；其他五个平台运行数值/扫描独立测试集，**不是各跑 664 项**。
- 六平台均验证源码树外安装的 wheel，并在带空格的临时路径解压实际包，执行安装器、
  运行算例和独立 Scene / 串行 / 双进程扫描对照。
- Linux CPython 3.9 / 3.14 分别验证纯 Python 回退和同一 `cp39-abi3` wheel；
  不表示验证了所有解释器版本与所有平台的笛卡尔积，也不覆盖 free-threaded / PyPy。
- 每个平台压缩包同时包含 Python 主程序 wheel 和 Rust 扩展 wheel、自动创建虚拟环境的安装器、
  联网下载依赖的流程、中文说明及运行算例。Python-only 包只是可选下载，不需要手工组装。
- [v2.8.0 Release](https://github.com/weiguanght/MachUpX/releases/tag/v2.8.0) 共 11 个分发附件及一个
  `SHA256SUMS`；详细系统/架构和安装限制见 [发布说明](../../docs/releases/v2.8.0.md)。

## 4. 性能结论不能混淆的边界

1. 首轮 N200/400/800 的 2.20 / 2.68 / 3.00 倍只属于首轮匹配基线的 Rust 组合对照，
   不是 packed、翼型查询和多进程全部叠加后的新加速比。
2. 第二轮是在保持语言/缓存相同的前提下比较布局和 early stop；第三轮要区分普通求解、
   不变状态的已收敛 `previous` 初值和改变状态，包含持平与回退场景。
3. 第四轮 N800、128 点的固定几何扫描首批次为逐点新建约 295.5 秒、串行复用 40.1 秒、
   4 进程 16.3 秒。它衡量批量吞吐，不是单个 Rust 内核速度。
4. 第四轮仅完成 **48 次完整首轮 + 12 次反序复测**，96 次原计划没有全部完成。
   4 进程采样峰值 RSS 约 2.2 GiB，小批次并行可能变慢，不能省略负载与内存限制。
5. 对比 `942a5d6` 与 `b3b4318`，业务数值源码及 Rust 内核未变；业务目录仅 CLI 版本横幅变更，
   Rust 目录仅版本元数据变更。第四轮验收中记录的 11 个业务/基准源码 SHA256 均仍匹配。
   这支持保留历史测量的代码归属，**不等于重新测量，也不证明六平台有同样的性能收益**。

新实验应使用新输出目录并记录提交和源码 SHA256；不要覆盖历史 JSON、测试数量或原始计时，
也不要直接相加不同轮次的加速百分比。
