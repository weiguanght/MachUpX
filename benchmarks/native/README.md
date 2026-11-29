# MachUpX 局部 Rust 重构与性能优化报告

报告统一使用两位编号、小写英文和下划线命名，按评估及实施顺序排列。`README.md` 作为目录入口。

## 最新已验收实现（不是仅首轮 Rust 接入）

**代码验收基准：`942a5d6` 为扫描版本，`b3b4318` 为已发布的 `v2.8.0`。**
后者的完整 pytest 为 **664 项通过 = 扫描版本 652 项 + 发布打包测试 12 项**；
Rust core 的 7 项测试另计，不能叠加或把跨平台重复执行次数当成新增测试。
[完整现状、阶段提交与发布验证证据](05_release_validation_and_current_status.md)。

Rust 的职责仍是 Jacobian 和尾涡两个组装内核，但**整体重构不止这两个内核**：

| 层次 | 已实施内容 | 默认/接口 |
|---|---|---|
| Rust 数值组装 | Jacobian、尾涡影响矩阵；正式 PyO3 接口 | `backend="auto"`，扩展缺失时使用 Python |
| Python / NumPy / BLAS 求解路径 | 连续 `(3*N, N)` 布局的诱导速度矩阵向量收缩；收敛后跳过最后一次更新；延迟 Jacobian 准备 | `induced_velocity="packed"`、`early_stop=True`、`lazy_jacobian=True` |
| Python / SciPy 翼型查询 | 插值结构缓存、有限差分查询批量化、固定展向索引和权重复用 | `airfoil_cache=True`、`airfoil_batch=True`、`airfoil_span_cache=True` |
| Python 多进程任务吞吐 | 固定几何 Scene/进程池复用；按设计并行、每设计内复用 Scene | `SweepRunner` / `run_design_sweeps`，默认 `workers=1`，显式增加工作进程 |
| 发布与新手安装 | 六个平台/架构实机验证；每包同时包含 Python/Rust wheel、安装器、中文说明和算例 | [v2.8.0 Release](https://github.com/weiguanght/MachUpX/releases/tag/v2.8.0) |

上表的 BLAS、Python/SciPy 缓存和多进程优化**不是新增 Rust 内核**。
各项收益须使用对应轮次的独立对照，不能把首轮加速比或旧测试数量当作上述整体版本的结果。

## 分阶段历史报告

| 阶段 | 报告 | 内容 |
|---|---|---|
| 前期评估 | [00_rust_feasibility_assessment.md](../rust_assessment/00_rust_feasibility_assessment.md) | Python 依赖、热点分析、隔离 Rust 原型和重构可行性 |
| 第一轮 | [01_rust_kernels_and_airfoil_cache.md](01_rust_kernels_and_airfoil_cache.md) | 正式 Rust 内核接入、翼型插值器缓存、正确性与独立性能对照 |
| 第二轮 | [02_solver_layout_and_early_stop.md](02_solver_layout_and_early_stop.md) | 诱导速度数据布局、收敛提前退出及逐项对照 |
| 第三轮 | [03_lazy_jacobian_and_airfoil_queries.md](03_lazy_jacobian_and_airfoil_queries.md) | 延迟 Jacobian、翼型查询合并、展向权重缓存及独立对照 |
| 第四轮 | [04_scene_reuse_and_parallel_sweeps.md](04_scene_reuse_and_parallel_sweeps.md) | 固定几何复用、设计级并行、独立扫描吞吐与启动/内存成本 |
| 发布验收与现状 | [05_release_validation_and_current_status.md](05_release_validation_and_current_status.md) | 完整优化范围、221→387→591→652→664 的测试口径、六平台发布验证与证据 |

各轮报告包含实现说明、验证结果、复现命令和原始数据链接。不同轮次的测量条件与基线以各自报告为准。
编号 00–04 的测试数量和计时是对应阶段的历史记录，保留原值，不追改成后续版本结果。

- [安装、配置与使用说明](../../docs/source/rust_backend.rst)
- [前期原型与实验复现](../rust_assessment/README.md)
- 基准程序：[第一轮](benchmark.py)、[第二轮](solve_optimizations.py)、[第三轮](query_optimizations.py)、[第四轮](sweep_throughput.py)
- 第四轮系统负载中断后的可核验续测：[续测程序](sweep_throughput_resume.py) · [原始结果与中断记录](results/sweep_throughput/summary.json)
