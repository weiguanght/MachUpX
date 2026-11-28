# MachUpX 局部 Rust 重构与性能优化报告

报告统一使用两位编号、小写英文和下划线命名，按评估及实施顺序排列。`README.md` 作为目录入口。

| 阶段 | 报告 | 内容 |
|---|---|---|
| 前期评估 | [00_rust_feasibility_assessment.md](../rust_assessment/00_rust_feasibility_assessment.md) | Python 依赖、热点分析、隔离 Rust 原型和重构可行性 |
| 第一轮 | [01_rust_kernels_and_airfoil_cache.md](01_rust_kernels_and_airfoil_cache.md) | 正式 Rust 内核接入、翼型插值器缓存、正确性与独立性能对照 |
| 第二轮 | [02_solver_layout_and_early_stop.md](02_solver_layout_and_early_stop.md) | 诱导速度数据布局、收敛提前退出及逐项对照 |
| 第三轮 | [03_lazy_jacobian_and_airfoil_queries.md](03_lazy_jacobian_and_airfoil_queries.md) | 延迟 Jacobian、翼型查询合并、展向权重缓存及独立对照 |
| 第四轮 | [04_scene_reuse_and_parallel_sweeps.md](04_scene_reuse_and_parallel_sweeps.md) | 固定几何复用、设计级并行、独立扫描吞吐与启动/内存成本 |

各轮报告包含实现说明、验证结果、复现命令和原始数据链接。不同轮次的测量条件与基线以各自报告为准。

- [安装、配置与使用说明](../../docs/source/rust_backend.rst)
- [前期原型与实验复现](../rust_assessment/README.md)
- 基准程序：[第一轮](benchmark.py)、[第二轮](solve_optimizations.py)、[第三轮](query_optimizations.py)、[第四轮](sweep_throughput.py)
- 第四轮系统负载中断后的可核验续测：[续测程序](sweep_throughput_resume.py) · [原始结果与中断记录](results/sweep_throughput/summary.json)
