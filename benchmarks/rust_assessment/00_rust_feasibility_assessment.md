# 前期评估：MachUpX 局部 Rust 重构可行性

> 归档评估：以下结果来自正式重构前的 `9935476`。当前正式实现及新一轮测试结果见 [正式报告](../native/README.md)。本文件保留原始实验结论。

> **不要将本页原型范围当作完整实现现状。** `942a5d6` 已增加 packed BLAS、
> `early_stop`、`lazy_jacobian`、`airfoil_batch`、`airfoil_span_cache` 以及两类扫描 API，
> 全套 652 项通过；`v2.8.0` / `b3b4318` 新增打包测试后为 664 项。
> [完整范围、各轮测试数量及发布证据](../native/05_release_validation_and_current_status.md)。

## 结论

可以局部重构，且已经通过隔离原型验证。推荐保留 Python 的 Scene/Airplane/WingSegment、输入输出、翼型数据库接口、导数与配平流程，用 Rust 替换批量数值内核。本次历史原型中的两个 Rust 内核让常规单机 N=200/400/800 的重复求解分别加速 2.21/2.69/2.71 倍。

不要先重写线性方程求解器。当前线性翼型样例的主要热点是 Jacobian 组装，不是已经调用原生 LAPACK 的 `numpy.linalg.solve`。

数据库翼型有另一个更大的瓶颈：重复构建插值结构。应先缓存原来的 SciPy 插值器，再决定哪些剩余计算需要 Rust。本次缓存实验把现有数据库翼型样例的求解时间从 1560.94 ms 降到 61.74 ms，约 25.3 倍。这是缓存优化的收益，不是 Rust 的收益。

本次未修改业务源码或安装包文件。Rust 内核、数组接口、独立测试和结果均位于 `/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment`。只在测试进程内替换两个数值语句块，不将内存补丁作为正式业务接口。

## 1. 范围和环境

- 工作区：`/Users/hoto/GitHub/MachUpX`。
- 源码提交：`9935476395b205e74612b6dc53d931eb1cad8d5e`。
- 测试环境：`/Users/hoto/GitHub/MachUpX/.venv-bench`。
- CPU：Intel Core i5-8259U，16 GiB 内存，macOS 13.7.8。
- Python 3.14.2；NumPy 2.5.5；SciPy 1.18.1；airfoil_db 1.4.3。
- Rust 1.95.0；release、opt-level=3、thin LTO；没有 native CPU 编译选项和并行库。
- NumPy 使用 OpenBLAS。测量前设置数值库线程数为 1。
- `N` 表示场景的总控制点数，不是输入文件中某一半翼的 `grid.N`。
- 每个场景在独立 Python 进程中运行。性能测量不并行执行。
- 求解使用 `initial_guess="linear"`，收敛阈值 `1e-10`，松弛系数 `0.9`。
- 初始化报告 3 次测量的中位数；重复求解报告预热后 7 次测量的中位数。
- 初始化时间不包含 Python 导入时间。重复求解不包含初始化。
- cProfile 只用于热点归因。下面的耗时表来自未启用 cProfile 的独立测量。

## 2. Python 依赖

该历史提交的 [setup.py](https://github.com/weiguanght/MachUpX/blob/9935476395b205e74612b6dc53d931eb1cad8d5e/setup.py)
声明 6 个直接依赖（当时包含 pytest）。本次原型环境共安装 20 个第三方发行包，不含 pip。
正式重构后 pytest 已移到测试 extra，基础包为 5 项运行依赖；下表是当时的职责与建议，不是最新依赖清单。

| 依赖 | 当前职责 | 局部 Rust 重构后的建议 |
|---|---|---|
| NumPy | 数组、向量运算、稠密线性代数 | 保留，作为 Python/Rust 数组接口 |
| SciPy | 几何积分、插值、fsolve | 保留，先不重写成熟算法 |
| airfoil_db | linear/database/poly_fit/functional 翼型模型 | 保留，数据库查询先优化缓存 |
| matplotlib | 绘图 | MachUpX 可延迟导入；真正可选还需解耦 airfoil_db |
| numpy-stl | STL 导出 | 改为延迟导入后移到导出可选依赖 |
| pytest | 测试 | 移到开发依赖 |

绘图和 STL 目前被主要模块顶层导入，不能只删安装依赖。需要同时调整导入位置。

airfoil_db 同时声明 matplotlib 为依赖，并在模块顶层导入它。只调整 MachUpX 的依赖声明，matplotlib 仍会被安装和加载。真正瘦身需要同步解耦 airfoil_db；这与 Rust 加速是独立改动，不应捆绑实施。

FreeCAD 和 Part 在 STP 导出函数内部导入，是可选 CAD 功能，不属于默认求解依赖。位置见 [wing_segment.py](../../machupX/wing_segment.py) 第 1908–1909 行。

依赖数量不多。迁移难度主要来自 SciPy 的算法职责和 airfoil_db 的多种模型，而不是包的数量。局部 Rust 重构不会消除 NumPy/SciPy/airfoil_db 的运行依赖。

## 3. 首轮 Python 基线与热点归因

此表用于拆分初始化与求解。Rust 加速比使用第 7 节同轮独立 Python 对照，不与首轮耗时混算。

| 场景 | 总控制点 N | 初始化 ms | 重复求解 ms |
|---|---:|---:|---:|
| 常规单机，线性翼型 | 100 | 136.44 | 17.80 |
| 常规单机，线性翼型 | 200 | 264.57 | 46.37 |
| 常规单机，线性翼型 | 400 | 616.91 | 185.70 |
| 常规单机，线性翼型 | 800 | 1815.31 | 865.51 |
| 双机，各 200 个控制点 | 400 | 553.16 | 185.15 |
| 现有飞翼示例 | 180 | 277.25 | 47.41 |
| 现有后掠、展向变化数据库翼型测试 | 200 | 256.40 | 1560.94 |
| 同一数据库场景，缓存插值结构 | 200 | 258.61 | 61.74 |

### 3.1 线性翼型：Jacobian 是第一 Rust 候选

单机 N=200 和 N=800 的 cProfile 归因：

| 阶段 | N=200 | N=800 |
|---|---:|---:|
| 非线性 Jacobian 组装及少量迭代管理 | 57.3% | 62.6% |
| 流动影响及初始翼型参数 | 10.1% | 11.9% |
| 非线性残差 | 17.5% | 6.0% |
| 线性与非线性稠密求解合计 | 8.9% | 17.3% |
| 力与力矩积分 | 4.7% | 0.7% |

Jacobian 的原始 NumPy 代码包含多次 `cross`、`einsum`、广播、临时 N×N 数组和 N×N×3 数组。Rust 可融合这些计算，按行写入一个输出矩阵，减少内存访问和分配。

位置：[scene.py](../../machupX/scene.py) 第 832–917 行；组装主体第 860–893 行。

如果只替换 Jacobian，按当前归因计算的整次求解理论上限约为 2.3–2.7 倍。这个上限不是实际 Rust 测量结果。

### 3.2 数据库翼型：先缓存，再迁移

原版数据库样例中，翼型系数查询约占 96.7% 的求解时间。此时只加速 Jacobian 的收益很小。

调用链：

`Scene._get_section_lift` → `WingSegment._get_control_point_coef` → `airfoil_db.Airfoil` → `scipy.interpolate.griddata`。

外部翼型库每次系数查询都调用 `griddata`。对于本次二维 alpha/Re 数据，它反复建立三角剖分和插值器。CLa、CLRe 等有限差分导数又增加查询次数。

实验只在独立进程内替换查询调用，复用 `LinearNDInterpolator`。使用原来的归一化坐标、原来的线性插值规则和原来的越界异常。不修改安装包文件或业务源码。

结果：

- 同一场景求解：1560.94 ms → 61.74 ms，约 25.3 倍。
- 62 项库内回归测试全部通过。CLI 测试未计入缓存实验，因为它启动未打补丁的新进程；原版 CLI 已在 63 项基线中通过。
- 两个实际数据库分别为 534/497 个二维数据点。
- 每个数据库另测 200 个域内查询点，CL/CD/Cm 最大绝对差均为 0。
- 越界查询的 DatabaseBoundsError 类型与索引一致。

落地时需要明确数据库重载、数据修改和归一化改变后的缓存失效规则。实验使用对象标识检测替换；正式实现应使用数据库版本号。

### 3.3 初始化：重复几何积分也是明确热点

[wing_segment.py](../../machupX/wing_segment.py) 第 932–986 行的 `_get_quarter_chord_loc`，逐查询位置、逐分段调用三次 SciPy quad。

- 常规单机 N=200：初始化 profile 中调用 quad 1860 次。
- 常规单机 N=800：调用 quad 7260 次。
- 飞翼示例：调用 quad 2208 次。

建议先为常量后掠角/上反角建立解析积分快速路径，为重复分段积分建立缓存。任意 Python callable 保留原有路径。然后评估是否迁移 Reid 几何修正循环和坐标变换。

本次 Rust 原型不加速初始化。连续扫迎角、导数和配平应先接入求解内核；不断创建新几何、只求解一次的任务应先优化初始化积分。

### 3.4 内存

Scene 和 Airplane 的唯一底层 NumPy 数组存储：N=100/200/400/800 分别约 5.32/21.01/83.53/333.08 MiB。计算时还有临时数组。

主要存储随 N² 增长。Rust 融合影响矩阵和 Jacobian 运算的价值不仅是减少 Python 调用，也包括减少临时数组及内存带宽需求。

结果文件中的 process_peak_rss 是整个测试进程的峰值，包含重复初始化与 profiling，不是单个 Scene 的常驻内存。

## 4. 推荐实施顺序

### 阶段 A：正式实现数据库缓存（隔离实验已验证）

1. 保留当前 Python 实现作为 reference，不边迁移边调整数学模型。
2. 持久化本次环境版本、输入场景和正确性输出。
3. 将插值缓存正式实现为可独立开关的组件。
4. 以“原版 Python / 缓存 Python / 相同缓存基础上的 Rust”分别测试。

### 阶段 B：正式接入两个 Rust 内核（隔离原型已验证）

1. Jacobian 组装。
2. 尾涡影响矩阵组装。

第二项位置：[scene.py](../../machupX/scene.py) 第 613–634 行。定常束缚涡和连接涡影响位于第 521–541 行，可作为后续初始化内核。

先保留 Python Newton 迭代管理、airfoil_db 查询和 NumPy/LAPACK 求解。不要在每个控制点上进行一次跨语言调用。

### 阶段 C：按剩余 profile 继续

- 冷启动占主导：几何积分快速路径、Reid 几何修正、批量坐标变换。
- 影响矩阵占主导：融合束缚涡、连接涡、尾涡计算。
- 大规模稠密求解成为主导：独立比较现有 LAPACK、Rust faer 或其他同级求解器。
- 不优先迁移 JSON、绘图、CAD 导出、结果字典拼装、低占比的大气查询。

## 5. Rust/Python 边界

- `machupx-core`：纯 Rust 数值 crate，不依赖 Python，可单独 cargo test 和基准测试。
- `machupx-py`：PyO3 + rust-numpy 绑定，使用 maturin 构建。
- Python 保留现有公共接口，通过明确的 backend 选择调用 reference 或 Rust。
- 接口使用 float64 数组和少量显式配置，不把完整 Scene 对象传入 Rust。
- 一次调用处理整个矩阵或整批控制点。避免逐点 FFI。
- 几何不变的数据只在几何版本变化时更新。避免每个 Newton 迭代复制 N×N×3 数据。
- 先做单线程 Rust 对照。Rayon 并行另列结果，双方使用相同线程预算。
- 保留原有广播、索引、求和顺序、修正开关和奇异点规则。尤其要区分尾涡数值截断 `1e-13` 与可配置告警阈值，不能顺手统一。

## 6. 分别独立对比测试

### 6.1 内核正确性

每个内核有自己的输入、Python reference、Rust 实现和结果文件：

- Jacobian：比较完整 J 矩阵。
- 尾涡影响：比较完整 V_ji 和奇异点处理。
- 定常影响：比较 V_ji_const 和对角线处理。
- 诱导速度（后续候选）：比较 v_i。

覆盖线性翼型、数据库翼型、展向变化翼型、后掠、上反角、左右翼、控制面、角速度、双机，以及 use_in_plane/use_total_velocity 等开关。增加零分母、临界截断、非连续数组和 NaN/Inf 掩码测试。

### 6.2 整体正确性

- 原版和 Rust 后端分别跑现有 63 项测试。
- 同一场景比较 gamma、残差、分布、力、力矩、导数和配平结果。
- 保持当前测试精度，不为了通过测试而统一放宽阈值。
- 比较最终残差和迭代次数，避免通过少算迭代制造性能收益。

### 6.3 性能

- 原版 Python、缓存 Python、Rust 每个后端分别运行独立进程。
- 先逐个只替换一个内核，再测组合替换，区分贡献。
- 两层测量：不含绑定的纯内核；包含数组传递、分配和绑定成本的端到端调用。
- Rust 使用 release 编译。双方使用相同 float64、输入、初值、收敛条件和线程数。
- 分开测初始化、固定几何重复求解、状态变化、导数、配平。
- 覆盖 N=100/200/400/800、双机和现有数据库翼型场景。
- 记录原始重复测量、median、p95、峰值内存、最大数值误差和迭代次数。
- 建议接入门槛：目标工作负载的端到端收益明确，原有回归全部通过，小规模场景没有明显回退。不能只凭微基准接入。

## 7. Rust 原型的实际独立对照

### 7.1 分别只替换一个内核，再组合替换

每个场景/后端分别启动一个进程。下面均为相同输入、相同 float64、单线程、相同初值和收敛条件下，预热后 7 次 `solve_forces` 的中位数。初始化与 Python 导入不计入此表。

| 场景 | N | Python ms | 仅 Rust Jacobian ms | 仅 Rust 尾涡 ms | 两项 Rust ms | 组合加速 |
|---|---:|---:|---:|---:|---:|---:|
| 常规单机 | 100 | 15.616 | 10.698 | 15.706 | 10.213 | 1.53× |
| 常规单机 | 200 | 43.429 | 23.610 | 39.283 | 19.637 | 2.21× |
| 常规单机 | 400 | 173.293 | 80.774 | 151.571 | 64.410 | 2.69× |
| 常规单机 | 800 | 783.735 | 378.340 | 684.657 | 289.650 | 2.71× |
| 双机 | 400 | 189.393 | 85.870 | 166.509 | 73.836 | 2.57× |
| 飞翼 | 180 | 47.185 | 24.357 | 43.989 | 21.889 | 2.16× |
| 已缓存数据库翼型 | 200 | 60.985 | 40.916 | 60.325 | 35.604 | 1.71× |

未缓存数据库翼型另外做了两路对照：Python 1570.447 ms，两个 Rust 内核 1543.601 ms，只有 1.02×。缓存 Python 为 60.985 ms；在这个基础上，Rust 再加速 1.71×。因此数据库缓存与 Rust 收益必须分别归因。

判断：

- Jacobian 是主要 Rust 收益来源，适合作为第一个正式接入点。
- 尾涡单独替换通常只增加约 1.1× 收益，但组合后仍明显降低总时间。
- 100 点场景的尾涡单独替换没有显示收益。正式接口应保留独立开关，以目标工作负载确定默认选择。

### 7.2 独立内核微基准

以下 Rust 时间已经包含 Python 校验、连续数组处理、ctypes 调用和输出管理，不只比较 Rust 内部循环。

| 内核 | N | Python ms | Rust ms | 内核加速 |
|---|---:|---:|---:|---:|
| Jacobian | 200 | 2.016 | 0.280 | 7.2× |
| Jacobian | 800 | 46.298 | 3.602 | 12.9× |
| 尾涡影响 | 200 | 3.748 | 0.755 | 5.0× |
| 尾涡影响 | 800 | 97.856 | 14.618 | 6.7× |

同时提供 Rust 内部重复计时，明确排除 Python 验证与外层调用成本。比如 N=200 的 Jacobian：Rust 内部约 0.189 ms，含 Python 接口约 0.280 ms。小规模场景需要关注接口常数开销。

当前原型用 ctypes 以避免增加任何 Python/Cargo 依赖。正式绑定建议 PyO3/rust-numpy，数值 core 的实现可以直接复用。

### 7.3 内存与正确性

- N=800 的单次求解新增分配峰值：Python 88.3 MiB，两个 Rust 内核 39.5 MiB。此值来自 tracemalloc，不是进程 RSS。
- 原有 N² 常驻数组仍保留；本次降低的是运算中的临时数组。
- 30 路独立场景/后端对照中，gamma 和力/力矩最大绝对差均为 0。
- 每个场景的迭代次数与原版相同。最终残差满足原来的 `1e-10` 收敛条件。
- 矩阵测试明确比较 NaN/正负 Inf 掩码；有限值使用 atol=1e-10、rtol=1e-12。
- 端到端 gamma 和力矩对照使用 atol=1e-10、rtol=0。没有修改原有测试断言。

### 7.4 每个后端独立跑完整回归

| 验证对象 | 结果 |
|---|---:|
| 原版 Python | 63/63 |
| 纯 Rust 原生测试，无 Python | 7/7 |
| 单独内核与真实场景新对照测试 | 33/33 |
| 只替换 Rust Jacobian，原有全套测试 | 63/63 |
| 只替换 Rust 尾涡，原有全套测试 | 63/63 |
| 两个 Rust 内核组合，原有全套测试 | 63/63 |
| 缓存 + 两个 Rust 内核，原有全套测试 | 63/63 |
| Rust Clippy，所有 targets，禁止 warnings | 通过 |

四套 Rust 业务回归均包含原有 CLI 测试。显式启动钩子让 CLI 子进程也执行 Rust，调用计数文件提供实际调用证明，不是只在主测试进程中打补丁。

### 7.5 优化后再次 profile：下一步不要继续盲目迁移

对两项 Rust 替换再次做 cProfile，归因结果如下。profile 耗时不用于计算上表加速比。

- 常规单机 N=800：稠密线性求解约 47%，残差约 17%，Rust Jacobian 约 14%，投影等其余非线性计算约 12%。
- 已缓存数据库翼型 N=200：残差约 57%，其中全局翼型查询累计约占求解时间的 49%。

下一阶段应分别测量：

1. 800 点等较大场景的线性求解、诱导速度归约和批量投影。保留 LAPACK 作为对照，不假定 Rust LU 自动更快。
2. 数据库场景中 CL/CLa/CLRe/CLM 的批量查询与插值定位共享。保留原有插值规则和有限差分步长，不同时改成另一种模型。
3. 冷启动场景的解析几何积分与缓存。

[包初始化](../../machupX/__init__.py) 当前强制把数值库线程环境变量设为 1。下一阶段评估并行求解时，应先提供显式线程配置，并让 Python/Rust 使用相同线程预算。

## 8. 现有可复现文件

- [使用与复现说明](README.md)。
- [Rust 核心](src/lib.rs)。
- [独立性能汇总 CSV](results/comparison/summary.csv)。
- [独立性能汇总 JSON](results/comparison/summary.json)。
- [基线脚本](baseline.py)。
- [优化后 profile 脚本](profile_optimized.py)。
- [插值缓存实验](assessment_airfoil_cache.py)。
- [原版 63 项测试结果](results/pytest-python-original.txt)。
- [只替换 Jacobian 的 63 项测试结果](results/pytest-rust_jacobian.txt)。
- [只替换尾涡的 63 项测试结果](results/pytest-rust_trailing.txt)。
- [两项 Rust 组合的 63 项测试结果](results/pytest-rust.txt)。
- [缓存 + Rust 的 63 项测试结果](results/pytest-rust-cached.txt)。
- [缓存额外正确性结果](results/cache-correctness.json)。
- [固定依赖版本](results/requirements-lock.txt)。
- [编译器、BLAS 与输入/源码摘要](results/reproduction-metadata.json)。
- 首轮基线位于 `/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/results/baseline`。
- 独立对照与原始测量位于 `/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/results/comparison`。

示例：

```sh
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend python
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_jacobian
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_trailing
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_both
```

基线脚本按本次源码行号抽取未修改的 NumPy 内核。正式重构应改为显式 reference 模块，避免依赖源码行号。
