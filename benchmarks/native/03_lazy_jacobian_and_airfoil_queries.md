# 第三轮：延迟 Jacobian 准备与翼型系数查询优化

[报告目录](README.md)

> 历史阶段：`3c74bcf`，本轮累计 591 项 pytest。扫描版本为 652 项，发布版本为 664 项；
> 本文保留第三轮对照条件和原始数据。[完整实现与验收现状](05_release_validation_and_current_status.md)。

本轮基于 `ea21cb9`，实现三个独立开关：`lazy_jacobian`、`airfoil_batch`、`airfoil_span_cache`。
三个开关默认启用，构造参数优先于同名 `solver` JSON 配置；可以逐项关闭对照。
保留 `auto`/Python/Rust 后端选择，不新增运行依赖，不修改 Rust 内核或原生 API，无需重建 Rust 扩展。

## 实现与数值约定

- **延迟准备**：先计算残差，确认需要 Newton 更新后才分配 J、投影影响矩阵。
  一次非线性求解只准备一次；不跨求解缓存投影。`early_stop=False` 保持原来的提前准备顺序和最终更新。
  只对已经收敛的初值跳过准备，不改变收敛阈值、松弛系数或迭代上限。
- **查询批量化**：把每个数据库翼型切片的 CL/CLa/CLRe/CLM 查询合并为一次 SciPy 插值调用。
  CLa/CLRe 保持中央差分，CLM 保持前向差分；先在原参数 dtype 上扰动，再按原方式转换、归一化。
  导数缺参使用原导数默认值，不能用数据库中心默认值替换。不缓存任何状态相关的系数值。
- **参考路径**：线性、functional、poly_fit、关闭插值缓存、自定义 getter、不支持的查询形状、严格浮点配置、
  非有限/极端输入或越界批次均保持原查询流程。失败时整个翼段按原来的系数优先顺序重算，
  避免先报告另一个翼型的 CL 错误而遮蔽原来的 CLa 错误。异常参数、局部索引和单翼型诊断输出保持原路径。
- **静态展向权重**：只缓存固定控制点的索引和权重，系数仍每次按原公式插值。
  保留原 `searchsorted` 边界语义、左/右翼顺序和无效查询的异常。替换数组或重新初始化几何/翼型分布自动失效；
  私有位置数组的原位修改需要调用 `segment.invalidate_airfoil_span_cache()`。
- **可观测性**：`solver_info` 增加三个开关和累计 `jacobian_preparations`；
  `segment.coefficient_info` 返回批量调用/参考回退次数、权重构建/命中次数。均为只读含义的信息快照。

保留 Jacobian 和投影中原有的 `P[j]`、`dl[j]`、`chord[j]` 广播。
本轮没有采用分组投影、展开式投影、额外 BLAS 线程或重新实现 LAPACK。
新增批次与权重都是随控制点规模线性增长的存储，不增加持久的 N×N 矩阵缓存。

## 正确性验收

- 全套 **591 项通过**（之前 387 项，本轮新增 204 项），没有放宽既有数值断言。
- 原有 **63 项在 16 组配置中全部通过**，共 1008 项，包括真实 CLI。
  Python/Rust 分别覆盖 baseline、仅延迟、仅批量、仅权重、两项翼型优化、全部组合；
  另覆盖 `rust_jacobian`/`rust_trailing`/`auto` 默认组合和 Python 完整旧路径。
- Rust core **7 项 release 测试通过**，Clippy `--all-targets -- -D warnings` 通过。
- Python sdist/wheel 构建通过；wheel 中四个业务文件与源码逐字节一致。
  使用隔离导入路径验证 wheel 的单机、数据库翼型 Python/Rust 数值对照通过；运行依赖仍为原来的 5 项。
- 新增测试覆盖一至五维数据库、自由度顺序、缺失导数、标量/向量/strided/float32、显式差分步长、
  导数默认参数、错误索引与首个错误顺序、严格浮点模式、自定义 getter、重新导入及类型切换、
  几何与权重失效、状态/控制变更、四种速度选项、其他求解器、未收敛异常和真实 CLI。

环量、全部力与力矩使用 `atol=1e-10, rtol=0`；NaN/正负 Inf 掩码分别核对。
插值与差分单元测试直接比较未修改的上游 airfoil_db；展向权重比较冻结的原公式。

[验收记录](results/query_optimizations/validation.json) · [16 组回归命令与结果](results/query_optimizations/regressions/summary.json)

## 性能测量

环境为 Intel i5-8259U、macOS 13.7.8 x86_64、Python 3.14.2、NumPy 2.5.5、SciPy 1.18.1、Rust 1.95.0。
float64、Rust release、数值库单线程；相同收敛阈值及松弛系数，构造/导入/编译不计入求解计时。

**收益集中在已收敛初值和数据库查询，普通线性翼型的完整求解不保证加速。**
三个开关默认启用；以下同时保留单项效果、无收益和变慢的场景。

### 主矩阵：全部组合与上一轮正式版本

84 个独立进程，预热 2 次、测量 7 次。每格为「baseline → all（耗时降低比例）」；
单位 ms，负比例表示变慢。完整六种候选、CPU 时间和原始样本见链接数据。

| 后端 | 场景 | linear 初值 | 不变状态 previous，零更新 | 改变状态 previous |
|---|---|---:|---:|---:|
| rust | single_N100 | 9.017 → 9.457 (-4.9%) | 2.981 → 2.763 (+7.3%) | 10.558 → 10.945 (-3.7%) |
| rust | single_N200 | 18.538 → 18.081 (+2.5%) | 6.008 → 3.623 (+39.7%) | 21.537 → 21.363 (+0.8%) |
| rust | single_N400 | 57.272 → 60.577 (-5.8%) | 16.609 → 8.925 (+46.3%) | 57.762 → 65.474 (-13.4%) |
| rust | single_N800 | 252.852 → 275.702 (-9.0%) | 64.636 → 28.478 (+55.9%) | 268.807 → 298.204 (-10.9%) |
| rust | two_aircraft_N400 | 65.024 → 64.334 (+1.1%) | 18.989 → 9.608 (+49.4%) | 92.752 → 90.565 (+2.4%) |
| rust | flying_wing | 19.267 → 19.890 (-3.2%) | 5.045 → 3.102 (+38.5%) | 23.902 → 22.971 (+3.9%) |
| rust | database_wing_N200 | 37.309 → 29.601 (+20.7%) | 9.279 → 5.999 (+35.3%) | 40.468 → 32.039 (+20.8%) |
| python | single_N100 | 16.480 → 17.674 (-7.2%) | 4.199 → 3.402 (+19.0%) | 20.286 → 21.541 (-6.2%) |
| python | single_N200 | 45.236 → 46.657 (-3.1%) | 9.491 → 7.223 (+23.9%) | 54.097 → 53.176 (+1.7%) |
| python | single_N400 | 174.057 → 159.235 (+8.5%) | 33.744 → 23.102 (+31.5%) | 199.934 → 182.042 (+8.9%) |
| python | single_N800 | 806.476 → 840.113 (-4.2%) | 167.207 → 118.825 (+28.9%) | 909.087 → 915.569 (-0.7%) |
| python | two_aircraft_N400 | 182.886 → 184.038 (-0.6%) | 35.229 → 30.579 (+13.2%) | 310.115 → 278.999 (+10.0%) |
| python | flying_wing | 47.918 → 50.788 (-6.0%) | 7.984 → 6.501 (+18.6%) | 59.996 → 59.063 (+1.6%) |
| python | database_wing_N200 | 61.942 → 56.252 (+9.2%) | 12.561 → 9.096 (+27.6%) | 67.506 → 60.027 (+11.1%) |

### 重点复测与系统负载

六候选两轮顺序反转复测（24 个进程，每轮预热 3 次、测量 11 次）遇到明显系统负载波动。
例如 N800 的 all 普通求解中位数为 396.912/324.667 ms，而对应 baseline 为 263.000/258.487 ms；
数据库仅批量查询的一轮微基准也从通常约 0.94 ms 升至 13.55 ms。
同期观测到 Spotlight `mds_stores` 占用超过两个 CPU 核心，系统 load average 明显升高。
这些异常样本没有删除，不能可靠地把这一轮的端到端变化归因于代码。

为缩短配置之间的时间间隔，另做 baseline/all 三轮相邻进程对照，第二轮反转顺序，
每轮仍预热 3 次、测量 11 次。下表将三轮 **33 个原始样本合并后取中位数**；
每个进程仍独立构造 Scene，计时进程不并行。它能减少时间漂移影响，不能消除目标机器的环境差异。

| 场景 | 阶段 | baseline ms | all ms | 耗时降低 | baseline/all CPU ms |
|---|---|---:|---:|---:|---:|
| single_N800 | linear | 256.469 | 255.310 | 0.45% | 254.929 / 253.498 |
| single_N800 | previous | 65.790 | 26.721 | 59.38% | 65.258 / 26.662 |
| single_N800 | changed | 274.097 | 271.428 | 0.97% | 271.910 / 269.378 |
| database_wing_N200 | linear | 34.522 | 29.593 | 14.28% | 34.284 / 29.263 |
| database_wing_N200 | previous | 8.763 | 5.714 | 34.79% | 8.708 / 5.698 |
| database_wing_N200 | changed | 35.368 | 28.874 | 18.36% | 35.180 / 28.761 |

N800 的 linear/changed 改善约 0.5%/1.0%，应视为基本持平；零迭代 previous 的约 59% 收益来自跳过整次准备。
改变状态时仍需要原来的 Jacobian 准备和 Newton 更新，不能套用零迭代收益。
数据库算例的 linear/changed 约 14%/18% 改善与减少插值调用一致。
主矩阵 Rust N400 changed 仍测得 13.4% 回退，小网格也有回退；本轮不声称所有求解都加速，
部署时应按实际工作负载使用独立开关复测。

### 各项查询优化单独效果

数据库 N200、Rust、主矩阵 `_get_section_lift` 微基准；每个样本内部循环 20 次后折算单次耗时。

| 配置 | 查询 ms | 相对 baseline 耗时降低 |
|---|---:|---:|
| baseline | 1.3867 | 0.0% |
| lazy_only | 1.3474 | 2.8% |
| batch_only | 0.9455 | 31.8% |
| span_only | 1.2556 | 9.5% |
| airfoil_both | 0.8148 | 41.2% |
| all | 0.8921 | 35.7% |

三轮相邻对照的查询合并中位数为 1.2934 → 0.8178 ms，降低 36.8%。
微基准只解释局部查询成本；它不能替代整次求解的性能结果，各项比例也不能相加。

### 数值一致性与内存

全部 **120 个独立进程 / 360 组阶段对比**通过，另外与上一轮归档结果进行了 **24 次对照**。
各新配置与同后端 baseline 的环量、力及力矩最大差值均为 **0**；
跨 Python/Rust 最大差值分别为 **8.88e-15 / 3.55e-15**。
每次求解的 Newton 更新次数一致；零迭代 previous 的准备次数从 1 降至 0，其他阶段仍为 1。

三轮相邻对照的进程峰值 RSS：N800 baseline/all 均约 **515.3 MiB**，数据库均约 **122 MiB**。
这是包含解释器、依赖、流场矩阵和各阶段的进程峰值，不能解释为单项优化的精确分配量；
没有测出显著的进程峰值差异。本轮仍不保存额外的持久 N×N 投影矩阵。

[主矩阵 JSON](results/query_optimizations/summary.json) · [CSV](results/query_optimizations/summary.csv)
 · [两轮六候选复测](results/query_optimizations/refined/summary.json)
 · [三轮相邻对照](results/query_optimizations/paired/summary.json)
 · [原始样本汇总方法与结果](results/query_optimizations/analysis.json)
 · [负载观测](results/query_optimizations/load_observation.json)

## 独立复现

所有计时使用正式 Scene 参数，不加载旧实验的运行时源码替换。
每个算例/后端/候选在独立进程中测量；单线程，计时进程不并行。
三种阶段分别测量：linear 初值；状态完全不变且已经收敛的 previous 初值；
交替改变完整状态后使用 previous 初值（包含公开状态 setter 的时间）。
数据库算例另测 `_get_section_lift`，每个样本循环 20 次，报告每次耗时；它不计入整次求解时间。

```sh
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv-bench/cache/matplotlib"
export TMPDIR="$PWD/.venv-bench/cache/tmp"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

.venv-bench/bin/python -m pytest -q test \
  --basetemp=.venv-bench/cache/pytest/query-full

# 主矩阵：七种算例 × Python/Rust × 六个候选，预热 2 次，测量 7 次
.venv-bench/bin/python -B benchmarks/native/query_optimizations.py \
  --rounds 1 --repeat 7 --warmup 2

# 重点复测：两轮顺序反转，每轮预热 3 次，测量 11 次
.venv-bench/bin/python -B benchmarks/native/query_optimizations.py \
  --cases single_N800 database_wing_N200 --backends rust \
  --rounds 2 --repeat 11 --warmup 3 \
  --output benchmarks/native/results/query_optimizations/refined

# 缩短配置间隔：三轮 baseline/all 相邻独立进程对照，第二轮顺序反转
.venv-bench/bin/python -B benchmarks/native/query_optimizations.py \
  --cases single_N800 database_wing_N200 --backends rust --variants baseline all \
  --rounds 3 --repeat 11 --warmup 3 \
  --output benchmarks/native/results/query_optimizations/paired

# 使用原有断言测试某个独立配置；其余参数同理替换
.venv-bench/bin/python -m pytest -q \
  test/airplane_tests test/main_tests test/scene_tests test/wing_segment_tests \
  --numerical-backend=rust --airfoil-cache=on --induced-velocity=packed --early-stop=on \
  --lazy-jacobian=off --airfoil-batch=on --airfoil-span-cache=off \
  --basetemp=.venv-bench/cache/pytest/query-rust-batch
```

前两轮基准脚本显式关闭本轮三个开关，保留历史基准含义。
本轮 baseline 固定 `airfoil_cache=True, induced_velocity="packed", early_stop=True`，只关闭本轮三个开关。
各项百分比不能相加，零迭代 previous 的收益不能用于声称任意改变状态后的热启动收益。

[基准程序](query_optimizations.py) · [实现与配置文档](../../docs/source/rust_backend.rst)
