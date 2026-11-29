# 第四轮：Scene 复用与独立扫描并行

[报告目录](README.md)

> 历史阶段：`942a5d6`，本轮累计 **652 项 pytest**。`v2.8.0` 的 `b3b4318` 新增 12 项
> 打包测试后为 664 项；没有新增或重测本轮性能数据。[完整实现与验收现状](05_release_validation_and_current_status.md)。

本轮基于 `d5923ca`，同时实现两种工作流：固定几何的迎角/状态/控制量扫描，
以及多种几何设计各自包含多个工况的扫描。目标是提高批量任务吞吐，数值内核和求解算法沿用第三轮版本。

## 实现与接口

- `SweepRunner(scene_input, workers=1, scene_options=None)`：固定几何；串行时复用一个 Scene，
  并行时每个活跃进程独占一个 Scene。上下文内多次 `solve_forces` 保留进程池和 Scene。
- `run_design_sweeps(designs, workers=1, scene_options=None, solve_options=None)`：以设计为任务单位，
  每个设计构造一次 Scene，在内部串行扫描工况，完成后释放。不同设计并行，没有嵌套进程池；
  该函数返回时关闭进程池，不跨调用缓存设计。
- `SweepError`：保留从零开始的工况索引、设计索引、原异常类型、消息和工作进程 traceback。
  构造、状态设置或求解失败后丢弃相关 Scene，后续任务重新构造。已入队任务可能继续完成。

每个工况的 `states` / `controls` 按飞机名给出补丁，始终与**原始输入**合并，
不继承前一个点的状态或操纵量；所有飞机每点都重置。空工况恢复原始配置。
整批输入先复制并校验，结果按设计/工况输入顺序返回。
对小于原 setter `allclose` 容差的姿态/位置变化，扫描器也会严格失效并刷新几何，
避免复用缓存与全新 Scene 产生差异；原 Scene 的交互式 setter 不作全局修改。

所有点固定使用 `initial_guess="linear"`，不利用上一个点的数值解。
这里“复用后的批次”只指已有进程和 Scene，不能解释为 previous 初值或减少 Newton 更新次数。
几何改型使用设计扫描接口；不会在固定几何 runner 内悄悄修改网格。

并行使用标准库 `ProcessPoolExecutor` 和显式 `spawn`，需要 Python 3.7+、可导入脚本和 main guard。
串行路径不要求输入可 pickle；并行提前拒绝 lambda 等不可序列化对象。
原 Scene 的相对路径语义、后端选择和输出结构保持一致；显式 Rust 后端不会静默回退。
不增加第三方运行依赖，不修改 Rust 源码、收敛判据或 BLAS 线程默认值。

完整调用方式及限制见 [扫描接口文档](../../docs/source/multiprocessing.md)，
可运行示例见 [reusable_sweeps.py](../../examples/reusable_sweeps.py)。

## 正确性与打包验证

全套 **652 项测试通过**，其中本轮新增 **61 项**，没有放宽已有数值断言。
新增测试将每个点与独立新建的 Scene 对照，覆盖：

- Python/Rust、串行/双进程、普通翼型/数据库翼型/双飞机。
- 全部分段及坐标系输出；迎角、侧滑、操纵量、姿态、位置、带单位速度、角速度。
- 工况倒序、遗漏字段恢复、跨批次复用、调用者输入和先前返回值不被修改。
- 小于原 setter 容差的姿态/位置变化及恢复，与独立 Scene 严格对照。
- 每进程一次构造、每设计一次构造、真实 spawn、异常跨进程传输及错误后恢复。
- 空批次、输入路径、无效参数、关闭生命周期、串行可调用几何和并行序列化检查。

力与力矩使用 `atol=1e-10, rtol=0`。sdist/wheel 构建通过；隔离路径安装 wheel 后，
Python/Rust 分别使用双进程验证两类扫描，均与独立 Scene 一致，且没有遗留子进程。
wheel 内 **15 个 Python 源文件与工作区逐字节一致**，运行依赖仍为原来的 **5 项**。
示例还从仓库以外的目录运行，显式内联测试几何引用的翼型数据，避免依赖启动目录。

## 性能测试方法

主矩阵使用 Rust release 后端，所有第三轮默认优化保持启用。
环境为 Intel i5-8259U（4 物理核心/8 逻辑核心）、16 GiB 内存、macOS 13.7.8、Python 3.14.2；
数值库单线程。结果代表本机工作负载，不能外推为任意机器的并行扩展比例。

两类扫描各覆盖 N200、N800 和数据库翼型 N200，总工况数为 16/128。
设计扫描包含四种半展长/后掠角组合，分别每设计 4/32 个工况，并改变迎角和操纵量。
四个方案为逐点新建 `fresh`、串行复用 `reuse`、`parallel2`、`parallel4`。
原计划两轮、方案顺序反转，共 96 个独立驱动进程；因主机负载异常，最终完成首轮 48 项和
**12 项反序复测，总计 60 个有效进程**。不同方案的驱动进程不同时运行；
只有候选方案内部按指定工作进程数并行。

- **首次批次 cold**：包含 Scene 构造、必要的工作进程启动/导入、序列化及求解。
  主驱动自身的包导入不在 cold 内，另保存 `external_process_ms`。
  `fresh` 每点释放 Scene 并执行循环 GC，防止 Scene/Airplane 引用环不断积累大矩阵，回收耗时包含在基线内。
- **复用后批次 warm**：仅固定几何接口在同一个 runner 内再完整运行相同批次，包含状态重置和 IPC；
  不包含池关闭。设计接口不保留跨调用的池，不填造 warm 数据。
- **总耗时 total**：包含 warm（如有）、关闭及部分核验；不能把它当作一个 cold 批次比较。
  `cpu_total_ms` 包含已回收子进程及内存采样辅助进程，也不能用于分摊 cold/warm 的 CPU 时间。
  `external_process_ms` 同样包含 warm（如有），不用于宣称单个批次的命令行端到端加速。
- **内存**：每 0.2 秒用 `ps` 采样驱动及后代的 RSS 之和，包括工作进程和资源追踪器。
  这是采样峰值，可能遗漏短时峰值，共享页也可能重复计数，不是精确分配峰值或独占物理内存。
- **结果**：每个独立进程保存完整返回值的展平键和数据，逐项与同组 fresh 核对，
  分别核对 NaN/正负 Inf 掩码。固定几何还核对每点 Newton 更新次数和 cold/warm 一致性。
  源文件 SHA-256 随记录保存，测试过程中检查源码没有变动。

### 系统干扰与续测

第二轮固定几何 N800/128 组运行期间，系统一分钟 load average 突然升至 **245.46**，
同时观察到模拟器相关进程。停止自己的基准进程，没有终止其他应用。
保留此前已核验的 60 项；异常附近已完成候选和未完成任务保存在
[excluded_runs](results/sweep_throughput/excluded_runs/)。负载短暂回落后开始续测，
但一分钟 load 再次升至 **175** 以上，遂停止完整第二轮，不从中挑选较快计时。
最终保留首轮完整矩阵，以及第二轮开始的 12 项反序复测；N800/128 第二轮不进入主表。

[续测程序](sweep_throughput_resume.py) 重新计算缺失的整个工况组，校验已有输出与源码指纹，
保留已核验项的原始外部进程耗时；不把缓存读取时间当作任务计时。续测期间另存每 30 秒负载快照。
完整 [中止记录](results/sweep_throughput/interruption.json) 和
[负载记录](results/sweep_throughput/load_observations.json) 随原始数据一起保留。

### 首轮完整矩阵：首次批次

本表只取完整的 round 1；单位为秒。4P/串行为 parallel4 相对串行 Scene 复用的加速倍数。

| 工作流 | 模型 | 总点数 | 逐点新建 | 串行复用 | 2 进程 | 4 进程 | 4P/串行 | 进程 RSS MiB（复用/2P/4P） |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | single_N200 | 16 | 5.842 | 0.590 | 1.607 | 1.841 | 0.32× | 122 / 352 / 595 |
| fixed | single_N200 | 128 | 45.528 | 2.863 | 2.641 | 2.147 | 1.33× | 125 / 357 / 600 |
| fixed | single_N800 | 16 | 36.307 | 6.506 | 5.310 | 5.121 | 1.27× | 516 / 1139 / 2170 |
| fixed | single_N800 | 128 | 295.472 | 40.071 | 23.426 | 16.309 | 2.46× | 520 / 1146 / 2178 |
| fixed | database_wing_N200 | 16 | 6.022 | 0.792 | 1.665 | 1.656 | 0.48× | 122 / 351 / 594 |
| fixed | database_wing_N200 | 128 | 53.427 | 4.310 | 3.440 | 2.655 | 1.62× | 124 / 357 / 601 |
| design | single_N200 | 16 | 5.696 | 1.847 | 2.372 | 1.849 | 1.00× | 111 / 351 / 562 |
| design | single_N200 | 128 | 45.944 | 5.322 | 3.891 | 3.290 | 1.62× | 124 / 353 / 597 |
| design | single_N800 | 16 | 38.047 | 15.394 | 9.155 | 6.151 | 2.50× | 516 / 1138 / 2167 |
| design | single_N800 | 128 | 307.635 | 61.789 | 31.015 | 26.856 | 2.30× | 518 / 1142 / 2174 |
| design | database_wing_N200 | 16 | 6.070 | 1.932 | 2.219 | 1.912 | 1.01× | 106 / 318 / 592 |
| design | database_wing_N200 | 128 | 48.999 | 5.586 | 4.009 | 3.287 | 1.70× | 124 / 354 / 596 |

### 首轮固定几何：同池、同 Scene 的复用批次

单位为秒。复用批次包含状态重置/IPC及求解，不包含池关闭；仍使用 linear 初值。RSS 为本次独立进程整个运行的采样峰值。

| 模型 | 点数 | 串行复用 | 2 进程 | 4 进程 | 4P/串行 | RSS（串行/2P/4P MiB） |
|---|---:|---:|---:|---:|---:|---:|
| single_N200 | 16 | 0.322 / 0.154 / 0.094 | 3.44× | 122 / 352 / 595 |
| single_N200 | 128 | 2.487 / 1.204 / 0.672 | 3.70× | 125 / 357 / 600 |
| single_N800 | 16 | 4.873 / 2.239 / 1.383 | 3.52× | 516 / 1139 / 2170 |
| single_N800 | 128 | 37.584 / 18.742 / 12.752 | 2.95× | 520 / 1146 / 2178 |
| database_wing_N200 | 16 | 0.509 / 0.249 / 0.128 | 3.99× | 122 / 351 / 594 |
| database_wing_N200 | 128 | 4.043 / 2.023 / 1.048 | 3.86× | 124 / 357 / 601 |

### 已完成的反序复测（12 项，非完整第二轮）

下面只列有两轮配对的固定几何 N200/N800 组；数字为 round 1 → round 2 的 cold 秒；括号内为 round 2/round 1 耗时比值。所有列均是不同驱动进程。

| 模型 | 点数 | fresh | reuse | parallel2 | parallel4 |
|---|---:|---:|---:|---:|---:|
| single_N200 | 16 | 5.84 → 5.66 (0.97×) | 0.59 → 0.59 (0.99×) | 1.61 → 1.63 (1.01×) | 1.84 → 1.70 (0.92×) |
| single_N200 | 128 | 45.53 → 47.24 (1.04×) | 2.86 → 2.82 (0.99×) | 2.64 → 2.74 (1.04×) | 2.15 → 2.22 (1.03×) |
| single_N800 | 16 | 36.31 → 37.14 (1.02×) | 6.51 → 6.85 (1.05×) | 5.31 → 6.10 (1.15×) | 5.12 → 5.67 (1.11×) |
| single_N800 | 128 | 仅 round 1 | 仅 round 1 | 仅 round 1 | 仅 round 1 |

N200 两轮总体接近；N800/16 的反序复测为 1.02–1.15 倍，只有两个顺序不能区分机器漂移与计时噪声。N800/128 的第二轮运行期间系统负载两次升至 170–245；仅保留供审计，不并入主表，也不据此声称性能变化。

[全体原始数据与续测状态](results/sweep_throughput/summary.json) · [CSV](results/sweep_throughput/summary.csv) · [排除及中止记录](results/sweep_throughput/interruption.json) · [完整负载快照](results/sweep_throughput/load_observations.json)

## 使用建议

先使用 `workers=1` 消除重复构造，再根据真实扫描长度和机器内存选择进程数。
本机串行复用相对逐点新建在固定几何首批扫描获得约 5–17 倍吞吐，
设计级扫描约 3–6 倍；这主要来自避免每点重复构造，不是求解器内核变快。
固定几何的多批扫描应尽量在同一 `with SweepRunner(...)` 内完成，以摊薄启动成本。
多设计扫描把一个设计及其全部工况作为一个任务；可用并行度不超过设计数。
较大的 `chunksize` 能减少任务分发，但短扫描可能因此只用到部分工作进程。

每个工作进程有自己的数值矩阵和翼型数据；不要直接把逻辑核心数当作推荐进程数。
保持底层数值库单线程，避免进程与 BLAS 线程相乘。当前接口默认串行复用，显式选择并行，
没有根据本机少量基准硬编码一个“自动最优”阈值。

输入批次会在内存中物化，适合本轮几十至数百点任务；超大扫描应在父进程分批提交并及时保存结果。
扫描文件输出由父进程负责，避免工作进程写同一文件。涉及修改几何或依赖上一点解的连续求解，
仍应使用专门的 Scene 工作流，不能把独立点扫描的结果解释为连续跟踪解支。

## 独立复现

```sh
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv-bench/cache/matplotlib"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

.venv-bench/bin/python -m pytest -q test \
  --basetemp=.venv-bench/cache/pytest/sweep-full
.venv-bench/bin/python -m build --no-isolation --wheel --sdist \
  --outdir .venv-bench/cache/dist/sweeps
.venv-bench/bin/python -B examples/reusable_sweeps.py --workers 2 --backend auto

# 原计划完整 96 项矩阵；若系统负载不稳定，应分批测量并记录未完成项
.venv-bench/bin/python -B benchmarks/native/sweep_throughput.py

# 从有效的 progress.json 续测缺失项（会重算当前未完成的完整工况组）
.venv-bench/bin/python -B benchmarks/native/sweep_throughput_resume.py
```

[基准程序](sweep_throughput.py) · [完整原始结果](results/sweep_throughput/summary.json)
 · [CSV](results/sweep_throughput/summary.csv) · [验收记录](results/sweep_throughput/validation.json)
