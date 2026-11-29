# 第一轮：Rust 数值内核与翼型插值缓存

[报告目录](README.md)

> **历史阶段：`96f754a`，221 项 pytest。** 这里的“两内核”是 Rust 迁移范围，
> 不代表后续整体优化范围或最新测试数量。`942a5d6` 已包含四轮优化和扫描 API，652 项通过；
> `v2.8.0` 发布版本 `b3b4318` 为 664 项。见 [完整实现与验收现状](05_release_validation_and_current_status.md)。

**首轮正式重构已完成。** Jacobian 与尾涡影响矩阵已通过正式 PyO3 接口接入 Scene。翼型插值缓存独立开关。常规单机 N=200/400/800 的重复求解实测加速 **2.20/2.68/3.00 倍**。

默认 `auto`：安装扩展时两个内核用 Rust，未安装时用 NumPy。显式 Rust 模式不回退。几何、残差、Newton 流程、配平、导数和 NumPy/LAPACK 求解保留。

第二轮增加独立的 `induced_velocity="packed"` 和 `early_stop=True`，默认启用。
首轮基准固定关闭这两项，下面的首轮数据保留不变。
第二轮的正式基准使用 [solve_optimizations.py](solve_optimizations.py)，分别对比基线、仅布局、仅提前退出和组合。
[第二轮完整验收与性能结果](02_solver_layout_and_early_stop.md)：全套 387 项通过，80 路独立进程对比；Rust 单机 N200/400/800 的组合耗时降低约 15–16%。

第三轮增加独立的 `lazy_jacobian`、`airfoil_batch`、`airfoil_span_cache`。
前两轮基准显式关闭这三项，历史计时不变。本轮分别测试延迟准备、查询批量、静态权重及组合，
区分普通求解、已收敛的不变状态和改变状态的热启动。
[第三轮实现、验收和性能结果](03_lazy_jacobian_and_airfoil_queries.md)。

第四轮增加 `SweepRunner` / `run_design_sweeps` 的 Scene/进程池复用与独立工况并行，
详见 [第四轮完整报告](04_scene_reuse_and_parallel_sweeps.md)。各轮测试与计时仍按历史阶段分别归属。

## 1. 已实施的接口

| 文件 | 职责 |
|---|---|
| [Scene](../../machupX/scene.py) | 后端/缓存构造参数、JSON 配置、两处矩阵组装接入、`backend_info` |
| [NumPy 内核与输入类型](../../machupX/_numerics.py) | 保留原公式；显式 float64 数组接口；形状、布局与别名检查 |
| [后端选择](../../machupX/_backends.py) | 每个 Scene 独立路由；缺失扩展回退；损坏安装/API 不匹配报错 |
| [翼型缓存](../../machupX/_airfoil.py) | 本地 Airfoil 子类；复用插值器；导入、生成、类型变更自动失效 |
| [Rust core](../../rust/machupx-core/src/lib.rs) | 两个融合 float64 内核；零第三方依赖；禁止 unsafe |
| [PyO3 绑定](../../rust/machupx-python/src/lib.rs) | 二次检查 NumPy 数组；借用检查；释放 GIL；API_VERSION=1 |

生产代码没有 AST 语句替换或 ctypes ABI。未修改已安装的 airfoil_db 源码。
[旧实验](../rust_assessment/README.md) 已归档；旧补丁入口检测到正式接口时直接停止。

以下是包含后续优化开关的发布版本用法，不是 `96f754a` 的原样接口快照：

```python
import machupX as MX

scene = MX.Scene(scene_input, backend="auto", airfoil_cache=True,
                 induced_velocity="packed", early_stop=True,
                 lazy_jacobian=True, airfoil_batch=True, airfoil_span_cache=True)
forces = scene.solve_forces()
print(scene.backend_info)
print(scene.solver_info)

# 独立对照原数值路径
reference = MX.Scene(scene_input, backend="python", airfoil_cache=False,
                     induced_velocity="einsum", early_stop=False,
                     lazy_jacobian=False, airfoil_batch=False, airfoil_span_cache=False)
```

可选模式为 `python`、`rust_jacobian`、`rust_trailing`、`rust`、`auto`。
构造参数优先于同名 `solver` 配置。CLI 直接读取后端、缓存和上述求解优化配置。

[安装与完整使用说明](../../docs/source/rust_backend.rst)

## 2. 首轮正确性验收

- 默认自动收集 **221 项测试全部通过**：原有 63 项 + 新增 158 项。
- 原有 63 项在下列 **7 种配置**中逐组通过。每组都包括真实 CLI 子进程。
- Rust core **7 项 release 测试通过**。Clippy `--all-targets -- -D warnings` 通过。
- 实际卸载扩展后，默认 `auto` 使用 Python；**160 项通过、61 项 Rust 专用测试跳过**。
- 首轮验收结束时扩展已恢复安装，当时 `.venv-bench` 使用正式 release wheel；这不是对后续环境状态的断言。
- Python/扩展分别生成 wheel 和 sdist。扩展 sdist 在项目内另行解包并成功重新构建。

| 原有回归配置 | 结果 |
|---|---:|
| Python，关闭缓存 | 63/63 |
| Python，启用缓存 | 63/63 |
| 仅 Rust Jacobian，关闭缓存 | 63/63 |
| 仅 Rust 尾涡，关闭缓存 | 63/63 |
| 两个 Rust 内核，关闭缓存 | 63/63 |
| 两个 Rust 内核，启用缓存 | 63/63 |
| auto，启用缓存 | 63/63 |

新增测试独立覆盖：

- 冻结的重构前 NumPy 公式；四种速度开关组合；非零 Re/M 导数与变化弦长。
- strided 输入、输出别名、只读输出、错误形状、float32、非原生字节序、空数组。
- 正值分母截断边界；警告阈值独立性；NaN/±Inf 掩码及数值处理。
- 一维/二维/三维数据库；标量/向量/默认参数；有限差分导数；越界异常索引。
- 缓存复用、重新导入、实际上游数据库生成流程、类型切换和显式失效。
- 自动回退、损坏扩展、API 不匹配、参数优先级、不同 Scene 的后端独立性。
- 单机、飞翼、两架飞机、数据库翼型及 CLI 的逐内核对照。

矩阵有限值使用 `atol=1e-10, rtol=1e-12`，NaN/±Inf 掩码逐项一致。
环量、力、力矩使用 `atol=1e-10, rtol=0`。没有放宽原测试断言。

[测试源码](../../test/numerics_tests)
 · [回归与构建日志](results/regressions)
 · [打包检查](results/packaging.json)
 · [最终验收汇总](results/validation.json)

## 3. 正式版本性能

环境：Intel i5-8259U、16 GiB、macOS 13.7.8 x86_64。Python 3.14.2、NumPy 2.5.5、SciPy 1.18.1、airfoil_db 1.4.3、Rust 1.95.0。float64、release、数值库单线程。

每个场景/模式单独启动进程。预热 2 次，测量 7 次，报告中位数。求解使用 `initial_guess="linear"`、收敛阈值 `1e-10`、松弛系数 `0.9`。

**以下是复用 Scene 的重复求解，不包含几何初始化、导入或编译。N 是场景总控制点数。**

### 3.1 分别替换内核

下表均关闭缓存。线性翼型不调用数据库插值，因此不混入缓存收益。

| 场景 | N | Python ms | 仅 Rust J ms | 仅 Rust 尾涡 ms | 两个 Rust 内核 ms | 组合加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 单机 | 100 | 17.163 | 11.016 | 15.190 | 9.309 | 1.84× |
| 单机 | 200 | 44.064 | 21.942 | 40.770 | 20.013 | 2.20× |
| 单机 | 400 | 175.356 | 83.941 | 168.474 | 65.487 | 2.68× |
| 单机 | 800 | 871.846 | 382.988 | 764.983 | 290.215 | 3.00× |
| 两架飞机 | 400 | 190.118 | 89.149 | 177.396 | 71.728 | 2.65× |
| 飞翼 | 180 | 51.324 | 23.921 | 49.766 | 21.185 | 2.42× |

### 3.2 缓存与 Rust 分开归因

数据库翼型 N=200：

| 配置 | 重复求解 ms | 相同缓存状态下的加速比 |
|---|---:|---:|
| Python，无缓存 | 1614.079 | 1.00× |
| 两个 Rust 内核，无缓存 | 1577.820 | 1.02× |
| Python，有缓存 | 63.884 | 1.00× |
| 仅 Rust J，有缓存 | 38.946 | 1.64× |
| 仅 Rust 尾涡，有缓存 | 59.023 | 1.08× |
| 两个 Rust 内核，有缓存 | 36.425 | 1.75× |

**仅缓存带来约 25.27× 收益；缓存之后，Rust 再带来 1.75×。**
两者组合相对原路径约 44.31×。不能把这 44.31× 全部归因于 Rust。

### 3.3 内核独立计时

N=800，包含 Python 适配、输入检查和 PyO3 调用成本：

| 内核 | 正式 NumPy ms | Rust ms | 加速比 |
|---|---:|---:|---:|
| Jacobian 组装 | 44.3595 | 3.4895 | 12.71× |
| 尾涡影响矩阵组装 | 104.7096 | 15.0060 | 6.98× |

保留的残差、投影、LAPACK 和力矩积分仍占求解时间，因此整段求解的加速比低于单独内核。

**30 路独立进程对照的环量、力、力矩最大差值均为 0，迭代次数全部一致。**
每条记录包含请求/实际后端、调用次数、原始样本、迭代次数、缓存构建次数和独立的初始化时间。

[完整 CSV](results/comparison/summary.csv)
 · [版本、源文件 SHA256 与完整汇总](results/comparison/summary.json)

## 4. Python 依赖与适用约定

基础包仍有 **5 项 Python 运行依赖**：NumPy、SciPy、matplotlib、numpy-stl、airfoil_db。
pytest 已移到 `test` extra。Rust 扩展单独分发，只声明 NumPy 运行依赖，不强迫基础包安装 Rust。
matplotlib 仍被 airfoil_db 依赖，本轮没有把绘图链路拆成可选安装。

保留原来的广播轴和公式，包括 Jacobian 中 `dl[j]`、`chord[j]` 的既有行为。模型修正应与语言替换分开测试。

- 正常输入使用 native-endian float64；strided 输入在 Rust 边界按需复制。
- 计算期间不要并发修改同一个 Scene 或同一输入数组。
- `np.seterr` 只控制 NumPy 运算。Rust 返回 IEEE754 结果，不产生 NumPy 浮点告警/异常。
- 私有数据库系数修改后调用 `invalidate_database_cache()`；坐标修改后调用 `set_type("database")` 重算归一化信息。
- `import_database(..., update_type=False)` 保留 airfoil_db 原归一化语义。

本轮没有迁移几何初始化，也没有重新实现 LAPACK。

## 5. 复现

以下命令在执行时所在的源码版本上运行；在发布版本运行完整 pytest 会收集 664 项，
不能将其输出解释为首轮 221 项验收的重跑。首轮精确代码快照以 `96f754a` 为准。

```sh
# 在仓库根目录执行
export CARGO_HOME="$PWD/.venv-bench/cache/cargo"
export TMPDIR="$PWD/.venv-bench/cache/tmp"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.venv-bench/cache/matplotlib"
export PYTHONPATH="$PWD"

# 自动收集的正式测试
.venv-bench/bin/python -m pytest -q test \
  --basetemp=.venv-bench/cache/pytest/default

# 只验证原有回归；替换 mode/cache 可独立运行各组合
.venv-bench/bin/python -m pytest -q \
  test/airplane_tests test/main_tests test/scene_tests test/wing_segment_tests \
  --numerical-backend=rust_jacobian --airfoil-cache=off \
  --basetemp=.venv-bench/cache/pytest/one-mode

cargo test --release --locked --manifest-path rust/Cargo.toml -p machupx-core
cargo clippy --locked --manifest-path rust/Cargo.toml --all-targets -- -D warnings

# 逐进程、逐模式性能对照；需先安装正式 Rust 扩展
.venv-bench/bin/python -B benchmarks/native/benchmark.py --repeat 7 --warmup 2

# 第二轮：分别验证两项求解优化，再验证组合，不混入 BLAS 多线程收益
.venv-bench/bin/python -B benchmarks/native/solve_optimizations.py --repeat 7 --warmup 2

# 第三轮：六种配置独立进程比较，三个初值/状态场景分别报告
.venv-bench/bin/python -B benchmarks/native/query_optimizations.py --rounds 2 --repeat 9 --warmup 3
```

[基准程序](benchmark.py)
使用正式接口，不加载旧实验启动钩子。运行依赖版本与测试/构建结果均保存在本目录；缓存和临时文件位于项目内。
