# MachUpX 隔离 Rust 原型与独立对照

**归档：本目录记录正式重构前、提交 `9935476` 上的隔离实验。原有 AST/ctypes 补丁入口不用于当前业务源码。当前接口、测试和性能结果见 [正式重构](../native/README.md)。**

> 这不是完整实现的最新报告。`942a5d6` 已有 packed BLAS、early stop、lazy Jacobian、
> 翼型批量/展向缓存及 `SweepRunner` / `run_design_sweeps`，累计 652 项 pytest；
> 已发布的 `v2.8.0` / `b3b4318` 为 664 项。[完整现状与版本化验收证据](../native/05_release_validation_and_current_status.md)。

本目录实现两个 float64 Rust 内核，并通过独立进程验证局部替换收益。**不修改 MachUpX 业务源码或安装包文件。**

- Jacobian：替换原版 NumPy 的组装语句，保留 Python Newton 流程和 NumPy/LAPACK 求解。
- 尾涡影响矩阵：替换组装语句，保留尾涡方向计算、修正开关和翼型查询。
- 翼型插值缓存：独立实验开关，不计入 Rust 的语言替换收益。

[完整评估报告](00_rust_feasibility_assessment.md)

已完成：7 项纯 Rust 测试、33 项独立对照测试。只替换 Jacobian、只替换尾涡、组合替换、缓存与 Rust 组合四个模式，分别通过全部 63 项原有回归，均包括 CLI。Clippy 在禁止 warnings 条件下通过。

30 路独立性能对照中，环量和力/力矩最大差均为 0，迭代次数不变。常规单机 200/400/800 点的重复求解，组合加速分别为 2.21/2.69/2.71 倍。

## 文件

| 文件 | 职责 |
|---|---|
| [Rust 核心](src/lib.rs) | 纯 Rust slice 接口、C ABI、原生测试、Rust 内部计时 |
| [Cargo 配置](Cargo.toml) | 零第三方 crate 依赖；release 构建 |
| [数组接口](kernels.py) | ctypes、ABI 校验、float64/shape/alias 校验；连续输入不复制 |
| [运行时替换](runtime_patch.py) | 仅在内存中替换两个数值语句块；源码边界改变时直接报错 |
| [独立正确性测试](kernel_checks.py) | 每个内核分别对照 NumPy；真实场景分别只替换一个内核和组合替换 |
| [独立性能对照](compare.py) | 每个场景/后端分别启动进程；原始耗时、p95、误差、迭代次数、分配峰值 |
| [Python 基线](baseline.py) | 初始化和求解分开测量；cProfile 归因；原版 NumPy 内核参考 |
| [优化后 profile](profile_optimized.py) | 每个部分替换后重新判断剩余热点 |
| [缓存实验](assessment_airfoil_cache.py) | 复用原规则的 SciPy LinearNDInterpolator；独立于 Rust |
| [CLI 测试启动钩子](sitecustomize.py) | 仅在显式设置评估环境变量时启用；确保 CLI 子进程也执行 Rust |

本次用 ctypes 是为了在不增加 Python/Cargo 依赖的情况下测量内核。正式集成建议单独建立纯 Rust core crate 和 PyO3/rust-numpy 绑定 crate。

## 环境与构建

已创建的 Python 环境：`/Users/hoto/GitHub/MachUpX/.venv-bench`。依赖版本记录在 [requirements-lock.txt](results/requirements-lock.txt)。

缓存、临时文件和编译输出均放在项目目录内：

```sh
cd /Users/hoto/GitHub/MachUpX
export CARGO_HOME=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/cargo
export CARGO_TARGET_DIR=/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/target
export TMPDIR=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/tmp
cargo build --offline --release --manifest-path /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/Cargo.toml
```

Rust 核心不需要 Python，原生测试可单独运行：

```sh
cargo test --offline --release --manifest-path /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/Cargo.toml
```

## 分别独立测量

四个后端：

- `python`：完整原版 NumPy。
- `rust_jacobian`：只替换 Jacobian。
- `rust_trailing`：只替换尾涡影响矩阵。
- `rust_both`：组合替换。

单独运行某个场景/后端：

```sh
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend python
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_jacobian
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_trailing
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario single_N200 --backend rust_both
```

全部对照：

```sh
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/compare.py --scenario all --repeat 7
```

输出：[汇总 CSV](results/comparison/summary.csv)、[汇总 JSON](results/comparison/summary.json)。每个后端还有独立 JSON 和日志。

复现元数据：[编译器、BLAS、依赖版本和源码/输入 SHA256](results/reproduction-metadata.json)。

`database_original` 不使用缓存；`database_cached` 使用相同插值缓存基础上的 Python/Rust 对照。两者不混算 Rust 加速比。

测量条件：

- 相同模型、float64、单线程、`initial_guess="linear"`、`1e-10` 收敛条件。
- 不并行运行性能进程；后端执行顺序按固定种子打乱。
- 微基准包含 Python 数组校验和 ctypes 成本。
- Rust 内部重复计时不包含 Python 校验、NumPy 分配和外层 ctypes 调用。
- 端到端列测量预热后的重复 `solve_forces`，**不包含 Scene 初始化与 Python 导入**。
- 另记录完整 gamma/力矩比较的最大误差、最终残差、迭代次数和实际 Rust 调用次数。
- 内存列是一次求解新增分配的 tracemalloc 峰值，不是整个进程 RSS。

## 独立正确性测试

```sh
cd /Users/hoto/GitHub/MachUpX
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/Users/hoto/GitHub/MachUpX:/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment \
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B -m pytest /Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment/kernel_checks.py -q \
  -o cache_dir=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/pytest-kernels \
  --basetemp=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/pytest-kernels-tmp
```

覆盖非零 CLRe/CLM、所有 in-plane/total-velocity 组合、非连续输入、别名输出拒绝、截断边界、告警阈值、NaN/Inf 和真实单机/双机/数据库模型。

核检查采用非默认测试文件名，只在显式指定路径时运行。原版默认 pytest 的收集范围保持 63 项，不要求先编译 Rust。

## 运行原有 63 项回归，包括 CLI

显式指定启动钩子环境变量，不需要编辑原版测试：

```sh
cd /Users/hoto/GitHub/MachUpX
PATH=/Users/hoto/GitHub/MachUpX/.venv-bench/bin:$PATH \
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/Users/hoto/GitHub/MachUpX:/Users/hoto/GitHub/MachUpX/benchmarks/rust_assessment \
MPLBACKEND=Agg \
MPLCONFIGDIR=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/matplotlib \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
MACHUPX_ASSESSMENT_BACKEND=rust_both \
MACHUPX_ASSESSMENT_AIRFOIL=original \
/Users/hoto/GitHub/MachUpX/.venv-bench/bin/python -B -m pytest /Users/hoto/GitHub/MachUpX/test -q \
  -o cache_dir=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/pytest-rust \
  --basetemp=/Users/hoto/GitHub/MachUpX/.venv-bench/cache/pytest-rust-tmp
```

将 `MACHUPX_ASSESSMENT_AIRFOIL` 改为 `cached`，可独立验证缓存与 Rust 的组合。也可把后端改为只替换一个内核。

`sitecustomize` 只在评估变量存在时安装内存补丁。若加载或 ABI 检查失败，进程直接失败，不会静默使用 Python。测试记录中的 Rust 调用计数包含 CLI 子进程。

## 该历史原型的边界

- 只迁移两个数值内核，不迁移求解器、翼型库、初始化、输入输出或绘图。
- 保留原版 NumPy 广播轴，不同时修改物理模型或修复其他算法行为。
- 当前缓存实验按对象替换检测失效；正式缓存需要数据库版本号和显式失效接口。
- 原版 NumPy reference 与语句替换按当前源码边界抽取；正式集成应改为显式后端接口。
