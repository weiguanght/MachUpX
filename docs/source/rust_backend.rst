Rust 数值后端与翼型插值缓存
==========================

这是局部重构。默认 ``auto`` 在安装扩展时使用 Rust，未安装时使用 NumPy。
显式 Rust 模式缺少扩展时直接报错。损坏的扩展或 API 版本不匹配不会自动回退。

范围
----

* Rust：非线性 Jacobian 组装、尾涡影响矩阵组装。
* Python：Scene/Airplane/WingSegment、几何、输入输出、残差、Newton 迭代、配平及导数流程。
* NumPy/LAPACK：线性方程求解。没有重新实现稠密线性求解器。
* SciPy：翼型数据库插值。每个翼型复用插值结构，缓存与后端选择独立。

Python 包仍可单独安装。Rust 核心没有第三方依赖。
可选绑定使用 PyO3 和 rust-numpy，不需要 ctypes 或运行期源码补丁。
Python 运行依赖为 NumPy、SciPy、matplotlib、numpy-stl、airfoil_db。
pytest 已移入 ``test`` extra。matplotlib 仍被 airfoil_db 依赖。

安装
----

下列命令从仓库根目录执行。基础 Python 包不要求 Rust 工具链：

.. code-block:: sh

   python3 -m venv .venv-bench
   export TMPDIR="$PWD/.venv-bench/cache/tmp"
   export PIP_CACHE_DIR="$PWD/.venv-bench/cache/pip"
   mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"
   .venv-bench/bin/python -m pip install '.[test]'

为了启用 Rust，在同一个环境构建可选扩展。扩展要求 Python >=3.9、NumPy >=1.24：

.. code-block:: sh

   export VIRTUAL_ENV="$PWD/.venv-bench"
   export PATH="$VIRTUAL_ENV/bin:$PATH"
   export CARGO_HOME="$PWD/.venv-bench/cache/cargo"
   export TMPDIR="$PWD/.venv-bench/cache/tmp"
   export PIP_CACHE_DIR="$PWD/.venv-bench/cache/pip"
   mkdir -p "$CARGO_HOME" "$TMPDIR" "$PIP_CACHE_DIR"
   python -m pip install 'maturin>=1.9,<2'
   maturin develop --release --locked \
     --manifest-path rust/machupx-python/Cargo.toml

发布安装可使用 ``maturin build --release --locked`` 生成的 wheel。
用户安装 wheel 不要求 Rust 工具链。两个包分开分发，基础包不强制安装扩展。

配置
----

构造参数优先于输入文件的 ``solver`` 配置：

.. code-block:: python

   import machupX as MX

   scene = MX.Scene("input.json", backend="auto", airfoil_cache=True)
   forces = scene.solve_forces()
   print(scene.backend_info)

后端选择：

================== ================== ==================
backend            Jacobian           尾涡影响矩阵
================== ================== ==================
python             NumPy              NumPy
rust_jacobian      Rust               NumPy
rust_trailing      NumPy              Rust
rust               Rust               Rust
auto               有扩展时 Rust      有扩展时 Rust
================== ================== ==================

``auto`` 未安装扩展时两个内核均为 NumPy。默认启用 ``airfoil_cache``。
为了独立复现旧的数值路径，使用 ``backend="python", airfoil_cache=False``。

CLI 使用同一份 JSON 配置，不需要环境变量或启动钩子：

.. code-block:: json

   {
     "solver": {
       "type": "nonlinear",
       "backend": "rust_jacobian",
       "airfoil_cache": false
     }
   }

``backend_info`` 返回请求模式、两个实际内核、原生 API 版本、调用次数和缓存开关。
它是信息快照，修改返回的字典不会改变 Scene。
每个 Scene 独立持有后端；创建一个 Rust Scene 不会修改已有 Python Scene。

数值和数组约定
--------------

* 输入与输出使用 native-endian float64。不隐式把 float32 转成 float64。
* Python 边界接受 strided 输入；仅在传入 Rust 时复制非 C-contiguous 输入。
* Jacobian 输出必须可写、C-contiguous，且不能与输入共享内存。
* 绑定层再次检查形状、dtype、连续布局及 NumPy 借用状态。
* Rust 内核释放 GIL。计算期间不要并发写同一 Scene 或同一输入数组。
* 保留旧实现的广播轴、运算次序、正值 ``denom > 1e-13`` 截断规则。
* impingement 警告阈值与数值截断阈值分开；NaN/Inf 的数值处理沿用 NumPy 规则。
* ``np.seterr`` 只控制保留的 NumPy 运算。Rust 运算产生 IEEE754 结果，不触发 NumPy 浮点告警或 ``FloatingPointError``。

本次重构没有修改空气动力学公式。既有广播行为若需要调整，应另建模型变更与对照。

缓存规则
--------

每个 ``CachedAirfoil`` 延迟创建一次插值结构。二维及以上共享一个
``LinearNDInterpolator``；一维保留每个系数各自的 ``interp1d`` 路径。
不缓存查询值，有限差分导数仍计算原来的查询点。
标量/向量返回值、默认参数、越界异常及其索引保持一致。

以下操作自动失效缓存：``import_database``、``generate_database``、``set_type``。
数组整体替换也触发重建。直接修改私有数据库数组时：

* 只修改系数：调用 ``airfoil.invalidate_database_cache()``。
* 修改坐标：调用 ``airfoil.set_type("database")``，同时重算上游归一化信息。
* ``update_type=False`` 保留 airfoil_db 的旧归一化语义，不自动修正数据库坐标。

独立测试和基准
--------------

从项目目录执行测试，并把临时文件保留在项目内：

.. code-block:: sh

   export MPLBACKEND=Agg
   export MPLCONFIGDIR="$PWD/.venv-bench/cache/matplotlib"
   export TMPDIR="$PWD/.venv-bench/cache/tmp"
   export PYTHONPATH="$PWD"

   .venv-bench/bin/python -m pytest -q test/numerics_tests \
     --basetemp=.venv-bench/cache/pytest/independent

   .venv-bench/bin/python -m pytest -q \
     test/airplane_tests test/main_tests test/scene_tests test/wing_segment_tests \
     --numerical-backend=rust_jacobian --airfoil-cache=off \
     --basetemp=.venv-bench/cache/pytest/regression

   cargo test --locked --manifest-path rust/Cargo.toml \
     -p machupx-core
   cargo clippy --locked --manifest-path rust/Cargo.toml \
     --all-targets -- -D warnings

原有回归的配置选项只向 Scene 传入参数，并同步到 CLI JSON。
新增测试始终显式选择后端，不被上述回归选项覆盖。
未安装扩展时 Rust 专用测试跳过；纯 Python、缓存和后端选择测试仍执行。

独立性能基准逐个启动进程，不并行计时：

.. code-block:: sh

   .venv-bench/bin/python \
     benchmarks/native/benchmark.py \
     --repeat 7 --warmup 2

输出位于 ``benchmarks/native/results/comparison``。
结果包含原始样本、源文件 SHA256、环境版本、内核计时、实际调用次数、迭代次数及误差。
重复求解计时不含几何初始化、导入和编译。
缓存带来的收益与 Rust 内核带来的收益分别计算。
