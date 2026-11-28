Rust 数值后端、缓存与求解优化
========================================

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

   scene = MX.Scene("input.json", backend="auto", airfoil_cache=True,
                    induced_velocity="packed", early_stop=True,
                    lazy_jacobian=True, airfoil_batch=True, airfoil_span_cache=True)
   forces = scene.solve_forces()
   print(scene.backend_info)
   print(scene.solver_info)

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
默认也启用连续布局和收敛提前退出。为了复现首次 Rust 重构前的数值路径，
使用 ``backend="python", airfoil_cache=False, induced_velocity="einsum", early_stop=False,
lazy_jacobian=False, airfoil_batch=False, airfoil_span_cache=False``。

CLI 使用同一份 JSON 配置，不需要环境变量或启动钩子：

.. code-block:: json

   {
     "solver": {
       "type": "nonlinear",
       "backend": "rust_jacobian",
       "airfoil_cache": false,
       "induced_velocity": "packed",
       "early_stop": true,
       "lazy_jacobian": true,
       "airfoil_batch": true,
       "airfoil_span_cache": true
     }
   }

``backend_info`` 返回请求模式、两个实际内核、原生 API 版本、调用次数和缓存开关。
它是信息快照，修改返回的字典不会改变 Scene。
每个 Scene 独立持有后端；创建一个 Rust Scene 不会修改已有 Python Scene。

独立求解优化
------------

这两个开关不依赖 Rust，也不依赖翼型缓存。构造参数优先于同名 JSON 配置。
``induced_velocity`` 只接受 ``"einsum"`` 和 ``"packed"``；``early_stop`` 必须是布尔值。

===================== ================== ================== ==================
配置                  induced_velocity   early_stop         目的
===================== ================== ================== ==================
基线                  einsum             False              保留首轮求解路径
仅连续布局            packed             False              单独测布局收益
仅提前退出            einsum             True               单独测迭代收益
组合                  packed             True               新默认配置
===================== ================== ================== ==================

* 连续布局把 ``V[i,j,k]`` 打包为 ``(3*N, N)``，再与 ``gamma[j]`` 做矩阵向量乘法。
  原 ``(N, N, 3)`` 数组和 Jacobian 广播轴不变。每份影响矩阵只打包一次；不缓存速度或解。
* 布局在首次计算诱导速度时延迟生成。重算尾涡影响矩阵之前、几何更新、存储重建、
  增删飞机时释放旧布局。替换影响矩阵对象也触发重建。
* 额外布局存储为 ``24*N*N`` 字节。N=800 时约 14.65 MiB。不强制改变 BLAS 线程配置。
* 原实现达到残差阈值后仍做一次 Jacobian/LU 更新。``early_stop=True`` 在这次更新前返回，
  保留当前残差计算得到的速度及翼型属性。阈值、松弛系数及未收敛异常不变。
  线性求解器和 ``scipy_fsolve`` 不使用这个提前退出开关。
* BLAS 求和顺序会带来浮点舍入差异。NaN/Inf 输入、可能溢出的有限输入或非有限输出
  改用原 ``einsum`` 收缩。BLAS 内部浮点告警不向外传播，保持原收缩的 ``np.seterr`` 行为。
  后续速度加法等 NumPy 运算继续使用用户的浮点告警配置。

``solver_info`` 返回独立快照：方法、提前退出开关、累计打包次数、当前布局字节数和
数值保护触发的参考路径调用次数。``backend_info`` 的既有字段和含义不变。
若直接原位修改私有 ``scene._V_ji``，应调用 ``scene._induced_velocity.invalidate()``；
公开状态、控制及几何更新流程不需要手工失效。

延迟准备与系数查询
------------------

``lazy_jacobian``、``airfoil_batch``、``airfoil_span_cache`` 是三个独立布尔开关，
构造参数优先于同名 ``solver`` JSON 配置。关闭三项即可与第二轮正式版本独立对照。

* ``lazy_jacobian=True`` 在确认需要 Newton 更新后才分配 Jacobian 并投影影响矩阵。
  每次非线性求解至多准备一次，不跨求解缓存投影。已收敛的 ``initial_guess="previous"``
  可以避免这笔开销；改变状态后的热启动仍可能需要准备。``early_stop=False`` 保留原先
  残差检查之前的准备顺序和最后一次更新。线性与 SciPy 求解器不使用此开关。
* ``airfoil_batch=True`` 把一个翼型切片的 CL、CLa、CLRe、CLM 查询点合并交给 SciPy。
  只加速启用了插值缓存的数据库翼型。CLa/CLRe 保持原中央差分，CLM 保持前向差分；
  扰动在归一化之前计算，默认值和 float32 扰动运算保持上游行为。不缓存系数查询结果。
  线性、functional、poly_fit、自定义 getter、严格浮点配置、不支持的形状、非有限值和
  越界批次使用原始查询路径。失败时整个翼段按原系数优先顺序重算，保持首个异常的
  翼型、查询参数和局部索引，不能用批次中的展平索引替换异常索引。
* ``airfoil_span_cache=True`` 只缓存固定控制点与翼型展向位置的索引、权重。
  不缓存系数；每次仍按原公式插值。任意其他查询位置保持即时计算。严格浮点配置与
  非有限元数据不复用权重，重复非法调用仍产生原浮点告警。
* ``solver_info`` 增加三个请求开关和累计 ``jacobian_preparations``。
  ``segment.coefficient_info`` 返回两个翼型开关、批量调用/参考回退次数、权重构建/命中次数。
  这些字典均是快照；计数可以帮助区分请求配置和实际使用的路径。

控制点几何重新初始化和翼型分布重新初始化会释放展向权重；替换位置数组也触发重建。
直接原位修改 ``segment.cp_span_locs`` 或私有 ``segment._airfoil_spans`` 后，应调用
``segment.invalidate_airfoil_span_cache()``。直接改变翼型分布时还需按原流程重建
翼型切片。公开控制/状态更新不会使固定展向权重失效。

数值和数组约定
--------------

* 输入与输出使用 native-endian float64。不隐式把 float32 转成 float64。
* Python 边界接受 strided 输入；仅在传入 Rust 时复制非 C-contiguous 输入。
* Jacobian 输出必须可写、C-contiguous，且不能与输入共享内存。
* 绑定层再次检查形状、dtype、连续布局及 NumPy 借用状态。
* Rust 内核释放 GIL。计算期间不要并发写同一 Scene 或同一输入数组。
* Rust 组装内核保留旧实现的广播轴、运算次序、正值 ``denom > 1e-13`` 截断规则。
* impingement 警告阈值与数值截断阈值分开；NaN/Inf 的数值处理沿用 NumPy 规则。
* ``np.seterr`` 只控制保留的 NumPy 运算。Rust 运算产生 IEEE754 结果，不触发 NumPy 浮点告警或 ``FloatingPointError``。

Rust 内核保留旧运算次序；连续布局收缩的舍入行为见上节。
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
     --induced-velocity=packed --early-stop=off \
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

上述首轮基准固定 ``induced_velocity="einsum", early_stop=False``，不混入新的求解收益。
新增优化使用另一套正式接口基准，分别启动 Python/Rust 的四种配置：

.. code-block:: sh

   .venv-bench/bin/python -B benchmarks/native/solve_optimizations.py \
     --repeat 7 --warmup 2

输出位于 ``benchmarks/native/results/solve_optimizations``，包括每次原始样本、布局存储、
Newton 更新次数、原始首轮基线对照及 ``atol=1e-10, rtol=0`` 的涡量/力/力矩误差。
其中提前退出会减少一次 Newton 更新，不再要求它与基线更新次数相同。
纯 Python 环境可以用 ``--backends python`` 单独运行，不要求 Rust 工具链。

前两轮基准显式关闭本轮三个开关，保留历史数据含义。本轮逐项与组合比较使用：

.. code-block:: sh

   .venv-bench/bin/python -B benchmarks/native/query_optimizations.py \
     --rounds 2 --repeat 9 --warmup 3

独立对比 baseline、lazy_only、batch_only、span_only、airfoil_both、all；
分别记录 linear 初值、不变状态的 previous 初值、交替改变完整状态后的 previous 初值。
每个配置启动独立进程，两轮顺序反转，单线程且不并行计时。
记录 wall/process CPU 原始样本、Jacobian 准备/更新次数和系数路径计数。
``previous`` 零迭代的收益不能作为任意状态热启动的收益，也不能把各项百分比相加。
