# 第二轮：诱导速度布局与收敛提前退出

[报告目录](README.md)

> 历史阶段：`ea21cb9`，本轮累计 387 项 pytest。后续累计为 591 / 652 / 664；
> 本文保留第二轮对照条件和原始数据。[完整实现与验收现状](05_release_validation_and_current_status.md)。

**两项优化已完成。** Rust 后端下，单机 N=200/400/800 的组合优化分别降低求解耗时 **15.22% / 16.11% / 15.92%**。两个开关独立，关闭后保留首轮求解路径。Rust 内核及原生 API 不变，Python 运行依赖仍为 5 项。

## 1. 实施范围

| 改动 | 行为 |
|---|---|
| `induced_velocity="packed"`，默认 | 将 `V[i,j,k]` 打包成连续 `(3*N, N)` 矩阵，后续与当前 `gamma[j]` 相乘 |
| `induced_velocity="einsum"` | 使用原 `np.einsum('ijk,j->ik', ...)`，不创建布局缓存 |
| `early_stop=True`，默认 | 当前残差达到原收敛阈值时，跳过最后一次 Jacobian/LU 更新 |
| `early_stop=False` | 保留首轮的最后一次更新和残差刷新 |
| `solver_info` | 独立快照：方法、提前退出开关、打包次数、布局字节数、数值保护调用次数 |

- 两项与语言后端、翼型缓存独立。构造参数优先于同名 `solver` JSON 配置。
- 原影响矩阵和 Jacobian 广播轴不变。不缓存速度、环量或空气动力学结果。
- 同一影响矩阵只打包一次。重算尾涡矩阵前释放旧布局；几何、存储、增删飞机及源数组替换均使缓存失效。
- 额外存储为 `24*N*N` 字节，N800 为 **14.65 MiB**。每次求解的打包成本计入基准。
- NaN/Inf、可能溢出的有限输入或非有限收缩结果使用原 `einsum`。保留原收缩的浮点告警行为。
- 没有修改 BLAS 默认线程数，没有迁移数据库查询、几何初始化或 LAPACK。
- 生命周期测试发现 `remove_aircraft` 调用了不存在的 `Airplane.get_num_cps()`。已改为现有 `Airplane.N`，并验证增删飞机后的计数、缓存和结果。

## 2. 使用与逐项对照

```python
from machupX import Scene

# 新默认配置；安装扩展时用 Rust，缺少扩展时用 Python
scene = Scene(scene_input, backend="auto", airfoil_cache=True,
              induced_velocity="packed", early_stop=True)
forces = scene.solve_forces()
print(scene.backend_info)  # 既有接口不变
print(scene.solver_info)

# 对照只改变两个求解开关，保持语言和翼型缓存相同
baseline = Scene(scene_input, backend="auto", airfoil_cache=True,
                 induced_velocity="einsum", early_stop=False)
packed_only = Scene(scene_input, backend="auto", airfoil_cache=True,
                    induced_velocity="packed", early_stop=False)
early_only = Scene(scene_input, backend="auto", airfoil_cache=True,
                   induced_velocity="einsum", early_stop=True)
```

CLI 对应配置为 `solver.induced_velocity` 和 `solver.early_stop`。
前者只接受 `"einsum"` / `"packed"`，后者必须为布尔值。
以上示例突出本轮两个开关。在包含第三轮改动的源码上复现第二轮配置，还需为基线和候选
同时设置 `lazy_jacobian=False, airfoil_batch=False, airfoil_span_cache=False`；
如需完整首轮重构前对照，再设 `backend="python", airfoil_cache=False`。
正式 `solve_optimizations.py` 已显式关闭这三个后续开关。

## 3. 正确性验收

- 默认全套 **387 项通过**：首轮 221 项，加本轮 166 项。
- 原有 **63 项**在下列 **10 组配置**逐组通过，包含真实 CLI 子进程。
- 原有测试文件和数值断言没有修改。仅扩展 `test/conftest.py` 的配置注入选项。
- Rust core **7 项 release 测试通过**；Clippy `--all-targets -- -D warnings` 通过。
- 基础 wheel 包含新模块，仍只声明 5 项运行依赖。安装到项目内隔离目标目录后，在 fresh `python -I` 进程阻止原生扩展导入，默认 auto 和两项单独配置均通过 Python 求解对照；显式 Rust 报错。

| 后端 | 求解配置 | 翼型缓存 | 原有回归 |
|---|---|---|---:|
| Python | 基线 / 仅布局 / 仅提前退出 / 组合，分别运行 | off | 每组 63/63 |
| Rust | 基线 / 仅布局 / 仅提前退出 / 组合，分别运行 | off | 每组 63/63 |
| 仅 Rust Jacobian | 组合 | off | 63/63 |
| 仅 Rust 尾涡 | 组合 | off | 63/63 |

新增覆盖：C/F/strided/reversed 布局，空/单元素矩阵，四种速度开关的残差和环量，NaN/±Inf/溢出/下溢，布局复用与释放，姿态/速度/角速度/控制变化，增删飞机，线性与 scipy_fsolve，收敛边界、最大迭代数、未收敛异常，以及 CLI 的四种组合。

四种速度开关测试针对残差/Jacobian/环量。`use_in_plane=True, use_total_velocity=False` 的既有力积分路径缺少 `_V_i` 属性；本轮未扩展范围修改该路径。

**80 路独立进程对照全部通过。** 环量和力/力矩使用 `atol=1e-10, rtol=0`；最大差值分别为 **3.55e-13 / 3.22e-13**。
首轮基准的 14 份旧结果和复测的 6 份旧结果检查均为 **0 差值**，关闭两个开关后的 Newton 更新次数也一致。

[测试和构建汇总](results/solve_optimizations/validation/summary.json)
 · [wheel 验收](results/solve_optimizations/validation/packaging.json)
 · [新增布局测试](../../test/numerics_tests/test_induced_velocity.py)
 · [新增求解测试](../../test/numerics_tests/test_solver_optimizations.py)

## 4. 性能：每项独立启用

环境为 Intel i5-8259U、macOS 13.7.8 x86_64、Python 3.14.2、NumPy 2.5.5、SciPy 1.18.1、Rust 1.95.0。float64、原生扩展 release，数值库单线程。

每个场景、后端、配置单独启动进程，不并行计时。复用 Scene，`initial_guess="linear"`，收敛 `1e-10`、松弛 `0.9`。下表预热 2 次、测量 7 次，报告中位数。计时含流场重算、布局打包及力矩积分，不含构造、导入和编译。

### 4.1 Rust 后端

| 场景 | N | 基线 ms | 仅布局 ms | 仅提前退出 ms | 组合 ms | 组合耗时降低 |
|---|---:|---:|---:|---:|---:|---:|
| 单机 | 100 | 9.952 | 10.131 | 11.149 | 9.045 | 9.11% |
| 单机 | 200 | 21.710 | 19.427 | 19.910 | 18.406 | 15.22% |
| 单机 | 400 | 71.054 | 61.531 | 70.417 | 59.608 | 16.11% |
| 单机 | 800 | 302.792 | 275.082 | 282.999 | 254.595 | 15.92% |
| 两架飞机 | 400 | 76.696 | 68.009 | 72.481 | 67.381 | 12.15% |
| 飞翼 | 180 | 21.668 | 21.035 | 21.388 | 21.832 | -0.76% |
| 数据库翼型 | 200 | 38.956 | 39.185 | 35.426 | 37.057 | 4.87% |

N800 单独布局降低 **9.15%**，单独提前退出降低 **6.54%**。组合降低 **15.92%**；不通过相加两个百分比计算组合收益。

### 4.2 Python 后端

| 场景 | N | 基线 ms | 仅布局 ms | 仅提前退出 ms | 组合 ms | 组合耗时降低 |
|---|---:|---:|---:|---:|---:|---:|
| 单机 | 100 | 19.409 | 20.663 | 19.280 | 16.814 | 13.37% |
| 单机 | 200 | 48.644 | 46.200 | 48.131 | 43.195 | 11.20% |
| 单机 | 400 | 210.269 | 213.372 | 187.530 | 175.799 | 16.39% |
| 单机 | 800 | 931.627 | 924.041 | 910.430 | 869.529 | 6.67% |
| 两架飞机 | 400 | 199.411 | 193.307 | 186.647 | 183.152 | 8.15% |
| 飞翼 | 180 | 51.653 | 51.673 | 48.492 | 48.576 | 5.96% |
| 数据库翼型 | 200 | 66.003 | 72.423 | 61.948 | 64.457 | 2.34% |

所有配置启用翼型缓存。线性翼型不调用数据库插值；数据库模型也保持相同缓存状态，不混入缓存或 Rust 内核自身的收益。

### 4.3 小模型与数据库复测

这些案例单项计时波动较大，因此另行预热 10 次、测量 31 次。N100 Rust 提前退出初测的单次样本跨度为 9.07–12.42 ms。以下保留完整复测结果，不从两轮中挑选最快值作为固定加速结论。

| 场景 | 后端 | 基线 ms | 仅布局 ms | 仅提前退出 ms | 组合 ms |
|---|---|---:|---:|---:|---:|
| 单机 N100 | Python | 19.916 | 17.176 | 15.704 | 15.576 |
| 单机 N100 | Rust | 9.173 | 9.023 | 9.548 | 8.550 |
| 飞翼 N180 | Python | 53.698 | 53.147 | 48.258 | 48.791 |
| 飞翼 N180 | Rust | 26.041 | 23.472 | 21.729 | 21.736 |
| 数据库 N200 | Python | 70.461 | 67.517 | 65.794 | 63.150 |
| 数据库 N200 | Rust | 39.365 | 44.464 | 40.323 | 31.563 |

本轮性能结论以单机大网格为主。小模型保留独立开关，根据同一实际工作流的测量选择配置。数据库查询和几何初始化仍是后续独立优化方向。

[完整 56 路数据与源码 SHA256](results/solve_optimizations/summary.json)
 · [CSV](results/solve_optimizations/summary.csv)
 · [24 路复测](results/solve_optimizations/refined/summary.json)

## 5. 复现

完整 pytest 的数量随执行版本变化；本轮历史 387 项对应 `ea21cb9`，不是发布版本的数量。

```sh
# 从项目目录执行，缓存留在项目内
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.venv-bench/cache/matplotlib"
export TMPDIR="$PWD/.venv-bench/cache/tmp" PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

.venv-bench/bin/python -B -m pytest -q test \
  --basetemp=.venv-bench/cache/pytest/solver-full

# 改变以下两个开关，分别运行基线、两个单项及组合；原断言不变
.venv-bench/bin/python -B -m pytest -q \
  test/airplane_tests test/main_tests test/scene_tests test/wing_segment_tests \
  --numerical-backend=rust --airfoil-cache=off \
  --induced-velocity=packed --early-stop=off \
  --lazy-jacobian=off --airfoil-batch=off --airfoil-span-cache=off \
  --basetemp=.venv-bench/cache/pytest/solver-one-mode

.venv-bench/bin/python -B benchmarks/native/solve_optimizations.py --repeat 7 --warmup 2

.venv-bench/bin/python -B benchmarks/native/solve_optimizations.py \
  --cases single_N100 flying_wing database_wing_N200 --backends python rust \
  --repeat 31 --warmup 10 \
  --output benchmarks/native/results/solve_optimizations/refined
```

基准使用正式构造参数，不加载运行期补丁。每次记录实际后端、Newton 更新次数、打包次数、原始样本、初始化时间和内存。首轮 `benchmark.py` 固定关闭这两个新开关，继续独立测 Rust 与翼型缓存。
