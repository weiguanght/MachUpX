# MachUpX
An implementation of the Goates-Hunsaker method for solving the general numerical lifting-line problem. This method has been developed in recent years based on the original numerical liting-line method developed by Phillips and Snyder. The main reference for the Goates-Hunsaker method is:

C. D. Goates and D. F. Hunsaker, "Practical Implementation of a General Numerical Lifting-Line Theory," *AIAA SciTech Forum*, Virtual Event, 2021.

Further background can be found in the following sources:

W. F. Phillips and D. O. Snyder. "Modern Adaptation of Prandtl's Classic Lifting-Line Theory", *Journal of Aircraft*, Vol. 37, No. 4 (2000), pp. 662-670.

W. F. Phillips, "Flow over Multiple Lifting Surfaces," *Mechanics of Flight*, 2nd ed., Wiley, New Jersey, 2010, pp. 94 -107.

J. T. Reid and D. F. Hunsaker, "A General Approach to Lifting-Line Theory, Applied to Wings with Sweep," *AIAA SciTech Forum*, Orlando, 2020.

## Documentation
Documentation can be found at [ReadTheDocs](https://machupx.readthedocs.io). Please refer to the documentation for instructions on installation, etc. Specific help with package functions can also be found in the docstrings. Please read the documentation thoroughly before contacting the development team.

### Optional Rust backend

Ready-to-install platform packages are available in the
[v2.8.0 refactor release](https://github.com/weiguanght/MachUpX/releases/tag/v2.8.0).
Each Linux/macOS/Windows x86_64 or ARM64 archive includes **both** the Python and
Rust wheels, an installer that creates a virtual environment and downloads
dependencies, and a runnable example. Install matching regular CPython 3.9+
first; no Rust compiler or manual package pairing is needed. A standalone
Python wheel remains an optional download. These are not full offline environments. See the
[release installation and support matrix](docs/releases/v2.8.0.md).

`Scene(input, backend="auto", airfoil_cache=True)` retains the Python API. With
the separately installed `machupx-native` extension, `auto` uses Rust for Jacobian
and trailing-vortex matrix assembly. Without it, `auto` uses NumPy. Explicit
`backend="rust"` requires the extension. Geometry, Newton iteration, and LAPACK
solves remain in Python/NumPy. Airfoil interpolation caching is independent of Rust.

The independent `lazy_jacobian`, `airfoil_batch`, and `airfoil_span_cache` options
defer unnecessary Newton preparation, batch database finite-difference queries,
and reuse fixed span interpolation weights. Set each option to `False` to compare
it with the preceding implementation. See the [independent evaluation](benchmarks/native/03_lazy_jacobian_and_airfoil_queries.md).

See [backend installation, configuration and independent tests](docs/source/rust_backend.rst)
and the [assessment and optimization reports](benchmarks/native/README.md).
The [complete implementation and validation status](benchmarks/native/05_release_validation_and_current_status.md)
distinguishes the two Rust kernels from later BLAS, solver, airfoil and scan
optimizations: 652 pytest tests at `942a5d6`, then 664 at the v2.8.0 release.

### Independent operating-point and design scans

`SweepRunner` reuses one Scene per process for fixed-geometry state/control
scans, retaining its workers between batches. `run_design_sweeps` parallelizes
geometries and reuses each Scene across that design's points. Both preserve
input order and start each independent point from the original input and a
linear initial guess. Use `workers=1` for serial reuse; parallel execution uses
spawn processes and requires a main guard. No new runtime dependencies are needed.

See the [scan API and resource guidance](docs/source/multiprocessing.md),
[runnable example](examples/reusable_sweeps.py) and
[independent throughput benchmark](benchmarks/native/sweep_throughput.py).

Check out our introduction video [here](https://youtu.be/KLZWTqD8GhM).

## Support
There is an active MachUp discussion forum on [Google Groups](https://groups.google.com/forum/#!categories/machup_forum). Help on using MachUpX can be found there.
For bugs, create a new issue on the Github repo.

## License
This project is licensed under the MIT license. See LICENSE file for more information. 
