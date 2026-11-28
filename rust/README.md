# MachUpX native workspace

- `machupx-core`: two fused float64 kernels, no third-party dependencies, no unsafe code.
- `machupx-python`: checked PyO3/rust-numpy boundary, distributed separately as `machupx-native`.
- `Cargo.lock`: reproducible binding dependencies. Build release kernels with `--locked`.

The extension exports `API_VERSION=1`, `jacobian(inputs, output)` and
`trailing(inputs) -> (influence, warning_bits)`. Input field order follows
`JacobianInputs` and `TrailingInputs` in `machupX/_numerics.py`. The checked
production adapter is `machupX/_backends.py`; callers normally use `Scene` options.

No geometry, airfoil interpolation, residual solver, or LAPACK implementation is
part of the Rust core. No raw ctypes ABI is used by the application.

See [installation and usage](../docs/source/rust_backend.rst)
and [formal benchmarks](../benchmarks/native/README.md).
