# 重构 Release 下载与构建

首个重构版本为 **v2.8.0**。从
[fork 的 Releases](https://github.com/weiguanght/MachUpX/releases) 下载附件，
[发布说明](../releases/v2.8.0.md) 列出安装方式及平台边界。

## 包的分工

- `python-any.zip`：平台无关的 Python wheel 与 sdist。只安装它就可使用 Python 后端。
- `rust-<系统>-<架构>.zip/.tar.gz`：相应平台编译好的 `machupx-native` wheel。
  安装二进制 wheel 不需要 Rust 编译器。按解释器架构选择，而不是只看 CPU。
- 原生包使用常规 CPython >=3.9 的稳定 ABI `cp39-abi3`；不含 free-threaded/PyPy 版本。
- Linux glibc >=2.28；macOS 扩展最低 Intel 10.12 / Apple Silicon 11；Windows x64/ARM64。
  Python 科学计算依赖可能要求更新系统。没有 musl、32 位或 GPU 构建。
- 包中不包含解释器和运行依赖，不是离线完整环境。Python 与 Rust 不是两个独立的完整求解器。
- `SHA256SUMS` 可用 `sha256sum -c SHA256SUMS` 检查。Windows 可用
  `Get-FileHash <文件> -Algorithm SHA256` 对照。

## 可复现发布流程

`.github/workflows/release.yml` 在相关 PR 和手动触发时构建并测试，不发布。
推送匹配版本的 `v2.8.*` tag 时，必须所有构建、数值对照、spawn 扫描、安装测试和兼容性
测试都成功，才创建 GitHub Release；不上传 PyPI 或 crates.io。

六种原生架构使用对应架构 runner 构建并运行测试，不把单纯交叉编译视为运行验证。
Linux 使用 manylinux_2_28 构建容器，其他系统直接构建。固定 Rust 1.95.0、maturin 1.16.0、
提交版 Cargo.lock 和 Actions commit SHA；不设置 `target-cpu=native`，避免构建机 CPU
扩展指令泄漏。Python 运行依赖没有完全锁定，故不承诺逐字节重现。

本地从根目录构建（两个产物分别生成）：

```sh
python -m pip install build 'maturin==1.16.0'
python -m build
maturin build --release --locked --manifest-path rust/machupx-python/Cargo.toml --out native-dist
maturin sdist --manifest-path rust/machupx-python/Cargo.toml --out native-source
```

`tools/release.py` 校验版本、wheel 的实际 METADATA/ABI/平台，构造压缩包并生成校验清单。
`tools/release_smoke.py` 必须在安装 wheel 后从源码树外运行，检查包确实来自安装目录，
比较 Python/Rust 的结果，并运行真正的双进程复用及设计扫描。

发布新版本时同步修改 `setup.py`、两个 Rust crate 的版本、`Cargo.lock`、文档版本、
`tools/release.py` 和 workflow/发布说明中的版本，然后通过 PR 验证。
