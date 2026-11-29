"""Assemble ready-to-install platform release bundles (stdlib only, Python 3.9+)."""

import argparse
import ast
from email.parser import Parser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.8.0"
TARGETS = {
    "linux-x86_64": "manylinux_2_28_x86_64",
    "linux-aarch64": "manylinux_2_28_aarch64",
    "macos-x86_64": "macosx_10_12_x86_64",
    "macos-arm64": "macosx_11_0_arm64",
    "windows-x86_64": "win_amd64",
    "windows-arm64": "win_arm64",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_versions(tag=None):
    tree = ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))
    setup = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "setup")
    version = next(ast.literal_eval(k.value) for k in setup.keywords if k.arg == "version")
    if version != VERSION:
        raise ValueError("Python version differs from release version")
    for name in ("machupx-core", "machupx-python"):
        manifest = (ROOT / "rust" / name / "Cargo.toml").read_text(encoding="utf-8")
        if re.search(r'^version = "([^"]+)"', manifest, re.M).group(1) != VERSION:
            raise ValueError("Rust version differs from release version")
    if tag is not None and tag != "v" + VERSION:
        raise ValueError("release tag differs from package versions")


def validate_wheel(path, target):
    path = Path(path)
    with zipfile.ZipFile(path) as wheel:
        metadata_name, = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
        wheel_name, = [n for n in wheel.namelist() if n.endswith(".dist-info/WHEEL")]
        metadata = Parser().parsestr(wheel.read(metadata_name).decode("utf-8"))
        tags = Parser().parsestr(wheel.read(wheel_name).decode("utf-8")).get_all("Tag")
    expected = "MachUpX" if target == "python" else "machupx-native"
    normalize = lambda s: re.sub(r"[-_.]+", "-", s).lower()
    if normalize(metadata["Name"]) != normalize(expected) or metadata["Version"] != VERSION:
        raise ValueError("unexpected wheel name or version: " + path.name)
    if target == "python":
        if tags != ["py3-none-any"] or not path.name.endswith("-py3-none-any.whl"):
            raise ValueError("Python wheel must be architecture independent")
    else:
        platform_tag = TARGETS[target]
        expected_tag = "cp39-abi3-" + platform_tag
        if expected_tag not in tags or not path.name.endswith("-" + platform_tag + ".whl"):
            raise ValueError("native wheel has unexpected ABI/platform: " + path.name)
    return {"name": metadata["Name"], "version": metadata["Version"], "tags": tags}


def install_text(target):
    common = """MachUpX {version} — {target}

Use a virtual environment and Python's pip to install wheels; do not copy the
shared library into system directories. Python, pip and runtime dependencies
are NOT bundled. pip needs an index/network or a separately prepared wheelhouse.
There is no standalone executable or statically linked Rust SDK in this archive.

""".format(version=VERSION, target=target)
    if target == "python":
        return common + """This pure-Python wheel is shared by every OS/architecture; it does not require
Rust or the native extension. The .tar.gz beside it is the Python source package.

    python -m pip install ./machupx-2.8.0-py3-none-any.whl

The Python package retains its >=3.6 metadata; scans require >=3.7. This release's
CI validates regular CPython 3.9, 3.11 and 3.14 on Linux, and 3.11 on each native
platform. The optional Rust extension requires regular CPython >=3.9 and NumPy
>=1.24. Free-threaded Python and PyPy are not covered by the native wheels.
"""
    return common + """Both Python and native wheels are included: no separate downloads or assembly.
First install regular CPython >=3.9 of the matching architecture, then extract
the archive into a writable directory (do not run inside the archive viewer).

Windows: double-click install.cmd, then run.cmd.
macOS: double-click install.command, then run.command. If blocked by system
       permissions, open Terminal here and run: sh install.command
Linux: run sh install.sh, then sh run.sh.

The installer creates .venv in this directory, installs both wheels, downloads
runtime dependencies via pip, and checks that Rust loads. Nothing is installed
globally; no Rust compiler is required. The run script executes a small built-in
wing example. Use .venv/bin/python (Windows .venv\\Scripts\\python.exe) for your
own scripts, or activate that environment. Keep the extracted directory in place;
virtual environments are not portable. Delete it to uninstall. Re-run install
to retry after a network failure. Linux may need the python3-venv OS package.

For manual installation with an existing environment:

    python -m pip install ./machupx-2.8.0-py3-none-any.whl ./<native-wheel>.whl

Select the archive for the architecture of your Python interpreter, not only the
physical CPU. cp39-abi3 covers regular (GIL-enabled) CPython 3.9+; free-threaded
Python, PyPy and 32-bit interpreters are not covered. NumPy >=1.24 is required.
Linux requires glibc >=2.28 (not Alpine/musl); macOS requires >=10.12 on Intel or
>=11 on ARM64, with possibly newer requirements from NumPy/SciPy. Windows needs
a matching 64-bit Python and the Microsoft Visual C++ runtime.

Verify the selected backend:

    python -c "from machupX import Scene; print(Scene(backend='rust').backend_info)"

Scene defaults to auto: Rust when installed, Python otherwise. Explicit rust
does not silently fall back. The numerical Rust kernels are not a full solver.
"""


def bundle(target, wheels, out, sdist=None, revision=None):
    wheels = [Path(p) for p in wheels]
    expected_count = 1 if target == "python" else 2
    if len(wheels) != expected_count or len({p.name for p in wheels}) != expected_count:
        raise ValueError("bundle must contain exactly {} distinct wheel(s)".format(expected_count))
    wheel_info = {}
    for wheel in wheels:
        kind = target if wheel.name.startswith("machupx_native-") else "python"
        wheel_info[kind] = validate_wheel(wheel, kind)
    if set(wheel_info) != ({"python"} if target == "python" else {"python", target}):
        raise ValueError("platform bundle must contain both Python and native wheels")
    payload = list(wheels)
    if target == "python":
        if sdist is None or not Path(sdist).is_file():
            raise ValueError("Python bundle requires its source distribution")
        payload.append(Path(sdist))
    if revision is None:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    name = "MachUpX-" + VERSION + "-" + ("python-any" if target == "python" else target)
    suffix = ".zip" if target == "python" or target.startswith("windows") else ".tar.gz"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / (name + suffix)
    manifest = {"release": "v" + VERSION, "revision": revision, "target": target,
                "wheels": wheel_info,
                "files": {p.name: sha256(p) for p in payload}}
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / name
        stage.mkdir()
        for p in payload:
            (stage / p.name).write_bytes(p.read_bytes())
        (stage / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
        (stage / "INSTALL.txt").write_text(install_text(target), encoding="utf-8")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if target != "python":
            (stage / "README_zh-CN.md").write_text(quickguide(target), encoding="utf-8")
            installer = (ROOT / "tools/install_release.py").read_text(encoding="utf-8")
            installer = installer.replace("@TARGET@", target).replace("@VERSION@", VERSION)
            (stage / "install.py").write_text(installer, encoding="utf-8")
            (stage / "quickstart.py").write_bytes((ROOT / "tools/release_quickstart.py").read_bytes())
            for filename, content in launchers(target).items():
                path = stage / filename
                path.write_bytes(content.encode("utf-8"))
                path.chmod(0o755)
        if suffix == ".zip":
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for p in sorted(stage.iterdir()):
                    archive.write(p, arcname=name + "/" + p.name)
        else:
            with tarfile.open(destination, "w:gz") as archive:
                archive.add(stage, arcname=name)
    print(destination)
    return destination


def launchers(target):
    if target.startswith("windows"):
        return {
            "install.cmd": ('@echo off\r\ncd /d "%~dp0"\r\n'
                            'python -c "import sys; assert sys.version_info >= (3,9)" >nul 2>&1\r\n'
                            'if %ERRORLEVEL% EQU 0 (\r\n  python "%~dp0install.py"\r\n'
                            ') else (\r\n  py -3 "%~dp0install.py"\r\n)\r\n'
                            'set "RESULT=%ERRORLEVEL%"\r\nif not "%MACHUPX_NONINTERACTIVE%"=="1" pause\r\nexit /b %RESULT%\r\n'),
            "run.cmd": ('@echo off\r\ncd /d "%~dp0"\r\n'
                        '"%~dp0.venv\\Scripts\\python.exe" "%~dp0quickstart.py" %*\r\n'
                        'set "RESULT=%ERRORLEVEL%"\r\nif not "%MACHUPX_NONINTERACTIVE%"=="1" pause\r\nexit /b %RESULT%\r\n')}
    suffix = ".command" if target.startswith("macos") else ".sh"
    header = '#!/bin/sh\ncd -- "$(dirname -- "$0")" || exit 1\n'
    footer = ('result=$?\nif [ "${MACHUPX_NONINTERACTIVE:-0}" != 1 ]; then\n'
              '  printf "\\nPress Return to close..."\n  read -r ignored\nfi\nexit "$result"\n'
              if target.startswith("macos") else 'exit $?\n')
    return {"install" + suffix: header + 'python3 ./install.py\n' + footer,
            "run" + suffix: header + '"./.venv/bin/python" ./quickstart.py "$@"\n' + footer}


def quickguide(target):
    steps = ("双击 `install.cmd`，安装成功后双击 `run.cmd`。" if target.startswith("windows") else
             "双击 `install.command`，安装成功后双击 `run.command`。如被系统限制，"
             "在该目录的终端执行 `sh install.command` / `sh run.command`。" if target.startswith("macos") else
             "在该目录的终端执行 `sh install.sh`，安装成功后执行 `sh run.sh`。")
    return """# MachUpX {version} 快速开始（{target}）

本包已经包含 Python 主程序和对应平台的 Rust 加速模块，不需要自己配对或编译。

1. 安装与本包架构匹配的常规 **64 位 CPython 3.9+**（不是 free-threaded/PyPy）。
   x86_64 指 Intel/AMD 64 位，ARM64/aarch64 指 ARM 64 位。Windows 安装 Python 时建议勾选加入 PATH。
2. 将压缩包**完整解压**到有写权限的目录，不要在压缩包预览窗口直接运行。
3. {steps}

安装器在当前目录创建 `.venv`，自动安装两个 wheel 并联网下载 NumPy/SciPy 等依赖，
不修改系统 Python。Linux 如缺少 venv，请先安装系统的 python3-venv 包。
安装需要网络；失败时先查看窗口中的错误并排除问题，再重新运行安装脚本。
运行脚本不带参数时执行小机翼算例。可在终端给运行脚本传入自己的 input.json。

自己的 Python 脚本应使用本目录的 `.venv/bin/python`，Windows 使用
`.venv\\Scripts\\python.exe`；也可在 IDE 中选择该解释器。安装后不要移动目录，
因为虚拟环境不可移植；删除整个解压目录即可卸载。

这里不包含 Python 解释器和第三方运行依赖，不是完全离线的可执行应用。
Linux 需要 glibc >=2.28，macOS 需要 Intel >=10.12 / ARM64 >=11，
Windows 需要对应架构的 Visual C++ runtime；科学计算依赖可能要求更新的系统。
更详细的兼容范围和手动安装方式见 INSTALL.txt。
""".format(version=VERSION, target=target, steps=steps)


def finalize(directory):
    directory = Path(directory)
    names = {p.name for p in directory.iterdir() if p.is_file()}
    expected = {"MachUpX-" + VERSION + "-python-any.zip",
                "machupx-" + VERSION + "-py3-none-any.whl",
                "machupx-" + VERSION + ".tar.gz",
                "machupx_native-" + VERSION + ".tar.gz",
                "MachUpX-" + VERSION + "-source.tar.gz"}
    for target in TARGETS:
        suffix = ".zip" if target.startswith("windows") else ".tar.gz"
        expected.add("MachUpX-" + VERSION + "-" + target + suffix)
    if names != expected:
        raise ValueError("incomplete/unexpected release assets: missing={}, extra={}".format(
            sorted(expected - names), sorted(names - expected)))
    checksums = "".join(sha256(directory / n) + "  " + n + "\n" for n in sorted(names))
    (directory / "SHA256SUMS").write_text(checksums, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    check = subs.add_parser("check")
    check.add_argument("--tag")
    pack = subs.add_parser("bundle")
    pack.add_argument("--target", required=True, choices=["python"] + list(TARGETS))
    pack.add_argument("--wheel", required=True, nargs="+", type=Path)
    pack.add_argument("--sdist", type=Path)
    pack.add_argument("--out", required=True, type=Path)
    finish = subs.add_parser("finalize")
    finish.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        check_versions(args.tag)
    elif args.command == "bundle":
        bundle(args.target, args.wheel, args.out, args.sdist)
    else:
        finalize(args.directory)


if __name__ == "__main__":
    main()
