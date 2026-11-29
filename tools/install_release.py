"""Online installer embedded in each platform archive; no third-party modules."""

import hashlib
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import sysconfig
import venv

TARGET = "@TARGET@"
VERSION = "@VERSION@"


def main():
    if sys.version_info < (3, 9) or sys.implementation.name != "cpython":
        raise RuntimeError("Install regular CPython 3.9+ first: https://www.python.org/downloads/")
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("Use regular CPython, not the free-threaded build.")
    family = {"linux": "linux", "darwin": "macos", "win32": "windows"}.get(sys.platform)
    machine = platform.machine().lower()
    if sys.platform == "win32":
        machine = sysconfig.get_platform().removeprefix("win-")
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64",
            "aarch64": "arm64"}.get(machine)
    expected_family, expected_arch = TARGET.split("-")
    expected_arch = "arm64" if expected_arch == "aarch64" else expected_arch
    if (family, arch) != (expected_family, expected_arch) or struct.calcsize("P") != 8:
        raise RuntimeError("Archive {} does not match this Python ({}, {}). Download the matching "
                           "archive or install the matching 64-bit Python.".format(TARGET, family, arch))
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    python_wheel = root / ("machupx-" + VERSION + "-py3-none-any.whl")
    native_wheel, = root.glob("machupx_native-" + VERSION + "-cp39-abi3-*.whl")
    for wheel in (python_wheel, native_wheel):
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != manifest["files"][wheel.name]:
            raise RuntimeError("Corrupt wheel: " + wheel.name + ". Download the archive again.")
    environment = root / ".venv"
    print("Installing MachUpX {} ({}) into {}".format(VERSION, TARGET, environment), flush=True)
    print("Python dependencies will be downloaded from your configured pip index.", flush=True)
    try:
        venv.EnvBuilder(with_pip=True).create(environment)
    except Exception as error:
        raise RuntimeError("Cannot create .venv. Extract into a writable directory. On Debian/Ubuntu "
                           "you may need to install python3-venv. Original error: " + str(error)) from error
    python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                    str(python_wheel), str(native_wheel)], check=True)
    subprocess.run([str(python), "-c", "from machupX import Scene; "
                    "print('Installed backend:', Scene(backend='rust').backend_info)"],
                   cwd=root, check=True)
    print("\nInstallation complete. Run the run script in this directory for a small wing example.")
    print("For your own scripts use: {} your_script.py".format(python))
    print("Keep this directory in place: moving a virtual environment can break it.")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print("\nInstallation failed: {}\nCheck Python version/architecture, directory permissions, "
              "network access and the pip error above, then rerun the installer.".format(error),
              file=sys.stderr)
        sys.exit(1)
