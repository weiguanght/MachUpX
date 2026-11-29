"""Exercise the novice install/run launchers from an actual extracted archive."""

import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def check(path):
    path = Path(path).resolve()
    # Spaces catch launcher/path quoting bugs on all operating systems.
    with tempfile.TemporaryDirectory(prefix="MachUpX install test ") as temporary:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                archive.extractall(temporary)
        else:
            with tarfile.open(path) as archive:
                archive.extractall(temporary, filter="data")
        root, = Path(temporary).iterdir()
        env = dict(os.environ, MACHUPX_NONINTERACTIVE="1")
        # Ensure the launcher's Python resolves to this CI interpreter.
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        suffix = ".cmd" if sys.platform == "win32" else ".command" if sys.platform == "darwin" else ".sh"
        for name in ("install", "run"):
            script = root / (name + suffix)
            command = ["cmd", "/c", str(script)] if sys.platform == "win32" else ["sh", str(script)]
            subprocess.run(command, cwd=root, env=env, check=True)
        python = root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        smoke = Path(__file__).with_name("release_smoke.py").resolve()
        subprocess.run([str(python), str(smoke), "--native"], cwd=root, env=env, check=True)
    print("Extracted archive install/run validation passed:", path.name)


if __name__ == "__main__":
    check(sys.argv[1])
