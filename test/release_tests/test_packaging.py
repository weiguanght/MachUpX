"""Release assembly invariants without a compiler or runtime dependencies."""

import importlib.util
import json
from pathlib import Path
import tarfile
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release_tools", ROOT / "tools/release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def fake_wheel(directory, target, version="2.8.0"):
    name = "machupx" if target == "python" else "machupx_native"
    tag = "py3-none-any" if target == "python" else "cp39-abi3-" + release.TARGETS[target]
    path = directory / (name + "-" + version + "-" + tag + ".whl")
    with zipfile.ZipFile(path, "w") as wheel:
        prefix = name + "-" + version + ".dist-info/"
        wheel.writestr(prefix + "METADATA", "Name: " + name + "\nVersion: " + version + "\n")
        wheel.writestr(prefix + "WHEEL", "Wheel-Version: 1.0\nTag: " + tag + "\n")
    return path


def test_matching_versions():
    release.check_versions("v2.8.0")
    with pytest.raises(ValueError):
        release.check_versions("v2.7.2")


@pytest.mark.parametrize("target", ["python"] + list(release.TARGETS))
def test_bundles_contain_separate_payload_and_checksums(tmp_path, target):
    wheel = fake_wheel(tmp_path, target)
    wheels = [wheel] if target == "python" else [wheel, fake_wheel(tmp_path, "python")]
    sdist = tmp_path / "machupx-2.8.0.tar.gz"
    sdist.write_bytes(b"source")
    path = release.bundle(target, wheels, tmp_path / "release", sdist, revision="test-revision")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            content = {Path(n).name: archive.read(n) for n in archive.namelist()}
    else:
        with tarfile.open(path) as archive:
            content = {Path(m.name).name: archive.extractfile(m).read()
                       for m in archive.getmembers() if m.isfile()}
    manifest = json.loads(content["manifest.json"])
    assert manifest["revision"] == "test-revision"
    assert manifest["target"] == target
    assert manifest["files"][wheel.name] == release.sha256(wheel)
    assert (sdist.name in content) == (target == "python")
    assert "INSTALL.txt" in content and "LICENSE" in content
    if target != "python":
        assert "README_zh-CN.md" in content
        assert "machupx-2.8.0-py3-none-any.whl" in content
        assert "install.py" in content and "quickstart.py" in content
        assert target.encode() in content["install.py"]
        assert b"@TARGET@" not in content["install.py"]
        assert b"@VERSION@" not in content["install.py"]
        for name in release.launchers(target):
            assert name in content


def test_wrong_version_or_platform_is_rejected(tmp_path):
    old = fake_wheel(tmp_path, "python", version="0.1.0")
    with pytest.raises(ValueError):
        release.validate_wheel(old, "python")
    linux = fake_wheel(tmp_path, "linux-x86_64")
    with pytest.raises(ValueError):
        release.validate_wheel(linux, "windows-x86_64")
    with pytest.raises(ValueError):
        release.bundle("linux-x86_64", [linux, linux], tmp_path)
    with pytest.raises(ValueError):
        release.bundle("linux-x86_64", [linux], tmp_path)


def test_cannot_publish_incomplete_matrix(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        release.finalize(tmp_path)


def test_cannot_bundle_python_without_source(tmp_path):
    with pytest.raises(ValueError, match="source"):
        release.bundle("python", [fake_wheel(tmp_path, "python")], tmp_path)


def test_complete_matrix_produces_checksum_for_every_asset(tmp_path):
    names = ["MachUpX-2.8.0-python-any.zip", "machupx-2.8.0-py3-none-any.whl",
             "machupx-2.8.0.tar.gz", "machupx_native-2.8.0.tar.gz", "MachUpX-2.8.0-source.tar.gz"]
    for target in release.TARGETS:
        suffix = ".zip" if target.startswith("windows") else ".tar.gz"
        names.append("MachUpX-2.8.0-" + target + suffix)
    for name in names:
        (tmp_path / name).write_bytes(b"test payload")
    release.finalize(tmp_path)
    lines = (tmp_path / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 11
    for line in lines:
        checksum, name = line.split("  ")
        assert checksum == release.sha256(tmp_path / name)
