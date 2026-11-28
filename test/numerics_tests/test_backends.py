"""Selection, failure behavior, configuration precedence and per-Scene isolation."""

from types import SimpleNamespace

import numpy as np
import pytest

from machupX import Scene
from machupX import _backends
from machupX._backends import NumericalBackend
from ._fixtures import jacobian_inputs, synthetic_jacobian, synthetic_trailing, trailing_inputs


def missing(name):
    raise ModuleNotFoundError("missing optional extension", name="machupx_native")


def fake_native(calls=None):
    calls = [] if calls is None else calls

    def jacobian(p, output):
        calls.append("jacobian")
        output[:] = 0

    def trailing(p):
        calls.append("trailing")
        return np.zeros((p.n, p.n, 3)), 0

    return SimpleNamespace(API_VERSION=1, jacobian=jacobian, trailing=trailing)


def test_python_never_imports_native(monkeypatch):
    def unexpected(name):
        raise AssertionError("python backend must not load the extension")
    monkeypatch.setattr(_backends.importlib, "import_module", unexpected)
    assert NumericalBackend("python").info["native_api_version"] is None


def test_auto_falls_back_only_for_absent_extension(monkeypatch):
    monkeypatch.setattr(_backends.importlib, "import_module", missing)
    scene = Scene()
    assert scene.backend_info == {
        "requested": "auto", "jacobian": "python", "trailing": "python",
        "native_api_version": None, "calls": {"jacobian": 0, "trailing": 0},
        "airfoil_cache": True,
    }


@pytest.mark.parametrize("mode", ["rust", "rust_jacobian", "rust_trailing"])
def test_explicit_rust_never_falls_back(monkeypatch, mode):
    monkeypatch.setattr(_backends.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="not installed"):
        NumericalBackend(mode)


@pytest.mark.parametrize("mode", ["auto", "rust"])
@pytest.mark.parametrize("failure", ["dependency", "binary", "api", "function"])
def test_broken_native_installation_is_visible(monkeypatch, mode, failure):
    def load(name):
        if failure == "dependency":
            raise ModuleNotFoundError("internal dependency missing", name="internal_dependency")
        if failure == "binary":
            raise ImportError("invalid native binary")
        module = fake_native()
        if failure == "api":
            module.API_VERSION = 2
        else:
            module.trailing = None
        return module
    monkeypatch.setattr(_backends.importlib, "import_module", load)
    with pytest.raises(ImportError):
        NumericalBackend(mode)


@pytest.mark.parametrize("mode,jacobian,trailing,calls", [
    ("auto", "rust", "rust", ["jacobian", "trailing"]),
    ("rust", "rust", "rust", ["jacobian", "trailing"]),
    ("rust_jacobian", "rust", "python", ["jacobian"]),
    ("rust_trailing", "python", "rust", ["trailing"]),
    ("python", "python", "python", []),
])
def test_each_kernel_routes_independently(monkeypatch, mode, jacobian, trailing, calls):
    executed = []
    module = fake_native(executed)
    monkeypatch.setattr(_backends.importlib, "import_module", lambda name: module)
    backend = NumericalBackend(mode)
    s, v = synthetic_jacobian()
    backend.jacobian(jacobian_inputs(s, v), np.empty((s._N, s._N)))
    backend.trailing(trailing_inputs(synthetic_trailing()))
    assert executed == calls
    assert backend.info["jacobian"] == jacobian
    assert backend.info["trailing"] == trailing
    assert backend.info["calls"] == {"jacobian": 1, "trailing": 1}
    info = backend.info
    info["calls"]["jacobian"] = 999
    assert backend.info["calls"]["jacobian"] == 1


def test_constructor_options_override_json(monkeypatch):
    monkeypatch.setattr(_backends.importlib, "import_module", missing)
    data = {"solver": {"backend": "invalid", "airfoil_cache": "invalid"}}
    scene = Scene(data, backend="python", airfoil_cache=False)
    assert scene.backend_info["requested"] == "python"
    assert scene.backend_info["airfoil_cache"] is False
    assert data["solver"]["backend"] == "invalid"


def test_json_options_and_auto_default(monkeypatch):
    monkeypatch.setattr(_backends.importlib, "import_module", lambda name: fake_native())
    scene = Scene({"solver": {"backend": "rust_trailing", "airfoil_cache": False}})
    assert scene.backend_info["requested"] == "rust_trailing"
    assert scene.backend_info["jacobian"] == "python"
    assert scene.backend_info["trailing"] == "rust"
    assert scene.backend_info["airfoil_cache"] is False
    default = Scene()
    assert default.backend_info["requested"] == "auto"
    assert default.backend_info["jacobian"] == "rust"
    assert default.backend_info["trailing"] == "rust"


@pytest.mark.parametrize("value", ["invalid", None, 12])
def test_invalid_json_backend_fails(value):
    with pytest.raises(ValueError, match="backend"):
        Scene({"solver": {"backend": value}})


@pytest.mark.parametrize("value", ["false", 0, None])
def test_cache_requires_boolean(value):
    with pytest.raises(TypeError, match="bool"):
        Scene({"solver": {"backend": "python", "airfoil_cache": value}})


def test_missing_rust_fails_before_loading_aircraft(monkeypatch):
    monkeypatch.setattr(_backends.importlib, "import_module", missing)
    data = {"scene": {"aircraft": {"not_loaded": {"file": "missing-aircraft.json"}}}}
    with pytest.raises(ImportError, match="not installed"):
        Scene(data, backend="rust")
