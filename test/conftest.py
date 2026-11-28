"""Configure original regression tests without replacing numerical implementations."""

from functools import wraps

import pytest


def pytest_addoption(parser):
    parser.addoption("--numerical-backend", choices=[
        "auto", "python", "rust", "rust_jacobian", "rust_trailing"], default=None)
    parser.addoption("--airfoil-cache", choices=["on", "off"], default=None)
    parser.addoption("--induced-velocity", choices=["einsum", "packed"], default=None)
    parser.addoption("--early-stop", choices=["on", "off"], default=None)
    parser.addoption("--lazy-jacobian", choices=["on", "off"], default=None)
    parser.addoption("--airfoil-batch", choices=["on", "off"], default=None)
    parser.addoption("--airfoil-span-cache", choices=["on", "off"], default=None)


@pytest.fixture
def numerical_configuration(request):
    config = {}
    backend = request.config.getoption("--numerical-backend")
    cache = request.config.getoption("--airfoil-cache")
    velocity = request.config.getoption("--induced-velocity")
    early_stop = request.config.getoption("--early-stop")
    if backend is not None:
        config["backend"] = backend
    if cache is not None:
        config["airfoil_cache"] = cache == "on"
    if velocity is not None:
        config["induced_velocity"] = velocity
    if early_stop is not None:
        config["early_stop"] = early_stop == "on"
    for name in ("lazy_jacobian", "airfoil_batch", "airfoil_span_cache"):
        value = request.config.getoption("--"+name.replace("_", "-"))
        if value is not None:
            config[name] = value == "on"
    return config


@pytest.fixture(autouse=True)
def configure_original_scenes(request, monkeypatch, numerical_configuration):
    # New independent tests explicitly choose their backends and must not be overridden.
    if not numerical_configuration or "numerics_tests" in request.node.path.parts:
        return
    from machupX import Scene
    original = Scene.__init__

    @wraps(original)
    def initialize(self, *args, **kwargs):
        for key, value in numerical_configuration.items():
            kwargs.setdefault(key, value)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Scene, "__init__", initialize)
