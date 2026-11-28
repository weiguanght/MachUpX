"""Explicit, per-Scene backend selection; no global runtime patching."""

import importlib
import warnings

from machupX._numerics import checked_inputs, jacobian_numpy, trailing_numpy


BACKENDS = ("auto", "python", "rust", "rust_jacobian", "rust_trailing")
NATIVE_API_VERSION = 1
IMPINGEMENT_WARNING = (
    'MachUpX detected a trailing vortex impinging upon a control point. '
    'This can lead to greatly exaggerated induced velocities at the control point. '
    'See "Common Issues" in the documentation for more information. '
    'This warning can be suppressed by reducing "impingement_threshold" in the solver parameters.'
)


def _load_native(required):
    try:
        module = importlib.import_module("machupx_native")
    except ModuleNotFoundError as error:
        # Only an absent extension permits auto fallback. Broken dependencies do not.
        if error.name != "machupx_native":
            raise
        if not required:
            return None
        raise ImportError(
            "Rust backend requested but machupx-native is not installed. "
            "Build rust/machupx-python with maturin develop --release."
        ) from error
    if getattr(module, "API_VERSION", None) != NATIVE_API_VERSION:
        raise ImportError("machupx-native API mismatch: expected version {}".format(NATIVE_API_VERSION))
    if not callable(getattr(module, "jacobian", None)) or not callable(getattr(module, "trailing", None)):
        raise ImportError("machupx-native is missing required numerical functions")
    return module


class NumericalBackend:
    """Route each kernel independently and expose the actual execution choice."""

    def __init__(self, requested="auto"):
        if requested not in BACKENDS:
            raise ValueError("backend must be one of {}".format(", ".join(BACKENDS)))
        self.requested = requested
        self._native = None if requested == "python" else _load_native(required=requested != "auto")
        enabled = self._native is not None
        self.jacobian_backend = "rust" if enabled and requested != "rust_trailing" else "python"
        self.trailing_backend = "rust" if enabled and requested != "rust_jacobian" else "python"
        self._calls = {"jacobian": 0, "trailing": 0}

    @property
    def info(self):
        return {
            "requested": self.requested,
            "jacobian": self.jacobian_backend,
            "trailing": self.trailing_backend,
            "native_api_version": NATIVE_API_VERSION if self._native is not None else None,
            "calls": dict(self._calls),
        }

    def jacobian(self, inputs, output):
        if self.jacobian_backend == "rust":
            inputs = checked_inputs(inputs, output, contiguous=True)
            self._native.jacobian(inputs, output)
        else:
            jacobian_numpy(inputs, output)
        self._calls["jacobian"] += 1

    def trailing(self, inputs, warn=True):
        if self.trailing_backend == "rust":
            inputs = checked_inputs(inputs, contiguous=True)
            result, flags = self._native.trailing(inputs)
        else:
            result, flags = trailing_numpy(inputs)
        self._calls["trailing"] += 1
        if warn:
            # Distinct warning locations preserve the original default-filter behavior.
            if flags & 1:
                warnings.warn(IMPINGEMENT_WARNING)
            if flags & 2:
                warnings.warn(IMPINGEMENT_WARNING)
        return result, flags
