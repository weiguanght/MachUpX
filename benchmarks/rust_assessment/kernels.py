"""Validated, zero-copy C ABI calls for the isolated Rust experiment.

Production integration would use PyO3/rust-numpy. This wrapper deliberately uses
only ctypes, so the numerical experiment adds no Python or Cargo dependency.
The wrapper's validation and ABI-call cost are included in Python timings.
"""
import ctypes as C
from pathlib import Path
import sys
import warnings

import numpy as np

DOUBLE_PTR = C.POINTER(C.c_double)
JAC_POINTER_FIELDS = (
    "influence", "local_velocity", "w", "dl", "u_a", "u_n", "gamma", "w_mag",
    "ds", "cl", "cla", "cl_re", "cl_m", "chord", "nu", "sos", "speed",
    "speed_sq", "freestream_speed", "v_a", "v_n",
)
TRAIL_POINTER_FIELDS = ("r0", "r1", "mag0", "mag1", "u0", "u1", "constant")


class JacobianInput(C.Structure):
    _fields_ = [("n", C.c_size_t), ("use_total_velocity", C.c_uint32)] + [
        (name, DOUBLE_PTR) for name in JAC_POINTER_FIELDS
    ]


class TrailingInput(C.Structure):
    _fields_ = [("n", C.c_size_t), ("warning_threshold", C.c_double)] + [
        (name, DOUBLE_PTR) for name in TRAIL_POINTER_FIELDS
    ]


_LIB = None
WARNING = ('MachUpX detected a trailing vortex impinging upon a control point. '
           'This can lead to greatly exaggerated induced velocities at the control point. '
           'See "Common Issues" in the documentation for more information. '
           'This warning can be suppressed by reducing "impingement_threshold" in the solver parameters.')


def library():
    global _LIB
    if _LIB is not None:
        return _LIB
    name = ("libmachupx_assessment.dylib" if sys.platform == "darwin" else
            "machupx_assessment.dll" if sys.platform == "win32" else
            "libmachupx_assessment.so")
    path = Path(__file__).resolve().parent / "target" / "release" / name
    if not path.is_file():
        raise FileNotFoundError(f"Build the release Rust crate first: {path}")
    lib = C.CDLL(str(path))
    lib.machupx_jacobian_input_size.restype = C.c_size_t
    lib.machupx_trailing_input_size.restype = C.c_size_t
    if lib.machupx_jacobian_input_size() != C.sizeof(JacobianInput):
        raise RuntimeError("Jacobian ABI layout mismatch")
    if lib.machupx_trailing_input_size() != C.sizeof(TrailingInput):
        raise RuntimeError("Trailing ABI layout mismatch")
    lib.machupx_assemble_jacobian.argtypes = [C.POINTER(JacobianInput), DOUBLE_PTR]
    lib.machupx_assemble_jacobian.restype = C.c_int32
    lib.machupx_assemble_trailing.argtypes = [C.POINTER(TrailingInput), DOUBLE_PTR]
    lib.machupx_assemble_trailing.restype = C.c_int32
    lib.machupx_time_jacobian_ns.argtypes = [C.POINTER(JacobianInput), DOUBLE_PTR, C.c_size_t]
    lib.machupx_time_jacobian_ns.restype = C.c_double
    lib.machupx_time_trailing_ns.argtypes = [C.POINTER(TrailingInput), DOUBLE_PTR, C.c_size_t]
    lib.machupx_time_trailing_ns.restype = C.c_double
    _LIB = lib
    return lib


def _array(value, shape):
    arr = np.asarray(value)
    if arr.dtype != np.dtype(np.float64):
        raise TypeError(f"Expected native float64, got {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {arr.shape}")
    return np.ascontiguousarray(arr)


def _ptr(arr):
    return arr.ctypes.data_as(DOUBLE_PTR)


def jacobian(scene, output, projected, native_repeat=None):
    n = int(scene._N)
    if n < 0:
        raise ValueError("Negative N")
    if (output.dtype != np.dtype(np.float64) or output.shape != (n, n)
            or not output.flags.c_contiguous or not output.flags.writeable):
        raise ValueError("Output must be a writable contiguous float64 N-by-N matrix")
    plane = scene._use_in_plane
    values = [
        projected, scene._v_i_in_plane if plane else scene._v_i,
        scene._w_i, scene._dl, scene._u_a, scene._u_n,
        scene._gamma, scene._w_i_mag, scene._dS, scene._CL, scene._CLa,
        scene._CLRe, scene._CLM, scene._c_bar, scene._nu, scene._a,
        scene._V_i_in_plane if plane else scene._V_i,
        scene._V_i_in_plane_2 if plane else scene._V_i_2,
        scene._V_inf_in_plane if plane else scene._V_inf,
        scene._v_a, scene._v_n,
    ]
    shapes = [(n, n, 3)] + [(n, 3)] * 5 + [(n,)] * 15
    arrays = [_array(value, shape) for value, shape in zip(values, shapes)]
    if any(np.shares_memory(output, arr) for arr in arrays):
        raise ValueError("Output must not alias an input")
    params = JacobianInput(n, int(scene._use_total_velocity), *[_ptr(arr) for arr in arrays])
    if native_repeat is not None:
        return library().machupx_time_jacobian_ns(C.byref(params), _ptr(output), int(native_repeat))
    status = library().machupx_assemble_jacobian(C.byref(params), _ptr(output))
    if status != 0:
        raise RuntimeError(f"Rust Jacobian kernel failed: {status}")
    return output


def trailing(scene, warn=True, native_repeat=None):
    n = int(scene._N)
    if n < 0:
        raise ValueError("Negative N")
    values = [scene._r_0_joint, scene._r_1_joint,
              scene._r_0_joint_mag, scene._r_1_joint_mag,
              scene._u_trailing_0, scene._u_trailing_1, scene._V_ji_const]
    shapes = [(n, n, 3), (n, n, 3), (n, n), (n, n), (n, 3), (n, 3), (n, n, 3)]
    arrays = [_array(value, shape) for value, shape in zip(values, shapes)]
    output = np.empty((n, n, 3), dtype=np.float64)
    params = TrailingInput(n, float(scene._impingement_threshold), *[_ptr(arr) for arr in arrays])
    if native_repeat is not None:
        return library().machupx_time_trailing_ns(C.byref(params), _ptr(output), int(native_repeat))
    flags = library().machupx_assemble_trailing(C.byref(params), _ptr(output))
    if flags < 0:
        raise RuntimeError(f"Rust trailing kernel failed: {flags}")
    if warn:
        for bit in (1, 2):
            if flags & bit:
                warnings.warn(WARNING, stacklevel=2)
    return output, flags
