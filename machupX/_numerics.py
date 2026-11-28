"""Float64 numerical interface and retained NumPy reference implementations.

The first influence axis is the control point; the second is the vortex.
Inputs may be strided. Outputs are writable, C-contiguous, and never alias inputs.
"""

from numbers import Integral
from typing import NamedTuple

import numpy as np


class JacobianInputs(NamedTuple):
    n: int
    use_total_velocity: bool
    influence: np.ndarray
    local_velocity: np.ndarray
    w: np.ndarray
    dl: np.ndarray
    u_a: np.ndarray
    u_n: np.ndarray
    gamma: np.ndarray
    w_mag: np.ndarray
    ds: np.ndarray
    cl: np.ndarray
    cla: np.ndarray
    cl_re: np.ndarray
    cl_m: np.ndarray
    chord: np.ndarray
    nu: np.ndarray
    sos: np.ndarray
    speed: np.ndarray
    speed_sq: np.ndarray
    freestream_speed: np.ndarray
    v_a: np.ndarray
    v_n: np.ndarray


class TrailingInputs(NamedTuple):
    n: int
    warning_threshold: float
    r0: np.ndarray
    r1: np.ndarray
    mag0: np.ndarray
    mag1: np.ndarray
    u0: np.ndarray
    u1: np.ndarray
    constant: np.ndarray


def checked_inputs(inputs, output=None, contiguous=False):
    """Validate without dtype coercion; copy only non-C-contiguous input arrays."""
    if not isinstance(inputs, (JacobianInputs, TrailingInputs)):
        raise TypeError("Expected JacobianInputs or TrailingInputs")
    n = inputs.n
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("N must be a nonnegative integer")
    if isinstance(inputs, JacobianInputs):
        shapes = [(n, n, 3)] + [(n, 3)] * 5 + [(n,)] * 15
        if not isinstance(inputs.use_total_velocity, bool):
            raise TypeError("use_total_velocity must be a bool")
    elif isinstance(inputs, TrailingInputs):
        shapes = [(n, n, 3)] * 2 + [(n, n)] * 2 + [(n, 3)] * 2 + [(n, n, 3)]

    if output is not None:
        if not isinstance(output, np.ndarray) or output.dtype != np.dtype("float64"):
            raise TypeError("Output must be a native float64 ndarray")
        if output.shape != (n, n) or not output.flags.c_contiguous or not output.flags.writeable:
            raise ValueError("Output must be writable, C-contiguous, and have shape (N, N)")

    values = list(inputs[:2])
    copied = False
    for name, value, shape in zip(inputs._fields[2:], inputs[2:], shapes):
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype("float64"):
            raise TypeError("{} must be a native float64 ndarray".format(name))
        if value.shape != shape:
            raise ValueError("{} must have shape {}".format(name, shape))
        if output is not None and np.shares_memory(output, value):
            raise ValueError("Output must not alias input {}".format(name))
        if contiguous and not value.flags.c_contiguous:
            value = np.ascontiguousarray(value)
            copied = True
        values.append(value)
    return type(inputs)(*values) if copied else inputs


def jacobian_numpy(p, output):
    """Assemble the original Jacobian, including its existing broadcast axes."""
    p = checked_inputs(p, output)
    v_iji = np.einsum('ijk,ijk->ij', p.local_velocity[:, np.newaxis, :], p.influence)
    # Deliberately dl[j], not dl[i]. Changing it is a model change, not a port.
    output[:, :] = (2*p.gamma/p.w_mag)[:, np.newaxis] * np.einsum(
        'ijk,ijk->ij', p.w[:, np.newaxis, :], np.cross(p.influence, p.dl))
    if p.use_total_velocity:
        output[:, :] -= (2*p.ds*p.cl)[:, np.newaxis]*v_iji

    # Deliberately chord[j], matching CLRe[:,None] * chord in the original.
    cl_gamma_re = p.cl_re[:, np.newaxis]*p.chord/(p.nu*p.speed)[:, np.newaxis]*v_iji
    cl_gamma_m = p.cl_m[:, np.newaxis]/(p.sos*p.speed)[:, np.newaxis]*v_iji
    cl_gamma_alpha = p.cla[:, np.newaxis] * (
        p.v_a[:, np.newaxis]*np.einsum('ijk,ijk->ij', p.influence, p.u_n[:, np.newaxis])
        - p.v_n[:, np.newaxis]*np.einsum('ijk,ijk->ij', p.influence, p.u_a[:, np.newaxis])
    ) / (p.v_n*p.v_n+p.v_a*p.v_a)[:, np.newaxis]

    if p.use_total_velocity:
        output[:, :] -= (p.speed_sq*p.ds)[:, np.newaxis]*(cl_gamma_alpha+cl_gamma_re+cl_gamma_m)
    else:
        output[:, :] -= (p.freestream_speed*p.freestream_speed*p.ds)[:, np.newaxis]*(cl_gamma_alpha+cl_gamma_re+cl_gamma_m)
    output[np.diag_indices(p.n)] += 2*p.w_mag


def trailing_numpy(p):
    """Return the influence tensor and one impingement-warning bit per side."""
    p = checked_inputs(p)
    denom = p.mag0*(p.mag0-np.einsum('ijk,ijk->ij', p.u0[np.newaxis], p.r0))
    flags = int((np.abs(denom) < p.warning_threshold).any())
    side0 = np.where(denom[:, :, np.newaxis] > 1e-13,
                     np.nan_to_num(-np.cross(p.u0, p.r0)/denom[:, :, np.newaxis]), 0.0)
    denom = p.mag1*(p.mag1-np.einsum('ijk,ijk->ij', p.u1[np.newaxis], p.r1))
    flags |= int((np.abs(denom) < p.warning_threshold).any()) << 1
    side1 = np.where(denom[:, :, np.newaxis] > 1e-13,
                     np.nan_to_num(np.cross(p.u1, p.r1)/denom[:, :, np.newaxis]), 0.0)
    return 1/(4*np.pi)*(side0+p.constant+side1), flags
