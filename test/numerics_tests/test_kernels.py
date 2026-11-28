"""Compare each implementation against the frozen pre-refactor NumPy oracle."""

import warnings

import numpy as np
import pytest

from machupX._backends import NumericalBackend
from machupX._numerics import checked_inputs
from ._fixtures import (LEGACY, equal_arrays, jacobian_inputs, native,
                        synthetic_jacobian, synthetic_trailing, trailing_flags, trailing_inputs)


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "rust":
        request.getfixturevalue("native")
    return NumericalBackend(request.param)


@pytest.mark.parametrize("plane,total", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("strided", [False, True])
def test_jacobian_flags_derivatives_and_strides(backend, plane, total, strided):
    s, projected = synthetic_jacobian(plane, total)
    if strided:
        projected = projected[::-1]
        s._c_bar = s._c_bar[::-1]
    expected = np.empty((s._N, s._N))
    actual = np.empty_like(expected)
    LEGACY.jacobian_assembly(s, expected, projected)
    p = jacobian_inputs(s, projected)
    snapshots = [x.copy() for x in p[2:]]
    backend.jacobian(p, actual)
    equal_arrays(actual, expected)
    for before, after in zip(snapshots, p[2:]):
        np.testing.assert_array_equal(before, after)
    assert backend.info["calls"]["jacobian"] == 1


def test_jacobian_nan_inf_masks_at_zero_denominators(backend):
    s, projected = synthetic_jacobian()
    s._V_i_in_plane[0] = 0
    s._v_a[1] = s._v_n[1] = 0
    s._w_i_mag[2] = 0
    expected = np.empty((s._N, s._N))
    actual = np.empty_like(expected)
    with np.errstate(all="ignore"):
        LEGACY.jacobian_assembly(s, expected, projected)
        backend.jacobian(jacobian_inputs(s, projected), actual)
    equal_arrays(actual, expected)


@pytest.mark.parametrize("invalid", ["float32", "big_endian", "shape", "alias", "strided_output", "readonly_output"])
def test_jacobian_boundary_rejects_invalid_arrays(backend, invalid):
    s, projected = synthetic_jacobian(False, True)
    p = jacobian_inputs(s, projected)
    output = np.empty((s._N, s._N))
    if invalid == "float32":
        p = p._replace(influence=p.influence.astype(np.float32))
    elif invalid == "big_endian":
        p = p._replace(influence=p.influence.astype(">f8"))
    elif invalid == "shape":
        p = p._replace(chord=np.ones(s._N+1))
    elif invalid == "alias":
        output = p.influence.reshape(-1)[:s._N*s._N].reshape(s._N, s._N)
    elif invalid == "strided_output":
        output = output.T
    else:
        output.flags.writeable = False
    with pytest.raises((TypeError, ValueError)):
        backend.jacobian(p, output)
    assert backend.info["calls"]["jacobian"] == 0


@pytest.mark.parametrize("invalid", [-1, 1.5, True])
def test_checked_size_is_an_integer(invalid):
    s, v = synthetic_jacobian()
    with pytest.raises(ValueError, match="integer"):
        checked_inputs(jacobian_inputs(s, v)._replace(n=invalid))


def test_checked_boundary_requires_named_input():
    with pytest.raises(TypeError, match="Inputs"):
        checked_inputs(())


@pytest.mark.parametrize("invalid", ["float32", "big_endian", "shape", "strides", "fortran", "readonly_output", "alias", "fields"])
def test_raw_native_jacobian_validates_before_running(native, invalid):
    s, v = synthetic_jacobian(False, True)
    p = jacobian_inputs(s, v)
    output = np.empty((s._N, s._N))
    if invalid == "float32":
        p = p._replace(influence=v.astype(np.float32))
    elif invalid == "big_endian":
        p = p._replace(influence=v.astype(">f8"))
    elif invalid == "shape":
        p = p._replace(dl=np.ones((s._N, 4)))
    elif invalid == "strides":
        p = p._replace(influence=v[::-1])
    elif invalid == "fortran":
        p = p._replace(influence=np.asfortranarray(v))
    elif invalid == "readonly_output":
        output.flags.writeable = False
    elif invalid == "alias":
        output = v.reshape(-1)[:s._N*s._N].reshape(s._N, s._N)
    else:
        p = tuple(p[:-1])
    # Panics/PanicException are not accepted as normal validation errors.
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        native.jacobian(p, output)


@pytest.mark.parametrize("strided", [False, True])
def test_trailing_random_and_strided(backend, strided):
    s = synthetic_trailing()
    if strided:
        s._r_0_joint = s._r_0_joint[::-1]
        s._r_0_joint_mag = s._r_0_joint_mag[::-1]
    expected = LEGACY.trailing_influence(s).copy()
    p = trailing_inputs(s)
    snapshots = [x.copy() for x in p[2:]]
    actual, flags = backend.trailing(p)
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)
    for before, after in zip(snapshots, p[2:]):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("denom", [0.0, np.nextafter(1e-13, 0), 1e-13,
                                  np.nextafter(1e-13, np.inf), 2e-13, -1e-8])
def test_trailing_positive_cutoff_boundary(backend, denom):
    s = synthetic_trailing(1)
    s._r_0_joint = np.array([[[denom-1, 1.0, 0.0]]])
    s._r_0_joint_mag = np.array([[denom]])
    s._u_trailing_0 = np.array([[1.0, 0.0, 0.0]])
    s._r_1_joint = np.zeros((1, 1, 3))
    s._r_1_joint_mag = np.zeros((1, 1))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        expected = LEGACY.trailing_influence(s).copy()
        actual, flags = backend.trailing(trailing_inputs(s), warn=False)
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)


@pytest.mark.parametrize("threshold", [0.0, 1e-10, 1e-6])
def test_trailing_warning_threshold_separate_from_cutoff(backend, threshold):
    s = synthetic_trailing(1)
    s._impingement_threshold = threshold
    s._r_0_joint = np.array([[[0.0, 1.0, 0.0]]])
    s._r_0_joint_mag = np.array([[1e-7]])
    with warnings.catch_warnings(record=True) as old, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        expected = LEGACY.trailing_influence(s).copy()
    with warnings.catch_warnings(record=True) as new, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        actual, flags = backend.trailing(trailing_inputs(s))
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)
    assert [str(w.message) for w in new] == [str(w.message) for w in old]


def test_trailing_default_warning_filter_keeps_both_sides(backend):
    s = synthetic_trailing(1)
    s._r_0_joint_mag[:] = s._r_1_joint_mag[:] = 0
    with warnings.catch_warnings(record=True) as captured, np.errstate(all="ignore"):
        warnings.simplefilter("default")
        _, flags = backend.trailing(trailing_inputs(s))
    assert flags == 3
    assert len(captured) == 2


def test_trailing_nan_infinity_and_sanitization(backend):
    s = synthetic_trailing(3)
    s._r_0_joint[0, 0] = [1, -1, 0]
    s._r_0_joint_mag[0, 0] = 1
    s._u_trailing_0[0] = [1e308, 1e308, 0]
    s._r_1_joint[1, 1] = np.nan
    s._V_ji_const[2, 2, 1] = np.inf
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        expected = LEGACY.trailing_influence(s).copy()
        actual, flags = backend.trailing(trailing_inputs(s), warn=False)
        expected_flags = trailing_flags(s)
    equal_arrays(actual, expected)
    assert flags == expected_flags


@pytest.mark.parametrize("invalid", ["shape", "dtype", "strides", "fields"])
def test_raw_native_trailing_validates_inputs(native, invalid):
    p = trailing_inputs(synthetic_trailing())
    if invalid == "shape":
        p = p._replace(u0=p.u0[:, :2])
    elif invalid == "dtype":
        p = p._replace(mag0=p.mag0.astype(np.float32))
    elif invalid == "strides":
        p = p._replace(r0=p.r0[::-1])
    else:
        p = tuple(p[:-1])
    with pytest.raises((TypeError, ValueError)):
        native.trailing(p)


def test_empty_kernels(backend):
    s, v = synthetic_jacobian(n=0)
    output = np.empty((0, 0))
    backend.jacobian(jacobian_inputs(s, v), output)
    actual, flags = backend.trailing(trailing_inputs(synthetic_trailing(0)))
    assert actual.shape == (0, 0, 3)
    assert flags == 0
