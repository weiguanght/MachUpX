"""Independent per-kernel NumPy/Rust comparisons and isolated backend checks."""
import copy
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from baseline import fragments, inputs
import kernels
from runtime_patch import install_backend

REFERENCE = fragments()


def equal_arrays(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-12, atol=1e-10)


def equal_results(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            equal_results(actual[key], value)
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def synthetic_jacobian(plane, total, n=8):
    rng = np.random.default_rng(20261128)
    unit = lambda: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(rng.normal(size=(n, 3)))
    s = SimpleNamespace(_N=n, _use_in_plane=plane, _use_total_velocity=total)
    s._V_ji = rng.normal(scale=0.01, size=(n, n, 3))
    s._u_a, s._u_n, us = unit(), unit(), unit()
    s._P_in_plane = np.eye(3)[None] - us[:, :, None] * us[:, None, :]
    s._v_i = rng.normal(size=(n, 3)) * 10 + 40
    s._v_i_in_plane = (s._P_in_plane @ s._v_i[:, :, None]).reshape(n, 3)
    s._V_i_2 = np.einsum('ij,ij->i', s._v_i, s._v_i)
    s._V_i = np.sqrt(s._V_i_2)
    s._V_i_in_plane_2 = np.einsum('ij,ij->i', s._v_i_in_plane, s._v_i_in_plane)
    s._V_i_in_plane = np.sqrt(s._V_i_in_plane_2)
    s._V_inf = rng.uniform(30, 60, n)
    s._V_inf_in_plane = rng.uniform(20, 40, n)
    s._dl = rng.normal(size=(n, 3))
    s._w_i = np.cross(s._v_i, s._dl)
    s._w_i_mag = np.linalg.norm(s._w_i, axis=1)
    s._gamma = rng.uniform(-2, 2, n)
    s._dS = rng.uniform(0.1, 0.4, n)
    s._CL = rng.uniform(-1, 1, n)
    s._CLa = rng.uniform(5, 7, n)
    s._CLRe = rng.uniform(-1e-6, 1e-6, n)
    s._CLM = rng.uniform(-0.5, 0.5, n)
    s._c_bar = rng.uniform(0.1, 2, n)
    s._nu = rng.uniform(1e-5, 2e-5, n)
    s._a = rng.uniform(300, 350, n)
    s._v_a = np.einsum('ij,ij->i', s._v_i, s._u_a)
    s._v_n = np.einsum('ij,ij->i', s._v_i, s._u_n)
    projected = np.matmul(s._P_in_plane, s._V_ji[:, :, :, None]).reshape(n, n, 3) if plane else s._V_ji
    return s, projected


@pytest.mark.parametrize('plane,total', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('strided', [False, True])
def test_jacobian_flags_nonzero_derivatives_and_strides(plane, total, strided):
    s, projected = synthetic_jacobian(plane, total)
    if strided:
        projected = projected[::-1]
        s._c_bar = s._c_bar[::-1]
    expected = np.empty((s._N, s._N))
    actual = np.empty_like(expected)
    REFERENCE['jacobian_assembly'](s, expected, projected)
    kernels.jacobian(s, actual, projected)
    equal_arrays(actual, expected)


def test_jacobian_zero_denominators_preserve_nan_inf_masks():
    s, projected = synthetic_jacobian(True, True)
    s._V_i_in_plane[0] = 0
    s._v_a[1] = s._v_n[1] = 0
    s._w_i_mag[2] = 0
    expected = np.empty((s._N, s._N))
    with np.errstate(all='ignore'):
        REFERENCE['jacobian_assembly'](s, expected, projected)
    actual = np.empty_like(expected)
    kernels.jacobian(s, actual, projected)
    equal_arrays(actual, expected)


def test_jacobian_rejects_aliasing_output_and_bad_dtype():
    s, projected = synthetic_jacobian(False, True)
    alias = projected.reshape(-1)[:s._N * s._N].reshape(s._N, s._N)
    with pytest.raises(ValueError, match='alias'):
        kernels.jacobian(s, alias, projected)
    with pytest.raises(TypeError, match='float64'):
        kernels.jacobian(s, np.empty((s._N, s._N)), projected.astype(np.float32))
    with pytest.raises(ValueError, match='Output'):
        kernels.jacobian(s, np.empty((s._N, s._N)).T, projected)


def synthetic_trailing(n=8):
    rng = np.random.default_rng(211)
    s = SimpleNamespace(_N=n, _impingement_threshold=1e-10)
    s._r_0_joint = rng.normal(size=(n, n, 3))
    s._r_1_joint = rng.normal(size=(n, n, 3))
    s._r_0_joint_mag = np.linalg.norm(s._r_0_joint, axis=-1)
    s._r_1_joint_mag = np.linalg.norm(s._r_1_joint, axis=-1)
    s._u_trailing_0 = rng.normal(size=(n, 3))
    s._u_trailing_0 /= np.linalg.norm(s._u_trailing_0, axis=1, keepdims=True)
    s._u_trailing_1 = rng.normal(size=(n, 3))
    s._u_trailing_1 /= np.linalg.norm(s._u_trailing_1, axis=1, keepdims=True)
    s._V_ji_const = rng.normal(size=(n, n, 3))
    return s


def trailing_flags(s):
    d0 = s._r_0_joint_mag * (s._r_0_joint_mag - np.einsum('ijk,ijk->ij', s._u_trailing_0[None], s._r_0_joint))
    d1 = s._r_1_joint_mag * (s._r_1_joint_mag - np.einsum('ijk,ijk->ij', s._u_trailing_1[None], s._r_1_joint))
    return int((np.abs(d0) < s._impingement_threshold).any()) | (int((np.abs(d1) < s._impingement_threshold).any()) << 1)


@pytest.mark.parametrize('strided', [False, True])
def test_trailing_random_and_strided_arrays(strided):
    s = synthetic_trailing()
    if strided:
        s._r_0_joint = s._r_0_joint[::-1]
        s._r_0_joint_mag = s._r_0_joint_mag[::-1]
    expected = REFERENCE['trailing_influence'](s).copy()
    actual, flags = kernels.trailing(s)
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)


@pytest.mark.parametrize('mag', [0, np.nextafter(1e-13, 0), 1e-13, np.nextafter(1e-13, np.inf), 2e-13])
def test_trailing_numerical_cutoff_boundary(mag):
    s = synthetic_trailing(1)
    s._r_0_joint = np.array([[[mag - 1, 1.0, 0.0]]])
    s._r_0_joint_mag = np.array([[mag]], dtype=float)
    s._u_trailing_0 = np.array([[1.0, 0.0, 0.0]])
    s._r_1_joint = np.zeros((1, 1, 3))
    s._r_1_joint_mag = np.zeros((1, 1))
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        expected = REFERENCE['trailing_influence'](s).copy()
    actual, flags = kernels.trailing(s, warn=False)
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)


@pytest.mark.parametrize('threshold', [0, 1e-10, 1e-6])
def test_trailing_warning_threshold_is_not_the_numerical_cutoff(threshold):
    s = synthetic_trailing(1)
    s._impingement_threshold = threshold
    s._r_0_joint = np.array([[[0.0, 1.0, 0.0]]])
    s._r_0_joint_mag = np.array([[1e-7]])
    with warnings.catch_warnings(record=True) as old, np.errstate(all='ignore'):
        warnings.simplefilter('always')
        expected = REFERENCE['trailing_influence'](s).copy()
    with warnings.catch_warnings(record=True) as new:
        warnings.simplefilter('always')
        actual, flags = kernels.trailing(s)
    equal_arrays(actual, expected)
    assert flags == trailing_flags(s)
    assert [str(w.message) for w in new] == [str(w.message) for w in old]


def test_trailing_nan_and_infinity_match_numpy():
    s = synthetic_trailing(3)
    s._r_0_joint[0, 0] = [1, -1, 0]
    s._r_0_joint_mag[0, 0] = 1
    s._u_trailing_0[0] = [1e308, 1e308, 0]
    s._r_1_joint[1, 1] = np.nan
    s._V_ji_const[2, 2, 1] = np.inf
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        expected = REFERENCE['trailing_influence'](s).copy()
    actual, flags = kernels.trailing(s, warn=False)
    equal_arrays(actual, expected)
    with np.errstate(all='ignore'):
        assert flags == trailing_flags(s)


@pytest.mark.parametrize('case', ['single_N100', 'flying_wing', 'two_aircraft_N400', 'database_wing_N200'])
@pytest.mark.parametrize('backend', ['rust_jacobian', 'rust_trailing', 'rust_both'])
def test_real_scenes_with_each_kernel_replaced_independently(case, backend):
    import machupX as MX
    if case == 'database_wing_N200':
        from assessment_airfoil_cache import install_cache
        install_cache()
    install_backend('python')
    s = MX.Scene(inputs(case))
    expected = copy.deepcopy(s.solve_forces())
    gamma = s._gamma.copy()
    try:
        install_backend(backend)
        actual = s.solve_forces()
        np.testing.assert_allclose(s._gamma, gamma, rtol=0, atol=1e-10)
        equal_results(actual, expected)
        if backend in ('rust_jacobian', 'rust_both'):
            assert s._assessment_jacobian_calls > 0
        if backend in ('rust_trailing', 'rust_both'):
            assert s._assessment_trailing_calls > 0
    finally:
        install_backend('python')
