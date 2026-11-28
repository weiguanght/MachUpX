import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from machupX._numerics import JacobianInputs, TrailingInputs

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "machupx_legacy_numpy", ROOT / "benchmarks" / "rust_assessment" / "legacy_numpy.py")
LEGACY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LEGACY)


@pytest.fixture
def native():
    try:
        import machupx_native
    except ModuleNotFoundError as error:
        if error.name != "machupx_native":
            raise
        pytest.skip("optional machupx-native is not installed")
    return machupx_native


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


def synthetic_jacobian(plane=True, total=True, n=8):
    rng = np.random.default_rng(20261128)

    def unit():
        x = rng.normal(size=(n, 3))
        return x/np.linalg.norm(x, axis=1, keepdims=True)

    s = SimpleNamespace(_N=n, _use_in_plane=plane, _use_total_velocity=total)
    s._V_ji = rng.normal(scale=0.01, size=(n, n, 3))
    s._u_a, s._u_n, us = unit(), unit(), unit()
    s._P_in_plane = np.eye(3)[None]-us[:, :, None]*us[:, None, :]
    s._v_i = rng.normal(size=(n, 3))*10+40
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
    projected = (np.matmul(s._P_in_plane, s._V_ji[:, :, :, None]).reshape(n, n, 3)
                 if plane else s._V_ji)
    return s, projected


def jacobian_inputs(s, projected):
    plane = s._use_in_plane
    return JacobianInputs(
        s._N, s._use_total_velocity, projected,
        s._v_i_in_plane if plane else s._v_i, s._w_i, s._dl, s._u_a, s._u_n,
        s._gamma, s._w_i_mag, s._dS, s._CL, s._CLa, s._CLRe, s._CLM,
        s._c_bar, s._nu, s._a,
        s._V_i_in_plane if plane else s._V_i,
        s._V_i_in_plane_2 if plane else s._V_i_2,
        s._V_inf_in_plane if plane else s._V_inf, s._v_a, s._v_n,
    )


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


def trailing_inputs(s):
    return TrailingInputs(s._N, s._impingement_threshold,
                          s._r_0_joint, s._r_1_joint,
                          s._r_0_joint_mag, s._r_1_joint_mag,
                          s._u_trailing_0, s._u_trailing_1, s._V_ji_const)


def trailing_flags(s):
    d0 = s._r_0_joint_mag*(s._r_0_joint_mag-np.einsum(
        'ijk,ijk->ij', s._u_trailing_0[None], s._r_0_joint))
    d1 = s._r_1_joint_mag*(s._r_1_joint_mag-np.einsum(
        'ijk,ijk->ij', s._u_trailing_1[None], s._r_1_joint))
    return (int((np.abs(d0) < s._impingement_threshold).any())
            | int((np.abs(d1) < s._impingement_threshold).any()) << 1)
