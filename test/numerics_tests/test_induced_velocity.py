"""Independent layout, cache-lifecycle and IEEE754 contraction comparisons."""

import weakref

import numpy as np
import pytest

from machupX._induced_velocity import InducedVelocity
from ._fixtures import equal_arrays


@pytest.mark.parametrize("n", [0, 1, 7, 37])
@pytest.mark.parametrize("layout", ["C", "F", "strided", "reversed"])
@pytest.mark.parametrize("method", ["einsum", "packed"])
def test_contraction_preserves_axes_and_inputs(n, layout, method):
    rng = np.random.default_rng(391)
    influence = rng.normal(size=(n, n, 3))
    if layout == "F":
        influence = np.asfortranarray(influence)
    elif layout == "strided":
        influence = rng.normal(size=(n, 2*n, 6))[:, ::2, ::2]
    elif layout == "reversed":
        influence = influence[::-1, ::-1, ::-1]
    gamma = rng.normal(size=2*n)[::2]
    before, gamma_before = influence.copy(), gamma.copy()
    expected = np.einsum('ijk,j->ik', influence, gamma)
    kernel = InducedVelocity(method)
    actual = kernel.evaluate(influence, gamma)
    equal_arrays(actual, expected)
    assert actual.shape == (n, 3)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(influence, before)
    np.testing.assert_array_equal(gamma, gamma_before)
    assert kernel.builds == int(method == "packed")
    assert kernel.packed_bytes == (24*n*n if method == "packed" else 0)
    if method == "einsum":
        np.testing.assert_array_equal(actual, expected)


def test_layout_reused_only_while_influence_is_unchanged():
    rng = np.random.default_rng(83)
    influence = rng.normal(size=(11, 11, 3))
    gamma = rng.normal(size=11)
    kernel = InducedVelocity("packed")
    for factor in (1.0, -2.0, 0.0):
        equal_arrays(kernel.evaluate(influence, factor*gamma),
                     np.einsum('ijk,j->ik', influence, factor*gamma))
        assert kernel.builds == 1
    replacement = influence+0.5
    equal_arrays(kernel.evaluate(replacement, gamma),
                 np.einsum('ijk,j->ik', replacement, gamma))
    assert kernel.builds == 2
    replacement *= 2
    kernel.invalidate()
    equal_arrays(kernel.evaluate(replacement, gamma),
                 np.einsum('ijk,j->ik', replacement, gamma))
    assert kernel.builds == 3
    smaller = influence[:3, :3]
    equal_arrays(kernel.evaluate(smaller, gamma[:3]),
                 np.einsum('ijk,j->ik', smaller, gamma[:3]))
    assert kernel.builds == 4
    assert kernel.packed_bytes == 24*3*3


def test_invalidation_releases_source_and_packed_storage():
    kernel = InducedVelocity("packed")
    influence = np.ones((5, 5, 3))
    source_ref = weakref.ref(influence)
    kernel.evaluate(influence, np.ones(5))
    packed_ref = weakref.ref(kernel._packed)
    del influence
    assert source_ref() is not None
    kernel.invalidate()
    assert source_ref() is None
    assert packed_ref() is None
    assert kernel.packed_bytes == 0
    assert kernel.builds == 1


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", ["influence", "gamma"])
@pytest.mark.parametrize("zero_gamma", [False, True])
def test_nonfinite_masks_and_numpy_error_state_match_einsum(value, where, zero_gamma):
    influence = np.ones((5, 5, 3))
    gamma = np.zeros(5) if zero_gamma else np.linspace(-2.0, 2.0, 5)
    if where == "influence":
        influence[1, 2, 0] = value
        influence[3, 1, 2] = -value
    else:
        gamma[2] = value
    kernel = InducedVelocity("packed")
    with np.errstate(all="raise"):
        error_state = np.geterr()
        expected = np.einsum('ijk,j->ik', influence, gamma)
        actual = kernel.evaluate(influence, gamma)
        assert np.geterr() == error_state
    equal_arrays(actual, expected)
    assert kernel.fallbacks == 1


@pytest.mark.parametrize("scenario", ["overflow", "cancellation", "underflow"])
def test_extreme_finite_values_keep_einsum_semantics(scenario):
    influence = np.ones((4, 4, 3))
    gamma = np.ones(4)
    if scenario == "overflow":
        influence *= 1e308
        gamma *= 1e308
    elif scenario == "cancellation":
        influence[:, :2] *= 1e308
        influence[:, 2:] *= -1e308
    else:
        influence *= 1e-300
        gamma *= 1e-300
    kernel = InducedVelocity("packed")
    with np.errstate(all="raise"):
        error_state = np.geterr()
        expected = np.einsum('ijk,j->ik', influence, gamma)
        actual = kernel.evaluate(influence, gamma)
        assert np.geterr() == error_state
    equal_arrays(actual, expected)
    assert kernel.fallbacks == int(scenario != "underflow")


@pytest.mark.parametrize("value", [None, True, 1, [], {}, "invalid", "PACKED"])
def test_method_is_explicit(value):
    with pytest.raises(ValueError, match="induced_velocity"):
        InducedVelocity(value)
