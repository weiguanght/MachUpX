"""Cached interpolation versus the unmodified airfoil_db implementation."""

import copy
import itertools

import numpy as np
import pytest
from airfoil_db import Airfoil, DatabaseBoundsError

from machupX._airfoil import CachedAirfoil


def database(path, dimensions=2, offset=0.0):
    axes = [np.linspace(-0.2, 0.2, 5), np.array([1e6, 2e6, 3e6]), np.array([0.0, 0.3, 0.6])]
    points = np.array(list(itertools.product(*axes[:dimensions])))
    a = points[:, 0]
    r = points[:, 1]/1e6 if dimensions > 1 else 1.0
    m = points[:, 2] if dimensions > 2 else 0.0
    coefficients = np.column_stack((
        5*a*(1+0.05*r+0.1*m)+offset,
        0.02+a*a+0.001*r+0.002*m+offset,
        -0.02+0.1*a+0.001*r-0.01*m+offset,
    ))
    values = np.column_stack((points, coefficients))
    order = np.random.default_rng(93).permutation(len(values))
    np.savetxt(path, values[order], header=" ".join(["alpha", "Rey", "Mach"][:dimensions]+["CL", "CD", "Cm"]))
    return path


def pair(path, enabled=True):
    base = Airfoil("test", {"type": "linear"})
    cached = CachedAirfoil("test", {"type": "linear"}, cache_enabled=enabled)
    base.import_database(filename=str(path))
    cached.import_database(filename=str(path))
    return base, cached


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("query", [{}, {"alpha": 0.027}, {"alpha": np.array([0.027])},
                                  {"alpha": np.array([-0.12, 0.027, 0.13]), "Rey": np.array([1.5e6, 2e6, 2.5e6]), "Mach": 0.25}])
def test_coefficients_shapes_defaults_and_reuse(tmp_path, dimensions, query):
    base, cached = pair(database(tmp_path / "db.txt", dimensions))
    for method in ("get_CL", "get_CD", "get_Cm"):
        expected = getattr(base, method)(**query)
        actual = getattr(cached, method)(**query)
        assert type(actual) is type(expected)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert cached.database_cache_info["builds"] == 1


@pytest.mark.parametrize("dimensions", [1, 2, 3])
def test_finite_difference_derivatives_reuse_cache(tmp_path, dimensions):
    base, cached = pair(database(tmp_path / "db.txt", dimensions))
    query = {"alpha": np.array([-0.075, 0.035, 0.125]), "Rey": 2e6, "Mach": 0.3}
    for method in ("get_CLa", "get_CLRe", "get_CLM"):
        np.testing.assert_allclose(getattr(cached, method)(**query),
                                   getattr(base, method)(**query), rtol=0, atol=1e-12)
    assert cached.database_cache_info["builds"] == 1


@pytest.mark.parametrize("dimensions", [1, 2, 3])
@pytest.mark.parametrize("data_index", [0, 1, 2])
def test_bounds_exception_indices_and_arguments_unchanged(tmp_path, dimensions, data_index):
    base, cached = pair(database(tmp_path / "db.txt", dimensions))
    query = {"alpha": np.array([0.0, 0.25, -0.15, -0.3]), "Rey": 2e6, "Mach": 0.3}
    with pytest.raises(DatabaseBoundsError) as old:
        base._get_database_data(data_index, **query)
    with pytest.raises(DatabaseBoundsError) as new:
        cached._get_database_data(data_index, **query)
    assert str(new.value) == str(old.value)
    assert new.value.airfoil == old.value.airfoil
    np.testing.assert_array_equal(new.value.exception_indices, old.value.exception_indices)
    assert new.value.inputs_dict.keys() == old.value.inputs_dict.keys()
    for key in query:
        np.testing.assert_array_equal(new.value.inputs_dict[key], old.value.inputs_dict[key])


def test_disabled_cache_delegates_to_upstream(tmp_path, monkeypatch):
    base, cached = pair(database(tmp_path / "db.txt"), enabled=False)
    import airfoil_db.airfoil as upstream
    original = upstream.interp.griddata
    calls = []

    def griddata(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(upstream.interp, "griddata", griddata)
    for method in ("get_CL", "get_CD", "get_Cm"):
        np.testing.assert_allclose(getattr(cached, method)(alpha=0.027),
                                   getattr(base, method)(alpha=0.027), rtol=0, atol=1e-14)
    assert len(calls) == 6
    assert cached.database_cache_info["builds"] == 0


@pytest.mark.parametrize("update_type", [True, False])
def test_reimport_invalidates_cache(tmp_path, update_type):
    base, cached = pair(database(tmp_path / "first.txt"))
    cached.get_CL(alpha=0.027)
    path = database(tmp_path / "second.txt", offset=0.4)
    previous_norms = cached._data_norms
    base.import_database(filename=str(path), update_type=update_type)
    cached.import_database(filename=str(path), update_type=update_type)
    assert cached.database_cache_info["ready"] is False
    if not update_type:
        assert cached._data_norms is previous_norms
    np.testing.assert_allclose(cached.get_CL(alpha=0.027), base.get_CL(alpha=0.027), rtol=0, atol=1e-14)
    assert cached.database_cache_info["builds"] == 2


@pytest.mark.parametrize("mutation", ["coefficients", "replacement", "coordinates"])
def test_documented_direct_edit_invalidation(tmp_path, mutation):
    base, cached = pair(database(tmp_path / "db.txt"))
    cached.get_CL(alpha=0.027)
    if mutation == "coefficients":
        for obj in (base, cached):
            obj._data[:, obj._num_dofs] += 0.3
        cached.invalidate_database_cache()
    elif mutation == "replacement":
        for obj in (base, cached):
            obj._data = obj._data.copy()
            obj._data[:, obj._num_dofs] += 0.3
    else:
        for obj in (base, cached):
            obj._data[:, 0] *= 2
            obj.set_type("database")
    np.testing.assert_allclose(cached.get_CL(alpha=0.027), base.get_CL(alpha=0.027), rtol=0, atol=1e-14)
    assert cached.database_cache_info["builds"] == 2


def test_type_switch_discards_cache(tmp_path):
    base, cached = pair(database(tmp_path / "db.txt"))
    cached.get_CL(alpha=0.027)
    for obj in (base, cached):
        obj.set_type("linear")
    assert cached.database_cache_info["ready"] is False
    assert cached.get_CL(alpha=0.027) == base.get_CL(alpha=0.027)
    for obj in (base, cached):
        obj.set_type("database")
    assert cached.get_CL(alpha=0.027) == base.get_CL(alpha=0.027)
    assert cached.database_cache_info["builds"] == 2


@pytest.mark.parametrize("update_type", [True, False])
def test_generate_database_invalidates_using_real_upstream_flow(tmp_path, monkeypatch, update_type):
    base, cached = pair(database(tmp_path / "db.txt", dimensions=1))
    cached.get_CL(alpha=0.027)

    def xfoil(self, **kwargs):
        a = np.asarray(kwargs["alpha"]).reshape(-1, 1, 1, 1, 1)
        return 6*a+0.2, 0.02+a*a, -0.02+0.1*a

    # Only the external Xfoil execution is stubbed; database assembly stays upstream.
    monkeypatch.setattr(Airfoil, "run_xfoil", xfoil)
    kwargs = {"degrees_of_freedom": {
        "alpha": {"range": [-0.2, 0.2], "steps": 5, "index": 0},
        "Rey": 2e6, "Mach": 0.3, "trailing_flap_deflection": 0.0, "trailing_flap_fraction": 0.0,
    }, "update_type": update_type, "verbose": False}
    for obj in (base, cached):
        obj.generate_database(**copy.deepcopy(kwargs))
    assert cached.database_cache_info["ready"] is False
    np.testing.assert_allclose(cached.get_CL(alpha=0.027), base.get_CL(alpha=0.027), rtol=0, atol=1e-14)
    assert cached.database_cache_info["builds"] == 2


def test_bad_cache_flag_is_rejected():
    with pytest.raises(TypeError, match="bool"):
        CachedAirfoil("invalid", {}, cache_enabled="false")
