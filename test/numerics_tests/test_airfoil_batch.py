"""Database batches versus the unmodified upstream lift/derivative getters."""

import itertools

import numpy as np
import pytest
from airfoil_db import Airfoil, DatabaseBoundsError

from machupX._airfoil import CachedAirfoil
from machupX.wing_segment import WingSegment


METHODS = ("get_CLa", "get_CL", "get_CLRe", "get_CLM")
DOFS = [("alpha",), ("Rey",), ("Mach",), ("trailing_flap_deflection",),
        ("alpha", "Rey"), ("Rey", "alpha"), ("Mach", "Rey", "alpha"),
        ("alpha", "trailing_flap_deflection", "trailing_flap_fraction"),
        ("alpha", "Rey", "Mach", "trailing_flap_deflection", "trailing_flap_fraction")]


def database(path, dofs=("alpha", "Rey", "Mach"), offset=0.0):
    axes = {"alpha": [-0.2, 0.0, 0.2], "Rey": [0.5e6, 1.5e6, 2.5e6],
            "Mach": [-0.1, 0.2, 0.5], "trailing_flap_deflection": [-0.08, 0.0, 0.08],
            "trailing_flap_fraction": [0.1, 0.4, 0.7]}
    if len(dofs) > 3:
        axes = {name: [values[0], values[-1]] for name, values in axes.items()}
    points = np.array(list(itertools.product(*(axes[name] for name in dofs))))
    values = {name: points[:, dofs.index(name)] if name in dofs else 0.0 for name in axes}
    a, r, m = values["alpha"], values["Rey"]/1e6, values["Mach"]
    f, c = values["trailing_flap_deflection"], values["trailing_flap_fraction"]
    cl = 5*a+0.05*a*r+0.1*a*m+0.003*r*r+0.02*m*m+f*c+offset
    coefs = np.column_stack((cl, 0.02+a*a+0.001*r+0.002*m+0*f+offset,
                            -0.02+0.1*a+0.001*r-0.01*m+0*f+offset))
    order = np.random.default_rng(931).permutation(len(points))
    np.savetxt(path, np.column_stack((points, coefs))[order], header=" ".join(list(dofs)+["CL", "CD", "Cm"]))
    return path


def pair(path, enabled=True):
    upstream = Airfoil("test", {"type": "linear"})
    cached = CachedAirfoil("test", {"type": "linear"}, cache_enabled=enabled)
    for obj in (upstream, cached):
        obj.import_database(filename=str(path))
    return upstream, cached


def reference(obj, kwargs):
    return tuple(getattr(obj, name)(**kwargs) for name in METHODS)


def actual(obj, kwargs):
    bundle = obj._get_lift_bundle(**kwargs)
    return reference(obj, kwargs) if bundle is None else bundle


def equal_bundle(got, expected):
    assert len(got) == len(expected) == 4
    for x, y in zip(got, expected):
        assert type(x) is type(y)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
        np.testing.assert_array_equal(np.isposinf(x), np.isposinf(y))
        np.testing.assert_array_equal(np.isneginf(x), np.isneginf(y))
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dofs", DOFS)
@pytest.mark.parametrize("shape", ["scalar", "one", "vector", "strided", "float32"])
def test_shapes_dof_order_missing_derivatives_and_float32_perturbations(tmp_path, dofs, shape):
    upstream, cached = pair(database(tmp_path/"db.txt", dofs))
    kwargs = {"alpha": 0.037, "Rey": 1.8e6, "Mach": 0.25,
              "trailing_flap_deflection": 0.02, "trailing_flap_fraction": 0.3}
    if shape != "scalar":
        n = 1 if shape == "one" else 3
        kwargs = {name: np.repeat(value, n) for name, value in kwargs.items()}
        if shape == "strided":
            kwargs = {name: np.repeat(value, 2)[::2] for name, value in kwargs.items()}
        elif shape == "float32":
            kwargs = {name: value.astype(np.float32) for name, value in kwargs.items()}
    before = {name: np.copy(value) for name, value in kwargs.items()}
    bundle = cached._get_lift_bundle(**kwargs)
    assert bundle is not None
    equal_bundle(bundle, reference(upstream, kwargs))
    assert cached.database_cache_info["builds"] == 1
    for name, value in kwargs.items():
        np.testing.assert_array_equal(value, before[name])


@pytest.mark.parametrize("kwargs", [{}, {"alpha": 0.037}, {"Rey": 1.8e6},
                                    {"Mach": 0.25}, {"alpha": np.array([0.037])}])
def test_derivative_defaults_are_not_replaced_by_database_midpoints(tmp_path, kwargs):
    upstream, cached = pair(database(tmp_path/"db.txt"))
    assert cached._dof_defaults["Rey"] != 1000000
    assert cached._dof_defaults["Mach"] != 0.0
    bundle = cached._get_lift_bundle(**kwargs)
    assert bundle is not None
    equal_bundle(bundle, reference(upstream, kwargs))


@pytest.mark.parametrize("dx", [0.002, -0.002, np.float32(0.002)])
def test_explicit_finite_difference_step_keeps_upstream_arithmetic(tmp_path, dx):
    upstream, cached = pair(database(tmp_path/"db.txt", ("alpha",)))
    kwargs = {"alpha": np.array([-0.075, 0.037, 0.125], dtype=np.float32), "dx": dx}
    bundle = cached._get_lift_bundle(**kwargs)
    assert bundle is not None
    equal_bundle(bundle, reference(upstream, kwargs))


def test_one_interpolator_evaluation_for_all_stencils(tmp_path, monkeypatch):
    upstream, cached = pair(database(tmp_path/"db.txt"))
    interpolator = cached._interpolators()
    queries = []

    def evaluate(points):
        queries.append(points.copy())
        return interpolator(points)

    monkeypatch.setattr(cached, "_interpolators", lambda: evaluate)
    kwargs = {"alpha": np.array([-0.075, 0.037, 0.125]), "Rey": 1.8e6, "Mach": 0.25}
    equal_bundle(cached._get_lift_bundle(**kwargs), reference(upstream, kwargs))
    assert len(queries) == 1
    assert queries[0].shape == (7*3, 3)


@pytest.mark.parametrize("kwargs", [
    {"alpha": np.array([0.0, 0.2, -0.2]), "Rey": 1.8e6, "Mach": 0.25},
    {"alpha": np.array([0.0, 0.1, -0.1]), "Rey": 2.5e6, "Mach": 0.25},
    {"alpha": np.array([0.0, 0.1, -0.1]), "Rey": 1.8e6, "Mach": 0.49},
    {"alpha": np.array([0.0, np.nan, -0.1]), "Rey": 1.8e6, "Mach": 0.25},
])
def test_bounds_fallback_preserves_first_stencil_indices_and_arguments(tmp_path, kwargs):
    upstream, cached = pair(database(tmp_path/"db.txt"))
    assert cached._get_lift_bundle(**kwargs) is None
    with pytest.raises(DatabaseBoundsError) as old:
        reference(upstream, kwargs)
    with pytest.raises(DatabaseBoundsError) as new:
        actual(cached, kwargs)
    assert str(new.value) == str(old.value)
    assert new.value.airfoil == old.value.airfoil
    np.testing.assert_array_equal(new.value.exception_indices, old.value.exception_indices)
    assert new.value.inputs_dict.keys() == old.value.inputs_dict.keys()
    for name in new.value.inputs_dict:
        np.testing.assert_array_equal(new.value.inputs_dict[name], old.value.inputs_dict[name])


@pytest.mark.parametrize("value", [np.array(0.037), np.array([[0.037], [0.05]]),
                                   np.array([]), [0.037, 0.05], "0.037"])
def test_malformed_inputs_are_left_to_the_original_getters(tmp_path, value):
    upstream, cached = pair(database(tmp_path/"db.txt", ("alpha",)))
    kwargs = {"alpha": value}
    assert cached._get_lift_bundle(**kwargs) is None
    with pytest.raises(Exception) as old:
        reference(upstream, kwargs)
    with pytest.raises(type(old.value)) as new:
        actual(cached, kwargs)
    assert str(new.value) == str(old.value)


@pytest.mark.parametrize("errors", [{"all": "raise"}, {"under": "warn"}])
def test_nondefault_floating_point_modes_use_reference(tmp_path, errors):
    upstream, cached = pair(database(tmp_path/"db.txt"))
    kwargs = {"alpha": np.array([-0.075, 0.037, 0.125]), "Rey": 1.8e6, "Mach": 0.25}
    with np.errstate(**errors):
        assert cached._get_lift_bundle(**kwargs) is None
        equal_bundle(actual(cached, kwargs), reference(upstream, kwargs))


def test_disabled_cache_custom_getters_and_type_switch_keep_reference(tmp_path, monkeypatch):
    upstream, cached = pair(database(tmp_path/"db.txt"), enabled=False)
    kwargs = {"alpha": 0.037, "Rey": 1.8e6, "Mach": 0.25}
    assert cached._get_lift_bundle(**kwargs) is None
    equal_bundle(actual(cached, kwargs), reference(upstream, kwargs))
    _, cached = pair(database(tmp_path/"db2.txt"))
    monkeypatch.setattr(cached, "get_CL", lambda **kw: 5*kw.get("alpha", 0.0)+0.2)
    assert cached._get_lift_bundle(**kwargs) is None
    equal_bundle(actual(cached, kwargs), reference(cached, kwargs))
    monkeypatch.undo()
    cached.set_type("linear")
    assert cached._get_lift_bundle(**kwargs) is None
    cached.set_type("database")
    assert cached._get_lift_bundle(**kwargs) is not None


@pytest.mark.parametrize("update_type", [False, True])
def test_reimport_and_direct_coefficient_edit_invalidation(tmp_path, update_type):
    upstream, cached = pair(database(tmp_path/"first.txt"))
    kwargs = {"alpha": 0.037, "Rey": 1.8e6, "Mach": 0.25}
    cached._get_lift_bundle(**kwargs)
    path = database(tmp_path/"second.txt", offset=0.3)
    for obj in (upstream, cached):
        obj.import_database(filename=str(path), update_type=update_type)
    assert cached.database_cache_info["ready"] is False
    equal_bundle(cached._get_lift_bundle(**kwargs), reference(upstream, kwargs))
    for obj in (upstream, cached):
        obj._data[:, obj._num_dofs] += 0.2
    cached.invalidate_database_cache()
    equal_bundle(cached._get_lift_bundle(**kwargs), reference(upstream, kwargs))
    assert cached.database_cache_info["builds"] == 3


def test_whole_segment_fallback_preserves_coefficient_first_error_order(tmp_path):
    _, first = pair(database(tmp_path/"first.txt", ("Rey",)))
    _, second = pair(database(tmp_path/"second.txt", ("alpha",)))
    first.name, second.name = "Re-bounds", "alpha-bounds"
    segment = WingSegment("test", {"ID": 1, "semispan": 1.0, "airfoil": [[0.0, "first"], [1.0, "second"]],
                                  "grid": {"N": 4}}, "right", "English", {"first": first, "second": second})
    kwargs = (np.repeat(0.21, 4), np.repeat(3e6, 4), np.zeros(4))
    with pytest.raises(DatabaseBoundsError) as old:
        segment.get_cp_CLa(*kwargs)
    with pytest.raises(DatabaseBoundsError) as new:
        segment.get_cp_lift_bundle(*kwargs)
    # The first airfoil's CL batch is out of Re bounds, but the original CLa
    # pass must report the second airfoil's alpha stencil first.
    assert new.value.airfoil == old.value.airfoil == "alpha-bounds"
    np.testing.assert_array_equal(new.value.exception_indices, old.value.exception_indices)
    for name in old.value.inputs_dict:
        np.testing.assert_array_equal(new.value.inputs_dict[name], old.value.inputs_dict[name])
    assert segment.coefficient_info["lift_bundle_reference_calls"] == 1


def test_custom_segment_getter_is_not_bypassed(tmp_path, monkeypatch):
    _, airfoil = pair(database(tmp_path/"db.txt", ("alpha",)))
    segment = WingSegment("test", {"ID": 1, "semispan": 1.0, "airfoil": "db", "grid": {"N": 4}},
                          "right", "English", {"db": airfoil})
    args = (np.repeat(0.037, 4), np.repeat(1.8e6, 4), np.zeros(4))
    monkeypatch.setattr(segment, "get_cp_CLa", lambda *args: np.repeat(9.0, 4))
    assert segment._can_batch_lift() is False
    bundle = segment.get_cp_lift_bundle(*args)
    np.testing.assert_array_equal(bundle[0], np.repeat(9.0, 4))
    assert segment.coefficient_info["lift_bundle_reference_calls"] == 1
