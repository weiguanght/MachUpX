"""Static interpolation metadata versus the frozen original span formula."""

import numpy as np
import pytest

from machupX import Scene
from machupX.wing_segment import WingSegment
from benchmarks.native.models import inputs


def original(interp_spans, sample_spans, vals):
    i = np.arange(interp_spans.size)
    j = np.searchsorted(sample_spans, interp_spans)-1
    j = np.where(j < 0, 0, j)
    d = (interp_spans-sample_spans[j])/(sample_spans[j+1]-sample_spans[j])
    return (1-d)*vals[i, j]+d*vals[i, j+1]


def segment(cp=None, samples=None, enabled=True):
    # Unit fixture for metadata only; real initialization/lifecycle is tested below.
    obj = WingSegment.__new__(WingSegment)
    obj.cp_span_locs = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) if cp is None else np.asarray(cp)
    obj._airfoil_spans = np.array([0.0, 0.5, 1.0]) if samples is None else np.asarray(samples)
    obj._airfoil_batch_enabled = True
    obj._airfoil_span_cache_enabled = enabled
    obj._airfoil_span_cache = None
    obj._airfoil_span_cache_builds = obj._airfoil_span_cache_hits = 0
    obj._lift_bundle_calls = obj._lift_bundle_reference_calls = 0
    return obj


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_weights_match_original_without_caching_coefficients(enabled, reverse):
    obj = segment(enabled=enabled)
    if reverse:
        obj.cp_span_locs = obj.cp_span_locs[::-1]
    rng = np.random.default_rng(931)
    values = rng.normal(size=(obj.cp_span_locs.size, obj._airfoil_spans.size))
    for change in (0.0, 0.13, -0.2):
        current = values+change
        got = obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, current)
        np.testing.assert_array_equal(got, original(obj.cp_span_locs, obj._airfoil_spans, current))
    assert obj.coefficient_info["span_cache_builds"] == int(enabled)
    assert obj.coefficient_info["span_cache_hits"] == (2 if enabled else 0)
    snapshot = obj.coefficient_info
    snapshot["span_cache_builds"] = 99
    assert obj.coefficient_info["span_cache_builds"] == int(enabled)


def test_array_replacement_and_explicit_in_place_invalidation():
    obj = segment()
    values = np.arange(15.0).reshape(5, 3)

    def check():
        got = obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
        np.testing.assert_array_equal(got, original(obj.cp_span_locs, obj._airfoil_spans, values))

    check()
    old = obj.cp_span_locs
    obj.cp_span_locs = old.copy()
    obj.cp_span_locs[1] = 0.3
    check()
    assert obj.coefficient_info["span_cache_builds"] == 2
    assert obj._airfoil_span_cache[0] is obj.cp_span_locs
    obj._airfoil_spans[1] = 0.4
    obj.invalidate_airfoil_span_cache()
    assert obj._airfoil_span_cache is None
    check()
    assert obj.coefficient_info["span_cache_builds"] == 3


def test_generic_arrays_keep_the_uncached_formula_and_do_not_replace_fixed_cache():
    obj = segment()
    values = np.arange(15.0).reshape(5, 3)
    cp, samples = obj.cp_span_locs.copy(), obj._airfoil_spans.copy()
    np.testing.assert_array_equal(obj._airfoil_interpolator(cp, samples, values), original(cp, samples, values))
    assert obj._airfoil_span_cache is None
    obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    cache = obj._airfoil_span_cache
    cp[1] += 0.01
    np.testing.assert_array_equal(obj._airfoil_interpolator(cp, samples, values), original(cp, samples, values))
    assert obj._airfoil_span_cache is cache
    assert obj.coefficient_info["span_cache_builds"] == 1
    assert obj.coefficient_info["span_cache_hits"] == 0


@pytest.mark.parametrize("samples", [[0.0, 0.0, 1.0], [0.0, 1.0, np.inf], [0.0, 0.5, np.nan]])
def test_degenerate_or_nonfinite_metadata_is_not_cached(samples):
    obj = segment(cp=[0.0, 0.25, 0.5], samples=samples)
    values = np.arange(9.0).reshape(3, 3)
    with np.errstate(all="ignore"):
        expected = original(obj.cp_span_locs, obj._airfoil_spans, values)
        for _ in range(2):
            got = obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
            np.testing.assert_array_equal(got, expected)
    assert obj.coefficient_info["span_cache_builds"] == 0
    assert obj._airfoil_span_cache is None


def test_invalid_weight_warning_is_repeated_as_before():
    obj = segment(cp=[0.0, 0.25, 0.5], samples=[0.0, 0.0, 1.0])
    values = np.arange(9.0).reshape(3, 3)
    with np.errstate(invalid="warn"):
        for _ in range(2):
            with pytest.warns(RuntimeWarning, match="invalid"):
                obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    assert obj.coefficient_info["span_cache_builds"] == 0


def test_strict_floating_point_modes_bypass_existing_cached_weights():
    obj = segment()
    values = np.arange(15.0).reshape(5, 3)
    obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values),
                                      original(obj.cp_span_locs, obj._airfoil_spans, values))
    assert obj.coefficient_info["span_cache_builds"] == 1
    assert obj.coefficient_info["span_cache_hits"] == 0


def test_upper_bound_index_error_is_not_changed():
    obj = segment(cp=[0.1, 1.2], samples=[0.0, 0.5, 1.0])
    values = np.arange(6.0).reshape(2, 3)
    with pytest.raises(IndexError) as old:
        original(obj.cp_span_locs, obj._airfoil_spans, values)
    with pytest.raises(IndexError) as new:
        obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    assert str(new.value) == str(old.value)
    assert obj._airfoil_span_cache is None


@pytest.mark.parametrize("enabled", [False, True])
def test_real_geometry_refresh_and_airfoil_reinitialization_invalidate_weights(enabled):
    data = inputs("single_N100")
    for wing in data["scene"]["aircraft"]["plane_0"]["file"]["wings"].values():
        wing.update(airfoil=[[0.0, "NACA_0010"], [1.0, "NACA_2410"]])
        wing["grid"]["N"] = 4
    scene = Scene(data, backend="python", airfoil_span_cache=enabled)
    obj = scene._airplane_objects[0].segments[0]
    values = np.arange(obj.N*2.0).reshape(obj.N, 2)
    obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    before = obj.coefficient_info["span_cache_builds"]
    obj._setup_cp_data()
    assert obj._airfoil_span_cache is None
    obj._airfoil_interpolator(obj.cp_span_locs, obj._airfoil_spans, values)
    assert obj.coefficient_info["span_cache_builds"] == before+int(enabled)
    obj._initialize_airfoils(scene._airplane_objects[0]._airfoil_database)
    assert obj._airfoil_span_cache is None


@pytest.mark.parametrize("flags", [(False, False), (True, True), (True, False), (False, True)])
def test_options_propagate_through_attachment_and_new_aircraft(flags):
    data = inputs("single_N100")
    entry = data["scene"]["aircraft"]["plane_0"]
    scene = Scene(data, backend="python", airfoil_batch=flags[0], airfoil_span_cache=flags[1])
    state = dict(entry["state"], position=[0.0, 30.0, 0.0])
    scene.add_aircraft("plane_1", entry["file"], state=state,
                       control_state=entry.get("control_state", {}))
    scene._airplane_objects[0].add_wing_segment("extra", {
        "ID": 4, "side": "right", "semispan": 0.5, "connect_to": {"ID": 1, "location": "tip"},
        "grid": {"N": 4}, "airfoil": "NACA_0010"})
    for airplane in scene._airplane_objects:
        for obj in airplane.segments:
            assert obj.coefficient_info["airfoil_batch"] is flags[0]
            assert obj.coefficient_info["airfoil_span_cache"] is flags[1]
