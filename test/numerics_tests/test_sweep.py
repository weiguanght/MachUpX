"""Reusable scans versus independent fresh Scenes, including real spawn workers."""

import copy
import json
import multiprocessing
import pickle

import pytest

from machupX import Scene, SweepError, SweepRunner, run_design_sweeps
from benchmarks.native.models import inputs
from ._fixtures import equal_results, native


def model(case="single_N100"):
    data = inputs(case)
    for entry in data["scene"]["aircraft"].values():
        for wing in entry["file"]["wings"].values():
            wing["grid"]["N"] = 4
    return data


def points():
    return [{"states": {"plane_0": {"alpha": a, "beta": b}},
             "controls": {"plane_0": {"aileron": d}}}
            for a, b, d in ((1.5, 0.1, 0.2), (2.0, -0.2, -0.3), (1.9, 0.0, 0.0))]+[{}]


def independent(data, cases, backend, **kwargs):
    results = []
    for case in cases:
        data_copy = copy.deepcopy(data)
        for name, entry in data_copy["scene"]["aircraft"].items():
            entry.setdefault("state", {}).update(case.get("states", {}).get(name, {}))
            entry.setdefault("control_state", {}).update(case.get("controls", {}).get(name, {}))
        results.append(Scene(data_copy, backend=backend).solve_forces(**kwargs))
    return results


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("case", ["single_N100", "database_wing_N200", "two_aircraft_N400"])
def test_scan_order_resets_and_reuse_match_fresh_scenes(request, workers, backend, case):
    if backend == "rust":
        request.getfixturevalue("native")
    data, cases = model(case), points()
    before = copy.deepcopy((data, cases))
    kwargs = {"report_by_segment": True, "stab_frame": True}
    expected = independent(data, cases, backend, **kwargs)
    with SweepRunner(data, workers=workers, scene_options={"backend": backend}) as runner:
        actual = runner.solve_forces(iter(cases), solve_options=kwargs, chunksize=2)
        for a, b in zip(actual, expected):
            equal_results(a, b)
        info = runner.last_run_info
        assert info["cases"] == len(cases)
        assert all(p["scene_builds"] == 1 for p in info["processes"].values())
        assert sum(p["cases"] for p in info["processes"].values()) == len(cases)
        resource = runner._pool if workers > 1 else runner._local
        info["processes"].clear()
        assert runner.last_run_info["processes"]
        # Later calls keep workers/Scenes, and omitted state/control values
        # return to the initial input rather than the preceding point.
        again = runner.solve_forces(list(reversed(cases)))
        for a, b in zip(again, reversed(independent(data, cases, backend))):
            equal_results(a, b)
        assert (runner._pool if workers > 1 else runner._local) is resource
        assert all(p["scene_builds"] == 1 for p in runner.last_run_info["processes"].values())
        # A previously returned result must remain intact after later calls.
        for a, b in zip(actual, expected):
            equal_results(a, b)
    assert (data, cases) == before


@pytest.mark.parametrize("workers", [1, 2])
def test_geometry_pose_and_units_reset_between_points(workers):
    data = model("two_aircraft_N400")
    cases = [{"states": {"plane_0": {"position": [0.0, 0.5, 0.2],
                                     "orientation": [0.1, 0.2, -0.1],
                                     "velocity": [30.0, "m/s"],
                                     "angular_rates": [0.001, -0.002, 0.003]}}}, {}, points()[0]]
    expected = independent(data, cases, "python")
    with SweepRunner(data, workers=workers, scene_options={"backend": "python"}) as runner:
        for actual, reference in zip(runner.solve_forces(cases), expected):
            equal_results(actual, reference)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("patch", [
    {"plane_0": {"orientation": [0.0, 0.0000001, 0.0]}},
    {"plane_1": {"position": [0.0, 25.00001, 0.0]}},
])
def test_sub_allclose_pose_changes_match_fresh_geometry(request, workers, backend, patch):
    if backend == "rust":
        request.getfixturevalue("native")
    data = model("two_aircraft_N400")
    cases = [{"states": patch}, {}, {"states": patch}, {}]
    expected = independent(data, cases, backend)
    with SweepRunner(data, workers=workers, scene_options={"backend": backend}) as runner:
        actual = runner.solve_forces(cases, solve_options={"report_by_segment": False})
        for value, reference in zip(actual, expected):
            equal_results(value, reference)
        assert all(p["scene_builds"] == 1 for p in runner.last_run_info["processes"].values())


@pytest.mark.parametrize("workers", [1, 2])
def test_error_pickling_index_and_recovery(workers):
    data = model()
    with pytest.raises(Exception) as reference:
        Scene(data, backend="python").set_aircraft_state({
            "velocity": 100.0, "orientation": [1.0, 2.0]}, aircraft="plane_0")
    with SweepRunner(data, workers=workers, scene_options={"backend": "python"}) as runner:
        with pytest.raises(SweepError) as failure:
            runner.solve_forces([{}, {"states": {"plane_0": {"orientation": [1.0, 2.0]}}}, {}])
        error = pickle.loads(pickle.dumps(failure.value))
        assert error.case_index == 1
        assert error.design_index is None
        assert error.error_type == type(reference.value).__name__
        assert error.message == str(reference.value)
        assert "set_state" in error.worker_traceback
        equal_results(runner.solve_forces([{}])[0], independent(data, [{}], "python")[0])


@pytest.mark.parametrize("workers", [1, 2])
def test_solver_failure_is_reported_across_processes(workers):
    data = model()
    data["solver"]["max_iterations"] = 1
    with SweepRunner(data, workers=workers) as runner:
        with pytest.raises(SweepError) as failure:
            runner.solve_forces([{}])
        assert failure.value.error_type == "SolverNotConvergedError"
        assert failure.value.case_index == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_designs_reuse_each_geometry_and_match_independent_solutions(workers):
    data1, data2 = model(), model("database_wing_N200")
    data1["scene"]["aircraft"]["plane_0"]["file"]["wings"]["main_wing"]["sweep"] = 12.0
    cases = points()
    designs = [{"scene_input": data1, "cases": cases},
               {"scene_input": data2, "cases": cases[:2], "scene_options": {"backend": "python"}}]
    before = copy.deepcopy(designs)
    actual = run_design_sweeps(designs, workers=workers, scene_options={"backend": "python"})
    assert len(actual) == 2
    for results, data, selected in zip(actual, (data1, data2), (cases, cases[:2])):
        for a, b in zip(results, independent(data, selected, "python")):
            equal_results(a, b)
    assert designs == before


@pytest.mark.parametrize("workers", [1, 2])
def test_design_errors_identify_design_and_point(workers):
    designs = [{"scene_input": model(), "cases": [{}]},
               {"scene_input": model(), "cases": [{}, {"states": {"plane_0": {"velocity": -1.0}}}]}]
    # An unambiguous invalid shape, independent of the solver's velocity rules.
    designs[1]["cases"][1]["states"]["plane_0"]["orientation"] = [0.0]
    with pytest.raises(SweepError) as failure:
        run_design_sweeps(designs, workers=workers)
    assert (failure.value.design_index, failure.value.case_index) == (1, 1)


def test_single_worker_builds_once_per_geometry(monkeypatch):
    from machupX import sweep
    original = sweep.Scene
    calls = []

    def build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(sweep, "Scene", build)
    run_design_sweeps([{"scene_input": model(), "cases": points()} for _ in range(3)])
    assert len(calls) == 3


def test_path_snapshot_empty_and_lifecycle(tmp_path):
    path = tmp_path/"scene.json"
    path.write_text(json.dumps(model()))
    runner = SweepRunner(path, workers=2)
    assert runner.last_run_info is None
    assert runner.solve_forces([]) == []
    assert runner._pool is None
    assert run_design_sweeps([], workers=2) == []
    runner.close()
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.solve_forces([{}])
    with pytest.raises(RuntimeError, match="closed"):
        runner.__enter__()


@pytest.mark.parametrize("workers", [0, -1, 1.5, True, None])
def test_invalid_workers(workers):
    with pytest.raises(ValueError, match="workers"):
        SweepRunner(model(), workers=workers)
    with pytest.raises(ValueError, match="workers"):
        run_design_sweeps([], workers=workers)


@pytest.mark.parametrize("case", [None, [], {"alpha": 2.0}, {"states": []},
                                 {"states": {"missing": {}}}, {"controls": {"plane_0": 1.0}}])
def test_invalid_batch_starts_no_work(case):
    with SweepRunner(model(), workers=2) as runner:
        with pytest.raises((ValueError, TypeError)):
            runner.solve_forces([{}, case])
        assert runner._pool is None


@pytest.mark.parametrize("options", [{"initial_guess": "previous"}, {"filename": "bad.json"},
                                    {"verbose": True}, []])
def test_unsafe_or_unknown_solve_options_are_rejected(options):
    with SweepRunner(model()) as runner:
        with pytest.raises((ValueError, TypeError)):
            runner.solve_forces([{}], solve_options=options)


def test_unpicklable_input_is_rejected_before_spawning():
    data = model()
    data["unused_callable"] = lambda x: x
    with pytest.raises(TypeError, match="picklable"):
        SweepRunner(data, workers=2)
    assert not multiprocessing.active_children()


def test_snapshot_of_inputs_and_result_format():
    data = model()
    expected = independent(data, [{}], "python", non_dimensional=False, wind_frame=False)[0]
    runner = SweepRunner(data, scene_options={"backend": "python"})
    data["scene"]["aircraft"]["plane_0"]["state"]["alpha"] = 10.0
    with runner:
        actual = runner.solve_forces([{}], solve_options={"non_dimensional": False, "wind_frame": False})[0]
    equal_results(actual, expected)


@pytest.mark.parametrize("workers", [1, 2])
def test_bad_construction_has_index_and_no_silent_backend_fallback(workers):
    with SweepRunner(model(), workers=workers, scene_options={"backend": "unknown"}) as runner:
        with pytest.raises(SweepError) as error:
            runner.solve_forces([{}])
        assert error.value.case_index == 0
        assert error.value.error_type == "ValueError"
        assert "backend" in error.value.message


def test_serial_callable_geometry_does_not_require_pickling():
    data = model()
    data["scene"]["aircraft"]["plane_0"]["file"]["wings"]["main_wing"]["sweep"] = lambda span: 0.0
    with SweepRunner(data, scene_options={"backend": "python"}) as runner:
        equal_results(runner.solve_forces([{}])[0], independent(data, [{}], "python")[0])


@pytest.mark.parametrize("chunksize", [0, -1, 1.0, True])
def test_invalid_chunksize(chunksize):
    with SweepRunner(model()) as runner:
        with pytest.raises(ValueError, match="chunksize"):
            runner.solve_forces([{}], chunksize=chunksize)


@pytest.mark.parametrize("design", [{}, {"scene_input": {}},
                                   {"scene_input": model(), "cases": [{}], "extra": 1},
                                   {"scene_input": model(), "cases": [{"states": {"missing": {}}}]},
                                   {"scene_input": model(), "cases": [{}], "scene_options": []}])
def test_invalid_designs_fail_before_work(design):
    with pytest.raises((ValueError, TypeError)):
        run_design_sweeps([{"scene_input": model(), "cases": [{}]}, design], workers=2)
    assert not multiprocessing.active_children()
