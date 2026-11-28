"""Independent options, nonlinear preparation and real Scene/CLI regressions."""

import copy
import itertools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from machupX import Scene
from machupX.exceptions import SolverNotConvergedError
from benchmarks.native.models import ROOT, inputs
from ._fixtures import equal_arrays, equal_results, native, synthetic_jacobian


NAMES = ("lazy_jacobian", "airfoil_batch", "airfoil_span_cache")
REFERENCE = dict.fromkeys(NAMES, False)
OPTIONS = [(True, False, False), (False, True, False), (False, False, True),
           (False, True, True), (True, True, True)]


def test_options_defaults_precedence_and_snapshot():
    default = Scene(backend="python")
    assert all(default.solver_info[name] is True for name in NAMES)
    assert default.solver_info["jacobian_preparations"] == 0
    data = {"solver": dict.fromkeys(NAMES, "invalid")}
    before = copy.deepcopy(data)
    other = Scene(data, backend="python", **REFERENCE)
    assert all(other.solver_info[name] is False for name in NAMES)
    assert data == before
    snapshot = default.solver_info
    snapshot.update(REFERENCE, jacobian_preparations=99)
    assert all(default.solver_info[name] is True for name in NAMES)
    assert default.solver_info["jacobian_preparations"] == 0
    json_scene = Scene({"solver": REFERENCE}, backend="python")
    assert all(json_scene.solver_info[name] is False for name in NAMES)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("value", [None, 0, 1, "true", [], np.bool_(True)])
def test_json_options_require_real_booleans(name, value):
    with pytest.raises(TypeError, match=name+" must be a bool"):
        Scene({"solver": {name: value}}, backend="python")


@pytest.mark.parametrize("name", NAMES)
def test_constructor_rejects_non_boolean_override(name):
    with pytest.raises(TypeError, match=name+" must be a bool"):
        Scene(backend="python", **{name: "false"})


@pytest.mark.parametrize("flags", OPTIONS)
@pytest.mark.parametrize("mode", ["python", "rust"])
@pytest.mark.parametrize("case", ["single_N100", "two_aircraft_N400", "flying_wing", "database_wing_N200"])
def test_each_change_and_combination_matches_current_reference(request, case, mode, flags):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs(case)
    reference = Scene(data, backend=mode, early_stop=True, induced_velocity="packed", **REFERENCE)
    actual = Scene(data, backend=mode, early_stop=True, induced_velocity="packed", **dict(zip(NAMES, flags)))
    expected = copy.deepcopy(reference.solve_forces(initial_guess="linear"))
    result = actual.solve_forces(initial_guess="linear")
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    equal_results(result, expected)
    equal_arrays(actual._V_ji, reference._V_ji)
    for name in ("_CL", "_CLa", "_CLRe", "_CLM"):
        equal_arrays(getattr(actual, name), getattr(reference, name))
    assert actual.backend_info["calls"] == reference.backend_info["calls"]
    assert actual.solver_info["jacobian_preparations"] == reference.solver_info["jacobian_preparations"] == 1
    before = actual.backend_info["calls"]["jacobian"]
    equal_results(actual.solve_forces(initial_guess="previous"),
                  reference.solve_forces(initial_guess="previous"))
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    assert actual.backend_info["calls"]["jacobian"] == before
    assert actual.solver_info["jacobian_preparations"] == (1 if flags[0] else 2)
    assert reference.solver_info["jacobian_preparations"] == 2
    if case == "database_wing_N200":
        for segment in actual._airplane_objects[0].segments:
            info = segment.coefficient_info
            assert info["span_cache_builds"] == int(flags[2])
            assert info["lift_bundle_reference_calls"] == 0
            assert (info["lift_bundle_calls"] > 0) is flags[1]


@pytest.mark.parametrize("plane,total", list(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize("mode", ["python", "rust_jacobian", "rust_trailing", "rust"])
def test_all_velocity_and_backend_modes_preserve_broadcasts(request, plane, total, mode):
    if mode != "python":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    for wing in data["scene"]["aircraft"]["plane_0"]["file"]["wings"].values():
        wing["grid"]["N"] = 4
    data["solver"].update(use_in_plane=plane, use_total_velocity=total)
    reference = Scene(data, backend=mode, **REFERENCE)
    actual = Scene(data, backend=mode)
    for scene in (reference, actual):
        scene._solve_linear()
        scene._solve_nonlinear()
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    equal_arrays(actual._lifting_line_residual(actual._gamma),
                 reference._lifting_line_residual(reference._gamma))
    # Private nonlinear path also covers the existing in-plane/no-total force
    # integrator limitation; this change does not repair that separate issue.
    assert actual.backend_info["calls"] == reference.backend_info["calls"]


@pytest.mark.parametrize("flags", list(itertools.product((False, True), repeat=3)))
@pytest.mark.parametrize("solver_type", ["linear", "scipy_fsolve"])
def test_non_newton_solver_types_do_not_prepare_a_jacobian(flags, solver_type):
    data = inputs("single_N100")
    for wing in data["scene"]["aircraft"]["plane_0"]["file"]["wings"].values():
        wing["grid"]["N"] = 4
    data["solver"]["type"] = solver_type
    reference = Scene(data, backend="python", **REFERENCE)
    actual = Scene(data, backend="python", **dict(zip(NAMES, flags)))
    equal_results(actual.solve_forces(), reference.solve_forces())
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    assert actual.solver_info["jacobian_preparations"] == 0
    assert actual.backend_info["calls"]["jacobian"] == 0


@pytest.mark.parametrize("plane", [False, True])
def test_converged_initial_residual_never_reads_jacobian_inputs(monkeypatch, plane):
    scene = Scene({"solver": {"use_in_plane": plane, "max_iterations": 1}},
                  backend="python", lazy_jacobian=True, early_stop=True)
    scene._N = 1
    scene._gamma = np.array([3.0])
    monkeypatch.setattr(scene, "_lifting_line_residual", lambda gamma: np.zeros(1))

    def unexpected(*args, **kwargs):
        raise AssertionError("a converged initial residual must not prepare, assemble or factor J")

    monkeypatch.setattr(scene, "_prepare_nonlinear_jacobian", unexpected)
    monkeypatch.setattr(scene._backend, "jacobian", unexpected)
    monkeypatch.setattr(np.linalg, "solve", unexpected)
    assert scene._solve_nonlinear() >= 0
    np.testing.assert_array_equal(scene._gamma, [3.0])
    assert scene.solver_info["jacobian_preparations"] == 0


@pytest.mark.parametrize("lazy,early", list(itertools.product((False, True), repeat=2)))
def test_prepares_once_in_the_expected_order_and_reuses_j(monkeypatch, lazy, early):
    scene = Scene(backend="python", lazy_jacobian=lazy, early_stop=early)
    synthetic, influence = synthetic_jacobian(n=3)
    scene.__dict__.update(synthetic.__dict__)
    events, matrices = [], []
    original = scene._prepare_nonlinear_jacobian

    def prepare():
        events.append("prepare")
        return original()

    def residual(gamma):
        events.append("residual")
        return np.ones(3) if events.count("residual") <= 2 else np.zeros(3)

    def assemble(inputs, output):
        events.append("jacobian")
        matrices.append(output)
        equal_arrays(inputs.influence, influence)
        output[:] = np.eye(3)

    monkeypatch.setattr(scene, "_prepare_nonlinear_jacobian", prepare)
    monkeypatch.setattr(scene, "_lifting_line_residual", residual)
    monkeypatch.setattr(scene._backend, "jacobian", assemble)
    scene._solve_nonlinear()
    assert events[0] == ("residual" if lazy and early else "prepare")
    assert events.count("prepare") == scene.solver_info["jacobian_preparations"] == 1
    assert events.count("jacobian") == (2 if early else 3)
    assert all(matrix is matrices[0] for matrix in matrices)


@pytest.mark.parametrize("lazy,early", list(itertools.product((False, True), repeat=2)))
def test_nonconvergence_limit_keeps_the_original_exception(lazy, early):
    data = inputs("single_N100")
    data["solver"]["max_iterations"] = 1
    scene = Scene(data, backend="python", lazy_jacobian=lazy, early_stop=early)
    scene._solve_linear()
    with pytest.raises(SolverNotConvergedError) as failure:
        scene._solve_nonlinear()
    assert failure.value.solver_type == "nonlinear"
    assert np.isfinite(failure.value.final_error)
    assert scene.solver_info["jacobian_preparations"] == 1
    assert scene.backend_info["calls"]["jacobian"] == 1


@pytest.mark.parametrize("mode", ["python", "rust"])
def test_state_controls_import_and_type_changes_do_not_reuse_query_values(request, tmp_path, mode):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("database_wing_N200")
    # Initialize legitimate linear coefficients, then import the databases via
    # the public API. A database-only upstream Airfoil cannot switch to linear.
    database_files = {}
    for name, airfoil_input in data["scene"]["aircraft"]["plane_0"]["file"]["airfoils"].items():
        database_files[name] = airfoil_input.pop("input_file")
        airfoil_input["type"] = "linear"
    reference = Scene(data, backend=mode, **REFERENCE)
    actual = Scene(data, backend=mode)
    for scene in (reference, actual):
        for name, path in database_files.items():
            scene._airplane_objects[0]._airfoil_database[name].import_database(filename=path)

    def compare(guess="linear"):
        equal_results(actual.solve_forces(initial_guess=guess),
                      reference.solve_forces(initial_guess=guess))
        np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)

    compare()
    state = copy.deepcopy(data["scene"]["aircraft"]["plane_0"]["state"])
    state.update(alpha=-1.25, beta=0.2, angular_rates=[0.001, -0.002, 0.003])
    for scene in (reference, actual):
        scene.set_aircraft_state(state, aircraft="plane_0")
        scene.set_aircraft_control_state({"aileron": 0.2, "elevator": 0.0, "rudder": 0.0}, aircraft="plane_0")
    compare("previous")
    before = actual.solver_info["jacobian_preparations"]
    assert before == 2  # a changed state still needs a new Jacobian preparation
    for name, airfoil in actual._airplane_objects[0]._airfoil_database.items():
        path = tmp_path/(name+".txt")
        values = airfoil._data.copy()
        values[:, airfoil._num_dofs] += 0.001
        np.savetxt(path, values, header=" ".join(airfoil._dof_db_order+["CL", "CD", "Cm"]))
        for scene in (reference, actual):
            scene._airplane_objects[0]._airfoil_database[name].import_database(filename=str(path))
    compare()
    for scene in (reference, actual):
        for airfoil in scene._airplane_objects[0]._airfoil_database.values():
            airfoil.set_type("linear")
    compare()
    for scene in (reference, actual):
        for airfoil in scene._airplane_objects[0]._airfoil_database.values():
            airfoil.set_type("database")
    compare()
    for segment in actual._airplane_objects[0].segments:
        assert segment.coefficient_info["span_cache_builds"] == 1


@pytest.mark.parametrize("mode", ["python", "rust"])
@pytest.mark.parametrize("flags", OPTIONS)
def test_cli_reads_independent_query_options(request, tmp_path, mode, flags):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("database_wing_N200")
    data["solver"].update(backend=mode, **dict(zip(NAMES, flags)))
    output = tmp_path/"forces.json"
    data["run"] = {"solve_forces": {"filename": str(output)}}
    path = tmp_path/"scene.json"
    path.write_text(json.dumps(data))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT/".venv-bench/cache/matplotlib"))
    result = subprocess.run([sys.executable, "-m", "machupX", str(path)], cwd=ROOT,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = Scene(data, backend=mode, **REFERENCE).solve_forces()
    equal_results(json.loads(output.read_text()), expected)
