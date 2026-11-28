"""Independently compare the two solver optimizations with the legacy path."""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from machupX import Scene
from machupX.exceptions import SolverNotConvergedError
from benchmarks.native.models import ROOT, inputs
from ._fixtures import equal_arrays, equal_results, native


OPTIONS = [("packed", False), ("einsum", True), ("packed", True)]


def test_defaults_and_configuration_snapshot():
    default = Scene(backend="python")
    assert default.solver_info == {
        "induced_velocity": "packed", "early_stop": True, "pack_builds": 0,
        "packed_bytes": 0, "reference_fallbacks": 0,
        "lazy_jacobian": True, "jacobian_preparations": 0,
        "airfoil_batch": True, "airfoil_span_cache": True,
    }
    other = Scene({"solver": {"induced_velocity": "einsum", "early_stop": False}},
                  backend="python")
    assert other.solver_info["induced_velocity"] == "einsum"
    assert other.solver_info["early_stop"] is False
    snapshot = default.solver_info
    snapshot["early_stop"] = False
    snapshot["pack_builds"] = 90
    assert default.solver_info["early_stop"] is True
    assert default.solver_info["pack_builds"] == 0
    assert other.solver_info["early_stop"] is False


def test_constructor_options_override_json_without_modifying_input():
    data = {"solver": {"induced_velocity": "invalid", "early_stop": "invalid"}}
    before = copy.deepcopy(data)
    scene = Scene(data, backend="python", induced_velocity="einsum", early_stop=False)
    assert scene.solver_info["induced_velocity"] == "einsum"
    assert scene.solver_info["early_stop"] is False
    assert data == before


@pytest.mark.parametrize("value", [None, True, 0, [], "invalid"])
def test_invalid_json_velocity_method(value):
    with pytest.raises(ValueError, match="induced_velocity"):
        Scene({"solver": {"induced_velocity": value}}, backend="python")


@pytest.mark.parametrize("value", [None, 0, 1, "true", []])
def test_early_stop_requires_boolean(value):
    with pytest.raises(TypeError, match="early_stop must be a bool"):
        Scene({"solver": {"early_stop": value}}, backend="python")


@pytest.mark.parametrize("method,early", OPTIONS)
@pytest.mark.parametrize("mode", ["python", "rust", "rust_jacobian", "rust_trailing"])
@pytest.mark.parametrize("case", ["single_N100", "flying_wing", "two_aircraft_N400", "database_wing_N200"])
def test_each_optimization_independently_matches_legacy(request, case, mode, method, early):
    if mode != "python":
        request.getfixturevalue("native")
    data = inputs(case)
    reference = Scene(data, backend=mode, airfoil_cache=True,
                      induced_velocity="einsum", early_stop=False)
    expected = copy.deepcopy(reference.solve_forces(initial_guess="linear"))
    actual = Scene(data, backend=mode, airfoil_cache=True,
                   induced_velocity=method, early_stop=early)
    result = actual.solve_forces(initial_guess="linear")
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    equal_results(result, expected)
    equal_arrays(actual._V_ji, reference._V_ji)
    assert actual.backend_info["calls"]["trailing"] == reference.backend_info["calls"]["trailing"]
    assert actual.backend_info["calls"]["jacobian"] == reference.backend_info["calls"]["jacobian"]-int(early)
    assert actual.solver_info["pack_builds"] == int(method == "packed")
    assert actual.solver_info["reference_fallbacks"] == 0


@pytest.mark.parametrize("method,early", OPTIONS)
@pytest.mark.parametrize("mode", ["python", "rust"])
def test_layout_lifecycle_across_public_state_and_aircraft_changes(request, monkeypatch, mode, method, early):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    entry = data["scene"]["aircraft"]["plane_0"]
    reference = Scene(data, backend=mode, induced_velocity="einsum", early_stop=False)
    actual = Scene(data, backend=mode, induced_velocity=method, early_stop=early)
    real_trailing = actual._backend.trailing

    def check_cache_released_before_new_influence(*args, **kwargs):
        assert actual.solver_info["packed_bytes"] == 0
        return real_trailing(*args, **kwargs)
    monkeypatch.setattr(actual._backend, "trailing", check_cache_released_before_new_influence)

    def compare(initial_guess="linear"):
        before = actual.solver_info["pack_builds"]
        expected = copy.deepcopy(reference.solve_forces(initial_guess=initial_guess))
        result = actual.solve_forces(initial_guess=initial_guess)
        equal_results(result, expected)
        np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
        assert actual.solver_info["pack_builds"]-before == int(method == "packed")
        assert actual.solver_info["packed_bytes"] == (24*actual._N**2 if method == "packed" else 0)
        actual._calc_v_i()
        assert actual.solver_info["pack_builds"]-before == int(method == "packed")

    compare()
    compare(initial_guess="previous")
    state = copy.deepcopy(entry["state"])
    state.update(alpha=2.15, beta=0.5, angular_rates=[0.02, -0.01, 0.03])
    for scene in (reference, actual):
        scene.set_aircraft_state(state, aircraft="plane_0")
    compare(initial_guess="previous")
    for scene in (reference, actual):
        scene.set_aircraft_control_state({"elevator": 1.0, "rudder": 0.4, "aileron": -0.3},
                                         aircraft="plane_0")
    compare()
    state.update(position=[3.0, 1.0, -200.0], orientation=[4.0, 1.0, -2.0])
    for scene in (reference, actual):
        scene.set_aircraft_state(state, aircraft="plane_0")
    assert actual.solver_info["packed_bytes"] == 0
    compare()
    second_state = copy.deepcopy(entry["state"])
    second_state["position"] = [0.0, 30.0, 0.0]
    for scene in (reference, actual):
        scene.add_aircraft("plane_1", entry["file"], state=second_state,
                           control_state=entry.get("control_state", {}))
    assert actual.solver_info["packed_bytes"] == 0
    compare()
    for scene in (reference, actual):
        scene.remove_aircraft("plane_1")
    assert actual.solver_info["packed_bytes"] == 0
    compare()
    actual.remove_aircraft("plane_0")
    assert actual.solver_info["packed_bytes"] == 0


@pytest.mark.parametrize("solver_type", ["linear", "scipy_fsolve"])
@pytest.mark.parametrize("method,early", OPTIONS)
def test_other_solver_types_keep_their_result(solver_type, method, early):
    data = inputs("single_N100")
    data["solver"]["type"] = solver_type
    reference = Scene(data, backend="python", induced_velocity="einsum", early_stop=False)
    expected = copy.deepcopy(reference.solve_forces())
    actual = Scene(data, backend="python", induced_velocity=method, early_stop=early)
    result = actual.solve_forces()
    equal_results(result, expected)
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)
    assert actual.backend_info["calls"]["jacobian"] == reference.backend_info["calls"]["jacobian"] == 0


@pytest.mark.parametrize("plane,total", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("method,early", OPTIONS)
@pytest.mark.parametrize("mode", ["python", "rust"])
def test_velocity_flags_keep_existing_broadcast_axes(request, plane, total, method, early, mode):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    for wing in data["scene"]["aircraft"]["plane_0"]["file"]["wings"].values():
        wing["grid"]["N"] = 4
    data["solver"].update(use_in_plane=plane, use_total_velocity=total)
    reference = Scene(data, backend=mode, induced_velocity="einsum", early_stop=False)
    reference._solve_linear()
    reference._solve_nonlinear()
    # Cover all four residual/Jacobian modes independently of the force integrator.
    expected = reference._lifting_line_residual(reference._gamma)
    actual = Scene(data, backend=mode, induced_velocity=method, early_stop=early)
    actual._solve_linear()
    actual._solve_nonlinear()
    equal_arrays(actual._lifting_line_residual(actual._gamma), expected)
    np.testing.assert_allclose(actual._gamma, reference._gamma, atol=1e-10, rtol=0)


@pytest.mark.parametrize("factor", [0.0, 0.5, 1.0])
def test_converged_residual_skips_jacobian_and_lu_even_at_iteration_limit(monkeypatch, capsys, factor):
    scene = Scene({"solver": {"use_in_plane": False, "max_iterations": 1}},
                  backend="python", induced_velocity="einsum", early_stop=True)
    scene._N = 1
    scene._V_ji = np.zeros((1, 1, 3))
    scene._gamma = np.array([3.0])
    calls = []

    def residual(gamma):
        calls.append(gamma.copy())
        return np.array([factor*scene._solver_convergence])

    def unexpected(*args, **kwargs):
        raise AssertionError("converged residual must not assemble or factor a Jacobian")

    monkeypatch.setattr(scene, "_lifting_line_residual", residual)
    monkeypatch.setattr(scene._backend, "jacobian", unexpected)
    monkeypatch.setattr(np.linalg, "solve", unexpected)
    assert scene._solve_nonlinear(verbose=True) >= 0
    np.testing.assert_array_equal(scene._gamma, [3.0])
    assert len(calls) == 1
    assert "successfully converged" in capsys.readouterr().out


@pytest.mark.parametrize("early", [False, True])
def test_nonconvergence_limit_and_exception_are_retained(early):
    data = inputs("single_N100")
    data["solver"]["max_iterations"] = 1
    scene = Scene(data, backend="python", induced_velocity="einsum", early_stop=early)
    scene._solve_linear()
    with pytest.raises(SolverNotConvergedError) as failure:
        scene._solve_nonlinear()
    assert failure.value.solver_type == "nonlinear"
    assert np.isfinite(failure.value.final_error)
    assert scene.backend_info["calls"]["jacobian"] == 1


def test_converged_previous_guess_does_not_do_a_newton_update(monkeypatch):
    scene = Scene(inputs("single_N100"), backend="python", early_stop=True)
    scene.solve_forces()
    gamma = scene._gamma.copy()

    def unexpected(*args, **kwargs):
        raise AssertionError("previous converged gamma must not require LU")
    monkeypatch.setattr(np.linalg, "solve", unexpected)
    before = scene.backend_info["calls"]["jacobian"]
    scene.solve_forces(initial_guess="previous")
    np.testing.assert_array_equal(scene._gamma, gamma)
    assert scene.backend_info["calls"]["jacobian"] == before


@pytest.mark.parametrize("mode", ["python", "rust"])
@pytest.mark.parametrize("method,early", [("einsum", False)]+OPTIONS)
def test_cli_independent_optimization_options(request, tmp_path, mode, method, early):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    data["solver"].update(backend=mode, induced_velocity=method, early_stop=early)
    output = tmp_path / "forces.json"
    data["run"] = {"solve_forces": {"filename": str(output)}}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".venv-bench/cache/matplotlib"))
    result = subprocess.run([sys.executable, "-m", "machupX", str(path)], cwd=ROOT,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = Scene(data, backend="python", induced_velocity="einsum", early_stop=False).solve_forces()
    equal_results(json.loads(output.read_text()), expected)
