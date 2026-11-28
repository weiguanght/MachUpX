"""End-to-end independent backend/cache comparisons, including the real CLI."""

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from machupX import Scene
from benchmarks.native.models import ROOT, inputs
from ._fixtures import equal_arrays, equal_results, native


@pytest.mark.parametrize("mode", ["python", "rust"])
def test_existing_truthy_solver_flag_keeps_its_behavior(request, mode):
    if mode == "rust":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    expected = Scene(data, backend="python").solve_forces()
    data["solver"]["use_total_velocity"] = 1
    actual = Scene(data, backend=mode).solve_forces()
    equal_results(actual, expected)


@pytest.mark.parametrize("case", ["single_N100", "flying_wing", "two_aircraft_N400", "database_wing_N200"])
@pytest.mark.parametrize("mode", ["rust_jacobian", "rust_trailing", "rust"])
def test_each_rust_kernel_independent_scene(native, case, mode):
    data = inputs(case)
    reference = Scene(data, backend="python", airfoil_cache=False)
    expected = copy.deepcopy(reference.solve_forces(initial_guess="linear"))
    actual = Scene(data, backend=mode, airfoil_cache=False)
    result = actual.solve_forces(initial_guess="linear")
    np.testing.assert_allclose(actual._gamma, reference._gamma, rtol=0, atol=1e-10)
    equal_results(result, expected)
    equal_arrays(actual._V_ji, reference._V_ji)
    assert actual.backend_info["calls"] == reference.backend_info["calls"]
    assert actual.backend_info["calls"]["jacobian"] > 0
    assert actual.backend_info["calls"]["trailing"] > 0
    assert actual.backend_info["jacobian"] == ("python" if mode == "rust_trailing" else "rust")
    assert actual.backend_info["trailing"] == ("python" if mode == "rust_jacobian" else "rust")
    # Creating a Rust Scene must not alter an existing Python Scene.
    assert reference.backend_info["jacobian"] == reference.backend_info["trailing"] == "python"


@pytest.mark.parametrize("mode", ["python", "rust_jacobian", "rust_trailing", "rust"])
def test_database_cache_is_independent_of_language(request, mode):
    if mode != "python":
        request.getfixturevalue("native")
    data = inputs("database_wing_N200")
    reference = Scene(data, backend="python", airfoil_cache=False)
    expected = reference.solve_forces(initial_guess="linear")
    actual = Scene(data, backend=mode, airfoil_cache=True)
    result = actual.solve_forces(initial_guess="linear")
    equal_results(result, expected)
    np.testing.assert_allclose(actual._gamma, reference._gamma, rtol=0, atol=1e-10)
    assert actual.backend_info["calls"] == reference.backend_info["calls"]
    for plane in actual._airplane_objects:
        assert all(a.database_cache_info["builds"] == 1 for a in plane._airfoil_database.values())
    for plane in reference._airplane_objects:
        assert all(a.database_cache_info["builds"] == 0 for a in plane._airfoil_database.values())


@pytest.mark.parametrize("mode", ["python", "rust_jacobian", "rust_trailing", "rust", "auto"])
def test_cli_uses_json_backend_options(request, tmp_path, mode):
    if mode != "python":
        request.getfixturevalue("native")
    data = inputs("single_N100")
    data["solver"].update(backend=mode, airfoil_cache=False)
    output = tmp_path / "forces.json"
    data["run"] = {"solve_forces": {"filename": str(output)}}
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data))
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / ".venv-bench" / "cache" / "matplotlib"))
    result = subprocess.run([sys.executable, "-m", "machupX", str(path)], cwd=ROOT,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = Scene(data, backend="python", airfoil_cache=False).solve_forces()
    equal_results(json.loads(output.read_text()), expected)
