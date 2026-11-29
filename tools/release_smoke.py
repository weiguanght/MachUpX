"""Verify installed wheels outside the source tree, including real spawn workers."""

import argparse
import copy
from importlib.metadata import version
from pathlib import Path

import machupX
from machupX import Scene, SweepRunner, run_design_sweeps
import numpy as np


def model():
    return {
        "solver": {"type": "nonlinear", "convergence": 1e-10, "relaxation": 0.9},
        "units": "English",
        "scene": {"aircraft": {"plane": {
            "file": {
                "weight": 100, "CG": [0, 0, 0],
                "reference": {"area": 8, "longitudinal_length": 1, "lateral_length": 8},
                "airfoils": {"linear": {"type": "linear", "CLa": 6.283185307179586}},
                "controls": {"aileron": {"is_symmetric": False}},
                "wings": {"main": {"ID": 1, "side": "both", "is_main": True,
                    "semispan": 4, "chord": 1, "airfoil": "linear",
                    "control_surface": {"chord_fraction": 0.2,
                                        "control_mixing": {"aileron": 1}},
                    "grid": {"N": 8}}}},
            "state": {"velocity": 100, "alpha": 2, "beta": 0},
            "control_state": {"aileron": 0}}}}}


def equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    assert Path(machupX.__file__).resolve().parent != root / "machupX", machupX.__file__
    assert version("MachUpX") == "2.8.0"
    data = model()
    backend = "rust" if args.native else "python"
    if args.native:
        import machupx_native
        assert version("machupx-native") == "2.8.0"
        assert machupx_native.API_VERSION == 1
    scene = Scene(data, backend="auto")
    assert scene.backend_info["jacobian"] == scene.backend_info["trailing"] == backend
    reference = Scene(data, backend="python").solve_forces()
    equal(scene.solve_forces(), reference)
    points = [{"states": {"plane": {"alpha": 1.5}}, "controls": {"plane": {"aileron": 0.2}}},
              {"states": {"plane": {"alpha": 2.5}}}, {}]
    expected = []
    for point in points:
        fresh = copy.deepcopy(data)
        entry = fresh["scene"]["aircraft"]["plane"]
        entry["state"].update(point.get("states", {}).get("plane", {}))
        entry["control_state"].update(point.get("controls", {}).get("plane", {}))
        expected.append(Scene(fresh, backend="python").solve_forces())
    options = {"backend": backend}
    for workers in (1, 2):
        with SweepRunner(data, workers=workers, scene_options=options) as runner:
            for _ in range(2):
                for actual, result in zip(runner.solve_forces(points), expected):
                    equal(actual, result)
        designs = [{"scene_input": data, "cases": points} for _ in range(2)]
        for design in run_design_sweeps(designs, workers=workers, scene_options=options):
            for actual, result in zip(design, expected):
                equal(actual, result)
    print("Installed wheel validation passed:", machupX.__file__, backend)


if __name__ == "__main__":
    main()
