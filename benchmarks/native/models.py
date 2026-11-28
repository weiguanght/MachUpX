"""Fixed representative inputs for formal backend tests and benchmarks."""

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "single_N100": (20, 1), "single_N200": (40, 1),
    "single_N400": (80, 1), "single_N800": (160, 1),
    "two_aircraft_N400": (40, 2), "flying_wing": (None, 1),
    "database_wing_N200": (100, 1),
}


def inputs(case):
    n, count = CASES[case]
    data = json.loads((ROOT / "test" / "input_for_testing.json").read_text())
    path = (ROOT / "examples" / "FlyingWing" / "flying_wing.json" if n is None
            else ROOT / "test" / "airplane_for_testing.json")
    plane = json.loads(path.read_text())
    if n is not None:
        for wing in plane["wings"].values():
            wing["grid"]["N"] = n
    if case == "database_wing_N200":
        plane["airfoils"] = {
            "root": {"type": "database", "input_file": str(ROOT / "test" / "NACA 2414.txt")},
            "tip": {"type": "database", "input_file": str(ROOT / "test" / "NACA 0012.txt")},
        }
        plane["wings"] = {"main_wing": plane["wings"]["main_wing"]}
        plane["wings"]["main_wing"]["sweep"] = 20.0
        plane["wings"]["main_wing"]["airfoil"] = [[0.0, "root"], [1.0, "tip"]]
    template = data["scene"]["aircraft"]["test_plane"]
    data["scene"]["aircraft"] = {}
    for i in range(count):
        entry = copy.deepcopy(template)
        entry["file"] = copy.deepcopy(plane)
        entry["state"]["position"] = [0.0, i*25.0, 0.0]
        if case == "database_wing_N200":
            entry["state"]["alpha"] = -1.5
        data["scene"]["aircraft"]["plane_{}".format(i)] = entry
    return data
