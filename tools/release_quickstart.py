"""Small built-in wing example. Use this environment for your own Scene inputs."""

import subprocess
import sys

from machupX import Scene


def main():
    if len(sys.argv) > 1:
        subprocess.run([sys.executable, "-m", "machupX"] + sys.argv[1:], check=True)
        return
    data = {
        "solver": {"type": "nonlinear"}, "units": "English",
        "scene": {"aircraft": {"demo": {
            "file": {
                "weight": 100, "CG": [0, 0, 0],
                "reference": {"area": 8, "longitudinal_length": 1, "lateral_length": 8},
                "airfoils": {"linear": {"type": "linear", "CLa": 6.283185307179586}},
                "wings": {"main": {"ID": 1, "side": "both", "is_main": True,
                    "semispan": 4, "chord": 1, "airfoil": "linear", "grid": {"N": 8}}}},
            "state": {"velocity": 100, "alpha": 2, "beta": 0}}}}}
    scene = Scene(data, backend="rust")
    print("Backend:", scene.backend_info)
    forces = scene.solve_forces()["demo"]["total"]
    print("Small wing: CL={:.6f}, CD={:.6f}, lift={:.6f} lbf".format(
        forces["CL"], forces["CD"], forces["FL"]))
    print("For your aircraft replace data with the path to your Scene input JSON.")


if __name__ == "__main__":
    main()
