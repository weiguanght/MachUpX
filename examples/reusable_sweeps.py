"""Run both scan workflows with bundled test geometry (from any directory)."""

import argparse
import copy
import json
from pathlib import Path
import time

from machupX import SweepRunner, run_design_sweeps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--points", type=int, default=16)
    parser.add_argument("--backend", choices=("auto", "python", "rust"), default="auto")
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least two")
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root/"test/input_for_testing.json").read_text())
    geometry = json.loads((root/"test/airplane_for_testing.json").read_text())
    geometry["airfoils"] = json.loads((root/geometry["airfoils"]).read_text())
    for wing in geometry["wings"].values():
        wing["grid"]["N"] = 20
    name = next(iter(data["scene"]["aircraft"]))
    data["scene"]["aircraft"][name]["file"] = geometry
    cases = [{"states": {name: {"alpha": 1.5+i/(args.points-1)}}}
             for i in range(args.points)]
    options = {"backend": args.backend}

    with SweepRunner(data, workers=args.workers, scene_options=options) as runner:
        for batch in ("first", "reused"):
            start = time.perf_counter()
            results = runner.solve_forces(cases, chunksize=2)
            print("{} batch: {} points, {:.3f}s".format(
                batch, len(results), time.perf_counter()-start))
        print("Worker information:", runner.last_run_info)

    designs = []
    for scale in (0.95, 1.0, 1.05, 1.1):
        design = copy.deepcopy(data)
        design["scene"]["aircraft"][name]["file"]["wings"]["main_wing"]["semispan"] *= scale
        designs.append({"scene_input": design, "cases": cases})
    start = time.perf_counter()
    results = run_design_sweeps(designs, workers=args.workers, scene_options=options)
    print("Design scan: {} geometries, {} total points, {:.3f}s".format(
        len(results), sum(map(len, results)), time.perf_counter()-start))


if __name__ == "__main__":
    main()
