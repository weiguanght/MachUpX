"""MachUpX baseline; application source is never modified."""
import argparse
import ast
import cProfile
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import statistics
import subprocess
import sys
import textwrap
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results" / "baseline"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".venv-bench" / "cache" / "matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

CASES = {"single_N100": (20, 1), "single_N200": (40, 1),
         "single_N400": (80, 1), "single_N800": (160, 1),
         "two_aircraft_N400": (40, 2), "flying_wing": (None, 1),
         "database_wing_N200": (100, 1)}


def inputs(case):
    n, count = CASES[case]
    data = json.loads((ROOT / "test" / "input_for_testing.json").read_text())
    if n is None:
        plane = json.loads((ROOT / "examples" / "FlyingWing" / "flying_wing.json").read_text())
    else:
        plane = json.loads((ROOT / "test" / "airplane_for_testing.json").read_text())
        for wing in plane["wings"].values():
            wing["grid"]["N"] = n
    if case == "database_wing_N200":
        plane["airfoils"] = {"root": {"type": "database", "input_file": "test/NACA 2414.txt"},
                            "tip": {"type": "database", "input_file": "test/NACA 0012.txt"}}
        plane["wings"] = {"main_wing": plane["wings"]["main_wing"]}
        plane["wings"]["main_wing"]["sweep"] = 20.0
        plane["wings"]["main_wing"]["airfoil"] = [[0.0, "root"], [1.0, "tip"]]
    template = data["scene"]["aircraft"]["test_plane"]
    data["scene"]["aircraft"] = {}
    for i in range(count):
        entry = json.loads(json.dumps(template))
        entry["file"] = plane
        entry["state"]["position"] = [0.0, i * 25.0, 0.0]
        if case == "database_wing_N200":
            entry["state"]["alpha"] = -1.5
        data["scene"]["aircraft"][f"plane_{i}"] = entry
    return data


def timings(fn, repeat=7, warmup=2):
    for _ in range(warmup):
        fn()
    values = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        values.append((time.perf_counter() - t) * 1000)
    ordered = sorted(values)
    return {"median_ms": statistics.median(values), "min_ms": min(values),
            "max_ms": max(values), "samples_ms": values}


def profile(fn, path):
    pr = cProfile.Profile()
    t = time.perf_counter()
    pr.runcall(fn)
    elapsed = time.perf_counter() - t
    pr.dump_stats(str(path))
    stats = pstats.Stats(pr).stats
    rows = []
    for (file, line, name), (primitive, calls, own, cumulative, callers) in stats.items():
        rows.append({"file": file, "line": line, "function": name,
                     "calls": calls, "self_ms": own * 1000,
                     "cumulative_ms": cumulative * 1000})
    rows.sort(key=lambda x: x["cumulative_ms"], reverse=True)
    return elapsed * 1000, rows, stats


def function_time(stats, name):
    return sum(v[3] * 1000 for k, v in stats.items() if k[2] == name)


def solve_time_from(stats, caller):
    result = 0.0
    for key, value in stats.items():
        if key[2] != "solve" or "linalg" not in key[0]:
            continue
        for call_key, call_value in value[4].items():
            if call_key[2] == caller:
                result += call_value[3] * 1000
    return result


def fragments():
    """Return frozen references; formal refactoring must not change the oracle."""
    import legacy_numpy
    return {name: getattr(legacy_numpy, name) for name in
            ("constant_influence", "trailing_influence", "linear_assembly", "jacobian_assembly")}


def array_bytes(scene, np):
    seen = set()
    total = 0
    for obj in [scene, *scene._airplane_objects]:
        for value in vars(obj).values():
            if not isinstance(value, np.ndarray):
                continue
            while isinstance(value.base, np.ndarray):
                value = value.base
            if id(value) not in seen:
                seen.add(id(value))
                total += value.nbytes
    return total


def run(case, airfoil_backend="original"):
    import machupX as MX
    if hasattr(MX.Scene, "backend_info"):
        raise RuntimeError("Archived baseline: use benchmarks/native/benchmark.py; explicit backend/cache choices are required after refactoring.")
    import numpy as np
    import importlib.metadata as md
    if airfoil_backend == "cached":
        from assessment_airfoil_cache import install_cache
        install_cache()
    prefix = case + ("_cached" if airfoil_backend == "cached" else "")
    data = inputs(case)
    construction = timings(lambda: MX.Scene(data), repeat=3, warmup=1)
    scene = MX.Scene(data)
    solve = timings(lambda: scene.solve_forces(initial_guess="linear"))
    init_elapsed, init_rows, _ = profile(lambda: MX.Scene(data), OUT / f"{prefix}_init.prof")
    solve_elapsed, solve_rows, stats = profile(lambda: scene.solve_forces(initial_guess="linear"), OUT / f"{prefix}_solve.prof")
    linear = function_time(stats, "_solve_linear")
    flow = function_time(stats, "_calc_invariant_flow_properties")
    nonlinear = function_time(stats, "_solve_nonlinear")
    residual = function_time(stats, "_lifting_line_residual")
    linear_lu = solve_time_from(stats, "_solve_linear")
    nonlinear_lu = solve_time_from(stats, "_solve_nonlinear")
    phases = {"flow_influence_and_initial_airfoils_ms": flow,
              "linear_assembly_and_overhead_ms": linear - flow - linear_lu,
              "linear_lu_ms": linear_lu,
              "nonlinear_residual_ms": residual,
              "nonlinear_jacobian_and_overhead_ms": nonlinear - residual - nonlinear_lu,
              "nonlinear_lu_ms": nonlinear_lu,
              "force_integration_ms": function_time(stats, "_integrate_forces_and_moments")}
    reference = fragments()
    scene._lifting_line_residual(scene._gamma)
    projected = np.matmul(scene._P_in_plane, scene._V_ji[:, :, :, np.newaxis]).reshape((scene._N, scene._N, 3)) if scene._use_in_plane else scene._V_ji
    J = np.empty((scene._N, scene._N))
    A, b = reference["linear_assembly"](scene)
    micro = {
        "constant_influence": timings(lambda: reference["constant_influence"](scene)),
        "trailing_influence": timings(lambda: reference["trailing_influence"](scene)),
        "induced_velocity": timings(scene._calc_v_i),
        "jacobian_assembly": timings(lambda: reference["jacobian_assembly"](scene, J, projected)),
        "dense_linear_solve": timings(lambda: np.linalg.solve(A, b)),
    }
    output = {
        "case": case, "airfoil_backend": airfoil_backend, "N_total": scene._N, "aircraft": scene._num_aircraft,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {name: md.version(name) for name in ["numpy", "scipy", "airfoil_db", "pytest", "matplotlib", "numpy-stl"]},
        "threads_requested": 1, "initial_guess": "linear",
        "solver_convergence": scene._solver_convergence, "construction": construction,
        "solve": solve, "solve_profile_elapsed_ms": solve_elapsed,
        "profile_phases": phases,
        "airfoil_coefficient_queries_profile_ms": function_time(stats, "_get_control_point_coef"),
        "residual_calls_in_profile": sum(v[1] for k, v in stats.items() if k[2] == "_lifting_line_residual"),
        "array_storage_scene_and_airplanes_mib": array_bytes(scene, np) / 1024**2,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "init_profile_elapsed_ms": init_elapsed,
        "init_profile_top": init_rows[:20], "solve_profile_top": solve_rows[:25],
        "microbenchmarks": micro,
    }
    (OUT / f"{prefix}.json").write_text(json.dumps(output, indent=2))
    print(json.dumps({k: output[k] for k in ["case", "N_total", "construction", "solve", "profile_phases", "residual_calls_in_profile", "airfoil_coefficient_queries_profile_ms", "array_storage_scene_and_airplanes_mib", "process_peak_rss_mib", "microbenchmarks"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--airfoil-backend", choices=["original", "cached"], default="original")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.case == "all":
        for case in CASES:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--case", case,
                            "--airfoil-backend", args.airfoil_backend], check=True, cwd=ROOT)
    else:
        run(args.case, args.airfoil_backend)
