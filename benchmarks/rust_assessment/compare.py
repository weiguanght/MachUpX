"""Separate-process Python/Rust kernel and end-to-end comparisons.

Python supplies the same real MachUpX inputs and reference solution in each
process. Only the selected backend is executed inside measured intervals.
Application files and installed packages are never edited.
"""
import argparse
import copy
import csv
import gc
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import tracemalloc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results" / "comparison"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".venv-bench" / "cache" / "matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import machupX as MX
from baseline import fragments, inputs
import kernels
from runtime_patch import install_backend, MODES

SCENARIOS = {
    "single_N100": ("single_N100", "original"),
    "single_N200": ("single_N200", "original"),
    "single_N400": ("single_N400", "original"),
    "single_N800": ("single_N800", "original"),
    "two_aircraft_N400": ("two_aircraft_N400", "original"),
    "flying_wing": ("flying_wing", "original"),
    "database_cached": ("database_wing_N200", "cached"),
    "database_original": ("database_wing_N200", "original"),
}


def distribution(values):
    return {"median_ms": statistics.median(values), "p95_ms": float(np.quantile(values, 0.95)),
            "min_ms": min(values), "max_ms": max(values), "samples_ms": values}


def measure(fn, repeat, warmup=2):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return distribution(samples)


def counted_solve(scene, memory=False):
    original = scene._lifting_line_residual
    calls = 0
    def count(gamma):
        nonlocal calls
        calls += 1
        return original(gamma)
    scene._lifting_line_residual = count
    peak = None
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        fm = scene.solve_forces(initial_guess="linear")
        if memory:
            _, peak = tracemalloc.get_traced_memory()
    finally:
        del scene._lifting_line_residual
        if memory:
            tracemalloc.stop()
    gamma = scene._gamma.copy()
    residual = float(np.linalg.norm(scene._lifting_line_residual(gamma)))
    return copy.deepcopy(fm), gamma, calls, residual, peak


def result_errors(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError("Result key mismatch")
        return [x for key in expected for x in result_errors(actual[key], expected[key])]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    return np.abs(np.asarray(actual) - np.asarray(expected)).reshape(-1).tolist()


def matrix_error(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], rtol=1e-12, atol=1e-10)
    return float(np.max(np.abs(actual[finite] - expected[finite]), initial=0))


def child(scenario, backend, repeat):
    case, airfoil = SCENARIOS[scenario]
    if airfoil == "cached":
        from assessment_airfoil_cache import install_cache
        install_cache()
    install_backend("python")
    data = inputs(case)
    scene = MX.Scene(data)
    reference_fm, reference_gamma, reference_calls, reference_norm, _ = counted_solve(scene)
    ref = fragments()
    plane = scene._use_in_plane
    projected = (np.matmul(scene._P_in_plane, scene._V_ji[:, :, :, None]).reshape(scene._N, scene._N, 3)
                 if plane else scene._V_ji)
    reference_j = np.empty((scene._N, scene._N))
    ref["jacobian_assembly"](scene, reference_j, projected)
    reference_v = ref["trailing_influence"](scene).copy()
    output_j = np.empty_like(reference_j)
    rust_j = backend in ("rust_jacobian", "rust_both")
    rust_v = backend in ("rust_trailing", "rust_both")
    kernel_errors = {}
    if rust_j:
        kernels.jacobian(scene, output_j, projected)
        kernel_errors["jacobian_max_abs"] = matrix_error(output_j, reference_j)
    if rust_v:
        output_v, _ = kernels.trailing(scene)
        kernel_errors["trailing_max_abs"] = matrix_error(output_v, reference_v)
    j_call = (lambda: kernels.jacobian(scene, output_j, projected)) if rust_j else (lambda: ref["jacobian_assembly"](scene, output_j, projected))
    v_call = (lambda: kernels.trailing(scene, warn=False)) if rust_v else (lambda: ref["trailing_influence"](scene))
    micro = {"jacobian": measure(j_call, repeat), "trailing": measure(v_call, repeat)}
    native = {}
    internal_repeat = 100 if scene._N <= 200 else 20
    if rust_j:
        native["jacobian"] = distribution([kernels.jacobian(scene, output_j, projected, native_repeat=internal_repeat) / 1e6 for _ in range(5)])
    if rust_v:
        native["trailing"] = distribution([kernels.trailing(scene, warn=False, native_repeat=internal_repeat) / 1e6 for _ in range(5)])
    install_backend(backend)
    solve = measure(lambda: scene.solve_forces(initial_guess="linear"), repeat)
    before_j = getattr(scene, "_assessment_jacobian_calls", 0)
    before_v = getattr(scene, "_assessment_trailing_calls", 0)
    actual_fm, actual_gamma, calls, norm, peak = counted_solve(scene, memory=True)
    np.testing.assert_allclose(actual_gamma, reference_gamma, rtol=0, atol=1e-10)
    fm_errors = result_errors(actual_fm, reference_fm)
    if calls != reference_calls:
        raise AssertionError(f"Residual/iteration count changed: {reference_calls} -> {calls}")
    if norm > scene._solver_convergence:
        raise AssertionError(f"Final residual exceeds convergence: {norm}")
    call_proof = {"jacobian": getattr(scene, "_assessment_jacobian_calls", 0) - before_j,
                  "trailing": getattr(scene, "_assessment_trailing_calls", 0) - before_v}
    if rust_j and call_proof["jacobian"] <= 0:
        raise AssertionError("Rust Jacobian was not executed")
    if rust_v and call_proof["trailing"] <= 0:
        raise AssertionError("Rust trailing kernel was not executed")
    source = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    config_hash = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    output = {
        "scenario": scenario, "case": case, "backend": backend, "airfoil_backend": airfoil,
        "N_total": int(scene._N), "aircraft": int(scene._num_aircraft), "source_commit": source,
        "input_sha256": config_hash, "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {name: md.version(name) for name in ["numpy", "scipy", "airfoil_db"]},
        "threads": 1, "rust_profile": "release, opt-level=3, thin LTO, 1 codegen unit, no native CPU flags",
        "initial_guess": "linear", "convergence": float(scene._solver_convergence),
        "solve": solve, "microbenchmarks_with_python_binding": micro,
        "rust_internal_timings": native, "kernel_errors": kernel_errors,
        "gamma_max_abs_error": float(np.max(np.abs(actual_gamma - reference_gamma))),
        "force_moment_max_abs_error": float(max(fm_errors, default=0)),
        "reference_residual_norm": reference_norm, "actual_residual_norm": norm,
        "residual_calls": calls, "newton_iterations": calls - 1,
        "rust_kernel_calls_in_verified_solve": call_proof,
        "solve_peak_new_traced_allocation_mib": peak / 1024**2,
        "reference_forces_moments": reference_fm, "actual_forces_moments": actual_fm,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{scenario}__{backend}.json"
    path.write_text(json.dumps(output, indent=2))
    print(json.dumps({"scenario": scenario, "backend": backend, "N": scene._N,
                      "solve_ms": round(solve["median_ms"], 3), "iterations": calls - 1,
                      "gamma_error": output["gamma_max_abs_error"], "fm_error": output["force_moment_max_abs_error"]}), flush=True)


def summarize(scenarios):
    rows = []
    for scenario in scenarios:
        baseline = json.loads((OUT / f"{scenario}__python.json").read_text())
        for mode in MODES:
            path = OUT / f"{scenario}__{mode}.json"
            if not path.exists():
                continue
            d = json.loads(path.read_text())
            if d["input_sha256"] != baseline["input_sha256"] or d["source_commit"] != baseline["source_commit"]:
                raise AssertionError("Backend input or source mismatch")
            row = {"scenario": scenario, "N": d["N_total"], "backend": mode,
                   "airfoil_backend": d["airfoil_backend"], "solve_ms": d["solve"]["median_ms"],
                   "speedup": baseline["solve"]["median_ms"] / d["solve"]["median_ms"],
                   "jacobian_ms": d["microbenchmarks_with_python_binding"]["jacobian"]["median_ms"],
                   "trailing_ms": d["microbenchmarks_with_python_binding"]["trailing"]["median_ms"],
                   "solve_peak_new_traced_allocation_mib": d["solve_peak_new_traced_allocation_mib"],
                   "iterations": d["newton_iterations"], "gamma_max_abs_error": d["gamma_max_abs_error"],
                   "force_moment_max_abs_error": d["force_moment_max_abs_error"]}
            rows.append(row)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['scenario']:22} {row['backend']:15} {row['solve_ms']:9.3f} ms  {row['speedup']:5.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--backend", choices=MODES, default="python")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("repeat must be at least 3")
    if args.child:
        child(args.scenario, args.backend, args.repeat)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
        randomizer = random.Random(20261128)
        env = dict(os.environ)
        for key in ("MACHUPX_ASSESSMENT_BACKEND", "MACHUPX_ASSESSMENT_AIRFOIL", "MACHUPX_ASSESSMENT_TRACE"):
            env.pop(key, None)
        for scenario in scenarios:
            modes = list(MODES) if args.scenario == "all" else [args.backend]
            if scenario == "database_original" and args.scenario == "all":
                modes = ["python", "rust_both"]
            randomizer.shuffle(modes)
            for mode in modes:
                log = OUT / f"{scenario}__{mode}.log"
                with log.open("w") as handle:
                    result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child",
                                             "--scenario", scenario, "--backend", mode, "--repeat", str(args.repeat)],
                                            cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                if result.returncode:
                    print("\n".join(log.read_text().splitlines()[-60:]), flush=True)
                    raise SystemExit(result.returncode)
                print(log.read_text().splitlines()[-1], flush=True)
        if args.scenario == "all":
            summarize(scenarios)
