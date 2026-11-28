"""Formal separate-process comparisons using explicit production backend options."""

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".venv-bench" / "cache" / "matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = str(ROOT / ".venv-bench" / "cache" / "tmp")

import numpy as np
from machupX import Scene
from machupX._backends import NumericalBackend
from machupX._numerics import JacobianInputs, TrailingInputs
from benchmarks.native.models import CASES, inputs


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def timings(fn, repeat, warmup):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter()-start)*1000)
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "samples_ms": samples}


def max_delta(actual, expected, rtol=0):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(actual[finite], expected[finite], atol=1e-10, rtol=rtol)
    return float(np.max(np.abs(actual[finite]-expected[finite]), initial=0.0))


def flatten_results(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for key in sorted(value):
            result.update(flatten_results(value[key], prefix+"/"+key))
        return result
    return {prefix: float(value)}


def microbenchmarks(scene, repeat, warmup):
    spec = importlib.util.spec_from_file_location(
        "legacy_numpy", ROOT / "benchmarks" / "rust_assessment" / "legacy_numpy.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    s = scene
    v = (np.matmul(s._P_in_plane, s._V_ji[:, :, :, None]).reshape(s._N, s._N, 3)
         if s._use_in_plane else s._V_ji)
    j = JacobianInputs(
        s._N, s._use_total_velocity, v,
        s._v_i_in_plane if s._use_in_plane else s._v_i,
        s._w_i, s._dl, s._u_a, s._u_n, s._gamma, s._w_i_mag, s._dS,
        s._CL, s._CLa, s._CLRe, s._CLM, s._c_bar, s._nu, s._a,
        s._V_i_in_plane if s._use_in_plane else s._V_i,
        s._V_i_in_plane_2 if s._use_in_plane else s._V_i_2,
        s._V_inf_in_plane if s._use_in_plane else s._V_inf, s._v_a, s._v_n,
    )
    t = TrailingInputs(s._N, s._impingement_threshold,
                       s._r_0_joint, s._r_1_joint, s._r_0_joint_mag, s._r_1_joint_mag,
                       s._u_trailing_0, s._u_trailing_1, s._V_ji_const)
    reference = np.empty((s._N, s._N))
    output = np.empty_like(reference)
    legacy.jacobian_assembly(s, reference, v)
    reference_trailing = legacy.trailing_influence(s).copy()
    result = {"jacobian_legacy": timings(lambda: legacy.jacobian_assembly(s, reference, v), repeat, warmup),
              "trailing_legacy": timings(lambda: legacy.trailing_influence(s), repeat, warmup)}
    for mode in ("python", "rust"):
        backend = NumericalBackend(mode)
        backend.jacobian(j, output)
        j_delta = max_delta(output, reference, rtol=1e-12)
        influence, _ = backend.trailing(t, warn=False)
        t_delta = max_delta(influence, reference_trailing, rtol=1e-12)
        result["jacobian_"+mode] = dict(timings(lambda: backend.jacobian(j, output), repeat, warmup),
                                         max_abs_diff=j_delta)
        result["trailing_"+mode] = dict(timings(lambda: backend.trailing(t, warn=False), repeat, warmup),
                                         max_abs_diff=t_delta)
    return result


def worker(args):
    cache = args.cache == "on"
    start = time.perf_counter()
    # Keep this suite focused on Rust/cache effects, independent of later solver changes.
    scene = Scene(inputs(args.case), backend=args.backend, airfoil_cache=cache,
                  induced_velocity="einsum", early_stop=False, lazy_jacobian=False,
                  airfoil_batch=False, airfoil_span_cache=False)
    construction_ms = (time.perf_counter()-start)*1000
    iterations = []
    result = None

    def solve():
        nonlocal result
        before = scene.backend_info["calls"]["jacobian"]
        result = scene.solve_forces(initial_guess="linear")
        iterations.append(scene.backend_info["calls"]["jacobian"]-before)

    solve()
    first_gamma = scene._gamma.copy()
    solve_times = timings(solve, args.repeat, args.warmup)
    assert len(set(iterations)) == 1, iterations
    max_delta(scene._gamma, first_gamma)
    info = scene.backend_info
    if args.backend != "python":
        assert info["native_api_version"] == 1
    assert info["calls"]["trailing"] > 0 and info["calls"]["jacobian"] > 0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform == "darwin" else 1024)
    record = {
        "case": args.case, "N": scene._N, "backend": args.backend, "airfoil_cache": cache,
        "backend_info": info, "solver_info": scene.solver_info,
        "construction_ms": construction_ms, "solve": solve_times,
        "solver_convergence": scene._solver_convergence,
        "solver_relaxation": scene._solver_relaxation,
        "iterations": iterations[0], "iterations_all_solves": iterations,
        "peak_rss_before_micro_mib": rss_mib, "forces_and_moments": result,
        "cache_info": {plane.name: {name: airfoil.database_cache_info
                                   for name, airfoil in plane._airfoil_database.items()}
                       for plane in scene._airplane_objects},
    }
    np.savez(args.output / "arrays.npz", gamma=scene._gamma)
    # Kernel timings are independent of the whole-scene timings and include FFI checks.
    if args.backend == "python" and not cache:
        record["kernels"] = microbenchmarks(scene, args.repeat, args.warmup)
    (args.output / "run.json").write_text(json.dumps(record, indent=2, default=json_default))


def source_metadata():
    paths = ["machupX/scene.py", "machupX/airplane.py", "machupX/_numerics.py",
             "machupX/_induced_velocity.py", "machupX/wing_segment.py",
             "machupX/_backends.py", "machupX/_airfoil.py", "setup.py", "rust/Cargo.toml",
             "rust/Cargo.lock", "rust/machupx-core/src/lib.rs", "rust/machupx-python/src/lib.rs",
             "rust/machupx-core/Cargo.toml",
             "rust/machupx-python/Cargo.toml", "rust/machupx-python/pyproject.toml",
             "benchmarks/native/benchmark.py", "benchmarks/native/models.py",
             "benchmarks/rust_assessment/legacy_numpy.py"]
    packages = {}
    for name in ("numpy", "scipy", "airfoil_db", "matplotlib", "numpy-stl",
                 "machupx-native", "maturin", "pytest"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        rustc = subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True).strip()
    except FileNotFoundError:
        rustc = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "rustc": rustc,
        "packages": packages,
        "thread_settings": {key: os.environ[key] for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "dtype": "float64", "rust_profile": "release", "initial_guess": "linear",
        "induced_velocity": "einsum", "early_stop": False,
        "lazy_jacobian": False, "airfoil_batch": False, "airfoil_span_cache": False,
        "solver_convergence": 1e-10, "timing_scope": "repeated solve_forces; excludes scene construction/import/build",
    }


def suite(args):
    rows = []
    for case in args.cases:
        modes = [("python", False), ("rust_jacobian", False), ("rust_trailing", False), ("rust", False)]
        if case == "database_wing_N200":
            modes = [("python", False), ("rust", False), ("python", True),
                     ("rust_jacobian", True), ("rust_trailing", True), ("rust", True)]
        records = {}
        for mode, cache in modes:
            output = args.output / case / (mode+"_cache_"+("on" if cache else "off"))
            output.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, PYTHONPATH=str(ROOT))  # No prototype sitecustomize.
            subprocess.run([
                sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--case", case,
                "--backend", mode, "--cache", "on" if cache else "off", "--repeat", str(args.repeat),
                "--warmup", str(args.warmup), "--output", str(output),
            ], check=True, cwd=ROOT, env=env)
            record = json.loads((output / "run.json").read_text())
            with np.load(output / "arrays.npz") as arrays:
                record["gamma"] = arrays["gamma"].copy()
            records[(mode, cache)] = record
            print("{} {} cache={} {:.3f} ms".format(
                case, mode, cache, record["solve"]["median_ms"]), flush=True)
        reference = records[("python", False)]
        fm_reference = flatten_results(reference["forces_and_moments"])
        for (mode, cache), record in records.items():
            fm_actual = flatten_results(record["forces_and_moments"])
            assert fm_actual.keys() == fm_reference.keys()
            gamma_delta = max_delta(record["gamma"], reference["gamma"])
            fm_delta = max_delta(np.array(list(fm_actual.values())), np.array(list(fm_reference.values())))
            assert record["iterations"] == reference["iterations"]
            python = records.get(("python", cache), reference)
            rows.append({
                "case": case, "N": record["N"], "backend": mode, "airfoil_cache": cache,
                "solve_median_ms": record["solve"]["median_ms"],
                "python_same_cache_ms": python["solve"]["median_ms"],
                "speedup_same_cache": python["solve"]["median_ms"]/record["solve"]["median_ms"],
                "speedup_original_python": reference["solve"]["median_ms"]/record["solve"]["median_ms"],
                "gamma_max_abs_diff": gamma_delta, "forces_moments_max_abs_diff": fm_delta,
                "iterations": record["iterations"], "construction_ms": record["construction_ms"],
                "peak_rss_before_micro_mib": record["peak_rss_before_micro_mib"],
            })
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"metadata": source_metadata(), "repeat": args.repeat, "warmup": args.warmup,
              "comparisons": len(rows), "rows": rows}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, default=json_default))
    print("Validated {} independent process comparisons; saved {}".format(len(rows), args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=list(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--backend", choices=["python", "rust", "rust_jacobian", "rust_trailing"], default="python")
    parser.add_argument("--cache", choices=["on", "off"], default="off")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "native" / "results" / "comparison")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    (ROOT / ".venv-bench" / "cache" / "tmp").mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
    else:
        suite(args)


if __name__ == "__main__":
    main()
