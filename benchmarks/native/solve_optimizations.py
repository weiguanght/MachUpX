"""Separate-process production comparisons of layout and early-convergence changes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Set before importing NumPy; never benchmark multiple workers concurrently.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".venv-bench/cache/matplotlib")
os.environ["TMPDIR"] = str(ROOT / ".venv-bench/cache/tmp")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from machupX import Scene
from benchmarks.native.models import CASES, inputs
from benchmarks.native.benchmark import (
    flatten_results, json_default, max_delta, source_metadata, timings,
)

VARIANTS = {
    "baseline": ("einsum", False),
    "packed_only": ("packed", False),
    "early_stop_only": ("einsum", True),
    "both": ("packed", True),
}


def result_delta(actual, expected):
    actual, expected = flatten_results(actual), flatten_results(expected)
    assert actual.keys() == expected.keys()
    return max_delta(np.array(list(actual.values())), np.array(list(expected.values())))


def worker(args):
    method, early = VARIANTS[args.variant]
    start = time.perf_counter()
    scene = Scene(inputs(args.case), backend=args.backend, airfoil_cache=True,
                  induced_velocity=method, early_stop=early, lazy_jacobian=False,
                  airfoil_batch=False, airfoil_span_cache=False)
    construction_ms = (time.perf_counter()-start)*1000
    updates, packs = [], []
    first_gamma = first_fm = result = None

    def solve():
        nonlocal first_gamma, first_fm, result
        before = scene.backend_info["calls"]["jacobian"]
        pack_before = scene.solver_info["pack_builds"]
        result = scene.solve_forces(initial_guess="linear")
        updates.append(scene.backend_info["calls"]["jacobian"]-before)
        packs.append(scene.solver_info["pack_builds"]-pack_before)
        if first_gamma is None:
            first_gamma = scene._gamma.copy()
            first_fm = result

    samples = timings(solve, args.repeat, args.warmup)
    assert len(set(updates)) == 1, updates
    assert all(count == int(method == "packed") for count in packs), packs
    assert scene.solver_info["reference_fallbacks"] == 0
    record = {
        "case": args.case, "N": scene._N, "backend": args.backend,
        "variant": args.variant, "induced_velocity": method, "early_stop": early,
        "airfoil_cache": True, "backend_info": scene.backend_info,
        "solver_info": scene.solver_info, "construction_ms": construction_ms,
        "solver_convergence": scene._solver_convergence,
        "solver_relaxation": scene._solver_relaxation, "solve": samples,
        "newton_updates": updates[0], "newton_updates_all_solves": updates,
        "pack_builds_all_solves": packs,
        "repeat_gamma_max_abs_diff": max_delta(scene._gamma, first_gamma),
        "repeat_fm_max_abs_diff": result_delta(result, first_fm),
        "forces_and_moments": result,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024),
    }
    np.savez(args.output / "arrays.npz", gamma=scene._gamma)
    (args.output / "run.json").write_text(json.dumps(record, indent=2, default=json_default))


def suite(args):
    rows, archived = [], []
    for case in args.cases:
        records = {}
        for backend in args.backends:
            for variant in VARIANTS:
                output = args.output / case / backend / variant
                output.mkdir(parents=True, exist_ok=True)
                subprocess.run([
                    sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                    "--case", case, "--backend", backend, "--variant", variant,
                    "--repeat", str(args.repeat), "--warmup", str(args.warmup),
                    "--output", str(output),
                ], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), check=True)
                record = json.loads((output / "run.json").read_text())
                with np.load(output / "arrays.npz") as arrays:
                    record["gamma"] = arrays["gamma"].copy()
                records[(backend, variant)] = record
                print("{} {} {} {:.3f} ms updates={}".format(
                    case, backend, variant, record["solve"]["median_ms"],
                    record["newton_updates"]), flush=True)

        # Each optimization is compared with its own unchanged backend first.
        language_reference = records[(args.backends[0], "baseline")]
        for (backend, variant), record in records.items():
            reference = records[(backend, "baseline")]
            gamma_delta = max_delta(record["gamma"], reference["gamma"])
            fm_delta = result_delta(record["forces_and_moments"], reference["forces_and_moments"])
            assert record["newton_updates"] == reference["newton_updates"]-int(record["early_stop"])
            language_gamma_delta = max_delta(record["gamma"], language_reference["gamma"])
            language_fm_delta = result_delta(record["forces_and_moments"], language_reference["forces_and_moments"])
            median, baseline = record["solve"]["median_ms"], reference["solve"]["median_ms"]
            rows.append({
                "case": case, "N": record["N"], "backend": backend, "variant": variant,
                "induced_velocity": record["induced_velocity"], "early_stop": record["early_stop"],
                "airfoil_cache": True, "solve_median_ms": median, "baseline_median_ms": baseline,
                "speedup_same_backend": baseline/median,
                "time_reduction_percent": 100*(1-median/baseline),
                "newton_updates": record["newton_updates"],
                "gamma_max_abs_diff": gamma_delta, "forces_moments_max_abs_diff": fm_delta,
                "cross_backend_gamma_max_abs_diff": language_gamma_delta,
                "cross_backend_forces_moments_max_abs_diff": language_fm_delta,
                "packed_bytes": record["solver_info"]["packed_bytes"],
                "peak_rss_mib": record["peak_rss_mib"], "construction_ms": record["construction_ms"],
            })
            if variant == "baseline":
                # The stored first-refactor results provide an independent pre-change anchor.
                cache = "on" if case == "database_wing_N200" else "off"
                old_path = ROOT / "benchmarks/native/results/comparison" / case / (backend+"_cache_"+cache)
                if (old_path / "run.json").is_file() and (old_path / "arrays.npz").is_file():
                    old = json.loads((old_path / "run.json").read_text())
                    with np.load(old_path / "arrays.npz") as arrays:
                        old_gamma_delta = max_delta(record["gamma"], arrays["gamma"])
                    old_fm_delta = result_delta(record["forces_and_moments"], old["forces_and_moments"])
                    assert old["iterations"] == record["newton_updates"]
                    archived.append({"case": case, "backend": backend,
                                     "gamma_max_abs_diff": old_gamma_delta,
                                     "forces_moments_max_abs_diff": old_fm_delta})

    metadata = source_metadata()
    metadata.pop("induced_velocity")
    metadata.pop("early_stop")
    metadata["airfoil_cache"] = True
    metadata["variants"] = VARIANTS
    metadata["source_sha256"]["benchmarks/native/solve_optimizations.py"] = hashlib.sha256(
        Path(__file__).resolve().read_bytes()).hexdigest()
    report = {"metadata": metadata, "repeat": args.repeat, "warmup": args.warmup,
              "comparisons": len(rows), "archived_baseline_checks": archived, "rows": rows}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, default=json_default))
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Validated {} independent runs and {} archived baselines: {}".format(
        len(rows), len(archived), args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=list(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=["python", "rust", "rust_jacobian", "rust_trailing"], default="python")
    parser.add_argument("--variant", choices=list(VARIANTS), default="baseline", help=argparse.SUPPRESS)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--backends", nargs="+", choices=["python", "rust", "rust_jacobian", "rust_trailing"], default=["python", "rust"])
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/native/results/solve_optimizations")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    if args.worker and args.case is None:
        parser.error("--worker requires --case")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    (ROOT / ".venv-bench/cache/tmp").mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
    else:
        suite(args)


if __name__ == "__main__":
    main()
