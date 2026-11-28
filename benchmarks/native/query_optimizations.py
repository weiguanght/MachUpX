"""Separate-process comparisons of lazy preparation, query batches and span weights."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT/".venv-bench/cache/matplotlib")
os.environ["TMPDIR"] = str(ROOT/".venv-bench/cache/tmp")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from machupX import Scene
from benchmarks.native.models import CASES, inputs
from benchmarks.native.benchmark import flatten_results, json_default, max_delta, source_metadata


NAMES = ("lazy_jacobian", "airfoil_batch", "airfoil_span_cache")
VARIANTS = {
    "baseline": (False, False, False),
    "lazy_only": (True, False, False),
    "batch_only": (False, True, False),
    "span_only": (False, False, True),
    "airfoil_both": (False, True, True),
    "all": (True, True, True),
}
PHASES = ("linear", "previous", "changed")


def result_delta(actual, expected):
    actual, expected = flatten_results(actual), flatten_results(expected)
    assert actual.keys() == expected.keys()
    return max_delta(np.array(list(actual.values())), np.array(list(expected.values())))


def measure(fn, repeat, warmup):
    for _ in range(warmup):
        fn()
    samples, cpu = [], []
    for _ in range(repeat):
        cpu_start, start = time.process_time(), time.perf_counter()
        fn()
        samples.append((time.perf_counter()-start)*1000)
        cpu.append((time.process_time()-cpu_start)*1000)
    return {"median_ms": statistics.median(samples), "samples_ms": samples,
            "min_ms": min(samples), "max_ms": max(samples),
            "cpu_median_ms": statistics.median(cpu), "cpu_samples_ms": cpu}


def worker(args):
    data = inputs(args.case)
    options = dict(zip(NAMES, VARIANTS[args.variant]))
    start = time.perf_counter()
    scene = Scene(data, backend=args.backend, airfoil_cache=True,
                  induced_velocity="packed", early_stop=True, **options)
    construction_ms = (time.perf_counter()-start)*1000
    if "linear" not in args.phases:
        scene.solve_forces(initial_guess="linear")
    records, arrays = {}, {}
    for phase in PHASES:
        if phase not in args.phases:
            continue
        updates, preparations = [], []
        result = first_gamma = first_fm = None
        count = 0

        def solve():
            nonlocal result, first_gamma, first_fm, count
            before = scene.backend_info["calls"]["jacobian"]
            preparation_before = scene.solver_info["jacobian_preparations"]
            if phase == "changed":
                # Alternate two complete states; set_aircraft_state replaces,
                # rather than partially merges, the aircraft's state.
                shift = 0.05 if count % 2 == 0 else -0.05
                for name, entry in data["scene"]["aircraft"].items():
                    state = dict(entry["state"])
                    state["alpha"] = state.get("alpha", 0.0)+shift
                    scene.set_aircraft_state(state, aircraft=name)
            count += 1
            result = scene.solve_forces(initial_guess="linear" if phase == "linear" else "previous")
            updates.append(scene.backend_info["calls"]["jacobian"]-before)
            preparations.append(scene.solver_info["jacobian_preparations"]-preparation_before)
            if first_gamma is None:
                first_gamma = scene._gamma.copy()
                first_fm = result

        times = measure(solve, args.repeat, args.warmup)
        if phase == "previous":
            assert not any(updates), updates
            assert preparations == [int(not options["lazy_jacobian"])]*count
        else:
            assert all(value > 0 for value in updates), updates
            assert preparations == [1]*count
        records[phase] = {
            "timing": times, "newton_updates": updates,
            "jacobian_preparations": preparations,
            "forces_and_moments": result,
        }
        if phase != "changed":
            records[phase]["repeat_gamma_max_abs_diff"] = max_delta(scene._gamma, first_gamma)
            records[phase]["repeat_fm_max_abs_diff"] = result_delta(result, first_fm)
        arrays["gamma_"+phase] = scene._gamma.copy()

    section_lift = None
    if args.case == "database_wing_N200":
        # Isolate the optimized query chain; keep this outside whole-solve times.
        inner = 20

        def sections():
            for _ in range(inner):
                scene._get_section_lift()

        section_lift = measure(sections, args.repeat, args.warmup)
        for key in ("median_ms", "min_ms", "max_ms", "cpu_median_ms"):
            section_lift[key] /= inner
        for key in ("samples_ms", "cpu_samples_ms"):
            section_lift[key] = [value/inner for value in section_lift[key]]
        section_lift["inner_repeats"] = inner
        for name in ("CL", "CLa", "CLRe", "CLM"):
            arrays["section_"+name] = getattr(scene, "_"+name).copy()

    record = {
        "case": args.case, "N": scene._N, "backend": args.backend,
        "variant": args.variant, "options": options, "round": args.round,
        "construction_ms": construction_ms, "phases": records,
        "section_lift": section_lift,
        "backend_info": scene.backend_info, "solver_info": scene.solver_info,
        "coefficient_info": {plane.name: {segment.name: segment.coefficient_info
                              for segment in plane.segments} for plane in scene._airplane_objects},
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(
            1024**2 if sys.platform == "darwin" else 1024),
    }
    np.savez(args.output/"arrays.npz", **arrays)
    (args.output/"run.json").write_text(json.dumps(record, indent=2, default=json_default))


def suite(args):
    rows, archived = [], []
    for round_index in range(args.rounds):
        round_number = round_index+1
        # Reverse the order in the second round; no concurrent timing workers.
        variants = args.variants if round_index % 2 == 0 else list(reversed(args.variants))
        for case in args.cases:
            records = {}
            for backend in args.backends:
                for variant in variants:
                    output = args.output/("round_"+str(round_number))/case/backend/variant
                    output.mkdir(parents=True, exist_ok=True)
                    subprocess.run([
                        sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                        "--case", case, "--backend", backend, "--variant", variant,
                        "--repeat", str(args.repeat), "--warmup", str(args.warmup),
                        "--round", str(round_number), "--phases", *args.phases,
                        "--output", str(output),
                    ], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), check=True)
                    record = json.loads((output/"run.json").read_text())
                    with np.load(output/"arrays.npz") as arrays:
                        record["arrays"] = {key: arrays[key].copy() for key in arrays.files}
                    records[(backend, variant)] = record
                    print("round {} {} {} {} {}".format(round_number, case, backend, variant,
                          " ".join("{}={:.3f}ms".format(phase, r["timing"]["median_ms"])
                                   for phase, r in record["phases"].items())), flush=True)

            for (backend, variant), record in records.items():
                reference = records[(backend, "baseline")]
                language_reference = records[(args.backends[0], "baseline")]
                if record["section_lift"] is not None:
                    for name in ("CL", "CLa", "CLRe", "CLM"):
                        max_delta(record["arrays"]["section_"+name], reference["arrays"]["section_"+name])
                for phase, result in record["phases"].items():
                    expected = reference["phases"][phase]
                    language_expected = language_reference["phases"][phase]
                    gamma = record["arrays"]["gamma_"+phase]
                    gamma_delta = max_delta(gamma, reference["arrays"]["gamma_"+phase])
                    fm_delta = result_delta(result["forces_and_moments"], expected["forces_and_moments"])
                    assert result["newton_updates"] == expected["newton_updates"]
                    median, baseline = result["timing"]["median_ms"], expected["timing"]["median_ms"]
                    rows.append({
                        "round": round_number, "case": case, "N": record["N"],
                        "backend": backend, "variant": variant, "phase": phase,
                        **record["options"], "solve_median_ms": median, "baseline_median_ms": baseline,
                        "time_reduction_percent": 100*(1-median/baseline),
                        "cpu_median_ms": result["timing"]["cpu_median_ms"],
                        "gamma_max_abs_diff": gamma_delta, "forces_moments_max_abs_diff": fm_delta,
                        "cross_backend_gamma_max_abs_diff": max_delta(gamma, language_reference["arrays"]["gamma_"+phase]),
                        "cross_backend_fm_max_abs_diff": result_delta(result["forces_and_moments"], language_expected["forces_and_moments"]),
                        "newton_updates_min": min(result["newton_updates"]),
                        "newton_updates_max": max(result["newton_updates"]),
                        "jacobian_preparations_per_solve": result["jacobian_preparations"][0],
                        "construction_ms": record["construction_ms"], "peak_rss_mib": record["peak_rss_mib"],
                        "section_lift_median_ms": (record["section_lift"]["median_ms"]
                                                   if record["section_lift"] is not None else None),
                    })
                if variant == "baseline" and "linear" in record["phases"]:
                    old_path = ROOT/"benchmarks/native/results/solve_optimizations"/case/backend/"both"
                    if (old_path/"run.json").is_file() and (old_path/"arrays.npz").is_file():
                        old = json.loads((old_path/"run.json").read_text())
                        with np.load(old_path/"arrays.npz") as arrays:
                            old_gamma_delta = max_delta(record["arrays"]["gamma_linear"], arrays["gamma"])
                        old_fm_delta = result_delta(record["phases"]["linear"]["forces_and_moments"], old["forces_and_moments"])
                        assert all(value == old["newton_updates"] for value in record["phases"]["linear"]["newton_updates"])
                        archived.append({"round": round_number, "case": case, "backend": backend,
                                         "gamma_max_abs_diff": old_gamma_delta, "forces_moments_max_abs_diff": old_fm_delta})

    metadata = source_metadata()
    for name in NAMES:
        metadata.pop(name)
    metadata.update(induced_velocity="packed", early_stop=True, airfoil_cache=True,
                    initial_guess=list(args.phases), variants=VARIANTS,
                    timing_scope="repeated solve_forces; changed phase also includes complete state setters; excludes construction/import/build")
    for path in ("benchmarks/native/query_optimizations.py",):
        metadata["source_sha256"][path] = hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    report = {"metadata": metadata, "repeat": args.repeat, "warmup": args.warmup,
              "rounds": args.rounds, "worker_runs": len(args.cases)*len(args.backends)*len(args.variants)*args.rounds,
              "comparisons": len(rows), "archived_baseline_checks": archived, "rows": rows}
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, default=json_default))
    with (args.output/"summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Validated {} independent workers / {} phase comparisons: {}".format(
          report["worker_runs"], len(rows), args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=list(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=["python", "rust", "rust_jacobian", "rust_trailing"], default="python")
    parser.add_argument("--variant", choices=list(VARIANTS), default="baseline", help=argparse.SUPPRESS)
    parser.add_argument("--round", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--backends", nargs="+", choices=["python", "rust", "rust_jacobian", "rust_trailing"], default=["python", "rust"])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--phases", nargs="+", choices=list(PHASES), default=list(PHASES))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT/"benchmarks/native/results/query_optimizations")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0 or args.rounds < 1:
        parser.error("repeat/rounds must be positive and warmup nonnegative")
    if args.worker and args.case is None:
        parser.error("--worker requires --case")
    if not args.worker and "baseline" not in args.variants:
        parser.error("--variants must include baseline")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    (ROOT/".venv-bench/cache/tmp").mkdir(parents=True, exist_ok=True)
    worker(args) if args.worker else suite(args)


if __name__ == "__main__":
    main()
