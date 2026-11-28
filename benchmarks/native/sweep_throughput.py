"""Separate-process throughput comparisons for operating-point/design scans."""

import argparse
import copy
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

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
from machupX import Scene, SweepRunner, run_design_sweeps
from benchmarks.native.models import inputs
from benchmarks.native.benchmark import json_default, max_delta

CASES = ("single_N200", "single_N800", "database_wing_N200")
VARIANTS = ("fresh", "reuse", "parallel2", "parallel4")


def workload(case, kind, count):
    base = inputs(case)
    center = base["scene"]["aircraft"]["plane_0"]["state"]["alpha"]
    designs = []
    ndesigns = 1 if kind == "fixed" else 4
    for index in range(ndesigns):
        data = copy.deepcopy(base)
        if kind == "design":
            wing = data["scene"]["aircraft"]["plane_0"]["file"]["wings"]["main_wing"]
            wing["sweep"] = wing.get("sweep", 0.0)+(index-1.5)*4.0
            wing["semispan"] *= 0.94+index*0.04
        points = []
        for alpha in np.linspace(center-0.6, center+0.6, count//ndesigns):
            point = {"states": {"plane_0": {"alpha": float(alpha)}}}
            if kind == "design":
                point["controls"] = {"plane_0": {"aileron": (index-1.5)*0.15,
                                                  "elevator": (alpha-center)*0.25}}
            points.append(point)
        designs.append({"scene_input": data, "cases": points})
    return designs


class RSSSampler:
    """Sample parent + descendant RSS on this POSIX benchmark host, in MiB."""

    def __init__(self):
        self.peak_mib = 0.0
        self.samples = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        process = subprocess.Popen(["ps", "-axo", "pid=,ppid=,rss="],
                                   stdout=subprocess.PIPE, text=True)
        output, _ = process.communicate()
        if process.returncode:
            return
        rows = [tuple(map(int, line.split())) for line in output.splitlines() if line.strip()]
        family = {os.getpid()}
        while True:
            added = {pid for pid, parent, rss in rows if parent in family and pid != process.pid}
            if added <= family:
                break
            family.update(added)
        self.peak_mib = max(self.peak_mib, sum(rss for pid, parent, rss in rows if pid in family)/1024)
        self.samples += 1

    def _run(self):
        while not self.stop.is_set():
            self._sample()
            self.stop.wait(0.2)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


def fresh(designs, backend):
    results, updates = [], []
    for design in designs:
        values = []
        for case in design["cases"]:
            data = copy.deepcopy(design["scene_input"])
            for name, entry in data["scene"]["aircraft"].items():
                entry.setdefault("state", {}).update(case.get("states", {}).get(name, {}))
                entry.setdefault("control_state", {}).update(case.get("controls", {}).get(name, {}))
            scene = Scene(data, backend=backend)
            values.append(scene.solve_forces(initial_guess="linear"))
            updates.append(scene.backend_info["calls"]["jacobian"])
            del scene
            gc.collect()
        results.append(values)
    return results, updates


def flattened(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for name in sorted(value):
            result.update(flattened(value[name], prefix+"/"+name))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(flattened(item, prefix+"/"+str(index)))
        return result
    return {prefix: float(value)}


def worker(args):
    designs = workload(args.case, args.kind, args.points)
    workers = int(args.variant[-1]) if args.variant.startswith("parallel") else 1
    start = time.perf_counter()
    cpu_start = sum(os.times()[:4])
    warm_ms, info, updates = None, None, None
    with RSSSampler() as rss:
        if args.variant == "fresh":
            results, updates = fresh(designs, args.backend)
            cold_ms = (time.perf_counter()-start)*1000
        elif args.kind == "fixed":
            with SweepRunner(designs[0]["scene_input"], workers=workers,
                             scene_options={"backend": args.backend}) as runner:
                results = [runner.solve_forces(designs[0]["cases"], chunksize=args.chunksize)]
                cold_ms = (time.perf_counter()-start)*1000
                info = runner.last_run_info
                updates = info["newton_updates"]
                warm_start = time.perf_counter()
                again = [runner.solve_forces(designs[0]["cases"], chunksize=args.chunksize)]
                warm_ms = (time.perf_counter()-warm_start)*1000
                info = {"cold": info, "warm": runner.last_run_info}
                old, new = flattened(results), flattened(again)
                assert old.keys() == new.keys()
                max_delta(np.array(list(new.values())), np.array(list(old.values())))
        else:
            results = run_design_sweeps(designs, workers=workers,
                                        scene_options={"backend": args.backend})
            cold_ms = (time.perf_counter()-start)*1000
    total_ms = (time.perf_counter()-start)*1000
    values = flattened(results)
    np.savez_compressed(args.output/"results.npz", values=np.array(list(values.values())),
                        keys=np.array(list(values)))
    record = {"case": args.case, "kind": args.kind, "points": args.points,
              "designs": len(designs), "points_per_design": len(designs[0]["cases"]),
              "backend": args.backend, "variant": args.variant, "workers": workers,
              "round": args.round, "chunksize": args.chunksize,
              "cold_ms": cold_ms, "warm_ms": warm_ms, "total_ms": total_ms,
              "cpu_total_ms": (sum(os.times()[:4])-cpu_start)*1000,
              "sampled_family_peak_rss_mib": rss.peak_mib, "rss_samples": rss.samples,
              "newton_updates": updates, "worker_info": info,
              "source_sha256": sources()}
    (args.output/"run.json").write_text(json.dumps(record, indent=2, default=json_default)+"\n")


def sources():
    paths = ["machupX/__init__.py", "machupX/sweep.py", "machupX/scene.py", "machupX/airplane.py",
             "machupX/wing_segment.py", "machupX/_airfoil.py", "machupX/_backends.py",
             "machupX/_numerics.py", "machupX/_induced_velocity.py",
             "benchmarks/native/sweep_throughput.py", "benchmarks/native/models.py"]
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}


def suite(args):
    rows = []
    for round_index in range(args.rounds):
        variants = list(args.variants) if round_index % 2 == 0 else list(reversed(args.variants))
        for kind in args.kinds:
            for case in args.cases:
                for count in args.counts:
                    records = {}
                    for variant in variants:
                        output = args.output/("round_"+str(round_index+1))/kind/case/str(count)/variant
                        output.mkdir(parents=True, exist_ok=True)
                        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                                   "--kind", kind, "--case", case, "--points", str(count),
                                   "--variant", variant, "--backend", args.backend,
                                   "--round", str(round_index+1), "--chunksize", str(args.chunksize),
                                   "--output", str(output)]
                        start = time.perf_counter()
                        subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), check=True)
                        record = json.loads((output/"run.json").read_text())
                        record["external_process_ms"] = (time.perf_counter()-start)*1000
                        with np.load(output/"results.npz") as arrays:
                            record["keys"], record["values"] = arrays["keys"].copy(), arrays["values"].copy()
                        records[variant] = record
                        print("round {} {} {} points={} {} cold={:.1f}ms warm={}ms RSS={:.0f}MiB".format(
                            round_index+1, kind, case, count, variant, record["cold_ms"],
                            "n/a" if record["warm_ms"] is None else "{:.1f}".format(record["warm_ms"]),
                            record["sampled_family_peak_rss_mib"]), flush=True)
                    baseline = records["fresh"]
                    for variant, record in records.items():
                        assert record["source_sha256"] == sources()
                        np.testing.assert_array_equal(record["keys"], baseline["keys"])
                        error = max_delta(record["values"], baseline["values"])
                        if record["newton_updates"] is not None:
                            assert record["newton_updates"] == baseline["newton_updates"]
                        rows.append({k: v for k, v in record.items() if k not in ("keys", "values", "source_sha256")})
                        rows[-1].update(max_abs_fm_difference=error,
                                        reference_cold_ms=baseline["cold_ms"],
                                        cold_speedup=baseline["cold_ms"]/record["cold_ms"],
                                        cold_points_per_second=count*1000/record["cold_ms"],
                                        warm_points_per_second=(None if record["warm_ms"] is None
                                                                else count*1000/record["warm_ms"]))
                    # Preserve progress if a later independent job fails.
                    (args.output/"progress.json").write_text(json.dumps(rows, indent=2, default=json_default)+"\n")
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
                "packages": {name: package_version(name)
                             for name in ("numpy", "scipy", "airfoil_db", "machupx-native")},
                "threads": {name: os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                              "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
                "source_sha256": sources(), "rounds": args.rounds, "independent_runs": len(rows),
                "timing_scope": "cold includes construction/spawn/IPC; warm fixed reuses live pool/Scenes; total includes close/warm/check; external includes driver import",
                "memory_scope": "sampled sum of parent/descendant RSS every 0.2s, not exact allocation peak",
                "initial_guess": "linear", "atol": 1e-10, "rtol": 0}
    (args.output/"summary.json").write_text(json.dumps({"metadata": metadata, "rows": rows}, indent=2, default=json_default)+"\n")
    columns = [key for key in rows[0] if key not in ("newton_updates", "worker_info")]
    with (args.output/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Validated {} independent throughput runs: {}".format(len(rows), args.output), flush=True)


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kind", choices=("fixed", "design"), default="fixed")
    parser.add_argument("--case", choices=CASES, default=CASES[0])
    parser.add_argument("--points", type=int, default=16)
    parser.add_argument("--variant", choices=VARIANTS, default="fresh")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--backend", choices=("python", "rust"), default="rust")
    parser.add_argument("--kinds", nargs="+", choices=("fixed", "design"), default=["fixed", "design"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--counts", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--chunksize", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT/"benchmarks/native/results/sweep_throughput")
    args = parser.parse_args()
    if args.rounds < 1 or args.chunksize < 1 or any(n < 4 or n % 4 for n in args.counts+[args.points]):
        parser.error("rounds/chunksize must be positive; counts must be positive multiples of four")
    if not args.worker and "fresh" not in args.variants:
        parser.error("suite variants must include fresh")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    (ROOT/".venv-bench/cache/tmp").mkdir(parents=True, exist_ok=True)
    worker(args) if args.worker else suite(args)


if __name__ == "__main__":
    main()
