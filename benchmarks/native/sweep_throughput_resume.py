"""Resume the default matrix, retaining only previously validated whole groups.

Uses the unchanged sweep_throughput.py worker in a fresh process for every
missing run. A prior progress.json supplies the original external wall times;
cached runs must have matching sources and complete result arrays. Unvalidated
records must be archived explicitly before running this helper.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.native import sweep_throughput as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT/"benchmarks/native/results/sweep_throughput")
    args = parser.parse_args()
    output = args.output.resolve()
    prior = json.loads((output/"progress.json").read_text())
    key = lambda r: tuple(r[k] for k in ("round", "kind", "case", "points", "variant"))
    old = {key(row): row for row in prior}
    rows = []
    for round_index in (1, 2):
        variants = bench.VARIANTS if round_index == 1 else tuple(reversed(bench.VARIANTS))
        for kind in ("fixed", "design"):
            for case in bench.CASES:
                for count in (16, 128):
                    records = {}
                    for variant in variants:
                        target = output/("round_"+str(round_index))/kind/case/str(count)/variant
                        identity = (round_index, kind, case, count, variant)
                        cached = identity in old
                        if cached:
                            record = json.loads((target/"run.json").read_text())
                            record["external_process_ms"] = old[identity]["external_process_ms"]
                        else:
                            if (target/"run.json").exists() or (target/"results.npz").exists():
                                raise RuntimeError("Archive unvalidated output before resuming: "+str(target))
                            target.mkdir(parents=True, exist_ok=True)
                            command = [sys.executable, "-B", str(Path(bench.__file__).resolve()),
                                       "--worker", "--kind", kind, "--case", case, "--points", str(count),
                                       "--variant", variant, "--backend", "rust", "--round", str(round_index),
                                       "--chunksize", "4", "--output", str(target)]
                            start = time.perf_counter()
                            subprocess.run(command, cwd=ROOT,
                                           env=dict(bench.os.environ, PYTHONPATH=str(ROOT)), check=True)
                            record = json.loads((target/"run.json").read_text())
                            record["external_process_ms"] = (time.perf_counter()-start)*1000
                        assert key(record) == identity
                        assert record["backend"] == "rust" and record["chunksize"] == 4
                        assert record["source_sha256"] == bench.sources()
                        with bench.np.load(target/"results.npz") as arrays:
                            record["keys"], record["values"] = arrays["keys"].copy(), arrays["values"].copy()
                        records[variant] = record
                        if not cached:
                            print("round {} {} {} points={} {} cold={:.1f}ms warm={}ms".format(
                                round_index, kind, case, count, variant, record["cold_ms"],
                                "n/a" if record["warm_ms"] is None else "{:.1f}".format(record["warm_ms"])), flush=True)
                    baseline = records["fresh"]
                    for variant, record in records.items():
                        bench.np.testing.assert_array_equal(record["keys"], baseline["keys"])
                        difference = bench.max_delta(record["values"], baseline["values"])
                        if record["newton_updates"] is not None:
                            assert record["newton_updates"] == baseline["newton_updates"]
                        row = {k: v for k, v in record.items() if k not in ("keys", "values", "source_sha256")}
                        row.update(max_abs_fm_difference=difference, reference_cold_ms=baseline["cold_ms"],
                                   cold_speedup=baseline["cold_ms"]/record["cold_ms"],
                                   cold_points_per_second=count*1000/record["cold_ms"],
                                   warm_points_per_second=None if record["warm_ms"] is None
                                   else count*1000/record["warm_ms"])
                        rows.append(row)
                    (output/"progress.json").write_text(json.dumps(rows, indent=2, default=bench.json_default)+"\n")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": sys.version, "platform": bench.platform.platform(), "cpu_count": bench.os.cpu_count(),
        "packages": {name: bench.package_version(name)
                     for name in ("numpy", "scipy", "airfoil_db", "machupx-native")},
        "threads": {name: bench.os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "source_sha256": bench.sources(), "rounds": 2, "independent_runs": len(rows),
        "initial_guess": "linear", "atol": 1e-10, "rtol": 0,
        "timing_scope": "cold includes construction/spawn/IPC; warm fixed reuses live pool/Scenes; total includes close/warm/check; external includes driver import",
        "memory_scope": "sampled sum of parent/descendant RSS every 0.2s, not exact allocation peak",
        "resumed_after_external_load": True, "retained_validated_runs": len(old),
        "resume_driver": "benchmarks/native/sweep_throughput_resume.py",
        "resume_driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    assert len(rows) == 96
    (output/"summary.json").write_text(json.dumps({"metadata": metadata, "rows": rows},
                                                  indent=2, default=bench.json_default)+"\n")
    columns = [key for key in rows[0] if key not in ("newton_updates", "worker_info")]
    with (output/"summary.csv").open("w", newline="") as stream:
        writer = bench.csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Validated 96 independent throughput runs ({} retained).".format(len(old)), flush=True)


if __name__ == "__main__":
    main()
