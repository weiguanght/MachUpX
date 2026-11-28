# Reusable scenes and parallel scans

MachUpX provides two interfaces for independent force/moment calculations:

* `SweepRunner` scans operating points for one fixed geometry. It keeps one
  `Scene` per active worker and preserves those workers between calls.
* `run_design_sweeps` scans several geometries. Each design is a separate task;
  its points run sequentially using one reusable `Scene`. Designs run in
  parallel, without nested process pools. The pool closes when the call ends.

Both interfaces use the standard library and add no runtime dependencies.
Serial execution uses `workers=1`. Parallel execution requires Python 3.7 or
newer and uses processes started with `spawn`, including on Unix. Put calls
inside a `if __name__ == "__main__":` guard in an importable Python script.
Interactive notebooks and a `python -c` entry point are not supported for
parallel execution.

## Fixed geometry, many operating points

```python
from machupX import SweepRunner


def main():
    # Replace "plane" with the aircraft name in the input scene.
    cases = [
        {"states": {"plane": {"alpha": alpha}},
         "controls": {"plane": {"aileron": 0.0}}}
        for alpha in (0.0, 1.0, 2.0, 3.0)
    ]
    with SweepRunner("scene.json", workers=2,
                     scene_options={"backend": "auto"}) as runner:
        results = runner.solve_forces(cases, chunksize=1)
        print(runner.last_run_info)
        # This call reuses the same processes and their Scenes.
        more = runner.solve_forces([
            {"states": {"plane": {"alpha": 4.0}}},
            {},
        ])
    print(len(results), len(more))


if __name__ == "__main__":
    main()
```

Each case contains `states` and/or `controls`, keyed by aircraft name. A patch
merges with the **original input**, never the preceding point. An empty case
uses the original state and controls. Every aircraft is reset, including those
not mentioned in the case. State units, velocity modes, orientation and controls
follow the existing `Scene` setters; patches must form a valid complete state
after merging. For example, changing alpha does not change a vector velocity's
existing interpretation.
The scan interface also refreshes geometry for pose changes smaller than the
ordinary setter's `allclose` tolerance, preserving independent-point geometry.

Points always use `initial_guess="linear"`, so results and convergence do not
depend on scheduling or preceding points. Continuation using the previous
solution remains a separate, explicitly sequential `Scene` workflow.
`solve_options` accepts `non_dimensional`, `dimensional`, `report_by_segment`,
`body_frame`, `stab_frame` and `wind_frame`. File and verbose output are rejected;
write the returned dictionaries in the parent process. Results follow input
order and keep the normal `Scene.solve_forces` structure.

`last_run_info` is a snapshot containing the point count, requested worker
count, participating PIDs, cumulative Scene build counts, selected backends and
per-point Newton update counts. A short batch may use fewer workers than
requested. `chunksize` controls how many points are sent together; too large a
chunk can leave workers idle. A runner is not safe for simultaneous calls from
multiple threads. Use a context manager or call `close()` to release resources.

## Multiple geometries, several points per design

```python
from machupX import run_design_sweeps


def main():
    cases = [{"states": {"plane": {"alpha": a}}}
             for a in (0.0, 1.0, 2.0, 3.0)]
    designs = [
        {"scene_input": "design_a.json", "cases": cases},
        {"scene_input": "design_b.json", "cases": cases,
         "scene_options": {"backend": "python"}},
    ]
    results = run_design_sweeps(
        designs, workers=2, scene_options={"backend": "auto"})
    # results[design_index][case_index] is a normal force/moment dictionary.
    print(len(results[0]), len(results[1]))


if __name__ == "__main__":
    main()
```

Each design supplies a scene dictionary or JSON path and a list of cases.
Per-design `scene_options` override shared constructor options. The helper
releases each design's Scene after its points finish; it does not cache designs
between calls. Parallelism is limited by the number of designs. Group several
points per geometry to amortize its construction cost.

## Validation, failures and resource costs

Inputs are copied, and the whole batch is structurally validated before work
starts. Parallel inputs must be picklable: module-level functions may work,
while lambdas and local closures must use serial execution. Batches are
materialized in memory. Relative aircraft and airfoil paths retain `Scene`'s
working-directory semantics; changing the directory during a run is unsafe.
Referenced aircraft and airfoil files must remain unchanged throughout a run.
Custom geometry/atmosphere/airfoil functions must be deterministic and avoid
mutable external state if their results are to be independent of scheduling.

`SweepError` exposes zero-based `case_index`, optional `design_index`,
`error_type`, `message` and `worker_traceback`. Scene construction, setter and
solver failures are reported through it. A failed worker Scene is discarded
before later points rebuild it. Already queued points may still finish, and
closing waits for pending work. Process crashes or pickling failures can also
raise standard executor exceptions. An explicit Rust backend still requires
the extension; there is no silent fallback from `backend="rust"`.

Start with Scene reuse and measure the actual workload before adding workers.
Process startup, imports, serialization and duplicated matrices can exceed the
savings on short scans. Keep the runner open across fixed-geometry batches to
amortize startup. Memory grows with active workers and geometry size; choose
an explicit worker count rather than using every logical CPU automatically.

MachUpX sets several BLAS thread environment variables during import. Import
MachUpX before NumPy, or set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and, on macOS,
`VECLIB_MAXIMUM_THREADS` to `1` before starting Python. This prevents each worker
from starting another large set of numerical-library threads.

A runnable repository example is `examples/reusable_sweeps.py`. Independent
fresh-Scene, serial-reuse and 2/4-worker benchmarks are in
`benchmarks/native/sweep_throughput.py`; the fourth optimization report records
startup, steady batch throughput, memory and correctness separately.
