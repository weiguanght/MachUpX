"""Independent operating-point scans with one reusable Scene per process."""

import copy
import gc
import json
import multiprocessing
import os
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from machupX.scene import Scene


class SweepError(RuntimeError):
    """A failed scan point, with its zero-based input index and worker traceback."""

    def __init__(self, case_index, error_type, message, worker_traceback, design_index=None):
        self.case_index = case_index
        self.error_type = error_type
        self.message = message
        self.worker_traceback = worker_traceback
        self.design_index = design_index
        # Keep constructor arguments for exception pickling across processes.
        super().__init__(case_index, error_type, message, worker_traceback, design_index)

    def __str__(self):
        prefix = "" if self.design_index is None else "Design {}: ".format(self.design_index)
        return prefix+"Sweep case {} failed ({}): {}".format(
            self.case_index, self.error_type, self.message)


class _SceneWorker:
    def __init__(self, scene_input, scene_options):
        self.scene_input = scene_input
        self.scene_options = scene_options
        self.scene = None
        self.builds = 0

    def run(self, task):
        index, case, solve_options = task
        try:
            if self.scene is None:
                self.scene = Scene(self.scene_input, **self.scene_options)
                self.builds += 1
            scene = self.scene
            for name, entry in self.scene_input["scene"]["aircraft"].items():
                state = copy.deepcopy(entry.get("state", {}))
                state.update(case.get("states", {}).get(name, {}))
                controls = copy.deepcopy(entry.get("control_state", {}))
                controls.update(case.get("controls", {}).get(name, {}))
                airplane = scene._airplanes[name]
                old_position, old_orientation = airplane.p_bar.copy(), airplane.q.copy()
                scene.set_aircraft_state(state, aircraft=name)
                # Scene's interactive setter uses allclose to skip geometry
                # refreshes. Independent points must also honor smaller pose
                # changes, matching a freshly constructed Scene exactly.
                changed = (not np.array_equal(old_position, airplane.p_bar)
                           or not np.array_equal(old_orientation, airplane.q))
                if (changed and np.allclose(old_position, airplane.p_bar)
                        and np.allclose(old_orientation, airplane.q)):
                    scene._perform_geometry_and_atmos_calcs()
                scene.set_aircraft_control_state(controls, aircraft=name)
            before = scene.backend_info["calls"]["jacobian"]
            result = scene.solve_forces(**solve_options)
            return {
                "result": result, "pid": os.getpid(), "scene_builds": self.builds,
                "backend": {name: scene.backend_info[name] for name in ("jacobian", "trailing")},
                "newton_updates": scene.backend_info["calls"]["jacobian"]-before,
            }
        except Exception as error:
            # A setter may fail after modifying part of a Scene. Rebuild on the
            # next point rather than reusing partially updated geometry/arrays.
            self.scene = None
            return {"error": SweepError(index, type(error).__name__, str(error),
                                        traceback.format_exc())}


_worker = None


def _initialize_worker(scene_input, scene_options):
    global _worker
    _worker = _SceneWorker(scene_input, scene_options)


def _solve_point(task):
    return _worker.run(task)


class SweepRunner:
    """Reuse fixed geometry while scanning independent states and controls.

    ``scene_input`` is the same dictionary or JSON path accepted by Scene.
    Each case is ``{"states": {aircraft: state_patch}, "controls":
    {aircraft: control_patch}}``. Patches merge with the original input, never
    with a preceding case. All aircraft states and controls are reset per point.

    ``workers=1`` runs in this process. Larger values use a persistent spawn
    process pool; each process owns its Scene. ``scene_options`` forwards Scene
    constructor options such as ``backend="rust"``. Inputs must be picklable
    for multiprocessing. Use a context manager to release workers and arrays.

    Results follow input order. Points always use a linear initial guess, so
    their convergence history does not depend on process scheduling. Geometry
    edits and continuation/warm-start scans belong in separate Scene workflows.
    A runner must not be called concurrently from multiple threads.
    """

    def __init__(self, scene_input, *, workers=1, scene_options=None):
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if workers > 1 and sys.version_info < (3, 7):
            raise RuntimeError("parallel sweeps require Python 3.7 or newer")
        if isinstance(scene_input, (str, os.PathLike)):
            with open(scene_input) as stream:
                scene_input = json.load(stream)
        if not isinstance(scene_input, dict):
            raise TypeError("scene_input must be a dictionary or JSON path")
        self._input = copy.deepcopy(scene_input)
        aircraft = self._input.get("scene", {}).get("aircraft", {})
        if not isinstance(aircraft, dict) or not aircraft:
            raise ValueError("scene_input must contain at least one aircraft")
        self._options = copy.deepcopy({} if scene_options is None else scene_options)
        if not isinstance(self._options, dict):
            raise TypeError("scene_options must be a dictionary")
        if workers > 1:
            try:
                pickle.dumps((self._input, self._options))
            except Exception as error:
                raise TypeError("parallel scene inputs/options must be picklable") from error
        self.workers = workers
        self._pool = None
        self._local = None
        self._closed = False
        self._last_run_info = None

    @property
    def last_run_info(self):
        """Snapshot of worker builds/backends and Newton counts from the last call."""
        return copy.deepcopy(self._last_run_info)

    def _prepare_cases(self, cases, solve_options, chunksize):
        if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize < 1:
            raise ValueError("chunksize must be a positive integer")
        options = copy.deepcopy({} if solve_options is None else solve_options)
        if not isinstance(options, dict):
            raise TypeError("solve_options must be a dictionary")
        allowed = {"initial_guess", "non_dimensional", "dimensional", "report_by_segment",
                   "body_frame", "stab_frame", "wind_frame"}
        unknown = set(options)-allowed
        if unknown:
            raise ValueError("unsupported solve options: {}".format(sorted(unknown)))
        if options.get("initial_guess", "linear") != "linear":
            raise ValueError("independent sweep points require initial_guess='linear'")
        options["initial_guess"] = "linear"
        # Validate the complete batch before submitting any work, and detach it
        # from caller-owned dictionaries before handing it to the pool feeder.
        cases = copy.deepcopy(list(cases))
        names = set(self._input["scene"]["aircraft"])
        for index, case in enumerate(cases):
            if not isinstance(case, dict) or set(case)-{"states", "controls"}:
                raise ValueError("case {} must contain only states/controls dictionaries".format(index))
            for kind in ("states", "controls"):
                patches = case.get(kind, {})
                if not isinstance(patches, dict) or set(patches)-names:
                    raise ValueError("case {} has invalid {} aircraft".format(index, kind))
                if any(not isinstance(patch, dict) for patch in patches.values()):
                    raise TypeError("case {} {} patches must be dictionaries".format(index, kind))
        if self.workers > 1:
            try:
                pickle.dumps((cases, options))
            except Exception as error:
                raise TypeError("parallel cases/options must be picklable") from error
        return cases, options

    def solve_forces(self, cases, *, solve_options=None, chunksize=1):
        """Return force/moment dictionaries, in the same order as ``cases``.

        ``solve_options`` forwards result/frame options to Scene.solve_forces.
        File output, verbose output and previous-solution initial guesses are
        rejected. Write returned results in the parent process. Exceptions are
        wrapped in SweepError, including the failing input index. Already queued
        points may finish after a failure; a later call starts independent points.
        """
        if self._closed:
            raise RuntimeError("SweepRunner is closed")
        cases, options = self._prepare_cases(cases, solve_options, chunksize)
        self._last_run_info = {"cases": len(cases), "requested_workers": self.workers,
                               "processes": {}, "newton_updates": []}
        if not cases:
            return []
        tasks = ((index, case, options) for index, case in enumerate(cases))
        if self.workers == 1:
            if self._local is None:
                self._local = _SceneWorker(self._input, self._options)
            records = map(self._local.run, tasks)
        else:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker, initargs=(self._input, self._options))
            records = self._pool.map(_solve_point, tasks, chunksize=chunksize)
        results = []
        for record in records:
            if "error" in record:
                raise record["error"]
            pid = record["pid"]
            process = self._last_run_info["processes"].setdefault(
                pid, {"cases": 0, "scene_builds": 0, "backend": record["backend"]})
            process["cases"] += 1
            process["scene_builds"] = record["scene_builds"]
            self._last_run_info["newton_updates"].append(record["newton_updates"])
            results.append(record["result"])
        return results

    def close(self):
        """Wait for pending points and release worker processes and local Scene."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self._local = None
        self._closed = True
        # Scene/Airplane reference each other. Release local large matrices now
        # rather than relying on the next cyclic-GC collection.
        gc.collect()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("SweepRunner is closed")
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.close()


def _solve_design(job):
    design_index, scene_input, scene_options, cases, options = job
    worker = _SceneWorker(scene_input, scene_options)
    results = []
    try:
        for index, case in enumerate(cases):
            record = worker.run((index, case, options))
            if "error" in record:
                error = record["error"]
                return {"error": SweepError(error.case_index, error.error_type,
                                            error.message, error.worker_traceback, design_index)}
            results.append(record["result"])
        return {"results": results}
    finally:
        worker.scene = None
        gc.collect()


def run_design_sweeps(designs, *, workers=1, scene_options=None, solve_options=None):
    """Scan several geometries, parallelizing designs without nested pools.

    Each design is ``{"scene_input": scene_dict_or_path, "cases": cases}``,
    optionally with its own ``scene_options`` overriding the shared options.
    Each design constructs one Scene and reuses it for all of its points.
    A worker processes one design at a time and releases its Scene afterward.
    Results are lists of force/moment dictionaries in design/case input order.
    SweepError identifies both the design and the operating point on failure.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if workers > 1 and sys.version_info < (3, 7):
        raise RuntimeError("parallel sweeps require Python 3.7 or newer")
    if scene_options is not None and not isinstance(scene_options, dict):
        raise TypeError("scene_options must be a dictionary")
    jobs = []
    for index, design in enumerate(copy.deepcopy(list(designs))):
        if (not isinstance(design, dict) or "scene_input" not in design or "cases" not in design
                or set(design)-{"scene_input", "cases", "scene_options"}):
            raise ValueError("design {} requires scene_input and cases".format(index))
        options = copy.deepcopy({} if scene_options is None else scene_options)
        overrides = design.get("scene_options", {})
        if not isinstance(overrides, dict):
            raise TypeError("design {} scene_options must be a dictionary".format(index))
        options.update(overrides)
        runner = SweepRunner(design["scene_input"], scene_options=options)
        cases, forces_options = runner._prepare_cases(design["cases"], solve_options, 1)
        jobs.append((index, runner._input, runner._options, cases, forces_options))
    if not jobs:
        return []
    if workers > 1:
        try:
            pickle.dumps(jobs)
        except Exception as error:
            raise TypeError("parallel designs/options must be picklable") from error

    def collect(records):
        results = []
        for record in records:
            if "error" in record:
                raise record["error"]
            results.append(record["results"])
        return results

    if workers == 1:
        return collect(map(_solve_design, jobs))
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return collect(pool.map(_solve_design, jobs))
