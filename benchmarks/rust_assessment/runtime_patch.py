"""Replace only two numerical statement blocks, in memory, for this experiment."""
import ast
import atexit
import copy
import json
import os
from pathlib import Path

import kernels

ROOT = Path(__file__).resolve().parents[2]
MODES = ("python", "rust_jacobian", "rust_trailing", "rust_both")
COUNTS = {"jacobian": 0, "trailing": 0}
_ORIGINALS = None
_TRACE_REGISTERED = False


def rust_jacobian(scene, output, projected):
    COUNTS["jacobian"] += 1
    scene._assessment_jacobian_calls = getattr(scene, "_assessment_jacobian_calls", 0) + 1
    return kernels.jacobian(scene, output, projected)


def rust_trailing(scene):
    COUNTS["trailing"] += 1
    scene._assessment_trailing_calls = getattr(scene, "_assessment_trailing_calls", 0) + 1
    scene._V_ji, _ = kernels.trailing(scene)


def _replace(name, start, end, callback, args, original):
    source = ROOT / "machupX" / "scene.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scene")
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name))
    replacements = 0
    for node in ast.walk(method):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        selected = [i for i, stmt in enumerate(body)
                    if isinstance(stmt, ast.stmt) and stmt.lineno >= start and stmt.end_lineno <= end]
        if not selected:
            continue
        first, last = selected[0], selected[-1]
        if (body[first].lineno != start or body[last].end_lineno != end
                or selected != list(range(first, last + 1))):
            continue
        call = ast.Expr(value=ast.Call(func=ast.Name(id=callback, ctx=ast.Load()),
                                      args=[ast.Name(id=arg, ctx=ast.Load()) for arg in args], keywords=[]))
        ast.copy_location(call, body[first])
        body[first:last + 1] = [call]
        replacements += 1
        break
    if replacements != 1:
        raise RuntimeError(f"Source statement boundary changed: {name}:{start}-{end}")
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(original.__globals__)
    namespace["_assessment_rust_jacobian"] = rust_jacobian
    namespace["_assessment_rust_trailing"] = rust_trailing
    exec(compile(module, __file__, "exec"), namespace)
    function = namespace[name]
    function.__qualname__ = original.__qualname__
    function.__module__ = original.__module__
    return function


def install_backend(mode):
    global _ORIGINALS, _TRACE_REGISTERED
    if mode not in MODES:
        raise ValueError(f"Unknown backend {mode}")
    from machupX.scene import Scene
    if hasattr(Scene, "backend_info"):
        raise RuntimeError("Archived prototype: use Scene(backend=...) and benchmarks/native/benchmark.py on the refactored source.")
    if _ORIGINALS is None:
        _ORIGINALS = {name: getattr(Scene, name) for name in ["_solve_nonlinear", "_calc_invariant_flow_properties"]}
    for name, original in _ORIGINALS.items():
        setattr(Scene, name, original)
    if mode != "python":
        kernels.library()  # Verify release binary and ABI before any calculation.
    if mode in ("rust_jacobian", "rust_both"):
        Scene._solve_nonlinear = _replace("_solve_nonlinear", 861, 893,
                                         "_assessment_rust_jacobian", ["self", "J", "V_ji"],
                                         _ORIGINALS["_solve_nonlinear"])
    if mode in ("rust_trailing", "rust_both"):
        Scene._calc_invariant_flow_properties = _replace("_calc_invariant_flow_properties", 621, 634,
                                                        "_assessment_rust_trailing", ["self"],
                                                        _ORIGINALS["_calc_invariant_flow_properties"])
    Scene._assessment_backend = mode
    trace = os.environ.get("MACHUPX_ASSESSMENT_TRACE")
    if trace and not _TRACE_REGISTERED:
        def record():
            with open(trace, "a") as handle:
                handle.write(json.dumps({"pid": os.getpid(), "backend": mode, "kernel_calls": COUNTS}) + "\n")
        atexit.register(record)
        _TRACE_REGISTERED = True
