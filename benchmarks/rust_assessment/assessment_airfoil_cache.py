"""In-process experiment only: reuse SciPy's original linear interpolator."""
import ast
import inspect
import textwrap


def install_cache():
    from machupX.scene import Scene
    if hasattr(Scene, "backend_info"):
        raise RuntimeError("Archived cache experiment: use Scene(airfoil_cache=True) on the refactored source.")
    import airfoil_db.airfoil as module
    import scipy.interpolate as interpolate

    original = module.Airfoil._get_database_data
    base = getattr(original, "_assessment_cache_original", None)
    if base is not None:
        return base

    def cached_query(self, data_index, param_vals):
        # griddata's 1-D path has no triangulation; retain it unchanged.
        if self._num_dofs < 2:
            return interpolate.griddata(self._normed_ind_vars,
                                        self._data[:, self._num_dofs + data_index].flatten(),
                                        param_vals / self._data_norms, method="linear")
        token = (id(self._normed_ind_vars), id(self._data), self._num_dofs)
        current = getattr(self, "_assessment_interpolator", None)
        if current is None or current[0] != token:
            values = self._data[:, self._num_dofs:self._num_dofs + 3]
            current = (token, interpolate.LinearNDInterpolator(self._normed_ind_vars, values))
            self._assessment_interpolator = current
        return current[1](param_vals / self._data_norms)[:, data_index]

    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))

    class ReplaceGriddata(ast.NodeTransformer):
        def visit_Call(self, node):
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "griddata"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "interp"):
                replacement = ast.Call(func=ast.Name(id="_assessment_cached_query", ctx=ast.Load()),
                                       args=[ast.Name(id=x, ctx=ast.Load()) for x in ["self", "data_index", "param_vals"]],
                                       keywords=[])
                return ast.copy_location(replacement, node)
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(ReplaceGriddata().visit(tree))
    namespace = dict(original.__globals__)
    namespace["_assessment_cached_query"] = cached_query
    exec(compile(tree, __file__, "exec"), namespace)
    patched = namespace["_get_database_data"]
    patched._assessment_cache_original = original
    module.Airfoil._get_database_data = patched
    return original
