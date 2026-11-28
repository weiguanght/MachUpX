"""Local airfoil_db adapter that reuses database interpolation geometry.

No installed-package or global monkeypatches. Imports, generation and type changes
invalidate the cache. After direct in-place coefficient edits, call
invalidate_database_cache(); after coordinate edits, call set_type("database")
to also recompute upstream normalization.
"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
from airfoil_db import Airfoil, DatabaseBoundsError


# A custom lift getter must keep its own behavior, rather than being bypassed by
# the database-only fast path (including instance/class monkeypatches).
_LIFT_METHOD_NAMES = ("get_CLa", "get_CL", "get_CLRe", "get_CLM")
_LIFT_METHODS = tuple(getattr(Airfoil, name) for name in _LIFT_METHOD_NAMES)
_BATCH_LIMIT = np.sqrt(np.finfo(float).max)/16


class CachedAirfoil(Airfoil):
    """An Airfoil with optional, lazy, per-instance interpolation caching."""

    def __init__(self, name, airfoil_input, cache_enabled=True, **kwargs):
        if not isinstance(cache_enabled, bool):
            raise TypeError("cache_enabled must be a bool")
        # Upstream initialization calls the overridden import/type methods.
        self._database_cache_enabled = cache_enabled
        self._database_cache_revision = 0
        self._database_cache_builds = 0
        self._database_cache_key = None
        self._database_interpolators = None
        super().__init__(name, airfoil_input, **kwargs)

    @property
    def database_cache_info(self):
        return {
            "enabled": self._database_cache_enabled,
            "revision": self._database_cache_revision,
            "builds": self._database_cache_builds,
            "ready": self._database_interpolators is not None,
        }

    def invalidate_database_cache(self):
        """Discard interpolation state after direct private coefficient edits."""
        self._database_cache_revision += 1
        self._database_cache_key = None
        self._database_interpolators = None

    def set_type(self, database_type):
        self.invalidate_database_cache()
        return super().set_type(database_type)

    def import_database(self, **kwargs):
        self.invalidate_database_cache()
        return super().import_database(**kwargs)

    def generate_database(self, **kwargs):
        self.invalidate_database_cache()
        return super().generate_database(**kwargs)

    def _interpolators(self):
        key = (self._database_cache_revision, id(self._data), id(self._normed_ind_vars),
               id(self._data_norms), self._num_dofs, self._data.shape)
        if key != self._database_cache_key:
            values = self._data[:, self._num_dofs:self._num_dofs+3]
            if self._num_dofs == 1:
                # Match griddata's 1-D sort and its separate np.interp route.
                points = self._normed_ind_vars.ravel()
                order = np.argsort(points)
                interpolators = tuple(interp1d(
                    points[order], values[order, i], kind="linear", axis=0,
                    bounds_error=False, fill_value=np.nan) for i in range(3))
            else:
                # One triangulation, shared by CL, CD and Cm, including all stencils.
                interpolators = LinearNDInterpolator(self._normed_ind_vars, values)
            self._database_interpolators = interpolators
            self._database_cache_key = key
            self._database_cache_builds += 1
        return self._database_interpolators

    def _get_database_data(self, data_index, **kwargs):
        if not self._database_cache_enabled or self._num_dofs < 1 or data_index not in (0, 1, 2):
            return super()._get_database_data(data_index, **kwargs)
        # Keep upstream default handling and scalar/vector return conventions.
        max_size = 1
        for dof in self._dof_db_order:
            param = kwargs.get(dof, self._dof_defaults[dof])
            if isinstance(param, np.ndarray):
                max_size = max(max_size, param.shape[0])
        param_vals = np.zeros((max_size, self._num_dofs))
        for i, dof in enumerate(self._dof_db_order):
            param_vals[:, i] = kwargs.get(dof, self._dof_defaults[dof])
        query = param_vals/self._data_norms
        interpolators = self._interpolators()
        if self._num_dofs == 1:
            result = interpolators[data_index](query).flatten()
        else:
            result = interpolators(query)[:, data_index].flatten()
        if np.isnan(result).any():
            raise DatabaseBoundsError(self.name, np.argwhere(np.isnan(result)).flatten(), kwargs)
        return result.item() if max_size == 1 else result

    def _get_lift_bundle(self, **kwargs):
        """Return (CLa, CL, CLRe, CLM), or None to request the reference path.

        This is a per-call batch, not a cache of state-dependent coefficients.
        Perturb the original arguments *before* normalization, just as upstream
        does. Do not replace finite differences by interpolation gradients.
        A failed/unsupported batch is replayed by the caller in the original
        coefficient/airfoil order, preserving bounds errors and their indices.
        """
        if (type(self) is not CachedAirfoil or self._type != "database"
                or not self._database_cache_enabled or self._num_dofs < 1
                or len(self._dof_db_order) != self._num_dofs):
            return None
        for name, method in zip(_LIFT_METHOD_NAMES, _LIFT_METHODS):
            if getattr(getattr(self, name), "__func__", None) is not method:
                return None
        if getattr(self._get_database_data, "__func__", None) is not _CACHED_DATABASE_METHOD:
            return None
        errors = np.geterr()
        if (errors["under"] != "ignore"
                or any(mode not in ("ignore", "warn") for mode in errors.values())):
            return None

        params = [kwargs.get(dof, self._dof_defaults[dof]) for dof in self._dof_db_order]
        limit = _BATCH_LIMIT
        max_size = 1
        for param in params:
            values = np.asarray(param)
            if values.dtype.kind not in "biuf" or values.ndim > 1 or values.size == 0:
                return None
            if isinstance(param, np.ndarray):
                if param.ndim != 1:
                    return None  # upstream has distinct 0-D/2-D conventions
                max_size = max(max_size, param.shape[0])
            elif values.ndim != 0:
                return None

        try:
            base = np.zeros((max_size, self._num_dofs))
            for column, param in enumerate(params):
                base[:, column] = param
            if not np.isfinite(base).all() or (np.abs(base) > limit).any():
                return None
        except (TypeError, ValueError, OverflowError):
            return None

        # A derivative's missing argument uses the upstream derivative default,
        # which need not equal the database's midpoint default used for CL.
        stencils = []
        positions = {}
        steps = {}
        for name, dof, default, step in (
                ("CLa", "alpha", 0.0, 0.001),
                ("CL", None, None, None),
                ("CLRe", "Rey", 1000000, 1000),
                ("CLM", "Mach", 0.0, 0.05)):
            if dof is None:
                positions[name] = (len(stencils),)
                stencils.append((None, None))
            elif dof in self._dof_db_order:
                dx = kwargs.get("dx", step)
                value = kwargs.get(dof, default)
                if "dx" in kwargs:
                    step_array = np.asarray(dx)
                    if (step_array.ndim != 0 or step_array.dtype.kind not in "biuf"
                            or not np.isfinite(step_array).all()
                            or not 1/limit <= abs(dx) <= limit):
                        return None
                steps[name] = dx
                positions[name] = (len(stencils), len(stencils)+1)
                # CLM is forward/center, CLa and CLRe are central differences.
                with np.errstate(all="ignore"):
                    plus = value+dx
                    minus = value if name == "CLM" else value-dx
                column = self._dof_db_order.index(dof)
                stencils.extend(((column, plus), (column, minus)))

        # Invalid broadcasting is left to the original getters, in their order.
        try:
            queries = np.empty((len(stencils),)+base.shape)
            queries[:] = base
            for index, (column, value) in enumerate(stencils):
                if column is not None:
                    queries[index, :, column] = value
            with np.errstate(all="ignore"):
                query = queries.reshape((-1, self._num_dofs))/self._data_norms
            if not np.isfinite(query).all():
                return None
        except (TypeError, ValueError, OverflowError):
            return None

        interpolators = self._interpolators()
        if self._num_dofs == 1:
            result = interpolators[0](query).reshape((len(stencils), max_size))
        else:
            result = interpolators(query)[:, 0].reshape((len(stencils), max_size))
        if not np.isfinite(result).all() or (np.abs(result) > limit).any():
            return None

        def value(index):
            return result[index].item() if max_size == 1 else result[index]

        bundle = []
        for name in ("CLa", "CL", "CLRe", "CLM"):
            if name not in positions:
                bundle.append(0.0)
            elif name == "CL":
                bundle.append(value(positions[name][0]))
            else:
                plus, minus = positions[name]
                divisor = steps[name] if name == "CLM" else 2*steps[name]
                bundle.append((value(plus)-value(minus))/divisor)
        return tuple(bundle)


_CACHED_DATABASE_METHOD = CachedAirfoil._get_database_data
