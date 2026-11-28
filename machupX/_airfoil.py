"""Local airfoil_db adapter that reuses database interpolation geometry.

No installed-package or global monkeypatches. Imports, generation and type changes
invalidate the cache. After direct in-place coefficient edits, call
invalidate_database_cache(); after coordinate edits, call set_type("database")
to also recompute upstream normalization.
"""

import numpy as np
from scipy.interpolate import LinearNDInterpolator, interp1d
from airfoil_db import Airfoil, DatabaseBoundsError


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
