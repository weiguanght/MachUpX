"""Per-Scene induced-velocity layout cache; no aerodynamic result caching."""

import numpy as np


INDUCED_VELOCITY_METHODS = ("einsum", "packed")
_MAX_FLOAT64 = float(np.finfo(np.float64).max)


class InducedVelocity:
    """Contract V[i,j,k] with gamma[j], optionally using a packed BLAS matrix.

    The influence matrix stays in its original layout for the Jacobian. Only a
    second, contiguous (3*N, N) layout is cached. The owner invalidates it before
    recomputing flow/geometry; replacing the source array also invalidates it.
    """

    def __init__(self, method="packed"):
        if not isinstance(method, str) or method not in INDUCED_VELOCITY_METHODS:
            raise ValueError("induced_velocity must be one of {}".format(
                ", ".join(INDUCED_VELOCITY_METHODS)))
        self.method = method
        self.builds = 0
        self.fallbacks = 0
        self.invalidate()

    @property
    def packed_bytes(self):
        return 0 if self._packed is None else self._packed.nbytes

    def invalidate(self):
        """Release both references before another influence matrix is built."""
        self._source = None
        self._packed = None
        self._max_abs = 0.0

    def evaluate(self, influence, gamma):
        if self.method == "einsum":
            return np.einsum('ijk,j->ik', influence, gamma)

        n = influence.shape[0]
        if self._source is not influence:
            self.invalidate()
            self._source = influence
            # Two reductions avoid allocating another full-size abs/finite array.
            self._max_abs = max(abs(float(np.min(influence, initial=0.0))),
                                abs(float(np.max(influence, initial=0.0))))
            if np.isfinite(self._max_abs):
                self._packed = np.ascontiguousarray(
                    influence.transpose(0, 2, 1)).reshape(3*n, n)
                self.builds += 1

        max_gamma = max(abs(float(np.min(gamma, initial=0.0))),
                        abs(float(np.max(gamma, initial=0.0))))
        # einsum does not emit matmul's underflow/overflow/invalid warnings.
        # Preserve its NaN/Inf and extreme-value behavior through the reference
        # contraction rather than depending on BLAS's summation order.
        unsafe = (self._packed is None or not np.isfinite(max_gamma))
        if not unsafe and max_gamma != 0.0:
            unsafe = self._max_abs > (_MAX_FLOAT64/max(1, n))/max_gamma
        if unsafe:
            self.fallbacks += 1
            return np.einsum('ijk,j->ik', influence, gamma)

        with np.errstate(all="ignore"):
            result = (self._packed @ gamma).reshape(n, 3)
        if not np.isfinite(result).all():
            self.fallbacks += 1
            return np.einsum('ijk,j->ik', influence, gamma)
        return result
