"""Plane waves: the atoms of a finite-rank Maxwell prior, and functionals of them.

A field is a weighted sum of the features, E and B of one plane wave of one
polarization each. A linear functional of the field sees the same functional of
every feature, so a set of functionals is the array of its values on the
features, `(F, ...)`. `points` gives the most basic ones, Dirac currents: all six
components at points. Every other functional of the field is a linear map of
those, such as `electric` or `tangential`, or a weighted sum for an integral.
"""

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float

from maxwellgp.utils import fibonacci_sphere, normalize


class PlaneWaves(eqx.Module):
    """The features of N_s propagation directions on the sphere of radius k.

    Each direction carries two polarizations, so there are F = 2 N_s features,
    ordered direction-major.
    """

    directions: Float[Array, "N_s 3"]
    wavenumber: float = eqx.field(static=True)

    def __init__(self, directions: Float[Array, "N_s 3"], wavenumber: float):
        self.directions = normalize(jnp.asarray(directions, dtype=jnp.float64))
        self.wavenumber = float(wavenumber)

    @classmethod
    def fibonacci(cls, n_spectral: int, wavenumber: float) -> "PlaneWaves":
        """The directions of a Fibonacci lattice, the equal-weight quadrature of the sphere."""
        return cls(fibonacci_sphere(n_spectral), wavenumber)

    @property
    def n_spectral(self) -> int:
        return self.directions.shape[0]

    @property
    def n_features(self) -> int:
        return 2 * self.n_spectral

    def amplitudes(self) -> Complex[Array, "F 6"]:
        """E and B of each feature at the origin."""
        kdirs = self.directions
        # Pivot on the coordinate axis least aligned with k (its smallest component).
        pivot = jnp.eye(3, dtype=kdirs.dtype)[jnp.argmin(jnp.abs(kdirs), axis=1)]
        e1 = normalize(jnp.cross(kdirs, pivot))
        e2 = normalize(jnp.cross(kdirs, e1))
        pols = jnp.stack([e1, e2], axis=1)  # (N_s, 2, 3)
        E0 = -jnp.cross(self.wavenumber * kdirs[:, None, :], pols)
        B0 = jnp.cross(kdirs[:, None, :], E0)  # Faraday's law for exp(-i omega t), omega = |k|
        return jnp.concatenate([E0, B0], axis=-1).reshape(-1, 6).astype(jnp.complex128)

    def points(self, X: Float[Array, "N 3"]) -> Complex[Array, "F N 6"]:
        """The Dirac currents at X: E and B of every feature at every point."""
        phases = jnp.exp(1j * self.wavenumber * (X @ self.directions.T))  # (N, N_s)
        phases = jnp.repeat(phases, 2, axis=1)  # (N, F)
        return phases.T[:, :, None] * self.amplitudes()[:, None, :]


def electric(P: Complex[Array, "F ... 6"]) -> Complex[Array, "F ... 3"]:
    """The electric part of point values."""
    return P[..., :3]


def magnetic(P: Complex[Array, "F ... 6"]) -> Complex[Array, "F ... 3"]:
    """The magnetic part of point values."""
    return P[..., 3:]


def tangential(
    E: Complex[Array, "F N 3"], normals: Float[Array, "N 3"]
) -> Complex[Array, "F N 3"]:
    """The tangential part of a vector field on a surface, given its normals."""
    return E - jnp.sum(E * normals, axis=-1, keepdims=True) * normals
