"""A Gaussian over the feature weights, in information form.

The prior and every posterior are the same type: conditioning on noisy values of
linear functionals adds to the precision and the shift, so conditioning in batches,
or one batch after another, is repeated addition. The shift may carry trailing
columns, one per right-hand side, all sharing the precision.

A set of functionals is the array of its values on the features, `(F, *shape)`
(see `planewaves`); data `y` have shape `shape`, or `shape + (J,)` for J columns.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float


def _flat(Phi: Array) -> Array:
    return Phi.reshape(Phi.shape[0], -1)


def _columns(y: Array, Phi: Array) -> Array:
    """Data as (M, J)."""
    return y.reshape(_flat(Phi).shape[1], -1)


class Gaussian(eqx.Module):
    """The Gaussian with precision `precision` and mean `precision⁻¹ shift`.

    The Cholesky factor of the precision is formed once, on construction;
    a failed factorization shows as a non-finite `chol`.
    """

    precision: Complex[Array, "F F"]
    shift: Complex[Array, "F *J"]
    chol: Complex[Array, "F F"]

    def __init__(self, precision: Array, shift: Array):
        self.precision = jnp.asarray(precision, dtype=jnp.complex128)
        self.shift = jnp.asarray(shift, dtype=jnp.complex128)
        self.chol = jax.scipy.linalg.cholesky(self.precision, lower=True)

    @classmethod
    def prior(cls, weights: Float[Array, "F"]) -> "Gaussian":
        """The centred prior with independent feature weights of variances `weights`."""
        weights = jnp.asarray(weights)
        return cls(jnp.diag(1.0 / weights), jnp.zeros(weights.shape[0]))

    def _solve(self, B: Array) -> Array:
        return jax.scipy.linalg.cho_solve((self.chol, True), B)

    def condition(self, Phi: Array, y: Array, noise: float | Array) -> "Gaussian":
        """The posterior given `y`, the values of the functionals `Phi` plus white noise of variance `noise`."""
        P, Y = _flat(Phi), _columns(y, Phi)
        shift = P @ Y / noise
        if y.ndim == Phi.ndim - 1:
            shift = shift[:, 0]
        base = self.shift[:, None] if self.shift.ndim < shift.ndim else self.shift
        return Gaussian(self.precision + P @ P.conj().T / noise, base + shift)

    @property
    def weights_mean(self) -> Complex[Array, "F *J"]:
        return self._solve(self.shift)

    def mean(self, Phi: Array) -> Array:
        """The mean of the functionals `Phi`, of shape `Phi.shape[1:]`, then the columns."""
        return jnp.tensordot(Phi.conj(), self.weights_mean, axes=(0, 0))

    def cov(self, Phi: Array) -> Complex[Array, "M M"]:
        """The covariance of the functionals `Phi`, flattened."""
        P = _flat(Phi)
        S = P.conj().T @ self._solve(P)
        return 0.5 * (S + S.conj().T)

    def var(self, Phi: Array) -> Array:
        """The variance of each functional, of shape `Phi.shape[1:]`."""
        P = _flat(Phi)
        v = jnp.sum(P.conj() * self._solve(P), axis=0).real
        return jnp.clip(v, min=0.0).reshape(Phi.shape[1:])

    def sample(self, Phi: Array, n: int, key) -> Array:
        """`n` samples of the functionals `Phi`, of shape `(n,) + Phi.shape[1:]`, then the columns."""
        F = self.precision.shape[0]
        J = self.shift.shape[1:]
        z = jax.random.normal(key, (2, F, n) + J, dtype=jnp.float64)
        z = (z[0] + 1j * z[1]) / jnp.sqrt(2.0)
        # chol^-H z has covariance (chol chol^H)^-1, the covariance of the weights.
        u = jax.scipy.linalg.solve_triangular(
            self.chol.conj().T, z.reshape(F, -1), lower=False
        ).reshape((F, n) + J)
        w = self.weights_mean[:, None] + u
        return jnp.moveaxis(jnp.tensordot(Phi.conj(), w, axes=(0, 0)), Phi.ndim - 1, 0)

    def logdet_precision(self) -> Float[Array, ""]:
        return 2.0 * jnp.sum(jnp.log(jnp.diagonal(self.chol).real))

    def evidence(self, Phi: Array, y: Array):
        """log p(y) as a function of `(scale, noise)`, the covariance scaled by `scale`.

        For y the values of the functionals `Phi` plus white noise of variance `noise`,
        the data covariance is scale T^H T + noise I, with T the features whitened by
        this Gaussian. One SVD of T^H diagonalizes it for every (scale, noise) at once
        (the evidence framework of Bayesian linear regression), so each evaluation is
        closed form and cheap; every term of the data part is positive, so nothing
        cancels when the noise is far below the data. Complex proper Gaussian, summed
        over the columns; the mean stays unscaled.
        """
        P, Y = _flat(Phi), _columns(y, Phi)
        M, J = Y.shape
        Y = Y - P.conj().T @ self.weights_mean.reshape(P.shape[0], -1)
        T = jax.scipy.linalg.solve_triangular(self.chol, P, lower=True)
        V, s, _ = jnp.linalg.svd(T.conj().T, full_matrices=False)
        c = V.conj().T @ Y
        c2 = jnp.sum(jnp.abs(c) ** 2, axis=1)
        perp = jnp.sum(jnp.abs(Y - V @ c) ** 2)
        s2, r = s**2, s.shape[0]

        def log_evidence(scale, noise):
            d = noise + scale * s2
            quad = perp / noise + jnp.sum(c2 / d)
            logdet = (M - r) * jnp.log(noise) + jnp.sum(jnp.log(d))
            return -(quad + J * (logdet + M * jnp.log(jnp.pi)))

        return log_evidence

    def log_marginal_likelihood(
        self, Phi: Array, y: Array, noise: float | Array
    ) -> Float[Array, ""]:
        """log p(y) for y the values of the functionals `Phi` plus white noise of variance `noise`.

        Complex proper Gaussian, summed over the columns. The data term
        y^H C^-1 y is the minimum of the posterior objective,
        |y - Phi^H m|^2 / noise + (m - m0)^H precision (m - m0) at the posterior mean m:
        a sum of positive terms, insensitive to rounding in m to first order,
        which does not cancel when the noise is far below the data.
        """
        post = self.condition(Phi, y, noise)
        P, Y = _flat(Phi), _columns(y, Phi)
        M, J = Y.shape
        m = post.weights_mean.reshape(P.shape[0], -1)
        dm = m - self.weights_mean.reshape(P.shape[0], -1)
        resid = Y - P.conj().T @ m
        quad = jnp.vdot(resid, resid).real / noise + jnp.vdot(dm, self.precision @ dm).real
        logdet = M * jnp.log(noise) + post.logdet_precision() - self.logdet_precision()
        return -(quad + J * (logdet + M * jnp.log(jnp.pi)))
