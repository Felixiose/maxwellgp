"""Recover a known Maxwell field from noisy point values of E.

The amplitude s and the noise level are fitted by maximum marginal likelihood,
then the posterior is checked against the truth.
"""

import jax
import jax.numpy as jnp
import optax

from maxwellgp import Gaussian, PlaneWaves, electric

jax.config.update("jax_enable_x64", True)


def truth(X, wavenumber):
    """A sum of five plane waves, E and B at X."""
    k = jnp.array([[1, 0, 2], [0, 0, 1], [0, -1, 1], [-1, 1, 1], [0, 3, -2]], float)
    k = k / jnp.linalg.norm(k, axis=1, keepdims=True)
    E0 = jnp.array([[-2, 0, 1], [1, 1, 0], [1, -1, -1], [3, 2, 1], [-7, 2, 3]], float)
    E0 = E0 - jnp.sum(E0 * k, axis=1, keepdims=True) * k  # transverse
    phases = jnp.exp(1j * wavenumber * X @ k.T)
    return jnp.concatenate([phases @ E0, phases @ jnp.cross(k, E0)], axis=-1)


def main():
    key_x, key_noise = jax.random.split(jax.random.PRNGKey(42))
    wavenumber = 2.0 * jnp.pi
    pw = PlaneWaves.fibonacci(n_spectral=256, wavenumber=wavenumber)

    X = jax.random.uniform(key_x, (100, 3), minval=-1.0, maxval=1.0)
    sigma = 0.1
    noise = sigma * jax.random.normal(key_noise, (100, 3, 2)) @ jnp.array([1.0, 1j])
    y = truth(X, wavenumber)[:, :3] + noise / jnp.sqrt(2.0)
    Phi = electric(pw.points(X))

    def prior(log_s2):
        return Gaussian.prior(jnp.full(pw.n_features, jnp.exp(log_s2) / pw.n_spectral))

    def loss(theta):
        log_s2, log_n2 = theta
        return -prior(log_s2).log_marginal_likelihood(Phi, y, jnp.exp(log_n2))

    theta = jnp.array([0.0, -2.0])
    opt = optax.adam(0.1)
    state = opt.init(theta)
    step = jax.jit(jax.value_and_grad(loss))
    for _ in range(300):
        value, grad = step(theta)
        updates, state = opt.update(grad, state)
        theta = optax.apply_updates(theta, updates)
    log_s2, log_n2 = theta
    print(f"fitted s = {jnp.exp(log_s2 / 2):.3f}, noise = {jnp.exp(log_n2 / 2):.4f} (true {sigma})")

    post = prior(log_s2).condition(Phi, y, jnp.exp(log_n2))
    axis = jnp.linspace(-1.0, 1.0, 12)
    Xq = jnp.stack(jnp.meshgrid(axis, axis, axis), axis=-1).reshape(-1, 3)
    Pq = pw.points(Xq)
    err = jnp.abs(post.mean(Pq) - truth(Xq, wavenumber))
    std = jnp.sqrt(post.var(Pq))
    print(f"relative error {jnp.linalg.norm(err) / jnp.linalg.norm(truth(Xq, wavenumber)):.3e}")
    print(f"predicted std / actual error {jnp.sqrt(jnp.mean(std**2) / jnp.mean(err**2)):.2f}")


if __name__ == "__main__":
    main()
