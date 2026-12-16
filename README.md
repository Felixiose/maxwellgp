# maxwellgp

A Gaussian process (GP) framework for modeling 3D time-harmonic electromagnetic
fields constrained by Maxwell's equations, built on JAX. The prior is an
Ehrenpreis-Palamodov plane-wave feature map, so every sample and the posterior
mean satisfy the homogeneous Maxwell system exactly; only the data (boundary or
interior field observations) are fit.

This is the general-purpose solver core. The cavity-specific physics and the
reaction-operator assembly live in
[cavity-maxwellgp](https://github.com/luiswirth/cavity-maxwellgp), which depends on this
package.

## Public API

- `PlaneWaves.fibonacci(n_spectral, wavenumber)`, or `PlaneWaves(directions,
  wavenumber)`: the atoms of the prior, two polarizations per direction.
  `points(X)` gives the Dirac currents at `X`, the values of E and B of every
  feature, `(F, N, 6)`.
- `electric`, `magnetic`, `tangential(E, normals)`: functionals as linear maps of
  point values. Any linear functional of the field is an array `(F, ...)`.
- `Gaussian`: a Gaussian over the feature weights in information form, the prior
  (`Gaussian.prior(weights)`) and every posterior alike: `condition`, `mean`,
  `var`, `cov`, `sample` and `log_marginal_likelihood`, each on functionals.
  Conditioning adds to the precision, so batches condition one after another.

The default density weighs each feature with `s**2 / n_spectral`; the amplitude
`s` and the noise are fitted by maximum marginal likelihood with JAX (see the
example).

## Requirements

- [uv](https://docs.astral.sh/uv/)

## Example

```bash
uv run python examples/basic.py
```

`examples/basic.py` recovers a known plane-wave superposition from noisy point
values of E, fits the amplitude and the noise by maximum marginal likelihood,
and reports the error and the calibration of the posterior.

## Development

```bash
uv run ruff check
uv run pyright
```
