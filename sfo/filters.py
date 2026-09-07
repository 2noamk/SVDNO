"""Physical Hankel eigenfilters and cell-average convolution discretization.

All eigendecompositions are in a fixed, continuous radial coordinate, using a
small dual Gram matrix. No grid eigenvectors, tensor-index tying, or point-sample
normalization enters the new bank. See docs/FILTER_THEORY.md for exact scope.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf
from scipy.integrate import quad_vec


@dataclass
class GaussianMixture:
    rates: np.ndarray
    weights: np.ndarray
    shifts: np.ndarray
    name: str


def _global_bank(dimension, rank, rate_min, rate_max, directional_pairs=2,
                quadrature=192, eigenvalue_floor=1e-12):
    """Return exactly rank real kernels; directional_pairs is per spatial axis.

    Radial modes use the tapered log-rate Hankel construction of the theory
    report, extended to one broad rate interval. Each kernel is represented as
    a signed mixture of normalized Gaussians. Its coefficient l1 norm is an
    explicit upper bound on its L1 norm, including during discretization.
    """
    if dimension not in (1, 2, 3) or not 0 < rate_min < rate_max:
        raise ValueError("Require dimension 1..3 and 0 < rate_min < rate_max")
    radial_rank = rank - dimension * directional_pairs
    if directional_pairs < 0 or radial_rank < 1 or quadrature < max(16, radial_rank + 1):
        raise ValueError("Invalid filter budget or insufficient rate quadrature")
    nu = dimension / 2
    a = float(rate_min)
    log_lo, log_hi = math.log(.5), math.log(rate_max / a - .5)
    nodes, weights = leggauss(quadrature)
    r = np.exp(log_lo + (nodes + 1) * (log_hi - log_lo) / 2)
    weights = weights / 2
    gram = (2 * np.sqrt(r[:, None] * r[None, :]) / (r[:, None] + r[None, :])) ** nu
    covariance = np.sqrt(weights[:, None] * weights[None, :]) * gram
    eig, vectors = np.linalg.eigh(covariance)
    eig, vectors = eig[::-1].copy(), vectors[:, ::-1].copy()
    if eig[radial_rank - 1] < eigenvalue_floor:
        raise ValueError("Requested modes reach numerical nullspace; reduce radial rank or widen rate range")
    # Fix sign once using the analytic value at zero. Store resulting mixtures
    # in checkpoints so coefficient meaning never depends on a later solve.
    for j in range(radial_rank):
        anchor = np.dot(vectors[:, j] * np.sqrt(weights), (2 * r) ** (nu / 2))
        sign = np.sign(anchor) if abs(anchor) > 1e-14 else np.sign(vectors[np.argmax(np.abs(vectors[:, j])), j])
        vectors[:, j] *= sign
    dual = (vectors[:, :radial_rank] * np.sqrt(weights[:, None]) /
            np.sqrt(eig[None, :radial_rank]))
    masses = dual.T * ((2 * r) ** (nu / 2) * math.pi ** nu /
                       (math.sqrt(math.gamma(nu)) * (r + .5) ** nu))[None, :]
    # Fixed physical rescaling, independent of grid. Scaling a basis vector
    # changes its coefficient units, not its span or approximation guarantee.
    upper_scales = np.sum(np.abs(masses), axis=1)
    masses /= upper_scales[:, None]
    # A triangle-inequality bound can greatly exceed the true L1 norm for a
    # signed eigenfilter. Using that bound as its amplitude made coefficient
    # fits ill-conditioned. Precondition with a fixed continuous integral,
    # evaluated in log squared-radius; this never depends on a training grid.
    t = r + .5
    weighted = masses * t[None, :] ** nu / math.gamma(nu)
    def integrand(log_y):
        y = math.exp(log_y)
        return np.abs(weighted @ np.exp(-t * y)) * math.exp(nu * log_y)
    lower, upper = -80 / nu - math.log(t.max()), math.log(80 / t.min())
    norms, norm_error = quad_vec(integrand, lower, upper, points=-np.log(t),
                                  epsabs=1e-12, epsrel=1e-10, limit=2000)
    if np.any(norms < 1e-10):
        raise FloatingPointError("Eigenfilter has numerically unresolved physical amplitude")
    masses /= norms[:, None]
    scales = upper_scales * norms
    bank = [GaussianMixture(a * (r + .5), row.copy(),
                            np.zeros((quadrature, dimension)), f"hankel_{j}")
            for j, row in enumerate(masses)]
    for axis in range(dimension):
        for j in range(directional_pairs):
            fraction = (j + 1) / (directional_pairs + 1)
            s = rate_min * (rate_max / rate_min) ** fraction
            shift = np.zeros((2, dimension))
            shift[:, axis] = np.array([1., -1.]) / math.sqrt(s)
            bank.append(GaussianMixture(np.array([s, s]), np.array([.5, -.5]),
                                         shift, f"odd_axis{axis}_scale{j}"))
    return bank, {"radial_rank": radial_rank, "directional_rank": rank - radial_rank,
                  "quadrature": quadrature, "eigenvalues": eig.tolist(),
                  "quadrature_tail": float(np.maximum(eig[radial_rank:], 0).sum()),
                  "physical_rescalings": scales.tolist(), "rate_min": rate_min,
                  "rate_max": rate_max, "log_r_span": log_hi - log_lo,
                  "normalization": "fixed continuous L1 quadrature preconditioning",
                  "normalization_quadrature_error_estimate": float(norm_error),
                  "kernel_L1_upper_bounds": np.sum(np.abs(masses), axis=1).tolist() + [1.]*(rank-radial_rank),
                  "note": "Quadrature diagnostics are numerical, not rigorous continuum eigenvalue certificates."}


def hankel_bank(dimension, rank, rate_min, rate_max, directional_pairs=2,
                quadrature=192, eigenvalue_floor=1e-12, bank_mode='dyadic'):
    """A budgeted union of the dyadic Hankel templates proved in the report.

    Every dyadic band receives at least one mode; remaining modes are assigned
    to finer bands first. Total count includes all directional filters. The
    broad global covariance is retained only as an explicit experimental option.
    """
    if bank_mode == 'global':
        return _global_bank(dimension, rank, rate_min, rate_max, directional_pairs,
                            quadrature, eigenvalue_floor)
    if bank_mode != 'dyadic' or not 0 < rate_min < rate_max or dimension not in (1, 2, 3):
        raise ValueError('Invalid bank mode, dimension or physical rate range')
    radial = rank - dimension * directional_pairs
    bands = max(1, math.ceil(math.log2(rate_max / rate_min) - 1e-12))
    if directional_pairs < 0 or radial < bands:
        raise ValueError(f'Need at least {bands} radial modes for this physical range; have {radial}. Increase total rank, reduce directional count, or narrow the declared range.')
    counts = [radial // bands + int(i >= bands - radial % bands) for i in range(bands)]
    templates = {}
    bank, tails, scalings, bounds = [], [], [], []
    for j, count in enumerate(counts):
        if count not in templates:
            templates[count] = _global_bank(dimension, count, 1., 2., 0, quadrature, eigenvalue_floor)
        template, info = templates[count]
        a = rate_min * 2 ** j
        bank.extend(GaussianMixture(k.rates * a, k.weights.copy(), k.shifts.copy(),
                                    f'hankel_band{j}_mode{i}') for i, k in enumerate(template))
        tails.append(info['quadrature_tail'])
        scalings.extend(info['physical_rescalings'])
        bounds.extend(info['kernel_L1_upper_bounds'])
    for axis in range(dimension):
        for j in range(directional_pairs):
            s = rate_min * (rate_max / rate_min) ** ((j + 1) / (directional_pairs + 1))
            shifts = np.zeros((2, dimension))
            shifts[:, axis] = np.array([1., -1.]) / math.sqrt(s)
            bank.append(GaussianMixture(np.array([s, s]), np.array([.5, -.5]), shifts,
                                        f'odd_axis{axis}_scale{j}'))
    return bank, {'bank_mode':'dyadic','radial_rank':radial,'directional_rank':rank-radial,
                  'bands':bands,'modes_per_band':counts,'rate_min':rate_min,'rate_max':rate_max,
                  'covered_rate_max':rate_min * 2 ** bands,'quadrature':quadrature,
                  'quadrature_tail':float(max(tails)), 'band_quadrature_tails':tails,
                  'physical_rescalings':scalings,'kernel_L1_upper_bounds':bounds+[1.]*(rank-radial),
                  'normalization':'fixed continuous L1 quadrature preconditioning',
                  'note':'Exact dyadic continuum construction from Theorem 7.1, numerically realized by positive rate quadrature. The finite quadrature tail is not a rigorous continuum certificate; low per-band ranks do not certify small error.'}


def gaussian_tent_weights(lags, h, rate, shift=0.):
    """Integral of normalized Gaussian against the cell-overlap tent.

    This is E_h* C_g E_h, including its quadrature factor. Float64 evaluates the
    analytic second primitive; tiny negative roundoff is clipped, not real data.
    """
    z = np.asarray(lags, dtype=np.float64) * h - shift
    root = math.sqrt(rate)
    def primitive(t):
        return .5 * t * erf(root * t) + np.exp(-rate * t * t) / (2 * math.sqrt(math.pi * rate))
    result = (primitive(z + h) - 2 * primitive(z) + primitive(z - h)) / h
    if result.min(initial=0) < -1e-9:
        raise FloatingPointError("Unstable cell integration")
    return np.maximum(result, 0.)


def gaussian_axis_multiplier(n, length, rate, shift, boundary, tolerance=1e-12):
    """Full FFT axis multiplier, periodic aliases or exact finite zero extension."""
    if boundary == "zero":
        lags = np.arange(-n + 1, n)
        kernel = np.zeros(2 * n, dtype=np.float64)
        kernel[lags % (2 * n)] = gaussian_tent_weights(lags, length / n, rate, shift)
        return np.fft.fft(kernel)
    if boundary not in ("periodic", "even", "odd"):
        raise ValueError(f"Unknown computational boundary {boundary!r}")
    if boundary in ("even", "odd"):
        n, length = 2 * n, 2 * length
    modes = np.fft.fftfreq(n) * n
    # Sum alias contributions to the cell Galerkin multiplier. Since sum_m
    # sinc^2(n/N+m)=1, omitted mass <= exp(-pi^2(N/L)^2(A+.5)^2/s).
    alias = max(1, math.ceil(math.sqrt(rate * math.log(1 / tolerance)) /
                             (math.pi * n / length) - .5))
    out = np.zeros(n, dtype=np.complex128)
    for m in range(-alias, alias + 1):
        k = modes + m * n
        omega = 2 * math.pi * k / length
        out += (np.exp(-omega ** 2 / (4 * rate) - 1j * omega * shift) * np.sinc(k / n) ** 2)
    # Exact Hermitian symmetry, differing from finite alias sum only at its
    # stated tolerance. Necessary for odd filters at even-grid Nyquist modes.
    out = .5 * (out + out[(-np.arange(n)) % n].conj())
    return out


def discretize(bank, shape, lengths, boundaries, tolerance=1e-12):
    if not len(shape) == len(lengths) == len(boundaries):
        raise ValueError("Spatial metadata dimensionality mismatch")
    if any(n < 2 for n in shape) or any(x <= 0 for x in lengths):
        raise ValueError("Invalid grid or domain")
    fft_shape = tuple(n if b == "periodic" else 2 * n for n, b in zip(shape, boundaries))
    output = np.zeros((len(bank), *fft_shape[:-1], fft_shape[-1] // 2 + 1), dtype=np.complex128)
    cache = {}
    for k, kernel in enumerate(bank):
        local_tolerance = tolerance / max(1., np.abs(kernel.weights).sum())
        for s, weight, shifts in zip(kernel.rates, kernel.weights, kernel.shifts):
            product = np.array(1., dtype=np.complex128)
            for axis, (n, length, bc, shift) in enumerate(zip(shape, lengths, boundaries, shifts)):
                key = (n, length, float(s), float(shift), bc, local_tolerance)
                if key not in cache:
                    cache[key] = gaussian_axis_multiplier(n, length, s, shift, bc, local_tolerance / len(shape))
                factor = cache[key]
                if axis == len(shape) - 1:
                    factor = factor[:fft_shape[-1] // 2 + 1]
                product = np.multiply.outer(product, factor)
            output[k] += weight * product
    return output
