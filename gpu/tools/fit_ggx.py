"""Offline rational fit for correlated Smith GGX. Requires numpy and scipy.
Run with OPENBLAS_NUM_THREADS=1 python tools/fit_ggx.py. No renderer dependency.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre


def albedo(r, mu, order):
    """Integrate full spherical-cap VNDF with F=1. Symmetry halves azimuth."""
    u, w = roots_legendre(order)
    phi = np.cos((u + 1) * np.pi / 2)
    a = r**2
    sine = np.sqrt(1 - mu**2)
    t = np.hypot(mu, a * sine)
    z = 1 - (u[:, None] + 1) * (1 + mu / t) / 2
    radial = np.sqrt(1 - z * z)
    hx = a * (a * sine / t + radial * phi)
    hy2 = a * a * radial**2 * (1 - phi**2)
    hz = mu / t + z
    out = 2 * hz * (sine * hx + mu * hz) / (hx * hx + hy2 + hz * hz) - mu
    out = np.maximum(0, out)
    g = (
        out
        * (t + mu)
        / (out * t + mu * np.hypot(out, a * np.sqrt(np.maximum(0, 1 - out * out))))
    )
    return (w @ g @ w) / 4


def grid(n, offset, order):
    x = (np.arange(n) + offset) / n
    r, m = np.meshgrid(x, x)
    r, m = r.ravel(), m.ravel()
    e = np.array([albedo(i, j * j, order) for i, j in zip(r, m)])
    return r, m, e


def features(r, m, degree):
    return np.array(
        [r ** (d - j) * m**j for d in range(degree + 1) for j in range(d + 1)]
    ).T


if __name__ == "__main__":
    r, m, e = grid(48, 1.0, 128)
    rv, mv, ev = grid(40, 0.5, 192)
    # q resolves the sharp change near mu ~ alpha. Enforce zero loss for
    # smooth surfaces and at grazing using q*(1-q).
    for degree in [3, 4, 5]:

        def basis(r, m):
            q = r / (r + m)
            X = features(r, q, degree)
            return X * (q * (1 - q))[:, None], X

        X, Q = basis(r, m)
        V, W = basis(rv, mv)
        n = X.shape[1]

        def residual(p):
            den = 1 + Q[:, 1:] @ p[n:]
            return (1 + (X @ p[:n]) / den) * e - 1

        def jac(p):
            den = 1 + Q[:, 1:] @ p[n:]
            return (
                np.c_[X, -Q[:, 1:] * ((X @ p[:n]) / den)[:, None]] * (e / den)[:, None]
            )

        p = least_squares(residual, np.zeros(2 * n - 1), jac=jac, max_nfev=2000).x
        den = 1 + W[:, 1:] @ p[n:]
        err = (1 + np.maximum(0, (V @ p[:n]) / den)) * ev - 1
        print(
            degree,
            "min denom",
            den.min(),
            "max error",
            abs(err).max(),
            "rms",
            np.mean(err**2) ** 0.5,
            "normal",
            1 + X[-1] @ p[:n] / (1 + Q[-1, 1:] @ p[n:]),
        )
        print(p[:n], p[n:])
