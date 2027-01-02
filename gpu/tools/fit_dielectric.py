"""Reproduce the directional dielectric albedo fit in renderer/fresnel.rs.

Run with OPENBLAS_NUM_THREADS=1 python tools/fit_dielectric.py.
Only the offline fit uses numpy and scipy.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre


def fresnel(c, eta):
    t = np.sqrt(1 - (1 - c * c) / eta**2)
    return 0.5 * (((eta*c-t)/(eta*c+t))**2 + ((c-eta*t)/(c+eta*t))**2)


def integrate(a, mu, etas, order):
    """Integrate the full spherical-cap VNDF as in fit_ggx.py, including
    facet Fresnel and the same per-facet compensation as specular_weight.
    """
    u, w = roots_legendre(order)
    phi = np.cos((u + 1) * np.pi / 2)
    sine = np.sqrt(1 - mu**2)
    t = np.hypot(mu, a * sine)
    z = 1 - (u[:, None] + 1) * (1 + mu/t) / 2
    radial = np.sqrt(1 - z*z)
    hx = a * (a*sine/t + radial*phi)
    hy2 = a*a * radial**2 * (1 - phi**2)
    hz = mu/t + z
    norm = hx*hx + hy2 + hz*hz
    dot = sine*hx + mu*hz
    out = np.clip(2*hz*dot/norm - mu, 0, 1)
    g = out * (t + mu) / (out*t + mu*np.hypot(out, a*np.sqrt(1-out*out)))
    loss = 4 / (w @ g @ w) - 1
    f = fresnel((dot / np.sqrt(norm))[:, :, None], etas)
    return np.einsum("i,j,ij,ijk->k", w, w, g, f * (1 + loss*f)) / 4


def grid(n, etas, offset, order):
    x = ((np.arange(n) + offset) / n)**2
    a, m, e = np.meshgrid(x, x, etas, indexing="ij")
    energy = np.array([integrate(i, j, etas, order) for i in x for j in x])
    return a.ravel(), m.ravel(), e.ravel(), energy.ravel()


def predict(p, a, mu, eta):
    r = np.sqrt(a)
    q = a / (a + mu)
    f = (eta - 1) / (eta + 1)
    shift = (p[0] + q*(p[1] + q*(p[2] + q*p[15]))
             + r*(p[3] + q*(p[4] + p[16]*q) + r*(p[5] + p[17]*q))
             + f*(p[6] + q*p[7] + r*p[8] + p[18]*f))
    effective = np.clip(mu + a*shift/(r + p[9]), 0, 1)
    loss = p[10] + p[11]*a + p[12]*mu + p[13]*f + p[14]*q + p[19]*q*q + p[20]*f*f
    return fresnel(effective, eta) / (1 + a*a*mu*loss)


if __name__ == "__main__":
    a, mu, eta, y = grid(26, np.array([1.05, 1.15, 1.33, 1.5, 1.7, 2., 2.5]), 0.5, 48)
    init = [-.096, 1.486, -.725, -.272, .377, -.277, .23, .111, -.014, .16,
            1.15, -1.21, .214, .148, 2.12, 0, 0, 0, 0, 0, 0]
    fit = least_squares(lambda p: predict(p, a, mu, eta) - y, init, max_nfev=150)
    print(fit.x)
    a, mu, eta, y = grid(21, np.array([1.1, 1.25, 1.4, 1.5, 1.6, 1.8, 2.2]), 0.25, 128)
    error = abs(predict(fit.x, a, mu, eta) - y)
    print("Validation mean and maximum absolute error", error.mean(), error.max())
