"""Physics observables: spectral dimension, correlators, FSS statistics."""
from __future__ import annotations
import numpy as np

# ---------------------------------------------- spectral dimension d_s(sigma)
def spectral_dimension(eigs: np.ndarray, sigmas: np.ndarray,
                       n_random_vectors: int = 0, L=None) -> np.ndarray:
    """
    d_s(sigma) = -2 d log K(sigma) / d log sigma,
    K(sigma) = mean_i exp(-sigma * lambda_i)  (heat-kernel return prob.).
    """
    eigs = np.asarray(eigs, dtype=float)
    K = np.array([np.mean(np.exp(-s * eigs)) for s in sigmas])
    dlogK = np.gradient(np.log(K), np.log(sigmas))
    return -2.0 * dlogK

# ------------------------------------------------------------ correlator
def radial_bins(coords: np.ndarray, L: int, nbins: int = 12):
    """Approximate radial distance on the L^5 torus (minimum image)."""
    n = len(coords)
    # sample pairwise torus distances
    dx = np.abs(coords[:, None, :] - coords[None, :, :])
    dx = np.minimum(dx, L - dx)
    r = np.sqrt((dx ** 2).sum(axis=-1))
    edges = np.linspace(0, r.max() * 0.5, nbins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    return r, centres, edges

def curvature_correlator(coords: np.ndarray, R: np.ndarray, L: int,
                         nbins: int = 12):
    r, centres, edges = radial_bins(coords, L, nbins)
    Rc = R - R.mean()
    G = np.zeros(len(centres))
    for i, c in enumerate(centres):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        if mask.any():
            G[i] = float(np.mean(Rc[:, None] * Rc[None, :] * mask))
    return centres, G

def field_correlator(coords: np.ndarray, phi_samples: np.ndarray, L: int,
                     nbins: int = 12):
    """phi_samples: (Ns, N0) or (N0,) if single config."""
    phi = np.atleast_2d(phi_samples)
    r, centres, edges = radial_bins(coords, L, nbins)
    G = np.zeros(len(centres))
    for i, c in enumerate(centres):
        mask = (r >= edges[i]) & (r < edges[i + 1])
        if mask.any():
            G[i] = float(np.mean((phi[:, :, None] * phi[:, None, :]) * mask))
    return centres, G

# ---------------------------------------------------------- statistics
def bootstrap(x: np.ndarray, n_boot: int = 2000, statistic=np.mean,
              rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    boots = np.array([statistic(x[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(statistic(x)), float(boots.std(ddof=1))

def jackknife(x: np.ndarray, statistic=np.mean):
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    full = float(statistic(x))
    jk = np.array([statistic(np.delete(x, i)) for i in range(n)])
    bias = (n - 1) * (jk.mean() - full)
    err = np.sqrt((n - 1) * np.mean((jk - jk.mean()) ** 2))
    return full, float(err), float(bias)

def binder_cumulant(m: np.ndarray) -> float:
    m = np.asarray(m, dtype=float).ravel()
    m2 = np.mean(m ** 2)
    m4 = np.mean(m ** 4)
    return float(1.0 - m4 / (3.0 * m2 ** 2 + 1e-30))

def susceptibility(m: np.ndarray, V: int) -> float:
    m = np.asarray(m, dtype=float).ravel()
    return float(V * (np.mean(m ** 2) - np.mean(m) ** 2))

def fit_exponential(r: np.ndarray, G: np.ndarray):
    """fit G(r) = A exp(-r/xi); returns (A, xi, residuals)."""
    r = np.asarray(r, float); G = np.asarray(G, float)
    pos = G > 0
    if pos.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    logG = np.log(G[pos])
    A = np.polyfit(r[pos], logG, 1)
    xi = -1.0 / A[0] if A[0] != 0 else float("nan")
    pred = np.polyval(A, r[pos])
    resid = np.sqrt(np.mean((logG - pred) ** 2))
    return float(np.exp(A[1])), float(xi), float(resid)
