"""Cross-check: standard FD Laplacian on L^5 torus vs Freudenthal FEM."""
import numpy as np

def fd_laplacian_5d(L):
    k = np.arange(L)
    lam1d = 2.0 - 2.0*np.cos(2.0*np.pi*k/L)                # (L,)
    eigs = np.zeros((L,)*5)
    for d in range(5):
        shape = [1]*5; shape[d] = L
        eigs = eigs + lam1d.reshape(shape)
    return eigs.ravel()

def spectral_dimension(eigs, sigmas):
    K = np.array([np.mean(np.exp(-s*eigs)) for s in sigmas])
    return -2.0 * np.gradient(np.log(K), np.log(sigmas))

print(f"{'L':>4} {'N':>8} {'lam_1':>8} {'lam_max':>8} {'s_lo':>9} {'s_hi':>9} {'d_s_IR':>8}")
for L in (3, 4, 5, 6, 8, 10):
    eigs = fd_laplacian_5d(L)
    nz = eigs[eigs > 1e-10]
    lam1, lmax = float(nz.min()), float(eigs.max())
    s_lo, s_hi = 1.0/lmax, 2.0/lam1
    sig = np.logspace(np.log10(s_lo), np.log10(s_hi), 80)
    ds = spectral_dimension(eigs, sig)
    print(f"{L:>4} {L**5:>8} {lam1:>8.3f} {lmax:>8.1f} {s_lo:>9.4f} {s_hi:>9.4f} {ds[-10:].mean():>8.3f}")
