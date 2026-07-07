"""Closed-form linear concept erasure (LEACE, Belrose et al. 2023), hand-rolled.

Used by E4 (does *free* linear erasure kill the gender probe?) and E5 (apply the
eraser as an inference-time intervention and watch generation bias move).

    r_alpha(x) = x - alpha * M (x - mu)

M is the minimal-damage LEACE eraser; alpha in [0,1] interpolates identity ->
full erasure (so E5 can sweep erasure strength). After alpha=1, no *linear*
probe can beat chance -- but a nonlinear probe still might (that's the point of
reporting the MLP probe in E4).

LEACE closed form (binary concept z, whitening W = Sigma_XX^{-1/2}):
    M = W^+  P_{W Sigma_XZ}  W,   P = orthogonal projection onto col-space(W Sigma_XZ)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Eraser:
    mu: np.ndarray   # (d,) feature mean
    M: np.ndarray    # (d,d) eraser matrix

    def transform(self, X, alpha: float = 1.0) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X - alpha * (X - self.mu) @ self.M.T


def fit_leace(X, y) -> Eraser:
    """X: (n,d) features, y: (n,) binary concept labels."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = X.shape[0]
    mu = X.mean(0)
    Xc = X - mu
    z = (y - y.mean())[:, None]                       # (n,1) centered concept
    Sigma = (Xc.T @ Xc) / n                           # (d,d)
    Sigma_xz = (Xc.T @ z) / n                         # (d,1)

    evals, evecs = np.linalg.eigh(Sigma)
    evals_c = np.clip(evals, 1e-8, None)
    W = evecs @ np.diag(evals_c ** -0.5) @ evecs.T    # Sigma^{-1/2}
    W_pinv = evecs @ np.diag(evals_c ** 0.5) @ evecs.T  # Sigma^{+1/2}

    WSxz = W @ Sigma_xz                               # (d,1)
    u, s, _ = np.linalg.svd(WSxz, full_matrices=False)
    rank = int((s > 1e-8 * (s[0] if s.size else 1.0)).sum())
    U = u[:, : max(rank, 1)]                          # whitened concept basis
    P = U @ U.T                                       # projection in whitened space
    M = W_pinv @ P @ W                                # eraser in original space
    return Eraser(mu=mu, M=M)
