"""
IDKFA — Isolation-Driven K-partition Factor Analysis
=====================================================
A general co-localisation spectral analysis framework.

Builds an ensemble of random Voronoi partitions of a feature space,
decomposes the co-localisation frequency matrix via truncated SVD, and
returns the dominant axes of co-localisation ranked by reproducibility
above the Marchenko-Pastur noise floor.

The input is any feature matrix (objects × features).
Storage of results is the caller's responsibility.

Usage
-----
    kr = idkfa.kernel(X, n_estimators=400, max_samples=128, random_state=42)
    er = idkfa.embed(kr)
    # er.embedding : (N, r) float32
    # er.sigma     : (r,) float64
    # er.sigma_plus: float  — MP noise floor
    # er.n_signal  : int    — axes above σ+
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from ._anne import ANNEKernel as _ANNEKernel
from ._spectral import assignment_svd as _svd
from ._spectral import mp_sigma_plus as _mp
from ._logging import _logger

__version__ = "0.5.0"
__all__ = ["kernel", "embed", "KernelResult", "EmbeddingResult"]


@dataclass
class KernelResult:
    """
    Output of :func:`idkfa.kernel`.

    Attributes
    ----------
    assignments     : (N, t) int16  — Voronoi region index per object per partition
    partition_sizes : (t, ψ) int32  — region counts; row sums equal N
    degree          : (N,) float64  — mean region size per object
    n_estimators    : int           — t
    max_samples     : int           — ψ
    """
    assignments:     np.ndarray
    partition_sizes: np.ndarray
    degree:          np.ndarray
    n_estimators:    int
    max_samples:     int

    def __repr__(self) -> str:
        N   = self.assignments.shape[0]
        het = self.degree.max() / max(float(self.degree.min()), 1e-12)
        return (
            f"KernelResult("
            f"N={N:,}, t={self.n_estimators}, ψ={self.max_samples}, "
            f"degree=[{self.degree.min():.1f}, {self.degree.max():.1f}], "
            f"het={het:.1f}×)"
        )


@dataclass
class EmbeddingResult:
    """
    Output of :func:`idkfa.embed`.

    Attributes
    ----------
    embedding   : (N, r) float32  — X[:,k] = U[:,k] × σ_k
    sigma       : (r,) float64    — singular values, descending
    sigma_plus  : float           — Marchenko-Pastur noise floor
    n_signal    : int             — components with σ_k > σ+
    params      : dict            — ψ, t, r, σ+, N
    """
    embedding:  np.ndarray
    sigma:      np.ndarray
    sigma_plus: float
    n_signal:   int
    params:     dict = field(default_factory=dict)

    def __repr__(self) -> str:
        N, r = self.embedding.shape
        return (
            f"EmbeddingResult("
            f"N={N:,}, r={r}, "
            f"n_signal={self.n_signal}, "
            f"σ+={self.sigma_plus:.4f}, "
            f"σ_max={self.sigma[0]:.4f}, "
            f"σ_min={self.sigma[-1]:.4f})"
        )


def kernel(
    X,
    n_estimators: int = 200,
    max_samples: int = 16,
    random_state: int | None = None,
) -> KernelResult:
    """
    Build the aNNE co-localisation assignment matrix.

    Parameters
    ----------
    X            : array-like, shape (N, G)
    n_estimators : int   — partitions t (default 200)
    max_samples  : int   — Voronoi centres per partition ψ (default 16)
    random_state : int | None
    """
    X_arr = np.asarray(X, dtype=np.float32)
    N, G  = X_arr.shape
    _logger.info(f"idkfa.kernel  N={N:,}  G={G:,}  t={n_estimators}  ψ={max_samples}")

    ik = _ANNEKernel(n_estimators=n_estimators, max_samples=max_samples,
                     random_state=random_state)
    assignments, partition_sizes, degree = ik.fit_assignments(X_arr)

    het = float(degree.max()) / max(float(degree.min()), 1e-12)
    _logger.info(f"  degree=[{degree.min():.1f}, {degree.max():.1f}]  het={het:.1f}×")
    if het > 20:
        _logger.warning(
            f"  Degree heterogeneity {het:.1f}× — σ+ will be elevated "
            f"above the homogeneous formula."
        )

    return KernelResult(assignments=assignments, partition_sizes=partition_sizes,
                        degree=degree, n_estimators=n_estimators,
                        max_samples=max_samples)


def embed(
    result: KernelResult,
    n_components: int | None = None,
    n_oversampling: int = 10,
    n_iter: int = 4,
    random_state: int | None = 42,
    batch_B: np.ndarray | None = None,
) -> EmbeddingResult:
    """
    Co-localisation embedding via SVD of F_c = D^{-½}Φ_c.

    Embedding coordinates: X[:,k] = U[:,k] × σ_k.
    No β, no lazy regularisation.

    Parameters
    ----------
    result         : KernelResult from :func:`idkfa.kernel`
    n_components   : int | None — components to compute; None = min(N//4, 500)
    n_oversampling : int        — randomised SVD oversampling (default 10)
    n_iter         : int        — power iterations (default 4)
    random_state   : int | None
    batch_B        : (N, S) float64 | None — mean-centred batch indicator
                      matrix (one-hot per batch, columns mean-centred). When
                      given, removes the batch subspace from F_c before SVD:
                      F_c^corr = (I − B(B^T B)^{-1} B^T) F_c
    """
    t   = result.n_estimators
    psi = result.max_samples
    d   = result.degree.astype(np.float64)
    N   = len(d)

    sigma_plus = _mp(d, psi, t)

    M     = psi * t
    n_max = min(N - 1, M - 1)
    n_req = min(n_max, max(50, N // 4)) if n_components is None \
            else min(n_components, n_max)

    _logger.info(f"idkfa.embed  N={N:,}  r={n_req}  σ+={sigma_plus:.4f}")

    embedding, sigma = _svd(
        result.assignments, result.partition_sizes, d,
        n_components=n_req, sigma_plus=sigma_plus,
        n_oversampling=n_oversampling, n_iter=n_iter, random_state=random_state,
        batch_B=batch_B,
    )

    n_signal = int((sigma > sigma_plus).sum())

    if n_signal == n_req:
        _logger.warning(
            f"  All {n_req} components exceed σ+. "
            f"Re-run with n_components > {n_req} to reach the noise floor."
        )
    else:
        _logger.info(
            f"  {n_signal}/{n_req} above σ+  "
            f"σ_max={sigma[0]:.4f}  σ_min={sigma[-1]:.4f}"
        )

    if n_signal >= 2:
        gaps = sigma[:-1] / sigma[1:]
        top  = int(np.argmax(gaps))
        _logger.info(
            f"  Largest gap: σ[{top}]/σ[{top+1}] = {gaps[top]:.3f}× "
            f"(k={top+2})"
        )

    return EmbeddingResult(
        embedding=embedding, sigma=sigma,
        sigma_plus=sigma_plus, n_signal=n_signal,
        params={"psi": psi, "t": t, "r": n_req, "sigma_plus": sigma_plus, "N": N},
    )
