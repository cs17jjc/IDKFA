"""
SVD of the column-centred aNNE assignment feature matrix F_c.

    F_c = D^{-½} Φ_c
    Φ_c[i,(l,k)] = 𝟙[assignments[i,l]=k]  −  partition_sizes[l,k] / N

Embedding:  X[:,k] = U[:,k] × σ_k   (natural SVD reconstruction coordinates)
No β, no lazy regularisation.

Noise floor:  Silverstein-Choi (1995) fixed-point equations for the
upper edge of the Marchenko-Pastur bulk under heterogeneous row variance.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator


# ── Noise floor ────────────────────────────────────────────────────────────────

def mp_sigma_plus(
    degree: np.ndarray,
    psi: int,
    t: int,
) -> float:
    """
    Marchenko-Pastur upper edge σ+ for singular values of F_c.

    Uses the Silverstein-Choi (1995) self-consistent fixed-point system
    for sample covariance matrices with heterogeneous row variance, which
    reduces to the standard formula σ+ = √((ψ-1)/N) × (1+√(N/ψt)) when
    all degree values are equal.

    Row variance profile:  τ_i = (ψ-1) / (ψ² d_i)
    Aspect ratio:          γ   = N / (ψt)

    Solve for s > max(τ_i):
        (T)  γ (1/N) Σ_i τ_i² / (s − τ_i)²  =  1
    Then:
        (A)  λ+(C)   = s × ( 1 + γ (1/N) Σ_i τ_i / (s − τ_i) )
             λ+(K_c) = ψ × λ+(C)
             σ+      = √( t × λ+(K_c) )

    Parameters
    ----------
    degree : (N,) float64  — degree vector from ANNEKernel.fit_assignments
    psi    : int           — centres per partition ψ
    t      : int           — number of partitions

    Returns
    -------
    sigma_plus : float
    """
    d   = np.asarray(degree, dtype=np.float64)
    N   = len(d)
    tau = (psi - 1) / (psi ** 2 * d)          # row variance profile (N,)
    g   = N / (psi * t)                         # aspect ratio γ

    tau_max = tau.max()

    def eq_T(s: float) -> float:
        return float(g * np.mean(tau ** 2 / (s - tau) ** 2) - 1.0)

    # eq_T is monotone decreasing from +∞ to 0 on (tau_max, ∞)
    s_lo = tau_max * (1.0 + 1e-9)
    s_hi = tau_max * 1e6
    # Expand upper bracket if needed
    while eq_T(s_hi) > 0:
        s_hi *= 10.0

    s_star   = brentq(eq_T, s_lo, s_hi, xtol=1e-14, rtol=1e-12)
    lambda_C = s_star * (1.0 + g * np.mean(tau / (s_star - tau)))
    return float(np.sqrt(t * psi * lambda_C))


# ── Randomised SVD ─────────────────────────────────────────────────────────────

def _rsvd(
    op: LinearOperator,
    n_components: int,
    n_oversampling: int = 10,
    n_iter: int = 2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Randomised SVD of a LinearOperator (Halko, Martinsson, Tropp 2009).

    Returns U (N × n_components) and sigma (n_components,) in descending order.
    """
    rng   = np.random.default_rng(random_state)
    N, M  = op.shape
    n_req = min(n_components + n_oversampling, N, M)

    # Stage A: range approximation via power iteration.
    # Re-orthonormalising each sweep prevents collapse onto the leading
    # directions, so fewer iterations are needed (default 2 instead of 4).
    Omega = rng.standard_normal((M, n_req)).astype(np.float32)
    Y     = op.matmat(Omega)
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y)
        Y    = op.matmat(op.rmatmat(Q))

    Q, _ = np.linalg.qr(Y)

    # Stage B: project and decompose (float64 for accurate singular values)
    B         = op.rmatmat(Q).T.astype(np.float64)
    U_s, sig, _ = np.linalg.svd(B, full_matrices=False)

    return (Q @ U_s)[:, :n_components], sig[:n_components]


# ── Primary entry point ────────────────────────────────────────────────────────

def assignment_svd(
    assignments: np.ndarray,
    partition_sizes: np.ndarray,
    degree: np.ndarray,
    n_components: int,
    sigma_plus: float,
    n_oversampling: int = 10,
    n_iter: int = 2,
    random_state: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Truncated SVD of F_c = D^{-½} Φ_c via randomised power iteration.

    F_c is represented implicitly as a LinearOperator; the (N × ψt) matrix
    is never formed.

    Parameters
    ----------
    assignments     : (N, t) int16
    partition_sizes : (t, ψ) int32
    degree          : (N,) float64
    n_components    : int — components to compute
    sigma_plus      : float — MP noise floor; used only for diagnostic trimming
                      by the caller.  The SVD itself always computes exactly
                      n_components components.
    n_oversampling, n_iter, random_state — randomised SVD controls

    Returns
    -------
    embedding : (N, n_components) float32
        X[:,k] = U[:,k] × σ_k  (natural SVD reconstruction coordinates)
    sigma     : (n_components,) float64
        Raw singular values of F_c, descending.
    """
    N, t   = assignments.shape
    psi    = partition_sizes.shape[1]
    d_isqrt = (1.0 / np.sqrt(degree + 1e-12)).astype(np.float32)
    col_mf  = (partition_sizes / N).astype(np.float32)       # (t, ψ)
    # Φ as sparse CSR, both orientations, built once.  ~8·Nt bytes each.
    idt  = np.int32 if N * t < 2**31 else np.int64
    ones = np.ones(N * t, dtype=np.float32)
    Phi  = csr_matrix(
        (ones, (np.arange(t, dtype=idt) * psi + assignments.astype(idt)).ravel(),
         np.arange(N + 1, dtype=idt) * t), shape=(N, t * psi)
    )
    order = np.argsort(
        np.ascontiguousarray(assignments.T, dtype=np.int64), axis=1, kind="stable"
    ).astype(idt)
    PhiT = csr_matrix(
        (ones, order.ravel(),
         np.concatenate([[0], np.cumsum(partition_sizes.ravel())]).astype(idt)),
        shape=(t * psi, N)
    )

    def _matmat(V: np.ndarray) -> np.ndarray:
        """F_c @ V :  (ψt, r) → (N, r)"""
        return d_isqrt[:, None] * (Phi @ V - col_mf.ravel() @ V)

    def _rmatmat(U: np.ndarray) -> np.ndarray:
        """F_c^T @ U :  (N, r) → (ψt, r)"""
        W = d_isqrt[:, None] * U
        return PhiT @ W - np.outer(col_mf.ravel(), W.sum(axis=0))

    op = LinearOperator(
        shape=(N, t * psi),
        matvec=lambda v: _matmat(v.reshape(-1, 1)).ravel(),
        rmatvec=lambda u: _rmatmat(u.reshape(-1, 1)).ravel(),
        matmat=_matmat,
        rmatmat=_rmatmat,
        dtype=np.float32,
    )

    U, sigma = _rsvd(op, n_components, n_oversampling, n_iter, random_state)
    embedding = (U * sigma[np.newaxis, :]).astype(np.float32)
    return embedding, sigma.astype(np.float64)
