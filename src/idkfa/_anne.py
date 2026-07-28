"""
aNNE — approximate Nearest-Neighbour Ensemble isolation kernel.

Builds an ensemble of t independent random Voronoi partitions of the
feature space and records, for every object and every partition, the
index of the Voronoi region it was assigned to.  The output is a compact
integer matrix consumed by the SVD step; the O(N²) similarity matrix is
never formed.
"""

from __future__ import annotations
import numpy as np


class ANNEKernel:
    """
    aNNE isolation kernel.

    Parameters
    ----------
    n_estimators : int   — number of Voronoi partitions t (default 200)
    max_samples  : int   — centre points per partition ψ (default 16)
    random_state : int | None
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int  = 16,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_samples  = max_samples
        self.random_state = random_state
        self._center_ids:  np.ndarray | None = None
        self._unique_ids:  np.ndarray | None = None
        self._center_data: np.ndarray | None = None
        self._center_pos:  np.ndarray | None = None

    # ── public ────────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> "ANNEKernel":
        """Sample partition centres from the rows of X."""
        X   = np.asarray(X, dtype=np.float32)
        N   = X.shape[0]
        rng = np.random.RandomState(self.random_state)
        self._center_ids  = np.stack([
            rng.choice(N, self.max_samples, replace=False)
            for _ in range(self.n_estimators)
        ])                                                   # (t, ψ)
        self._unique_ids  = np.unique(self._center_ids)
        self._center_data = X[self._unique_ids].astype(np.float32)
        self._center_pos  = np.searchsorted(self._unique_ids, self._center_ids)
        return self

    def fit_assignments(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit centres and compute per-partition Voronoi assignments.

        Parameters
        ----------
        X : array-like, shape (N, G)
            Feature matrix.  Any dtype; converted to float32 internally.

        Returns
        -------
        assignments : np.ndarray, (N, t) int16
            assignments[i, l] — Voronoi region index in [0, ψ) for
            object i in partition l.
        partition_sizes : np.ndarray, (t, ψ) int32
            Number of objects per region per partition.  Row sums equal N.
        degree : np.ndarray, (N,) float64
            degree[i] = mean_l( partition_sizes[l, assignments[i, l]] ).
            Equals the row sum of the implicit co-localisation kernel K.
        """
        self.fit(X)
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss is required for ANNEKernel: pip install faiss-cpu"
            )

        X   = np.ascontiguousarray(X, dtype=np.float32)
        N   = X.shape[0]
        t   = self.n_estimators
        psi = self.max_samples

        nn_idx          = np.empty((N, t), dtype=np.int16)
        partition_sizes = np.zeros((t, psi), dtype=np.int32)
        degree          = np.zeros(N, dtype=np.float64)

        # One partition at a time: peak allocation is (N, ψ), never (N, t, ψ).
        for l in range(t):
            centers = self._center_data[self._center_pos[l]]          # (ψ, G)
            dists   = faiss.pairwise_distances(
                X, centers, metric=faiss.METRIC_L2
            )                                                         # (N, ψ)
            idx     = np.argmin(dists, axis=1)

            nn_idx[:, l]       = idx
            partition_sizes[l] = np.bincount(idx, minlength=psi)[:psi]
            degree            += partition_sizes[l, idx]
        degree /= t

        return nn_idx, partition_sizes, degree
