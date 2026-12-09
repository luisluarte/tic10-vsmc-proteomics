"""
Stage 2: Topology-Guided Sequential Binary Partitions (SBP) and
Isometric Log-Ratio (ILR) Balance Coordinates (Section 4, Eqs. 5-9).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


@dataclass
class SBPChart:
    """Topology-aligned SBP-ILR chart for an induced subgraph G_m."""

    nodes: np.ndarray              # Global node indices V_m of shape (k_m,)
    splits: list[tuple[np.ndarray, np.ndarray]]  # k_m - 1 local index splits (u_pos, u_neg)
    sign_matrix: np.ndarray        # S_m in {-1, 0, +1}^{(k_m - 1) x k_m}
    psi: np.ndarray                # Orthonormal ILR contrast matrix Psi_m in R^{(k_m - 1) x k_m}
    l_bal: np.ndarray              # Projected balance Laplacian L_bal,m in S_{++}^{k_m - 1}


def _deterministic_sign(vec: np.ndarray) -> np.ndarray:
    """Fix eigenvector sign deterministically by first entry above tolerance."""
    idx = np.flatnonzero(np.abs(vec) > 1e-12)
    if len(idx) > 0 and vec[idx[0]] < 0:
        return -vec
    return vec


def spectral_fiedler_bisection(
    W_sub: np.ndarray | sp.spmatrix,
    criterion: str = "ncut",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bisect active node set U (0..k-1) via the Fiedler vector of L_sym(U) (Eqs. 5-6).

    If G[U] is disconnected (lambda_2 == 0), splits directly across connected components.
    Otherwise orders vertices by D_U^{-1/2} f_2(U) and sweeps prefix threshold cuts to
    minimize Shi-Malik Normalized Cut ('ncut', breaking singleton Cheeger ties on |U|=3)
    or Cheeger conductance ('cheeger').
    """
    if sp.issparse(W_sub):
        k = W_sub.shape[0]
        if k == 2:
            return np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
        n_comp, labels = connected_components(W_sub, directed=False)
    else:
        W_dense = np.asarray(W_sub, dtype=np.float64)
        k = W_dense.shape[0]
        if k == 2:
            return np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
        n_comp, labels = connected_components(sp.csr_matrix(W_dense > 0), directed=False)

    if k < 2:
        raise ValueError("Cannot bisect set of size < 2.")

    if n_comp > 1:
        # Split first connected component against the remainder
        u_pos = np.flatnonzero(labels == 0)
        u_neg = np.flatnonzero(labels != 0)
        return u_pos, u_neg

    # Connected induced subgraph G[U] with k >= 3
    if sp.issparse(W_sub):
        W_csr = W_sub.tocsr()
        deg = np.asarray(W_csr.sum(axis=1)).ravel()
        inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-15))
        if k <= 700:
            W_d = W_csr.toarray()
            L_sym = np.eye(k) - (inv_sqrt_deg[:, None] * W_d) * inv_sqrt_deg[None, :]
            L_sym = 0.5 * (L_sym + L_sym.T)
            _, evecs = scipy.linalg.eigh(L_sym, subset_by_index=[0, 1])
            f2 = _deterministic_sign(evecs[:, 1])
        else:
            D_inv_sqrt = sp.diags(inv_sqrt_deg)
            L_sym_sp = sp.eye(k, format="csr") - D_inv_sqrt @ W_csr @ D_inv_sqrt
            # Shift slightly to ensure strict invertibility for shift-invert Lanczos
            rng = np.random.default_rng(42)
            v0 = rng.standard_normal(k)
            _, evecs = sp.linalg.eigsh(L_sym_sp, k=2, sigma=-1e-5, which="LM", v0=v0)
            f2 = _deterministic_sign(evecs[:, 1])
        order = np.argsort(inv_sqrt_deg * f2, kind="mergesort")

        # O(|U| + |E_U|) incremental sweep over prefix cuts
        pos_in_order = np.empty(k, dtype=np.int64)
        pos_in_order[order] = np.arange(k)
        total_vol = float(deg.sum())
        vol_left = 0.0
        cut_val = 0.0
        best_score = np.inf
        best_r = 1
        for r in range(k - 1):
            u = int(order[r])
            vol_left += float(deg[u])
            row_start, row_end = W_csr.indptr[u], W_csr.indptr[u + 1]
            nbrs = W_csr.indices[row_start:row_end]
            wts = W_csr.data[row_start:row_end]
            for nb, wt in zip(nbrs, wts):
                if nb == u:
                    continue
                if pos_in_order[nb] > r:
                    cut_val += float(wt)
                else:
                    cut_val -= float(wt)
            vol_right = total_vol - vol_left
            if vol_left <= 0.0 or vol_right <= 0.0:
                continue
            if criterion == "cheeger":
                score = cut_val / min(vol_left, vol_right)
            else:
                score = cut_val * (1.0 / vol_left + 1.0 / vol_right)
            if score < best_score - 1e-13:
                best_score = score
                best_r = r + 1
        return np.sort(order[:best_r]), np.sort(order[best_r:])

    # Dense branch (fast for local subgraphs k_m <= 50)
    W_d = np.asarray(W_sub, dtype=np.float64)
    np.fill_diagonal(W_d, 0.0)
    deg = W_d.sum(axis=1)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-15))
    L_sym = np.eye(k) - (inv_sqrt_deg[:, None] * W_d) * inv_sqrt_deg[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, evecs = scipy.linalg.eigh(L_sym, subset_by_index=[0, 1])
    f2 = _deterministic_sign(evecs[:, 1])
    order = np.argsort(inv_sqrt_deg * f2, kind="mergesort")

    W_ord = W_d[np.ix_(order, order)]
    deg_ord = deg[order]
    total_vol = float(deg_ord.sum())
    vol_left = 0.0
    cut_val = 0.0
    best_score = np.inf
    best_r = 1
    for r in range(k - 1):
        vol_left += float(deg_ord[r])
        w_to_right = float(W_ord[r, r + 1 :].sum())
        w_to_left = float(W_ord[r, :r].sum()) if r > 0 else 0.0
        cut_val += w_to_right - w_to_left
        vol_right = total_vol - vol_left
        if vol_left <= 0.0 or vol_right <= 0.0:
            continue
        if criterion == "cheeger":
            score = cut_val / min(vol_left, vol_right)
        else:
            score = cut_val * (1.0 / vol_left + 1.0 / vol_right)
        if score < best_score - 1e-13:
            best_score = score
            best_r = r + 1

    return np.sort(order[:best_r]), np.sort(order[best_r:])


def recursive_sbp_splits(
    W_sub: np.ndarray | sp.spmatrix,
    criterion: str = "ncut",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Recursively bisect node set {0, ..., k-1} via Fiedler cuts until all leaves
    are singletons, yielding k - 1 internal split tuples (u_pos, u_neg).
    """
    k = W_sub.shape[0]
    if k < 2:
        return []

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    is_sparse = sp.issparse(W_sub)
    W_mat = W_sub.tocsr() if is_sparse else np.asarray(W_sub, dtype=np.float64)

    def _recurse(active_nodes: np.ndarray) -> None:
        if len(active_nodes) < 2:
            return
        if len(active_nodes) == 2:
            splits.append((active_nodes[:1].copy(), active_nodes[1:].copy()))
            return
        if is_sparse:
            sub_W = W_mat[active_nodes, :][:, active_nodes]
        else:
            sub_W = W_mat[np.ix_(active_nodes, active_nodes)]
        local_pos, local_neg = spectral_fiedler_bisection(sub_W, criterion=criterion)
        u_pos = active_nodes[local_pos]
        u_neg = active_nodes[local_neg]
        splits.append((u_pos, u_neg))
        _recurse(u_pos)
        _recurse(u_neg)

    _recurse(np.arange(k, dtype=np.int64))
    assert len(splits) == k - 1, f"Expected {k - 1} splits, got {len(splits)}"
    return splits


def build_ilr_contrast_matrix(
    splits: list[tuple[np.ndarray, np.ndarray]],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct sign-partition matrix S_m in {-1, 0, +1}^{(k-1) x k} and
    orthonormal ILR contrast matrix Psi_m in R^{(k-1) x k} (Eq. 7).
    """
    sign_mat = np.zeros((k - 1, k), dtype=np.int8)
    psi = np.zeros((k - 1, k), dtype=np.float64)
    for alpha, (u_pos, u_neg) in enumerate(splits):
        r = len(u_pos)
        s = len(u_neg)
        sign_mat[alpha, u_pos] = 1
        sign_mat[alpha, u_neg] = -1
        psi[alpha, u_pos] = +np.sqrt(s / (r * (r + s)))
        psi[alpha, u_neg] = -np.sqrt(r / (s * (r + s)))
    return sign_mat, psi


def build_helmert_ilr_basis(d: int) -> np.ndarray:
    """Fast O(D) standard orthonormal Helmert ILR contrast matrix in R^{(D-1) x D}."""
    psi = np.zeros((d - 1, d), dtype=np.float64)
    for alpha in range(d - 1):
        r = alpha + 1
        psi[alpha, :r] = +1.0 / np.sqrt(r * (r + 1))
        psi[alpha, r] = -np.sqrt(r / (r + 1))
    return psi


def build_sbp_chart(
    W_global: sp.csr_matrix | np.ndarray,
    subgraph_nodes: np.ndarray,
    criterion: str = "ncut",
) -> SBPChart:
    """Build complete SBPChart (tree splits, S_m, Psi_m, L_bal,m) for subgraph V_m."""
    nodes = np.asarray(subgraph_nodes, dtype=np.int64)
    k = len(nodes)
    if sp.issparse(W_global):
        W_sub = W_global[nodes, :][:, nodes].toarray()
    else:
        W_sub = np.asarray(W_global[np.ix_(nodes, nodes)], dtype=np.float64).copy()
    np.fill_diagonal(W_sub, 0.0)
    W_sub = 0.5 * (W_sub + W_sub.T)

    splits = recursive_sbp_splits(W_sub, criterion=criterion)
    sign_mat, psi = build_ilr_contrast_matrix(splits, k)
    L_m = np.diag(W_sub.sum(axis=1)) - W_sub
    l_bal = psi @ L_m @ psi.T
    l_bal = 0.5 * (l_bal + l_bal.T)
    return SBPChart(
        nodes=nodes,
        splits=splits,
        sign_matrix=sign_mat,
        psi=psi,
        l_bal=l_bal,
    )


def log2_intensities_to_ilr_balances(
    Y_log2_sub: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map k_m x N matrix of log2 replicate intensities into ILR balance coordinates
    Z_m of shape (N, k_m - 1) (Eq. 8) and sample covariance S_m (Eq. 10).

    Note: ln(x) = ln(2) * Y_log2, and sample-wise median shifts c_n * 1_{k_m}
    lie identically in ker(Psi_m).
    """
    ln_x = np.log(2.0) * np.asarray(Y_log2_sub, dtype=np.float64)  # (k_m, N)
    Z_m = (psi @ ln_x).T  # (N, d_m)
    N = Z_m.shape[0]
    if N > 1:
        Z_centered = Z_m - Z_m.mean(axis=0, keepdims=True)
        S_m = (Z_centered.T @ Z_centered) / float(N - 1)
    else:
        S_m = np.zeros((Z_m.shape[1], Z_m.shape[1]), dtype=np.float64)
    S_m = 0.5 * (S_m + S_m.T)
    return Z_m, S_m
