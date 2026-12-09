"""
Stage 4: Global Stiffness Tensor Assembly Across Scales and Conditions
(Section 6, Eqs. 13-15) and Leakage-Free Sub-Simplex Conditional Prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.linalg

from .sbp_ilr import SBPChart, build_helmert_ilr_basis


@dataclass
class AssembledLayerPrecision:
    omega_ilr: np.ndarray        # Global ILR precision Omega^{(l)} in S_{++}^{D-1}
    omega_clr: np.ndarray        # Global CLR precision Psi_glob^T Omega^{(l)} Psi_glob in R^{D x D}
    chart_weights: np.ndarray    # Edge/node coverage-normalized weights omega_m
    node_visit_counts: np.ndarray  # Number of charts covering each protein
    n_overlap_pairs: int         # Count of chart pairs with |V_m cap V_{m'}| >= 2
    overlap_penalty_trace: float # Trace of mu_align * sum C_{mm'}^T C_{mm'}


def compute_transition_jacobian(chart: SBPChart, psi_glob: np.ndarray) -> np.ndarray:
    """
    Exact linear chart-to-global transition Jacobian J_m = Psi_m P_m Psi_glob^T
    in R^{d_m x (D-1)} (Eq. 13), exploiting P_m Psi_glob^T == (Psi_glob[:, V_m])^T.
    """
    psi_glob_sub = psi_glob[:, chart.nodes]  # (D - 1, k_m)
    return chart.psi @ psi_glob_sub.T        # (d_m, D - 1)


def compute_coverage_weights(charts: list[SBPChart], d_total: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute non-negative chart aggregation weights omega in R_{>0}^M normalized
    by inverse node/interface coverage multiplicity so heavily visited hubs are
    not over-counted relative to peripheral compartments.
    """
    visit_counts = np.zeros(d_total, dtype=np.int64)
    for ch in charts:
        visit_counts[ch.nodes] += 1

    weights = np.zeros(len(charts), dtype=np.float64)
    for m, ch in enumerate(charts):
        inv_mult = 1.0 / np.maximum(visit_counts[ch.nodes].astype(np.float64), 1.0)
        weights[m] = float(inv_mult.mean())

    return weights, visit_counts


def assemble_global_precision_layer(
    charts: list[SBPChart],
    local_thetas: list[np.ndarray],
    psi_glob: np.ndarray,
    mu_align: float = 0.05,
    eps_ridge: float = 1e-3,
    weights: np.ndarray | None = None,
) -> AssembledLayerPrecision:
    """
    Assemble global stiffness operator Omega^{(l)} in S_{++}^{D-1} (Eq. 14):
      Omega^{(l)} = sum_m omega_m J_m^T Theta_m^{(l)} J_m
                    + mu_align * sum_{m < m'} C_{mm'}^T C_{mm'} + eps * I_{D-1}

    Uses the exact algebraic CLR scatter identity verified in Proposition 3:
      J_m^T Theta_m J_m == Psi_glob (P_m^T Psi_m^T Theta_m Psi_m P_m) Psi_glob^T,
    accumulating local k_m x k_m CLR blocks in O(M k_m^2) before a single global
    orthonormal congruence projection.
    """
    d_minus_1, d_total = psi_glob.shape
    assert d_minus_1 == d_total - 1
    assert len(charts) == len(local_thetas)

    if weights is None:
        weights, visit_counts = compute_coverage_weights(charts, d_total)
    else:
        visit_counts = np.zeros(d_total, dtype=np.int64)
        for ch in charts:
            visit_counts[ch.nodes] += 1

    K_clr = np.zeros((d_total, d_total), dtype=np.float64)
    local_clr_blocks: list[np.ndarray] = []

    for m, (ch, theta_m) in enumerate(zip(charts, local_thetas)):
        # Local CLR stiffness block on V_m: Psi_m^T Theta_m Psi_m in R^{k_m x k_m}
        k_block = ch.psi.T @ theta_m @ ch.psi
        k_block = 0.5 * (k_block + k_block.T)
        local_clr_blocks.append(k_block)
        idx = np.ix_(ch.nodes, ch.nodes)
        K_clr[idx] += weights[m] * k_block

    # Cross-compartment bridge overlap alignment term mu_align * sum_{m < m'} C_{mm'}^T C_{mm'}
    n_overlap_pairs = 0
    overlap_penalty_trace = 0.0

    if mu_align > 0.0 and len(charts) > 1:
        # Build inverted index: protein -> list of (chart_idx, local_pos)
        node_to_charts: list[list[tuple[int, int]]] = [[] for _ in range(d_total)]
        for m, ch in enumerate(charts):
            for loc_pos, g_node in enumerate(ch.nodes):
                node_to_charts[int(g_node)].append((m, loc_pos))

        # Collect shared node lists for pairs (m, m') with >= 2 shared proteins
        pair_shared: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for g_node, memberships in enumerate(node_to_charts):
            n_mem = len(memberships)
            if n_mem < 2:
                continue
            for a in range(n_mem):
                m1, p1 = memberships[a]
                for b in range(a + 1, n_mem):
                    m2, p2 = memberships[b]
                    key = (m1, m2) if m1 < m2 else (m2, m1)
                    entry = (g_node, p1, p2) if m1 < m2 else (g_node, p2, p1)
                    if key not in pair_shared:
                        pair_shared[key] = [entry]
                    else:
                        pair_shared[key].append(entry)

        for (m1, m2), triples in pair_shared.items():
            k_cap = len(triples)
            if k_cap < 2:
                continue
            n_overlap_pairs += 1
            shared_global = np.array([t[0] for t in triples], dtype=np.int64)
            loc1 = np.array([t[1] for t in triples], dtype=np.int64)
            loc2 = np.array([t[2] for t in triples], dtype=np.int64)

            psi_cap = build_helmert_ilr_basis(k_cap)  # (k_cap - 1, k_cap)
            diff_clr = (
                local_clr_blocks[m1][np.ix_(loc1, loc1)]
                - local_clr_blocks[m2][np.ix_(loc2, loc2)]
            )
            delta_theta = psi_cap @ diff_clr @ psi_cap.T  # (k_cap - 1, k_cap - 1)
            # C_{mm'}^T C_{mm'} pulled back to CLR on V_cap:
            c_sq_clr = psi_cap.T @ (delta_theta.T @ delta_theta) @ psi_cap
            c_sq_clr = 0.5 * (c_sq_clr + c_sq_clr.T)
            K_clr[np.ix_(shared_global, shared_global)] += mu_align * c_sq_clr
            overlap_penalty_trace += float(mu_align * np.trace(delta_theta.T @ delta_theta))

    # Project once into global ILR reference basis (Eq. 14)
    omega_ilr = psi_glob @ K_clr @ psi_glob.T
    omega_ilr = 0.5 * (omega_ilr + omega_ilr.T)
    omega_ilr[np.diag_indices_from(omega_ilr)] += eps_ridge

    # Exact corresponding CLR precision: Psi_glob^T Omega^{(l)} Psi_glob
    # Using P_clr = I_D - (1/D) 1 1^T eliminates another dense D^3 multiply!
    row_means = K_clr.mean(axis=1, keepdims=True)
    col_means = K_clr.mean(axis=0, keepdims=True)
    grand_mean = float(K_clr.mean())
    omega_clr = (K_clr - row_means - col_means + grand_mean) + eps_ridge * (
        np.eye(d_total) - (1.0 / float(d_total))
    )
    omega_clr = 0.5 * (omega_clr + omega_clr.T)

    return AssembledLayerPrecision(
        omega_ilr=omega_ilr,
        omega_clr=omega_clr,
        chart_weights=weights,
        node_visit_counts=visit_counts,
        n_overlap_pairs=n_overlap_pairs,
        overlap_penalty_trace=overlap_penalty_trace,
    )


def stack_multilayer_precision_tensor(layers: list[AssembledLayerPrecision]) -> np.ndarray:
    """Stack aligned stiffness operators {Omega^{(l)}}_{l=1}^L into T in R^{(D-1) x (D-1) x L} (Eq. 15)."""
    return np.stack([lay.omega_ilr for lay in layers], axis=-1)


def predict_loocv_subsimplex(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    eval_indices: np.ndarray | None = None,
) -> np.ndarray:
    """
    Exact, zero-leakage single-node LOOCV conditional expectation on S^{D-1}
    (Theorem 1):
      y_hat_i = - (1 / K_{ii}) * sum_{j != i} K_{ij} y_j.

    Because K 1_D = 0_D (sum_{j != i} K_{ij} == -K_{ii}), this closed-form estimator:
      1. Never reads y_i (neither directly nor via any global mean -> d(y_hat_i)/d(y_i) == 0),
      2. Is strictly equivariant to additive log-closure constants (y + c*1 -> y_hat + c*1),
      3. Runs in O(D^2) across the entire proteome without per-node matrix inversions.
    """
    y = np.asarray(y_obs, dtype=np.float64).ravel()
    diag_k = np.diag(omega_clr)
    if np.any(diag_k <= 1e-14):
        raise ValueError("Diagonal entries of omega_clr must be strictly positive for LOOCV.")

    if eval_indices is None:
        # Zero diagonal explicitly prior to matmul to avoid any float64 cancellation from y_i
        omega_off = omega_clr.copy()
        np.fill_diagonal(omega_off, 0.0)
        return -(omega_off @ y) / diag_k

    idx = np.asarray(eval_indices, dtype=np.int64)
    k_rows = omega_clr[idx, :].copy()
    k_diag_sub = diag_k[idx]
    # Zero out the masked self-column on each evaluated row explicitly to guarantee zero leakage
    k_rows[np.arange(len(idx)), idx] = 0.0
    return -(k_rows @ y) / k_diag_sub


def predict_block_masked_subsimplex(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    masked_indices: np.ndarray,
) -> np.ndarray:
    """
    Exact, zero-leakage multi-node block conditional expectation for masked set S subset V
    (|S| < D) given observed complement bar{S} = V \\ S:
      K_{SS} y_hat_S = - K_{S, bar{S}} y_{bar{S}}.

    Because K_{SS} 1_{|S|} + K_{S, bar{S}} 1_{|bar{S}|} = 0, y_hat_S is invariant/equivariant
    to closure shifts and completely independent of y_obs[S].
    """
    y = np.asarray(y_obs, dtype=np.float64).ravel()
    d_total = len(y)
    s_idx = np.asarray(masked_indices, dtype=np.int64)
    if len(s_idx) == 0:
        return np.array([], dtype=np.float64)
    if len(s_idx) >= d_total:
        raise ValueError("Cannot mask all D nodes simultaneously on the simplex.")

    obs_mask = np.ones(d_total, dtype=bool)
    obs_mask[s_idx] = False
    bar_idx = np.flatnonzero(obs_mask)

    K_ss = omega_clr[np.ix_(s_idx, s_idx)]
    K_s_bar = omega_clr[np.ix_(s_idx, bar_idx)]
    rhs = -(K_s_bar @ y[bar_idx])

    return scipy.linalg.solve(K_ss, rhs, assume_a="pos")
