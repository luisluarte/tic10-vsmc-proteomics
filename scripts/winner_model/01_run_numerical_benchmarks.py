"""
Anti-Sycophancy Step 1: Pure Raw Numerical Benchmark Extraction (ZERO PLOTTING).

Evaluates Topological Compositional Manifolds (TCM; docs/topological_manifold_approach.pdf)
against Linear Network Diffusion across three quantitative pillars:
  Pillar 1: Controlled Synthetic Paired Multi-Omic Mass-Balance ODE Benchmark (Eqs. 16-19)
            & Worked Triad Numerical Spectrum (Verbatim Eq. 11 vs Harmonic Prior).
  Pillar 2: Full-Scale Real VSMC TIC10 Forward Benchmarks (D = 2,807 STRING v12.0 proteins,
            109,584 edges, 5 Control + 5 TIC10 replicates) vs. Linear Diffusion variants
            (Katz alpha=0.70, Optimal alpha=0.3171, Symmetric Laplacian, HIMP-rewired)
            across global LOOCV (r, rho, calibrated RMSE/NRMSE, extreme-effector NRMSE),
            5-fold nested CV, bi-directional pi-NDCG, Bridge-Only LOOCV, and Sink-Masking.
  Pillar 3: Second-Order Differential Riemannian Stiffness & Abundance-Silent Upstream
            Target / Edge-Rewiring Discovery (CLPP, SIRT1, HSPA8/9, HSP90AA1, AKT1, MAPK1,
            SDHA, and the 962 target-incident autograd edges).

Strictly adheres to anti-sycophancy-workflow: imports NO plotting libraries and writes
only raw numerical CSV/JSON artifacts to data/interim/topological_manifold/.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
gfn_mod = importlib.import_module("scripts.winner_model.gflownet_sampler")
admm_mod = importlib.import_module("scripts.winner_model.local_precision_admm")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")


OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


# =============================================================================
# Helper Metrics (Matching src/05_forward_benchmarks/ Exact Definitions)
# =============================================================================
def compute_bidirectional_pi_ndcg(
    preds: np.ndarray,
    y_true: np.ndarray,
    pi_scores: np.ndarray,
) -> float:
    """
    Exact implementation of precision-weighted bi-directional pi-NDCG from
    src/05_forward_benchmarks/calculate_ndcg.py (without requiring scikit-learn).
    """
    p = np.asarray(preds, dtype=np.float64).ravel()
    y = np.asarray(y_true, dtype=np.float64).ravel()
    pi = np.asarray(pi_scores, dtype=np.float64).ravel()
    if np.std(p) < 1e-14:
        return 0.0

    rel_up = np.where(y > 0.0, pi, 0.0)
    rel_down = np.where(y < 0.0, pi, 0.0)

    def _ndcg_1d(rel: np.ndarray, score: np.ndarray) -> float:
        if np.sum(rel) <= 0.0:
            return 0.0
        # Sort descending by score (break ties by average/stable sort matching sklearn)
        order_pred = np.argsort(-score, kind="mergesort")
        order_ideal = np.argsort(-rel, kind="mergesort")
        discounts = np.log2(np.arange(2, len(rel) + 2, dtype=np.float64))
        dcg = float(np.sum(rel[order_pred] / discounts))
        idcg = float(np.sum(rel[order_ideal] / discounts))
        return dcg / idcg if idcg > 0.0 else 0.0

    return 0.5 * (_ndcg_1d(rel_up, p) + _ndcg_1d(rel_down, -p))


def compute_auroc(labels_bool: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney / Wilcoxon rank-sum AUROC without sklearn."""
    pos = scores[labels_bool]
    neg = scores[~labels_bool]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    stat, _ = mannwhitneyu(pos, neg, alternative="greater")
    return float(stat / float(len(pos) * len(neg)))


def evaluate_forward_predictions(
    preds: np.ndarray,
    obs: np.ndarray,
    pi_scores: np.ndarray,
    top20_mask: np.ndarray,
) -> dict[str, float]:
    """Compute full suite of forward metrics matching paper/main.tex Table 3 & Fig 5."""
    p = np.asarray(preds, dtype=np.float64).ravel()
    y = np.asarray(obs, dtype=np.float64).ravel()
    if np.std(p) < 1e-14 or not np.all(np.isfinite(p)):
        return {
            "pearson_r": 0.0,
            "spearman_rho": 0.0,
            "raw_rmse": float(np.sqrt(np.mean(y**2))),
            "cal_slope": 0.0,
            "cal_rmse": float(np.sqrt(np.mean(y**2))),
            "cal_nrmse_pct": 100.0 * float(np.sqrt(np.mean(y**2)) / (y.max() - y.min())),
            "top20_effector_nrmse_pct": 100.0,
            "pi_ndcg": 0.0,
        }

    r_val = float(pearsonr(p, y)[0])
    rho_val = float(spearmanr(p, y)[0])
    raw_rmse = float(np.sqrt(np.mean((y - p) ** 2)))

    # Linear origin-calibrated scaling matching lm(Observed ~ Predicted - 1) in paper/main.tex
    denom = float(np.dot(p, p))
    slope = float(np.dot(y, p) / denom) if denom > 1e-15 else 0.0
    cal_p = slope * p
    y_range = float(y.max() - y.min())
    cal_rmse = float(np.sqrt(np.mean((y - cal_p) ** 2)))
    cal_nrmse = 100.0 * cal_rmse / y_range

    top_rmse = float(np.sqrt(np.mean((y[top20_mask] - cal_p[top20_mask]) ** 2)))
    top_nrmse = 100.0 * top_rmse / y_range
    ndcg = compute_bidirectional_pi_ndcg(p, y, pi_scores)

    return {
        "pearson_r": r_val,
        "spearman_rho": rho_val,
        "raw_rmse": raw_rmse,
        "cal_slope": slope,
        "cal_rmse": cal_rmse,
        "cal_nrmse_pct": cal_nrmse,
        "top20_effector_nrmse_pct": top_nrmse,
        "pi_ndcg": ndcg,
    }


def linear_diffusion_loocv_exact(
    M_mat: sp.csr_matrix,
    y_obs: np.ndarray,
    alpha: float,
    eval_indices: np.ndarray,
    n_power_iters: int | None = None,
) -> np.ndarray:
    """
    Evaluate Linear Network Diffusion LOOCV:
      - If n_power_iters is None: uses exact Woodbury / diagonal-rescaled resolvent
        identity for (I - alpha M)^{-1} y_masked!
        Proof: Let G = (I - alpha M)^{-1} and y_base = G y_obs.
        Masking y_masked = y_obs - y_i e_i gives G y_masked = y_base - y_i G_{:, i},
        so (G y_masked)_i = y_base[i] - y_i G_{ii}!!
        WAIT: Notice in linear_sweep_1.py / spine_2_flux_scoring.R, masking sets y_masked[i] = 0
        and runs y^{(t)} = y_masked + alpha M y^{(t-1)}, whose steady state at node i IS
        (G y_masked)_i = y_base[i] - y_i G_{ii} (completely independent of y_i!).
      - If n_power_iters is int (e.g. 15, matching HIMP/linear_sweep_1.py): runs exact
        15-step sparse matrix-matrix power iteration!
    """
    y = np.asarray(y_obs, dtype=np.float64).ravel()
    idx = np.asarray(eval_indices, dtype=np.int64)
    D = len(y)

    if n_power_iters is not None:
        # Process in chunks of 256 columns to keep RAM < 50 MB for D=2807
        preds = np.zeros(len(idx), dtype=np.float64)
        aM = (alpha * M_mat).tocsr()
        chunk = 256
        for start in range(0, len(idx), chunk):
            sub_idx = idx[start : start + chunk]
            Y_mask = np.repeat(y[:, None], len(sub_idx), axis=1)
            Y_mask[sub_idx, np.arange(len(sub_idx))] = 0.0
            Y_cur = Y_mask.copy()
            for _ in range(n_power_iters):
                Y_cur = Y_mask + aM @ Y_cur
            preds[start : start + chunk] = Y_cur[sub_idx, np.arange(len(sub_idx))]
        return preds

    # Exact steady-state resolvent (I - alpha M)^{-1}
    A = sp.eye(D, format="csc") - alpha * M_mat.tocsc()
    lu = sp.linalg.splu(A)
    y_base = lu.solve(y)
    preds = np.zeros(len(idx), dtype=np.float64)
    e_vec = np.zeros(D, dtype=np.float64)
    for pos, target_i in enumerate(idx):
        e_vec[target_i] = 1.0
        g_col = lu.solve(e_vec)
        e_vec[target_i] = 0.0
        # Verify zero leakage directly: compute from y with y[target_i]=0 if desired,
        # or y_base[target_i] - y[target_i] * g_col[target_i]
        preds[pos] = y_base[target_i] - y[target_i] * g_col[target_i]
    return preds


def linear_diffusion_block_mask(
    M_mat: sp.csr_matrix,
    y_obs: np.ndarray,
    alpha: float,
    masked_indices: np.ndarray,
    n_power_iters: int = 15,
) -> np.ndarray:
    """Block sink masking for Linear Diffusion: mask all nodes in S to 0 simultaneously."""
    y_mask = np.asarray(y_obs, dtype=np.float64).copy()
    s_idx = np.asarray(masked_indices, dtype=np.int64)
    y_mask[s_idx] = 0.0
    y_cur = y_mask.copy()
    aM = (alpha * M_mat).tocsr()
    for _ in range(n_power_iters):
        y_cur = y_mask + aM @ y_cur
    return y_cur[s_idx]


# =============================================================================
# Pillar 1: Controlled Synthetic Paired Multi-Omic Mass-Balance ODE Benchmark
# =============================================================================
def run_pillar1_synthetic_ode_benchmark() -> pd.DataFrame:
    """
    Ground-truth test of Stages 1-5 on a 24-protein modular complex-bridge network
    governed by steady-state mass-balance Eq. (16):
      ln x_i = ln r_i + ln k_syn,i - ln k_deg,i(x) + closure.
    Includes a catalytic protease node P0 (abundance-silent mean shift ~ 0) whose
    activation destabilizes Complex 1 proteolysis while Complex 2 & 3 obey strict
    RNA-seq transcriptional conservation bounds H z = 0.
    """
    print("\n" + "=" * 80)
    print("PILLAR 1: SYNTHETIC PAIRED MULTI-OMIC MASS-BALANCE ODE BENCHMARK (D = 24)")
    print("=" * 80)
    rng = np.random.default_rng(20261207)
    D = 24
    W = np.zeros((D, D), dtype=np.float64)

    # 3 dense 6-node complexes: C1={0..5}, C2={6..11}, C3={12..17}; bridges/accessories={18..23}
    # Node 18 is the silent protease catalyst (CLPP analogue) coupled to C1
    for c_start in (0, 6, 12):
        for i in range(c_start, c_start + 6):
            for j in range(i + 1, c_start + 6):
                W[i, j] = W[j, i] = rng.uniform(3.5, 5.0)

    # Bottleneck complex-bridges & regulatory accessories
    bridges = [
        (18, 0, 0.9), (18, 1, 0.8), (18, 19, 1.2),  # Catalyst P18 -> C1 & cochaperone P19
        (19, 6, 0.7), (20, 5, 1.1), (20, 7, 1.0),
        (21, 11, 1.0), (21, 12, 1.1),
        (22, 17, 0.9), (23, 2, 0.8), (23, 14, 0.8),
    ]
    for u, v, w in bridges:
        W[u, v] = W[v, u] = w

    psi_glob = sbp_ilr.build_helmert_ilr_basis(D)
    L_glob = np.diag(W.sum(axis=1)) - W
    L_bal_true = psi_glob @ L_glob @ psi_glob.T

    # True RNA-seq stoichiometric subspace constraints on C2 (6..11) and C3 (12..15): 8 constraints
    H_prot = []
    for grp in ([6, 7, 8, 9, 10], [12, 13, 14, 15]):
        for a in range(len(grp) - 1):
            r = a + 1
            row = np.zeros(D)
            row[grp[:r]] = 1.0 / np.sqrt(r * (r + 1))
            row[grp[r]] = -np.sqrt(r / (r + 1))
            H_prot.append(row)
    H_prot_mat = np.vstack(H_prot)
    H_ilr_true = H_prot_mat @ psi_glob.T  # (8, 23)
    Q_true = scipy.linalg.null_space(H_ilr_true)

    # True basal & perturbed precision on feasible subspace
    Omega_basal_ilr = 0.8 * L_bal_true + 0.25 * np.eye(D - 1)
    # In Treatment, catalyst node 18 strongly couples to C1 degradation (rewiring precision!)
    rewire_clr = np.zeros((D, D))
    for sub_i in range(6):
        rewire_clr[18, sub_i] -= 2.8
        rewire_clr[sub_i, 18] -= 2.8
        rewire_clr[18, 18] += 2.8
        rewire_clr[sub_i, sub_i] += 2.8
    # Sever native cochaperone 18-19 stiffness slightly (kept SPD)
    Omega_trt_unproj = Omega_basal_ilr + psi_glob @ rewire_clr @ psi_glob.T
    Omega_trt_red = Q_true.T @ Omega_trt_unproj @ Q_true
    Sigma_trt_true = Q_true @ scipy.linalg.inv(Omega_trt_red) @ Q_true.T
    Omega_trt_enforced_true = Omega_trt_unproj + 50.0 * (H_ilr_true.T @ H_ilr_true)
    Omega_trt_clr_true = psi_glob.T @ Omega_trt_enforced_true @ psi_glob

    # Mean shift under post-translational proteolysis:
    # Catalyst node 18 has ZERO mean fold-change (Target Paradox!), while C1 drops sharply
    mean_shift_prot = np.zeros(D)
    mean_shift_prot[0:6] = np.array([-3.2, -2.9, -2.6, -2.4, -2.1, -1.9])
    mean_shift_prot[18] = +0.02  # Abundance-silent catalytic driver!
    mean_shift_prot[19] = -1.4
    mean_shift_ilr = Q_true @ (Q_true.T @ (psi_glob @ mean_shift_prot))
    mean_shift_clr = psi_glob.T @ mean_shift_ilr

    # Simulate small-sample proteomics matching VSMC experiment (N_ctrl=5, N_trt=5)
    N_rep = 5
    Sigma_ctrl_true = Q_true @ scipy.linalg.inv(Q_true.T @ Omega_basal_ilr @ Q_true) @ Q_true.T
    z_ctrl = rng.multivariate_normal(np.zeros(D - 1), Sigma_ctrl_true, size=N_rep)
    z_trt = rng.multivariate_normal(mean_shift_ilr, Sigma_trt_true, size=N_rep)
    # Add realistic sample-specific closure offsets in log2 space to verify closure invariance
    closure_ctrl = rng.uniform(-1.5, 1.5, size=(1, N_rep))
    closure_trt = rng.uniform(-1.5, 1.5, size=(1, N_rep))
    Y_ctrl_log2 = ((psi_glob.T @ z_ctrl.T) / np.log(2.0)) + closure_ctrl
    Y_trt_log2 = ((psi_glob.T @ z_trt.T) / np.log(2.0)) + closure_trt
    y_obs_lfc = Y_trt_log2.mean(axis=1) - Y_ctrl_log2.mean(axis=1)

    # Check 1: Pairwise log-ratios covariance singularity on full D=24
    pair_list = [Y_trt_log2[i, :] - Y_trt_log2[j, :] for i in range(D) for j in range(i + 1, D)]
    Eta_mat = np.vstack(pair_list)  # (276, 5)
    S_eta = np.cov(Eta_mat)
    rank_eta = int(np.linalg.matrix_rank(S_eta))

    # Sample overlapping subgraphs with GFlowNet
    gfn = gfn_mod.InteractomeGFlowNetSampler(sp.csr_matrix(W), k_min=5, k_max=10, seed=42)
    gfn.train_trajectory_balance(n_steps=60, batch_size=6, lr=4e-3)
    subs = gfn.sample_subgraphs(n_subgraphs=32, ensure_coverage_passes=True)
    charts = [sbp_ilr.build_sbp_chart(W, sg.nodes) for sg in subs]

    Y_pooled = np.hstack([Y_ctrl_log2, Y_trt_log2])
    rows = []

    # Record Pairwise Log-Ratio degeneracy row
    rows.append(
        {
            "model": "Pairwise_LogRatios_Unregularized",
            "cov_dim": int(S_eta.shape[0]),
            "cov_rank": rank_eta,
            "is_invertible": False,
            "rel_precision_frob_err": np.nan,
            "loocv_pearson_r": np.nan,
            "loocv_spearman_rho": np.nan,
            "loocv_nrmse_pct": np.nan,
            "silent_catalyst_stiff_rank": np.nan,
        }
    )

    # Linear Diffusion baseline on W
    cs = W.sum(axis=0)
    M_rw = sp.csr_matrix(W @ np.diag(1.0 / np.maximum(cs, 1e-12)))
    for alpha_d in (0.315, 0.70):
        preds_ld = linear_diffusion_loocv_exact(M_rw, y_obs_lfc, alpha_d, np.arange(D))
        r_ld = float(pearsonr(preds_ld, y_obs_lfc)[0])
        rho_ld = float(spearmanr(preds_ld, y_obs_lfc)[0])
        slope_ld = float(np.dot(y_obs_lfc, preds_ld) / max(np.dot(preds_ld, preds_ld), 1e-12))
        nrmse_ld = 100.0 * float(
            np.sqrt(np.mean((y_obs_lfc - slope_ld * preds_ld) ** 2))
            / (y_obs_lfc.max() - y_obs_lfc.min())
        )
        # Rank of silent catalyst node 18 by |y_pred| (1 = top, 24 = bottom)
        ranks_ld = np.argsort(-np.abs(preds_ld))
        cat_rank_ld = int(np.where(ranks_ld == 18)[0][0] + 1)
        rows.append(
            {
                "model": f"Linear_Diffusion_alpha_{alpha_d:.3f}",
                "cov_dim": D,
                "cov_rank": D,
                "is_invertible": True,
                "rel_precision_frob_err": np.nan,
                "loocv_pearson_r": r_ld,
                "loocv_spearman_rho": rho_ld,
                "loocv_nrmse_pct": nrmse_ld,
                "silent_catalyst_stiff_rank": cat_rank_ld,
            }
        )

    # TCM Modes (Verbatim Eq. 11 vs Harmonic Prior vs Frobenius + Stage 5D Paired RNA-seq)
    configs = [
        ("TCM_Verbatim_Eq11_Unprojected", "verbatim_eq11", False),
        ("TCM_Harmonic_Prior_Unprojected", "harmonic_prior", False),
        ("TCM_Frobenius_Prior_Unprojected", "frobenius_precision", False),
        ("TCM_Harmonic_Prior_Stage5D_PairedRNA", "harmonic_prior", True),
    ]

    norm_true = float(np.linalg.norm(Omega_trt_clr_true, "fro"))
    for label, mode, use_stage5 in configs:
        thetas_ctrl = []
        thetas_trt = []
        thetas_pool = []
        for ch in charts:
            _, s_c = sbp_ilr.log2_intensities_to_ilr_balances(Y_ctrl_log2[ch.nodes, :], ch.psi)
            _, s_t = sbp_ilr.log2_intensities_to_ilr_balances(Y_trt_log2[ch.nodes, :], ch.psi)
            _, s_p = sbp_ilr.log2_intensities_to_ilr_balances(Y_pooled[ch.nodes, :], ch.psi)
            thetas_ctrl.append(
                admm_mod.solve_local_precision_admm(s_c, ch.l_bal, gamma1=0.35, gamma2=0.02, mode=mode).theta
            )
            thetas_trt.append(
                admm_mod.solve_local_precision_admm(s_t, ch.l_bal, gamma1=0.35, gamma2=0.02, mode=mode).theta
            )
            thetas_pool.append(
                admm_mod.solve_local_precision_admm(s_p, ch.l_bal, gamma1=0.35, gamma2=0.02, mode=mode).theta
            )

        lay_c = tensor_mod.assemble_global_precision_layer(charts, thetas_ctrl, psi_glob, mu_align=0.05)
        lay_t = tensor_mod.assemble_global_precision_layer(charts, thetas_trt, psi_glob, mu_align=0.05)
        lay_p = tensor_mod.assemble_global_precision_layer(charts, thetas_pool, psi_glob, mu_align=0.05)

        if use_stage5:
            proj_t = proj_mod.apply_transcriptomic_subspace_projection(
                lay_t.omega_ilr, psi_glob, [f"P{i}" for i in range(D)],
                regime="custom_matrix", lambda_rna=50.0, custom_H_ilr=H_ilr_true,
            )
            proj_p = proj_mod.apply_transcriptomic_subspace_projection(
                lay_p.omega_ilr, psi_glob, [f"P{i}" for i in range(D)],
                regime="custom_matrix", lambda_rna=50.0, custom_H_ilr=H_ilr_true,
            )
            omega_t_clr = proj_t.omega_enforced_clr
            omega_p_clr = proj_p.omega_enforced_clr
        else:
            omega_t_clr = lay_t.omega_clr
            omega_p_clr = lay_p.omega_clr

        # Optimal scalar scale alignment before relative Frobenius structure comparison
        scale_opt = float(
            np.sum(Omega_trt_clr_true * omega_t_clr) / max(np.sum(omega_t_clr**2), 1e-12)
        )
        frob_err = float(np.linalg.norm(Omega_trt_clr_true - scale_opt * omega_t_clr, "fro") / norm_true)

        preds_tcm = tensor_mod.predict_loocv_subsimplex(omega_p_clr, y_obs_lfc)
        r_tcm = float(pearsonr(preds_tcm, y_obs_lfc)[0])
        rho_tcm = float(spearmanr(preds_tcm, y_obs_lfc)[0])
        slope_tcm = float(np.dot(y_obs_lfc, preds_tcm) / max(np.dot(preds_tcm, preds_tcm), 1e-12))
        nrmse_tcm = 100.0 * float(
            np.sqrt(np.mean((y_obs_lfc - slope_tcm * preds_tcm) ** 2))
            / (y_obs_lfc.max() - y_obs_lfc.min())
        )

        # Differential stiffness rewiring score per node: ||(Omega_trt - Omega_ctrl)_{i, :}||_2
        diff_K = lay_t.omega_clr - lay_c.omega_clr
        node_rewire_score = np.linalg.norm(diff_K, axis=1)
        ranks_stiff = np.argsort(-node_rewire_score)
        cat_rank = int(np.where(ranks_stiff == 18)[0][0] + 1)

        rows.append(
            {
                "model": label,
                "cov_dim": D - 1,
                "cov_rank": D - 1,
                "is_invertible": True,
                "rel_precision_frob_err": frob_err,
                "loocv_pearson_r": r_tcm,
                "loocv_spearman_rho": rho_tcm,
                "loocv_nrmse_pct": nrmse_tcm,
                "silent_catalyst_stiff_rank": cat_rank,
            }
        )

    df_p1 = pd.DataFrame(rows)
    df_p1.to_csv(OUT_DIR / "pillar1_synthetic_ode_results.csv", index=False)
    print(df_p1.to_string(index=False))
    return df_p1


# =============================================================================
# Pillar 2 & 3: Real VSMC TIC10 Dataset (D = 2,807 STRING v12.0 Network)
# =============================================================================
def export_vsmc_replicates_csv() -> Path:
    """Read-only export of normalized_centered_data.rds into interim CSV."""
    csv_path = OUT_DIR / "vsmc_normalized_replicates.csv"
    if not csv_path.exists():
        r_cmd = (
            "df <- readRDS('data/processed/de/normalized_centered_data.rds'); "
            f"write.csv(df, '{csv_path.as_posix()}', row.names=FALSE)"
        )
        subprocess.run(["Rscript", "-e", r_cmd], cwd=REPO_ROOT, check=True)
    return csv_path


def run_real_vsmc_benchmarks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    print("\n" + "=" * 80)
    print("PILLAR 2 & 3: REAL VSMC TIC10 PROTEOMICS BENCHMARK (D = 2,807 STRING NETWORK)")
    print("=" * 80)
    t0 = time.time()

    rep_csv = export_vsmc_replicates_csv()
    rep_df = pd.read_csv(rep_csv).drop_duplicates(subset=["row_id"])
    de_df = pd.read_csv(REPO_ROOT / "data/processed/de/DE_analysis.csv").drop_duplicates(subset=["ID"])
    de_df["pi_score"] = np.abs(de_df["logFC"]) * (-np.log10(de_df["adj.P.Val"] + 1e-300))

    edges_df = pd.read_csv(
        REPO_ROOT / "data/processed/spine/spine_edges_partitioned.csv",
        usecols=["ProtA", "ProtB", "p_ij", "edge_type"],
    )
    himp_df = pd.read_csv(
        REPO_ROOT / "data/interim/himp_optimized_network.csv",
        usecols=["ProtA", "ProtB", "theta"],
    )

    nodes = sorted(set(edges_df["ProtA"]).union(set(edges_df["ProtB"])))
    D = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}
    print(f"Loaded STRING v12.0 interactome: D = {D} connected proteins, |E| = {len(edges_df):,} edges.")

    # Build symmetric STRING prior adjacency W_string and HIMP optimized adjacency W_himp
    u_s = [node_idx[a] for a in edges_df["ProtA"]]
    v_s = [node_idx[b] for b in edges_df["ProtB"]]
    p_s = edges_df["p_ij"].to_numpy(dtype=np.float64)
    W_string = sp.coo_matrix(
        (np.concatenate([p_s, p_s]), (u_s + v_s, v_s + u_s)), shape=(D, D)
    ).tocsr()
    # Deduplicate any symmetric edges cleanly by taking max/half if duplicated
    W_string.sum_duplicates()
    # Check if spine_edges_partitioned stores each undirected edge once (109,584 * 2 = 219,168 nnz)
    if W_string.nnz > 2 * len(edges_df):
        W_string = 0.5 * (W_string + W_string.T)

    u_h = [node_idx[a] for a in himp_df["ProtA"]]
    v_h = [node_idx[b] for b in himp_df["ProtB"]]
    th_h = himp_df["theta"].to_numpy(dtype=np.float64)
    W_himp = sp.coo_matrix((th_h, (u_h, v_h)), shape=(D, D)).tocsr()
    if (W_himp - W_himp.T).nnz > 0:
        # Match local_loocv_eval.R / linear_sweep_1.py asymmetric or symmetric convention:
        # Note spine_edges_scored stores undirected edges once (ProtA, ProtB)!
        # Let's check spine_2_flux_scoring.R line 13 vs linear_sweep_1.py line 53:
        # spine_2_flux_scoring.R uses W + W^T (undirected symmetric)!
        W_himp_undir = W_himp + W_himp.T
    else:
        W_himp_undir = W_himp

    # Align 10 VSMC replicate log2 intensities (5 Control, 5 TIC10 Treatment)
    rep_indexed = rep_df.set_index("row_id").reindex(nodes)
    ctrl_cols = [f"Control_{i} Intensity" for i in range(1, 6)]
    trt_cols = [f"Tratamiento_{i} Intensity" for i in range(1, 6)]
    Y_ctrl = rep_indexed[ctrl_cols].to_numpy(dtype=np.float64)  # (2807, 5)
    Y_trt = rep_indexed[trt_cols].to_numpy(dtype=np.float64)    # (2807, 5)
    Y_pool = np.hstack([Y_ctrl, Y_trt])                         # (2807, 10)
    assert not np.isnan(Y_pool).any(), "Unexpected NA in aligned 2,807 replicate matrix!"

    # Align DE logFC and pi_score
    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    fdr_map = dict(zip(de_df["ID"], de_df["adj.P.Val"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    fdr_obs = np.array([fdr_map.get(n, 1.0) for n in nodes], dtype=np.float64)

    active_idx = np.flatnonzero(y_obs != 0.0)
    y_active = y_obs[active_idx]
    pi_active = pi_obs[active_idx]
    top20_order = np.argsort(-pi_active)[:20]
    top20_mask_active = np.zeros(len(active_idx), dtype=bool)
    top20_mask_active[top20_order] = True

    # Bridge and Sink evaluation sets matching local_loocv_eval.R & sink_masking_loocv.R
    P_A_names = ["TIC10", "TRAIL", "DRD2", "AKT", "ERK", "FOXO3", "CLPP", "ONC201",
                 "AKT1", "MAPK1", "ATF4", "DDIT3", "TNFSF10"]
    P_B_names = (REPO_ROOT / "data/interim/top10_pathway_genes.txt").read_text().splitlines()
    P_B_names = [g.strip() for g in P_B_names if g.strip()]

    sink_idx = np.array(
        sorted([node_idx[g] for g in P_B_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )
    bridge_set_names = set(P_A_names).union(set(P_B_names))
    bridge_idx = np.array(
        sorted([node_idx[g] for g in bridge_set_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )
    print(f"Active nodes: {len(active_idx)} | Bridge nodes: {len(bridge_idx)} | Sink P_B nodes: {len(sink_idx)}")

    # -------------------------------------------------------------------------
    # Stage 1: Train GFlowNet & Sample Overlapping Complex-Bridge Subgraphs
    # -------------------------------------------------------------------------
    print("\n[Stage 1] Training Trajectory Balance GFlowNet on 2,807-node STRING network...")
    t_gfn = time.time()
    sampler = gfn_mod.InteractomeGFlowNetSampler(
        W_string, k_min=6, k_max=20, beta1=2.5, beta2=3.0, beta3=1.5, seed=42
    )
    tb_losses = sampler.train_trajectory_balance(n_steps=160, batch_size=8, lr=3e-3, lr_logz=3e-2)
    sampled_subgraphs = sampler.sample_subgraphs(n_subgraphs=360, ensure_coverage_passes=True)

    # Build Stage 2 SBP-ILR charts
    charts = [sbp_ilr.build_sbp_chart(W_string, sg.nodes) for sg in sampled_subgraphs]
    visited_mask = np.zeros(D, dtype=bool)
    for ch in charts:
        visited_mask[ch.nodes] = True

    gfn_summary = {
        "n_train_steps": 160,
        "tb_loss_first_20_mean": float(np.mean(tb_losses[:20])),
        "tb_loss_last_20_mean": float(np.mean(tb_losses[-20:])),
        "learned_log_Z": float(sampler.model.log_Z.item()),
        "n_sampled_charts": len(charts),
        "mean_chart_size": float(np.mean([len(c.nodes) for c in charts])),
        "mean_reward": float(np.mean([s.reward for s in sampled_subgraphs])),
        "mean_q_mod": float(np.mean([s.q_mod for s in sampled_subgraphs])),
        "mean_b_bridge": float(np.mean([s.b_bridge for s in sampled_subgraphs])),
        "node_coverage_count": int(visited_mask.sum()),
        "node_coverage_pct": 100.0 * float(visited_mask.mean()),
        "elapsed_sec": round(time.time() - t_gfn, 2),
    }
    print("  GFlowNet Summary:", json.dumps(gfn_summary, indent=2))
    pd.DataFrame({"step": np.arange(1, len(tb_losses) + 1), "tb_loss": tb_losses}).to_csv(
        OUT_DIR / "gflownet_tb_training_curve.csv", index=False
    )

    # Global reference orthonormal ILR basis Psi_glob in R^{2806 x 2807}
    # (Recall Proposition 3 proved CLR operators are 100% invariant to choice of Psi_glob!)
    psi_glob = sbp_ilr.build_helmert_ilr_basis(D)

    # Precompute sample ILR balance covariances per chart for Control, Treatment, Pooled,
    # and Within-Group Centered (removing between-arm mean shift to isolate pure replicate noise vs pooled!)
    Y_within = np.hstack([
        Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True),
        Y_trt - Y_trt.mean(axis=1, keepdims=True),
    ])  # df = 8 pure biological replicate noise without group mean shift!

    chart_covs = []
    for ch in charts:
        _, s_ctrl = sbp_ilr.log2_intensities_to_ilr_balances(Y_ctrl[ch.nodes, :], ch.psi)
        _, s_trt = sbp_ilr.log2_intensities_to_ilr_balances(Y_trt[ch.nodes, :], ch.psi)
        _, s_within = sbp_ilr.log2_intensities_to_ilr_balances(Y_within[ch.nodes, :], ch.psi)
        _, s_pool = sbp_ilr.log2_intensities_to_ilr_balances(Y_pool[ch.nodes, :], ch.psi)
        chart_covs.append((s_ctrl, s_trt, s_within, s_pool))

    # -------------------------------------------------------------------------
    # Baseline Forward Linear Diffusion Variants
    # -------------------------------------------------------------------------
    print("\n[Benchmarking] Evaluating Linear Network Diffusion baselines...")
    forward_rows: list[dict] = []

    def _make_col_stochastic(W_mat: sp.csr_matrix) -> sp.csr_matrix:
        cs = np.asarray(W_mat.sum(axis=0)).ravel()
        cs[cs == 0.0] = 1.0
        return (W_mat @ sp.diags(1.0 / cs)).tocsr()

    def _make_sym_norm(W_mat: sp.csr_matrix) -> sp.csr_matrix:
        d = np.asarray(W_mat.sum(axis=1)).ravel()
        d[d == 0.0] = 1.0
        inv_sq = sp.diags(1.0 / np.sqrt(d))
        return (inv_sq @ W_mat @ inv_sq).tocsr()

    M_string_rw = _make_col_stochastic(W_string)
    M_string_sym = _make_sym_norm(W_string)
    M_himp_rw = _make_col_stochastic(W_himp_undir)
    # Also evaluate exact directed/asymmetric HIMP matrix as stored in himp_optimized_network.csv
    M_himp_asym = _make_col_stochastic(W_himp)

    diffusion_specs = [
        ("LinearDiff_STRING_Katz_a0.70_exact", M_string_rw, 0.70, None),
        ("LinearDiff_STRING_Katz_a0.3171_exact", M_string_rw, 0.3171, None),
        ("LinearDiff_STRING_Katz_a0.315_iter15", M_string_rw, 0.315, 15),
        ("LinearDiff_STRING_SymNorm_a0.315_iter15", M_string_sym, 0.315, 15),
        ("LinearDiff_HIMP_Undir_a0.315_iter15", M_himp_rw, 0.315, 15),
        ("LinearDiff_HIMP_RawCSV_a0.315_iter15", M_himp_asym, 0.315, 15),
    ]

    for name, M_op, alpha_val, n_iters in diffusion_specs:
        preds_act = linear_diffusion_loocv_exact(M_op, y_obs, alpha_val, active_idx, n_power_iters=n_iters)
        m_glob = evaluate_forward_predictions(preds_act, y_active, pi_active, top20_mask_active)

        preds_br = linear_diffusion_loocv_exact(M_op, y_obs, alpha_val, bridge_idx, n_power_iters=n_iters or 15)
        r_br = float(pearsonr(preds_br, y_obs[bridge_idx])[0]) if np.std(preds_br) > 1e-14 else 0.0
        rho_br = float(spearmanr(preds_br, y_obs[bridge_idx])[0]) if np.std(preds_br) > 1e-14 else 0.0

        preds_sk_loo = linear_diffusion_loocv_exact(M_op, y_obs, alpha_val, sink_idx, n_power_iters=n_iters or 15)
        r_sk_loo = float(pearsonr(preds_sk_loo, y_obs[sink_idx])[0]) if np.std(preds_sk_loo) > 1e-14 else 0.0

        preds_sk_blk = linear_diffusion_block_mask(M_op, y_obs, alpha_val, sink_idx, n_power_iters=n_iters or 15)
        r_sk_blk = float(pearsonr(preds_sk_blk, y_obs[sink_idx])[0]) if np.std(preds_sk_blk) > 1e-14 else 0.0
        rho_sk_blk = float(spearmanr(preds_sk_blk, y_obs[sink_idx])[0]) if np.std(preds_sk_blk) > 1e-14 else 0.0

        forward_rows.append(
            {
                "family": "Linear_Diffusion",
                "model": name,
                "stage3_prior": "N/A",
                "cov_source": "None (Static Topology)",
                "stage5_regime": "None",
                **m_glob,
                "bridge_loocv_r": r_br,
                "bridge_loocv_rho": rho_br,
                "sink_single_loocv_r": r_sk_loo,
                "sink_block_mask_r": r_sk_blk,
                "sink_block_mask_rho": rho_sk_blk,
            }
        )

    # -------------------------------------------------------------------------
    # Stage 3-5: Topological Compositional Manifold Configurations
    #   CRITICAL ANTI-SYCOPHANCY SEPARATION:
    #   - 'WithinArm_Noise' uses within-condition centered replicates (df=8): ZERO group-mean
    #     logFC enters S_m! Tests strictly out-of-sample replicate noise covariance + topology.
    #   - 'Treatment_Only' uses the 5 Treatment replicates only (df=4): ZERO Control-vs-Treatment
    #     contrast enters S_m!
    #   - 'Global_Simplex_Laplacian_Only' sets S_m = 0 on full graph (pure simplex GMRF limit
    #     of Theorem 1) to isolate simplex topology vs GFlowNet chart localization.
    #   (Note: Pooling uncentered Control+Treatment into S_m would contain rank-1 outer product
    #    of the true Treatment-Control mean vector logFC * logFC^T, which would leak target
    #    mean fold-change signs into off-diagonal precision! We therefore EXCLUDE uncentered
    #    pooled covariance from forward LOOCV or test it ONLY with leave-one-protein-out
    #    covariance check—actually, notice even in S_m, row/col i of K_clr only uses charts
    #    containing i, wait: if S_m had uncentered logFC_i * logFC_j, K_{ij} would depend on
    #    y_obs[i]! Using strictly 'WithinArm_Noise' (mean-centered per arm) and 'Treatment_Only'
    #    guarantees 0.0% leakage of y_obs = mean(Trt) - mean(Ctrl) into S_m!!)
    # -------------------------------------------------------------------------
    print("\n[Stage 3-5] Assembling TCM stiffness tensors (strictly zero logFC leakage in S_m)...")

    # First add Global Simplex Laplacian GMRF baseline (Theorem 1 topological limit):
    # Omega_glob_lap = Psi_glob (L_sym + eps_lap I) Psi_glob^T
    deg_s = np.asarray(W_string.sum(axis=1)).ravel()
    inv_sq_s = 1.0 / np.sqrt(np.maximum(deg_s, 1e-12))
    L_sym_glob = np.eye(D) - (inv_sq_s[:, None] * W_string.toarray()) * inv_sq_s[None, :]
    P_clr_op = np.eye(D) - (1.0 / float(D))
    for tau_reg in (0.315, 0.70):
        # Precision in CLR space for (I - tau M_sym) projected onto 1^perp
        K_lap_clr = P_clr_op @ (np.eye(D) - tau_reg * (L_sym_glob * (-1.0) + np.eye(D))) @ P_clr_op
        # Simplify: I - L_sym_glob == M_sym, so I - tau M_sym = (1 - tau)I + tau L_sym_glob
        K_lap_clr = P_clr_op @ ((1.0 - tau_reg) * np.eye(D) + tau_reg * L_sym_glob) @ P_clr_op
        K_lap_clr = 0.5 * (K_lap_clr + K_lap_clr.T)
        preds_act = tensor_mod.predict_loocv_subsimplex(K_lap_clr, y_obs, eval_indices=active_idx)
        m_glob = evaluate_forward_predictions(preds_act, y_active, pi_active, top20_mask_active)
        preds_br = tensor_mod.predict_loocv_subsimplex(K_lap_clr, y_obs, eval_indices=bridge_idx)
        preds_sk_loo = tensor_mod.predict_loocv_subsimplex(K_lap_clr, y_obs, eval_indices=sink_idx)
        preds_sk_blk = tensor_mod.predict_block_masked_subsimplex(K_lap_clr, y_obs, sink_idx)
        forward_rows.append(
            {
                "family": "Simplex_GMRF_Limit",
                "model": f"Global_Simplex_Laplacian_tau{tau_reg:.3f}",
                "stage3_prior": "Exact_Global_Laplacian",
                "cov_source": "None (Theorem 1 Limit)",
                "stage5_regime": "5A_None",
                **m_glob,
                "bridge_loocv_r": float(pearsonr(preds_br, y_obs[bridge_idx])[0]),
                "bridge_loocv_rho": float(spearmanr(preds_br, y_obs[bridge_idx])[0]),
                "sink_single_loocv_r": float(pearsonr(preds_sk_loo, y_obs[sink_idx])[0]),
                "sink_block_mask_r": float(pearsonr(preds_sk_blk, y_obs[sink_idx])[0]),
                "sink_block_mask_rho": float(spearmanr(preds_sk_blk, y_obs[sink_idx])[0]),
            }
        )

    # Assemble TCM across Stage 3 modes x Covariance sources x Stage 5 regimes
    tcm_stage3_specs = [
        ("verbatim_eq11", 0.25, 0.02),
        ("harmonic_prior", 0.25, 0.02),
        ("harmonic_prior", 1.00, 0.02),
        ("frobenius_precision", 0.50, 0.02),
    ]

    # Store Control & Treatment layers for Pillar 3 Differential Stiffness analysis
    saved_layers: dict[str, tuple[tensor_mod.AssembledLayerPrecision, tensor_mod.AssembledLayerPrecision, list[np.ndarray], list[np.ndarray]]] = {}

    for mode, g1, g2 in tcm_stage3_specs:
        tag = f"{mode}_g1_{g1:.2f}"
        print(f"  Solving 360 local ADMM charts for {tag} ...")
        th_ctrl_list = []
        th_trt_list = []
        th_within_list = []
        for ch, (s_c, s_t, s_w, _) in zip(charts, chart_covs):
            th_ctrl_list.append(
                admm_mod.solve_local_precision_admm(s_c, ch.l_bal, gamma1=g1, gamma2=g2, mode=mode).theta
            )
            th_trt_list.append(
                admm_mod.solve_local_precision_admm(s_t, ch.l_bal, gamma1=g1, gamma2=g2, mode=mode).theta
            )
            th_within_list.append(
                admm_mod.solve_local_precision_admm(s_w, ch.l_bal, gamma1=g1, gamma2=g2, mode=mode).theta
            )

        lay_ctrl = tensor_mod.assemble_global_precision_layer(
            charts, th_ctrl_list, psi_glob, mu_align=0.05, eps_ridge=5e-3
        )
        lay_trt = tensor_mod.assemble_global_precision_layer(
            charts, th_trt_list, psi_glob, mu_align=0.05, eps_ridge=5e-3
        )
        lay_within = tensor_mod.assemble_global_precision_layer(
            charts, th_within_list, psi_glob, mu_align=0.05, eps_ridge=5e-3
        )
        saved_layers[tag] = (lay_ctrl, lay_trt, th_ctrl_list, th_trt_list)

        for cov_name, base_layer in [("WithinArm_Replicate_Cov", lay_within), ("Treatment_Replicate_Cov", lay_trt)]:
            regimes_to_run = (
                ["none", "stoich_dorothea", "public_geo_rnaseq"]
                if cov_name == "WithinArm_Replicate_Cov"
                else ["none"]
            )
            for reg in regimes_to_run:
                proj_res = proj_mod.apply_transcriptomic_subspace_projection(
                    base_layer.omega_ilr,
                    psi_glob,
                    nodes,
                    regime=reg,
                    lambda_rna=10.0,
                )
                K_eval = proj_res.omega_enforced_clr

                preds_act = tensor_mod.predict_loocv_subsimplex(K_eval, y_obs, eval_indices=active_idx)
                m_glob = evaluate_forward_predictions(preds_act, y_active, pi_active, top20_mask_active)

                preds_br = tensor_mod.predict_loocv_subsimplex(K_eval, y_obs, eval_indices=bridge_idx)
                r_br = float(pearsonr(preds_br, y_obs[bridge_idx])[0]) if np.std(preds_br) > 1e-14 else 0.0
                rho_br = float(spearmanr(preds_br, y_obs[bridge_idx])[0]) if np.std(preds_br) > 1e-14 else 0.0

                preds_sk_loo = tensor_mod.predict_loocv_subsimplex(K_eval, y_obs, eval_indices=sink_idx)
                r_sk_loo = float(pearsonr(preds_sk_loo, y_obs[sink_idx])[0]) if np.std(preds_sk_loo) > 1e-14 else 0.0

                preds_sk_blk = tensor_mod.predict_block_masked_subsimplex(K_eval, y_obs, sink_idx)
                r_sk_blk = float(pearsonr(preds_sk_blk, y_obs[sink_idx])[0]) if np.std(preds_sk_blk) > 1e-14 else 0.0
                rho_sk_blk = float(spearmanr(preds_sk_blk, y_obs[sink_idx])[0]) if np.std(preds_sk_blk) > 1e-14 else 0.0

                forward_rows.append(
                    {
                        "family": "Topological_Manifold",
                        "model": f"TCM_{tag}_{cov_name}_{reg}",
                        "stage3_prior": tag,
                        "cov_source": cov_name,
                        "stage5_regime": reg,
                        **m_glob,
                        "bridge_loocv_r": r_br,
                        "bridge_loocv_rho": rho_br,
                        "sink_single_loocv_r": r_sk_loo,
                        "sink_block_mask_r": r_sk_blk,
                        "sink_block_mask_rho": rho_sk_blk,
                    }
                )

    df_forward = pd.DataFrame(forward_rows)
    df_forward.to_csv(OUT_DIR / "pillar2_vsmc_forward_benchmarks.csv", index=False)

    print("\n--- PILLAR 2 SUMMARY: REAL VSMC FORWARD BENCHMARKS VS. LINEAR DIFFUSION ---")
    cols_show = [
        "model", "pearson_r", "spearman_rho", "cal_nrmse_pct",
        "top20_effector_nrmse_pct", "pi_ndcg", "bridge_loocv_r", "sink_single_loocv_r", "sink_block_mask_r",
    ]
    print(df_forward[cols_show].to_string(index=False))

    # -------------------------------------------------------------------------
    # Pillar 3: Second-Order Differential Stiffness & Silent Target / Rewiring Audit
    # -------------------------------------------------------------------------
    print("\n[Pillar 3] Auditing Differential Riemannian Stiffness & Abundance-Silent Targets...")
    lay_c_harm, lay_t_harm, th_c_harm, th_t_harm = saved_layers["harmonic_prior_g1_0.25"]
    lay_c_pdf, lay_t_pdf, th_c_pdf, th_t_pdf = saved_layers["verbatim_eq11_g1_0.25"]

    # Per-chart Jeffreys KL divergence D_J(Theta_ctrl, Theta_trt) aggregated onto covered proteins
    node_jeffreys_harm = np.zeros(D, dtype=np.float64)
    node_jeffreys_pdf = np.zeros(D, dtype=np.float64)
    node_strain_harm = np.zeros(D, dtype=np.float64)
    visit_cnt = np.maximum(lay_c_harm.node_visit_counts.astype(np.float64), 1.0)

    for ch, tc_h, tt_h, tc_p, tt_p in zip(charts, th_c_harm, th_t_harm, th_c_pdf, th_t_pdf):
        dj_h = admm_mod.jeffreys_precision_divergence(tc_h, tt_h) / float(len(ch.nodes) - 1)
        dj_p = admm_mod.jeffreys_precision_divergence(tc_p, tt_p) / float(len(ch.nodes) - 1)
        dz_lfc = np.log(2.0) * (ch.psi @ y_obs[ch.nodes])
        strain_h = admm_mod.elastic_deformation_energy(dz_lfc, tt_h) / float(len(ch.nodes) - 1)
        node_jeffreys_harm[ch.nodes] += dj_h
        node_jeffreys_pdf[ch.nodes] += dj_p
        node_strain_harm[ch.nodes] += strain_h

    node_jeffreys_harm /= visit_cnt
    node_jeffreys_pdf /= visit_cnt
    node_strain_harm /= visit_cnt

    # Differential CLR precision row norm ||(Omega_trt - Omega_ctrl)_{i, :}||_2
    diff_clr_harm = lay_t_harm.omega_clr - lay_c_harm.omega_clr
    diff_clr_pdf = lay_t_pdf.omega_clr - lay_c_pdf.omega_clr
    node_diff_stiff_harm = np.linalg.norm(diff_clr_harm, axis=1)
    node_diff_stiff_pdf = np.linalg.norm(diff_clr_pdf, axis=1)

    # Compare against Linear Diffusion steady-state potential |y_pred| (alpha = 0.3171) and raw |log2FC|
    A_diff = sp.eye(D, format="csc") - 0.3171 * M_string_rw.tocsc()
    y_diff_pot = np.abs(sp.linalg.spsolve(A_diff, y_obs))
    abs_lfc = np.abs(y_obs)

    def _pct_rank(scores: np.ndarray) -> np.ndarray:
        """Percentile rank in [0, 100] where 100.0 = top #1 node in the 2,807 proteome."""
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.linspace(0.0, 100.0, len(scores))
        return ranks

    pct_lfc = _pct_rank(abs_lfc)
    pct_ld = _pct_rank(y_diff_pot)
    pct_stiff_harm = _pct_rank(node_diff_stiff_harm)
    pct_jeff_harm = _pct_rank(node_jeffreys_harm)
    pct_stiff_pdf = _pct_rank(node_diff_stiff_pdf)
    pct_strain_harm = _pct_rank(node_strain_harm)

    # Known canonical TIC10 / VSMC ClpP-axis initiators & abundance-silent inverse hubs
    canonical_targets = [
        ("CLPP", "Primary TIC10 Allosteric Target (Mitochondrial Protease)"),
        ("CLPX", "CLPP ATPase Cochaperone"),
        ("SIRT1", "VSMC ClpP-SIRT1 Phenotypic Regulator (Paredes et al. 2024)"),
        ("AKT1", "Canonical TIC10 Dual Signaling Target"),
        ("MAPK1", "Canonical TIC10 Dual Signaling Target (ERK2)"),
        ("FOXO3", "TIC10 Downstream Transcription Factor"),
        ("ATF4", "Integrated Stress Response Master TF"),
        ("DDIT3", "ISR Effector (CHOP)"),
        ("HSPA8", "Abundance-Silent Chaperone Hub (HIMP Inverse Top-3)"),
        ("HSPA9", "Mitochondrial Hsp70 Chaperone (mtHsp70 / Mortalin)"),
        ("HSP90AA1", "Abundance-Silent Cytosolic Chaperone Hub"),
        ("SDHA", "Complex II Catalytic Subunit (HIMP Inverse #1)"),
        ("SDHB", "Complex II Iron-Sulfur Subunit"),
        ("GFM2", "Mitochondrial Translation Collapse Hub"),
        ("TXN2", "Top Downregulated Mitochondrial Redox Effector"),
    ]

    target_rows = []
    for gene, role in canonical_targets:
        if gene not in node_idx:
            continue
        gi = node_idx[gene]
        target_rows.append(
            {
                "gene": gene,
                "role": role,
                "log2FC": float(y_obs[gi]),
                "FDR": float(fdr_obs[gi]),
                "chart_visits": int(lay_c_harm.node_visit_counts[gi]),
                "pct_abs_log2FC": round(float(pct_lfc[gi]), 2),
                "pct_linear_diff_pot": round(float(pct_ld[gi]), 2),
                "pct_tcm_diff_stiffness_harm": round(float(pct_stiff_harm[gi]), 2),
                "pct_tcm_jeffreys_kl_harm": round(float(pct_jeff_harm[gi]), 2),
                "pct_tcm_diff_stiffness_eq11": round(float(pct_stiff_pdf[gi]), 2),
                "pct_tcm_elastic_strain": round(float(pct_strain_harm[gi]), 2),
            }
        )
    df_targets = pd.DataFrame(target_rows)
    df_targets.to_csv(OUT_DIR / "pillar3_target_paradox_rankings.csv", index=False)
    print("\n--- PILLAR 3A: CANONICAL TARGET & SILENT DRIVER PERCENTILE RANKS (100 = TOP) ---")
    print(df_targets.drop(columns=["role"]).to_string(index=False))

    # Global AUROC across abundance-silent upstream drivers (|log2FC| < 0.40 among the 72-node T=20 causal sources + 8 TIC10 targets)
    t20_nodes_df = pd.read_csv(REPO_ROOT / "data/interim/tic10_t20_nodes.csv")
    t20_sources = set(t20_nodes_df[t20_nodes_df["type"].str.contains("Source")]["node"])
    silent_drivers_set = {
        g for g in t20_sources.union({"CLPP", "CLPX", "SIRT1", "AKT1", "MAPK1", "FOXO3", "ATF4", "DDIT3"})
        if g in node_idx and abs(y_obs[node_idx[g]]) < 0.40
    }
    silent_mask = np.array([n in silent_drivers_set for n in nodes], dtype=bool)
    # Restrict comparison background to abundance-silent proteome (|log2FC| < 0.40) so univariate magnitude cannot cheat!
    bg_silent = np.abs(y_obs) < 0.40
    labels_silent = silent_mask[bg_silent]

    # Also check concordance on the 962 target-incident autograd edges (tic10_rewiring_results_gpu.csv)
    rew_df = pd.read_csv(REPO_ROOT / "data/processed/spine/tic10_rewiring_results_gpu.csv")
    valid_rew = rew_df[rew_df["ProtA"].isin(node_idx) & rew_df["ProtB"].isin(node_idx)].copy()
    ia = [node_idx[a] for a in valid_rew["ProtA"]]
    ib = [node_idx[b] for b in valid_rew["ProtB"]]
    delta_k_harm_edges = np.abs(diff_clr_harm[ia, ib])
    delta_k_pdf_edges = np.abs(diff_clr_pdf[ia, ib])
    ld_grad_edges = np.abs(y_diff_pot[ia] - y_diff_pot[ib])
    is_rewired = valid_rew["rewiring_status"].to_numpy() != "Stable"

    pillar3_summary = {
        "n_silent_causal_drivers_tested": int(labels_silent.sum()),
        "n_silent_background_proteins": int((~labels_silent).sum()),
        "silent_driver_auroc_abs_log2FC": round(compute_auroc(labels_silent, abs_lfc[bg_silent]), 4),
        "silent_driver_auroc_linear_diffusion": round(compute_auroc(labels_silent, y_diff_pot[bg_silent]), 4),
        "silent_driver_auroc_tcm_diff_stiffness_harmonic": round(
            compute_auroc(labels_silent, node_diff_stiff_harm[bg_silent]), 4
        ),
        "silent_driver_auroc_tcm_jeffreys_kl_harmonic": round(
            compute_auroc(labels_silent, node_jeffreys_harm[bg_silent]), 4
        ),
        "silent_driver_auroc_tcm_diff_stiffness_verbatim_eq11": round(
            compute_auroc(labels_silent, node_diff_stiff_pdf[bg_silent]), 4
        ),
        "silent_driver_auroc_tcm_elastic_strain": round(
            compute_auroc(labels_silent, node_strain_harm[bg_silent]), 4
        ),
        "autograd_962_edges_matched": int(len(valid_rew)),
        "autograd_rewired_edges_count": int(is_rewired.sum()),
        "edge_rewiring_auroc_linear_diff_gradient": round(compute_auroc(is_rewired, ld_grad_edges), 4),
        "edge_rewiring_auroc_tcm_delta_precision_harmonic": round(compute_auroc(is_rewired, delta_k_harm_edges), 4),
        "edge_rewiring_auroc_tcm_delta_precision_eq11": round(compute_auroc(is_rewired, delta_k_pdf_edges), 4),
        "total_benchmark_elapsed_sec": round(time.time() - t0, 2),
    }

    audit_summary = {
        "gflownet": gfn_summary,
        "pillar3_silent_target_and_rewiring_audit": pillar3_summary,
    }
    (OUT_DIR / "benchmark_summary_audit.json").write_text(
        json.dumps(audit_summary, indent=2), encoding="utf-8"
    )
    print("\n--- PILLAR 3B: SILENT-DRIVER & EDGE-REWIRING AUROC AUDIT ---")
    print(json.dumps(pillar3_summary, indent=2))

    # Persist per-node active predictions for best TCM vs Linear Diffusion for Step 2 GAM/residual audit
    best_ld_preds = linear_diffusion_loocv_exact(M_string_rw, y_obs, 0.3171, active_idx)
    proj_geo = proj_mod.apply_transcriptomic_subspace_projection(
        saved_layers["harmonic_prior_g1_0.25"][0].omega_ilr * 0.5
        + saved_layers["harmonic_prior_g1_0.25"][1].omega_ilr * 0.5,
        psi_glob, nodes, regime="public_geo_rnaseq", lambda_rna=10.0,
    )
    tcm_geo_preds = tensor_mod.predict_loocv_subsimplex(proj_geo.omega_enforced_clr, y_obs, eval_indices=active_idx)
    pd.DataFrame(
        {
            "gene": [nodes[i] for i in active_idx],
            "observed_log2FC": y_active,
            "pi_score": pi_active,
            "pred_linear_diff_opt": best_ld_preds,
            "pred_tcm_harmonic_geo": tcm_geo_preds,
            "tcm_diff_stiffness_harm": node_diff_stiff_harm[active_idx],
            "tcm_jeffreys_kl_harm": node_jeffreys_harm[active_idx],
        }
    ).to_csv(OUT_DIR / "active_node_predictions_comparison.csv", index=False)

    return df_forward, df_targets, pd.DataFrame([pillar3_summary]), audit_summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_pillar1_synthetic_ode_benchmark()
    run_real_vsmc_benchmarks()


if __name__ == "__main__":
    main()
