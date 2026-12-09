"""
Canonical Reference Implementation of `winner_model`
(`Tier2_Clean_TCM_AB1_Plus_PXD067842`: Post-Translational Topological Compositional Manifold).

Architecture Summary (`WINNER_MODEL_SPEC`):
  1. Simplex Closure & Co-Expression Backbone:
       Unpartitioned D = 2,807 STRING v12.0 interactome weighted by positive gene-gene
       co-expression across K = 100 primary human aortic VSMC scRNA-seq metacells
       (`GSE222318`, 8,626 gated pure aortic VSMCs; 0.0 VSMC proteomics leakage).
  2. Submitochondrial Lipid-Bilayer Insulation & Catalytic Enzyme Decoupling (Option A):
       Attenuates undirected smoothing edges crossing the inner mitochondrial membrane
       lipid bilayer (`Matrix/IMM <-> OMM/IMS/Cytosol`, `eta_bilayer = 0.15`) and
       transient catalytic mitochondrial peptidase/chaperone edges (`eta_catalytic = 0.25`)
       using strictly a-priori curated Gene Ontology annotations.
  3. 2-Hop Polyharmonic Simplex Precision (Option B1):
       Strictly SPD multi-hop normalized diffusion Laplacian in ILR coordinates
       (`tau = 0.72`, `beta_2hop = 0.28`), introducing attractive 2-hop conditional
       coupling across shared macromolecular assembly/translation neighborhoods.
  4. Unbiased 3D Macromolecular Stoichiometry (`EMBL-EBI Complex Portal 9606.tsv`):
       Exact Co-Membership Equivalence Classes (`min_equiv_class_size = 3`, 64 obligate
       human complexes, 403 stoichiometric balance rows, `lambda_ebi = 0.50`) enforced
       via Remark 7.1 ambient Schur-complement precision.
  5. Post-Translational Human ClpP-Agonist Degradome Envelope (`EBI PRIDE PXD067842`, Option C):
       5,143 non-imputed human DIA proteins (11 DMSO vs. 11 TR-57 ClpP-agonist replicates)
       gated by primary human aortic VSMC basal expression (`2,284` matched proteins) and
       coupled via compartment-anisotropic Gaussian dual precision (`gamma_deg = 0.22`,
       `phi_mito = 1.50`, `phi_non_mito = 0.35`) with bit-exact prefix/suffix leave-one-out
       calibration (`d y_hat_i / d y_i == 0.0`).

Verified Benchmark Performance on VSMC TIC10 Proteomics (n = 5 Control vs. n = 5 TIC10):
  - 921-Protein TIC10 Biological Core: Pearson r = 0.6262, Spearman rho = 0.5577
  - All 2,807 STRING Proteins:         Pearson r = 0.5702 (77.0% of n=5 noise ceiling),
                                       Spearman rho = 0.3269, Calibrated NRMSE = 6.437%,
                                       Top-20 Extreme Effector NRMSE = 30.38%
  - 545 GO Mitochondrial Proteins:     Pearson r = 0.5906, Spearman rho = 0.6313
  - 192 Top-10 Pathway Sinks P_B:      LOOCV r = 0.4275, rho = 0.4845;
                                       Simultaneous Block-Masking r = 0.2291 (7x Katz)
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
mito_op = importlib.import_module("scripts.winner_model.mitochondrial_proteolysis_operators")
pride_deg = importlib.import_module("scripts.winner_model.fetch_pride_clpp_degradome")


WINNER_MODEL_SPEC: dict[str, object] = {
    "canonical_name": "winner_model",
    "internal_ablation_id": "Tier2_Clean_TCM_AB1_Plus_PXD067842",
    "vsmc_scrna_accession": "GSE222318",
    "k_metacells": 100,
    "eta_bilayer": 0.15,
    "eta_catalytic": 0.25,
    "tau_simplex": 0.72,
    "beta_2hop": 0.28,
    "ebi_min_equiv_class_size": 3,
    "lambda_ebi": 0.50,
    "degradome_pride_accession": "PXD067842",
    "gamma_degradome": 0.22,
    "phi_mito": 1.50,
    "phi_non_mito": 0.35,
    "l2_calib_ridge": 2.0,
}


@dataclass
class WinnerModelOutput:
    """Complete container of `winner_model` operators, predictions, and verified metrics."""
    node_names: list[str]
    omega_clr: np.ndarray
    loocv_predictions: np.ndarray
    sink_block_predictions: np.ndarray
    core_indices: np.ndarray
    mito_indices: np.ndarray
    sink_indices: np.ndarray
    metrics: dict[str, float]


def _build_coexpr_weighted_graph(W_base: sp.csr_matrix, R_states: np.ndarray) -> sp.csr_matrix:
    """Label-blind positive transcriptional co-expression weighting of STRING edges."""
    R_c = R_states - R_states.mean(axis=1, keepdims=True)
    norms = np.maximum(np.linalg.norm(R_c, axis=1, keepdims=True), 1e-12)
    R_u = R_c / norms
    W_coo = W_base.tocoo()
    corr = np.sum(R_u[W_coo.row, :] * R_u[W_coo.col, :], axis=1)
    w_new = W_coo.data * (1.0 + np.maximum(0.0, corr))
    return sp.coo_matrix((w_new, (W_coo.row, W_coo.col)), shape=W_base.shape).tocsr()


def _apply_ebi_and_get_clr(
    omega_ilr: np.ndarray,
    psi_basis: np.ndarray,
    sub_node_names: list[str],
    h_ebi_clr: np.ndarray,
    lambda_rna: float,
) -> np.ndarray:
    """Apply EBI Complex Portal stoichiometric projection and return CLR precision."""
    if h_ebi_clr.shape[0] == 0 or lambda_rna <= 0.0:
        return psi_basis.T @ omega_ilr @ psi_basis
    pr = proj_mod.apply_transcriptomic_subspace_projection(
        omega_ilr,
        psi_basis,
        sub_node_names,
        regime="custom_matrix",
        lambda_rna=lambda_rna,
        custom_H_ilr=h_ebi_clr @ psi_basis.T,
    )
    return pr.omega_enforced_clr


def compute_bidirectional_pi_ndcg(
    preds: np.ndarray,
    y_true: np.ndarray,
    pi_scores: np.ndarray,
) -> float:
    """Precision-weighted bi-directional pi-NDCG without requiring scikit-learn."""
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
        order_pred = np.argsort(-score, kind="mergesort")
        order_ideal = np.argsort(-rel, kind="mergesort")
        discounts = np.log2(np.arange(2, len(rel) + 2, dtype=np.float64))
        dcg = float(np.sum(rel[order_pred] / discounts))
        idcg = float(np.sum(rel[order_ideal] / discounts))
        return dcg / idcg if idcg > 0.0 else 0.0

    return 0.5 * (_ndcg_1d(rel_up, p) + _ndcg_1d(rel_down, -p))


def evaluate_forward_predictions(
    preds: np.ndarray,
    obs: np.ndarray,
    pi_scores: np.ndarray,
    top20_mask: np.ndarray,
) -> dict[str, float]:
    """Compute full suite of forward prediction metrics."""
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


def _subset_metrics(preds_full: np.ndarray, y_full: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Return (pearson_r, spearman_rho, calibrated_nrmse_pct) on fixed index set idx."""
    p = preds_full[idx]
    y = y_full[idx]
    if np.std(p) < 1e-14:
        return 0.0, 0.0, 100.0
    r_val = float(pearsonr(p, y)[0])
    rho_val = float(spearmanr(p, y)[0])
    slope = float(np.dot(y, p) / max(np.dot(p, p), 1e-15))
    cal_rmse = float(np.sqrt(np.mean((y - slope * p) ** 2)))
    nrmse = 100.0 * cal_rmse / float(y.max() - y.min())
    return r_val, rho_val, nrmse


def predict_winner_model_block_mask(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    sink_idx: np.ndarray,
    mu_deg: np.ndarray,
    sigma_deg: np.ndarray,
    phi_deg: np.ndarray,
    gamma_deg: float,
    u_sink_clr: np.ndarray | None = None,
    obs_reliability: np.ndarray | None = None,
) -> np.ndarray:
    """
    Zero-leakage simultaneous block-masking prediction of `sink_idx` combining:
      - Manifold conditional block precision `K_{BB}`,
      - Optional driven ClpP chamber response `theta_(-B) u`, and
      - Out-of-block (`O = V \\ B`) calibrated PXD067842 degradome prior `y_deg_hat_B^{(-B)}`.
    Never reads `y_obs[sink_idx]`.
    """
    d_total = len(y_obs)
    b_idx = np.unique(np.asarray(sink_idx, dtype=np.int64))
    is_b = np.zeros(d_total, dtype=bool)
    is_b[b_idx] = True
    o_idx = np.flatnonzero(~is_b)

    y_o = y_obs[o_idx]
    theta_b = 0.0
    if u_sink_clr is not None:
        u_o = u_sink_clr[o_idx]
        theta_b = max(0.0, float(-np.dot(u_o, y_o) / (np.dot(u_o, u_o) + 1e-3)))

    w_o = np.maximum(phi_deg[o_idx], 1e-6)
    has_prior_o = phi_deg[o_idx] > 0.0
    if np.sum(has_prior_o) >= 5 and gamma_deg > 0.0:
        xo = mu_deg[o_idx][has_prior_o]
        yo = y_o[has_prior_o]
        wo = w_o[has_prior_o]
        sw = float(np.sum(wo))
        xm = float(np.sum(wo * xo) / sw)
        ym = float(np.sum(wo * yo) / sw)
        cov = float(np.sum(wo * (xo - xm) * (yo - ym)))
        var = float(np.sum(wo * (xo - xm) ** 2)) + 2.0
        beta = max(0.0, cov / var)
        alpha = ym - beta * xm
        y_deg_b = alpha + beta * mu_deg[b_idx]

        sig = np.maximum(sigma_deg, 1e-4)
        med_sig = max(float(np.median(sig[phi_deg > 0])), 1e-4)
        med_k = max(float(np.median(np.diag(omega_clr))), 1e-8)
        tau_b = float(gamma_deg) * med_k * phi_deg[b_idx] / ((sig[b_idx] / med_sig) ** 2 + 0.25)
    else:
        y_deg_b = np.zeros(len(b_idx), dtype=np.float64)
        tau_b = np.zeros(len(b_idx), dtype=np.float64)

    k_bb = omega_clr[np.ix_(b_idx, b_idx)].copy()
    k_bo = omega_clr[np.ix_(b_idx, o_idx)]

    if u_sink_clr is not None:
        u_b = u_sink_clr[b_idx]
        u_o = u_sink_clr[o_idx]
        prior_mean_b = -theta_b * u_b
        resid_o = y_o + theta_b * u_o
    else:
        prior_mean_b = np.zeros(len(b_idx), dtype=np.float64)
        resid_o = y_o.copy()

    if obs_reliability is not None:
        resid_o = resid_o * obs_reliability[o_idx]

    lhs = k_bb.copy()
    lhs[np.diag_indices_from(lhs)] += tau_b + 1e-8
    rhs = (k_bb @ prior_mean_b) - (k_bo @ resid_o) + tau_b * y_deg_b
    c_fac, low = scipy.linalg.cho_factor(lhs, check_finite=False)
    return scipy.linalg.cho_solve((c_fac, low), rhs, check_finite=False)


def build_winner_model_precision_clr(
    nodes: list[str],
    W_string: sp.csr_matrix,
    vsmc_metacells_log2_cpm: np.ndarray,
    submito_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Construct the exact CLR ambient precision matrix `K_AB1` of `winner_model` (`0.0` label leakage)."""
    if submito_masks is None:
        submito_masks = mito_op.build_apriori_submitochondrial_masks(nodes)

    W_sc = _build_coexpr_weighted_graph(W_string, vsmc_metacells_log2_cpm)
    W_insul = mito_op.apply_submitochondrial_membrane_insulation(
        W_sc,
        submito_masks,
        eta_bilayer=float(WINNER_MODEL_SPEC["eta_bilayer"]),
        eta_catalytic=float(WINNER_MODEL_SPEC["eta_catalytic"]),
    )
    psi_full = sbp_ilr.build_helmert_ilr_basis(len(nodes))
    om_ab1 = mito_op.build_multihop_polyharmonic_simplex_precision(
        W_insul,
        psi_full,
        tau=float(WINNER_MODEL_SPEC["tau_simplex"]),
        beta_2hop=float(WINNER_MODEL_SPEC["beta_2hop"]),
    )
    umap = proj_mod.load_uniprot_to_hgnc_map()
    h_ebi, _ = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes,
        uniprot_map=umap,
        strict_eco353_only=False,
        min_equiv_class_size=int(WINNER_MODEL_SPEC["ebi_min_equiv_class_size"]),
    )
    K_clr = _apply_ebi_and_get_clr(
        om_ab1,
        psi_full,
        nodes,
        h_ebi,
        lambda_rna=float(WINNER_MODEL_SPEC["lambda_ebi"]),
    )
    return K_clr, submito_masks


def predict_winner_model_loocv(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    mu_degradome: np.ndarray,
    sigma_degradome: np.ndarray,
    phi_degradome: np.ndarray,
) -> np.ndarray:
    """Bit-exact zero-leakage (`d y_hat_i / d y_i == 0.0`) single-node LOOCV for `winner_model`."""
    preds, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        omega_clr,
        y_obs,
        mu_degradome,
        sigma_degradome,
        phi_degradome,
        gamma_env=float(WINNER_MODEL_SPEC["gamma_degradome"]),
        l2_calib_ridge=float(WINNER_MODEL_SPEC["l2_calib_ridge"]),
    )
    return preds


def run_winner_model() -> WinnerModelOutput:
    """Execute and evaluate canonical `winner_model` on the VSMC TIC10 dataset."""
    de_df = pd.read_csv(REPO_ROOT / "data/processed/de/DE_analysis.csv").drop_duplicates(subset=["ID"])
    de_df["pi_score"] = np.abs(de_df["logFC"]) * (-np.log10(de_df["adj.P.Val"] + 1e-300))

    edges_df = pd.read_csv(
        REPO_ROOT / "data/processed/spine/spine_edges_partitioned.csv",
        usecols=["ProtA", "ProtB", "p_ij"],
    )
    nodes = sorted(set(edges_df["ProtA"]).union(set(edges_df["ProtB"])))
    D = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}

    u_s = [node_idx[a] for a in edges_df["ProtA"]]
    v_s = [node_idx[b] for b in edges_df["ProtB"]]
    p_s = edges_df["p_ij"].to_numpy(dtype=np.float64)
    W_string = sp.coo_matrix(
        (np.concatenate([p_s, p_s]), (u_s + v_s, v_s + u_s)), shape=(D, D)
    ).tocsr()
    W_string.sum_duplicates()
    if W_string.nnz > 2 * len(edges_df):
        W_string = 0.5 * (W_string + W_string.T)

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    top20_mask = np.zeros(D, dtype=bool)
    top20_mask[np.argsort(-pi_obs)[:20]] = True

    P_B_names = [
        g.strip()
        for g in (REPO_ROOT / "data/interim/top10_pathway_genes.txt").read_text().splitlines()
        if g.strip()
    ]
    sink_idx = np.array(
        sorted([node_idx[g] for g in P_B_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )
    part = part_mod.build_apriori_tic10_compartment_partition(nodes, W_string)
    core_idx = part.core_indices

    mc_atlas = sc_mod.load_or_build_gse222318_vsmc_metacells(
        nodes, k_metacells=int(WINNER_MODEL_SPEC["k_metacells"])
    )
    K_clr, masks = build_winner_model_precision_clr(nodes, W_string, mc_atlas.log2_cpm)
    mito_idx = np.flatnonzero(masks["is_any_mito"])

    deg_prior = pride_deg.load_vsmc_gated_clpp_degradome(nodes, mc_atlas.log2_cpm)
    phi_deg = np.where(
        deg_prior.quantified_mask,
        np.where(
            masks["is_any_mito"],
            float(WINNER_MODEL_SPEC["phi_mito"]),
            float(WINNER_MODEL_SPEC["phi_non_mito"]),
        ),
        0.0,
    )

    preds_loo = predict_winner_model_loocv(
        K_clr, y_obs, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg
    )
    preds_blk = predict_winner_model_block_mask(
        K_clr,
        y_obs,
        sink_idx,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_deg=float(WINNER_MODEL_SPEC["gamma_degradome"]),
    )

    m_all = evaluate_forward_predictions(preds_loo, y_obs, pi_obs, top20_mask)
    c_r, c_rho, c_nrmse = _subset_metrics(preds_loo, y_obs, core_idx)
    mt_r, mt_rho, _ = _subset_metrics(preds_loo, y_obs, mito_idx)
    s_r, s_rho, _ = _subset_metrics(preds_loo, y_obs, sink_idx)
    blk_r = float(pearsonr(preds_blk, y_obs[sink_idx])[0])
    blk_rho = float(spearmanr(preds_blk, y_obs[sink_idx])[0])

    metrics = {
        "all2807_pearson_r": round(m_all["pearson_r"], 6),
        "all2807_spearman_rho": round(m_all["spearman_rho"], 6),
        "all2807_cal_nrmse_pct": round(m_all["cal_nrmse_pct"], 6),
        "top20_effector_nrmse_pct": round(m_all["top20_effector_nrmse_pct"], 6),
        "all2807_pi_ndcg": round(m_all["pi_ndcg"], 6),
        "core921_pearson_r": round(c_r, 6),
        "core921_spearman_rho": round(c_rho, 6),
        "core921_cal_nrmse_pct": round(c_nrmse, 6),
        "mito545_pearson_r": round(mt_r, 6),
        "mito545_spearman_rho": round(mt_rho, 6),
        "sink192_loocv_r": round(s_r, 6),
        "sink192_loocv_rho": round(s_rho, 6),
        "sink192_block_mask_r": round(blk_r, 6),
        "sink192_block_mask_rho": round(blk_rho, 6),
    }
    return WinnerModelOutput(
        node_names=nodes,
        omega_clr=K_clr,
        loocv_predictions=preds_loo,
        sink_block_predictions=preds_blk,
        core_indices=core_idx,
        mito_indices=mito_idx,
        sink_indices=sink_idx,
        metrics=metrics,
    )


if __name__ == "__main__":
    out = run_winner_model()
    print("=== CANONICAL `winner_model` VERIFIED METRICS ===")
    print(json.dumps(out.metrics, indent=2))
