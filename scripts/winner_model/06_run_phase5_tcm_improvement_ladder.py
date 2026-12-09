"""
Phase 5 Anti-Sycophancy Step 1: Pure Numerical Two-Tier Ablation Ladder (Zero Plotting)
Evaluating All Four Improvements to `TCM_Simplex_Cell2_scRNA_EBI`:

  - Tier 0: Reference Baselines (`LinearDiff OptKatz`, `LinearDiff SymNorm`,
            `Rung 0: TCM_Simplex_Cell2_scRNA_EBI`).
  - Tier 1: Pure Intrinsic Biophysical & Mathematical Upgrades (`0.0` external drug data):
      * `+A`: Submitochondrial Inner-Membrane Lipid-Bilayer Insulation & Catalytic Decoupling
      * `+B1`: Multi-Hop (1-hop + 2-hop) Polyharmonic Simplex Precision
      * `+B2`: Within-Arm MS Replicate Reliability Weighting (`0.0` log2FC leakage)
      * `+B3`: Non-Catalytic Obligate Size-2 Metabolic Heterodimers from EBI `9606.tsv`
      * `+B`: Combined Mathematical Operator Upgrade (`B1 + B2 + B3`)
      * `+D`: Non-Homogeneous Driven Catalytic `CLPP` Chamber Sink Field
      * `+AB` & `+ABD`: Cumulative Pure Intrinsic TCM Ceiling
  - Tier 2: Post-Translational Human ClpP-Agonist Degradome Envelope (`PRIDE PXD067842`):
      * `Standalone PXD067842 Degradome Alone` (vs. Phase 4 Standalone RNA `r = 0.069`)
      * `Fair Controls`: `LinearDiff (OptKatz & SymNorm) + PXD067842`
      * `Rung 0 TCM + PXD067842` (`+C`)
      * `Full TCM + Intrinsic ABD + PXD067842` (`+ABDC`)
"""

from __future__ import annotations

import importlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
bench_mod = importlib.import_module("scripts.winner_model.01_run_numerical_benchmarks")
fact_mod = importlib.import_module("scripts.winner_model.04_run_factorial_partition_scrna")
p4_bench = importlib.import_module("scripts.winner_model.05_run_generative_envelope_benchmark")
mito_op = importlib.import_module("scripts.winner_model.mitochondrial_proteolysis_operators")
pride_deg = importlib.import_module("scripts.winner_model.fetch_pride_clpp_degradome")

OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


def _compute_noise_ceiling_table(
    Yc: np.ndarray,
    Yt: np.ndarray,
    y_obs: np.ndarray,
    subsets: list[tuple[str, np.ndarray]],
) -> pd.DataFrame:
    """Compute empirical n=5 replicate noise share, 2v3 split correlation, and Spearman r_max ceiling."""
    se2 = (np.var(Yc, axis=1, ddof=1) + np.var(Yt, axis=1, ddof=1)) / 5.0
    splits_c = list(combinations(range(5), 2))
    splits_t = list(combinations(range(5), 2))

    rows = []
    for name, idx in subsets:
        vy = float(np.var(y_obs[idx], ddof=1))
        mse2 = float(np.mean(se2[idx]))
        noise_share = min(1.0, mse2 / max(vy, 1e-12))
        rmax = float(np.sqrt(max(0.0, 1.0 - noise_share)))

        rs, rhos = [], []
        for sc in splits_c[:5]:
            rc_o = [i for i in range(5) if i not in sc]
            for st in splits_t[:5]:
                rt_o = [i for i in range(5) if i not in st]
                la = Yt[idx][:, st].mean(1) - Yc[idx][:, sc].mean(1)
                lb = Yt[idx][:, rt_o].mean(1) - Yc[idx][:, rc_o].mean(1)
                rs.append(float(pearsonr(la, lb)[0]))
                rhos.append(float(spearmanr(la, lb)[0]))
        rows.append(
            {
                "subset": name,
                "n_proteins": int(len(idx)),
                "var_log2fc": round(vy, 5),
                "mean_se2": round(mse2, 5),
                "noise_share_pct": round(100.0 * noise_share, 2),
                "split_2v3_pearson_r": round(float(np.mean(rs)), 4),
                "split_2v3_spearman_rho": round(float(np.mean(rhos)), 4),
                "oracle_r_max": round(rmax, 4),
            }
        )
    return pd.DataFrame(rows)


def _linear_diffusion_block_mask_sinks(
    M_op: sp.csr_matrix,
    y_obs: np.ndarray,
    alpha: float,
    sink_idx: np.ndarray,
) -> np.ndarray:
    """Exact simultaneous block-masking prediction of `sink_idx` under Linear Diffusion `(I - alpha M)^{-1} y_masked`."""
    d_total = len(y_obs)
    y_masked = y_obs.copy()
    y_masked[sink_idx] = 0.0
    A = (sp.eye(d_total, format="csc") - float(alpha) * M_op.tocsc())
    sol = sp.linalg.spsolve(A, y_masked)
    return np.asarray(sol, dtype=np.float64)[sink_idx]


def _predict_block_mask_with_degradome_prior(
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
    Never reads `y_obs[sink_idx]`!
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

    # Calibrate degradome amplitude strictly on observed non-sink proteins O = V \ B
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

    # Solve (K_BB + diag(tau_B)) y_hat_B = K_BB prior_mean_b - K_BO resid_o + tau_B * y_deg_b
    lhs = k_bb.copy()
    lhs[np.diag_indices_from(lhs)] += tau_b + 1e-8
    rhs = (k_bb @ prior_mean_b) - (k_bo @ resid_o) + tau_b * y_deg_b
    c_fac, low = scipy.linalg.cho_factor(lhs, check_finite=False)
    return scipy.linalg.cho_solve((c_fac, low), rhs, check_finite=False)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rep_df = pd.read_csv(OUT_DIR / "vsmc_normalized_replicates.csv").drop_duplicates(subset=["row_id"])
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

    rep_indexed = rep_df.set_index("row_id").reindex(nodes)
    Y_ctrl = rep_indexed[[f"Control_{i} Intensity" for i in range(1, 6)]].to_numpy(dtype=np.float64)
    Y_trt = rep_indexed[[f"Tratamiento_{i} Intensity" for i in range(1, 6)]].to_numpy(dtype=np.float64)

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    fdr_map = dict(zip(de_df["ID"], de_df["adj.P.Val"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    fdr_obs = np.array([fdr_map.get(n, 1.0) for n in nodes], dtype=np.float64)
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

    # A-priori submitochondrial masks & mechanistic subsets
    masks = mito_op.build_apriori_submitochondrial_masks(nodes)
    mito_idx = np.flatnonzero(masks["is_any_mito"])
    mat_imm_idx = np.flatnonzero(masks["is_matrix_or_imm"])
    _, rna_meta = proj_mod.build_apriori_transcriptional_compliance_weights(nodes)
    nonmito_reg_idx = np.flatnonzero((~rna_meta["is_mito_mask"]) & rna_meta["is_regulon_target_mask"])

    print("=== SUBMITOCHONDRIAL A-PRIORI COMPARTMENT AUDIT ===")
    print(
        f"  Total Mito: {len(mito_idx)} | Matrix/IMM (ClpP chamber): {len(mat_imm_idx)} | "
        f"OMM/IMS (Bilayer shielded): {int(masks['is_omm_or_ims'].sum())} | "
        f"Catalytic Mito Peptidases/Chaperones: {int(masks['is_catalytic_mito'].sum())}"
    )

    # Save empirical n=5 replicate noise ceiling & disattenuation table
    ceil_df = _compute_noise_ceiling_table(
        Y_ctrl,
        Y_trt,
        y_obs,
        [
            ("All_2807_STRING_Proteins", np.arange(D)),
            ("921_TIC10_Biological_Core", core_idx),
            ("541_GO_Mitochondrial_Proteins", mito_idx),
            ("Matrix_IMM_ClpP_Accessible", mat_imm_idx),
            ("886_NonMito_DoRothEA_Targets", nonmito_reg_idx),
        ],
    )
    ceil_df.to_csv(OUT_DIR / "phase5_noise_ceiling_disattenuation.csv", index=False)
    print("\n=== EMPIRICAL N=5 REPLICATE NOISE CEILING TABLE ===")
    print(ceil_df.to_string(index=False))
    rmax_all = float(ceil_df.loc[ceil_df["subset"] == "All_2807_STRING_Proteins", "oracle_r_max"].iloc[0])
    rmax_mito = float(ceil_df.loc[ceil_df["subset"] == "541_GO_Mitochondrial_Proteins", "oracle_r_max"].iloc[0])

    # Load Option 2 GSE222318 VSMC scRNA metacells (K=100) & base co-expression weighted graph
    mc_atlas = sc_mod.load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
    R_mc_ctrl = mc_atlas.log2_cpm
    W_opt2_sc = p4_bench._build_coexpr_weighted_graph(W_string, R_mc_ctrl)

    psi_full = sbp_ilr.build_helmert_ilr_basis(D)
    umap = proj_mod.load_uniprot_to_hgnc_map()
    h_ebi_ge3, _ = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    in_ebi_ge3 = np.any(np.abs(h_ebi_ge3) > 1e-9, axis=0)
    non_ebi_sig_idx = np.flatnonzero((fdr_obs < 0.05) & (~in_ebi_ge3))
    print(f"\n[Diagnostic Target] Non-EBI FDR<0.05 bottleneck proteins: {len(non_ebi_sig_idx)}")

    # Precompute Intrinsic Components A, B (B1, B2, B3), D
    W_insul_A = mito_op.apply_submitochondrial_membrane_insulation(
        W_opt2_sc, masks, eta_bilayer=0.15, eta_catalytic=0.25
    )
    obs_rel_B2 = mito_op.build_within_arm_precision_weights(Y_ctrl, Y_trt, power=0.50)
    h_ebi_dimers_B3, dimer_stats = mito_op.build_ebi_extended_clr_rows_with_metabolic_dimers(
        nodes, masks, uniprot_map=umap
    )
    print(f"[Option B3 EBI Dimers] {json.dumps(dimer_stats)}")
    s_chamber_D = mito_op.build_apriori_clpp_chamber_susceptibility(nodes, W_string, masks)

    # Precompute Tier 2 External ClpP Degradome Prior (PRIDE PXD067842)
    deg_prior = pride_deg.load_vsmc_gated_clpp_degradome(nodes, R_mc_ctrl)
    # Compartment-aware post-translational coupling weight for PXD067842:
    # 0.0 if unquantified/VSMC-silenced; 1.5 inside mitochondria (conserved ClpP chamber);
    # 0.35 outside mitochondria (allowing lineage-specific cytosolic differences)
    phi_deg = np.where(
        deg_prior.quantified_mask,
        np.where(masks["is_any_mito"], 1.50, 0.35),
        0.0,
    )

    results_rows: list[dict[str, object]] = []
    stored_preds: dict[str, np.ndarray] = {}

    def _record(tier: str, tag: str, preds_2807: np.ndarray, preds_sink_block: np.ndarray) -> None:
        stored_preds[tag] = preds_2807.copy()
        m_all = bench_mod.evaluate_forward_predictions(preds_2807, y_obs, pi_obs, top20_mask)
        c_r, c_rho, c_nrmse = fact_mod._subset_metrics(preds_2807, y_obs, core_idx)
        mt_r, mt_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, mito_idx)
        s_r, s_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, sink_idx)

        # Calibrated MAE on the 63 non-EBI significant bottleneck hits
        slope = float(np.dot(y_obs, preds_2807) / max(np.dot(preds_2807, preds_2807), 1e-15))
        p_cal = slope * preds_2807
        nonebi_mae = float(np.mean(np.abs(y_obs[non_ebi_sig_idx] - p_cal[non_ebi_sig_idx])))
        nonebi_r = float(pearsonr(preds_2807[non_ebi_sig_idx], y_obs[non_ebi_sig_idx])[0]) if np.std(preds_2807[non_ebi_sig_idx]) > 1e-12 else 0.0

        # Simultaneous 192-Sink Block-Masking correlation
        if np.std(preds_sink_block) > 1e-12:
            blk_r = float(pearsonr(preds_sink_block, y_obs[sink_idx])[0])
            blk_rho = float(spearmanr(preds_sink_block, y_obs[sink_idx])[0])
        else:
            blk_r, blk_rho = 0.0, 0.0

        results_rows.append(
            {
                "tier": tier,
                "model": tag,
                "all2807_pearson_r": m_all["pearson_r"],
                "all2807_disattenuated_r": m_all["pearson_r"] / rmax_all,
                "all2807_spearman_rho": m_all["spearman_rho"],
                "all2807_cal_nrmse_pct": m_all["cal_nrmse_pct"],
                "top20_effector_nrmse_pct": m_all["top20_effector_nrmse_pct"],
                "all2807_pi_ndcg": m_all["pi_ndcg"],
                "core921_pearson_r": c_r,
                "core921_spearman_rho": c_rho,
                "mito541_pearson_r": mt_r,
                "mito541_disattenuated_r": mt_r / rmax_mito,
                "mito541_spearman_rho": mt_rho,
                "nonebi63_sig_mae": nonebi_mae,
                "nonebi63_sig_pearson_r": nonebi_r,
                "sink192_loocv_r": s_r,
                "sink192_loocv_rho": s_rho,
                "sink192_block_mask_r": blk_r,
                "sink192_block_mask_rho": blk_rho,
            }
        )

    # =========================================================================
    # TIER 0: REFERENCE BASELINES
    # =========================================================================
    M_katz = fact_mod._make_col_stochastic(W_string)
    p_katz, diag_katz = p4_bench._linear_diffusion_loocv_with_diag_stiffness(M_katz, y_obs, 0.3171, None)
    blk_katz = _linear_diffusion_block_mask_sinks(M_katz, y_obs, 0.3171, sink_idx)
    _record("0_Baseline", "Ref_LinearDiff_OptKatz_a0.3171", p_katz, blk_katz)

    M_sym = fact_mod._make_sym_norm(W_string)
    p_sym, diag_sym = p4_bench._linear_diffusion_loocv_with_diag_stiffness(M_sym, y_obs, 0.315, 15)
    blk_sym = _linear_diffusion_block_mask_sinks(M_sym, y_obs, 0.315, sink_idx)
    _record("0_Baseline", "Ref_LinearDiff_SymNorm_a0.315", p_sym, blk_sym)

    om_rung0 = fact_mod._build_simplex_laplacian_ilr(W_opt2_sc, psi_full, tau=0.70)
    K_rung0 = fact_mod._apply_ebi_and_get_clr(om_rung0, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
    p_rung0 = tensor_mod.predict_loocv_subsimplex(K_rung0, y_obs)
    blk_rung0 = tensor_mod.predict_block_masked_subsimplex(K_rung0, y_obs, sink_idx)
    _record("0_Baseline", "Rung0_TCM_Simplex_Cell2_scRNA_EBI", p_rung0, blk_rung0)

    # =========================================================================
    # TIER 1: PURE INTRINSIC BIOPHYSICAL & MATHEMATICAL UPGRADES (0.0 EXT DATA)
    # =========================================================================
    # 1. Option A Only: Submitochondrial Membrane Insulation + Catalytic Decoupling
    om_A = fact_mod._build_simplex_laplacian_ilr(W_insul_A, psi_full, tau=0.70)
    K_A = fact_mod._apply_ebi_and_get_clr(om_A, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_A_Membrane_Insulation",
        tensor_mod.predict_loocv_subsimplex(K_A, y_obs),
        tensor_mod.predict_block_masked_subsimplex(K_A, y_obs, sink_idx),
    )

    # 2. Option B1 Only: Multi-Hop (1-hop + 2-hop) Polyharmonic Simplex Precision
    om_B1 = mito_op.build_multihop_polyharmonic_simplex_precision(W_opt2_sc, psi_full, tau=0.72, beta_2hop=0.28)
    K_B1 = fact_mod._apply_ebi_and_get_clr(om_B1, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_B1_MultiHop_Polyharmonic",
        tensor_mod.predict_loocv_subsimplex(K_B1, y_obs),
        tensor_mod.predict_block_masked_subsimplex(K_B1, y_obs, sink_idx),
    )

    # 3. Option B2 Only: Within-Arm MS Replicate Reliability Weighting
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_B2_WithinArm_MS_Reliability",
        mito_op.predict_heteroscedastic_subsimplex_loocv(K_rung0, y_obs, obs_rel_B2),
        _predict_block_mask_with_degradome_prior(
            K_rung0, y_obs, sink_idx, np.zeros(D), np.ones(D), np.zeros(D), 0.0, None, obs_rel_B2
        ),
    )

    # 4. Option B3 Only: Non-Catalytic Obligate Metabolic Heterodimers
    K_B3 = fact_mod._apply_ebi_and_get_clr(om_rung0, psi_full, nodes, h_ebi_dimers_B3, lambda_rna=0.50)
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_B3_Metabolic_Heterodimers",
        tensor_mod.predict_loocv_subsimplex(K_B3, y_obs),
        tensor_mod.predict_block_masked_subsimplex(K_B3, y_obs, sink_idx),
    )

    # 5. Combined Option B (B1 + B2 + B3)
    K_B_all = fact_mod._apply_ebi_and_get_clr(om_B1, psi_full, nodes, h_ebi_dimers_B3, lambda_rna=0.50)
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_B_Combined_Math_Upgrades",
        mito_op.predict_heteroscedastic_subsimplex_loocv(K_B_all, y_obs, obs_rel_B2),
        _predict_block_mask_with_degradome_prior(
            K_B_all, y_obs, sink_idx, np.zeros(D), np.ones(D), np.zeros(D), 0.0, None, obs_rel_B2
        ),
    )

    # 6. Option D Only: Driven Catalytic CLPP Chamber Sink Field on Rung 0
    om_rung0_enforced_ilr = psi_full @ K_rung0 @ psi_full.T
    u_D0 = mito_op.compute_manifold_sink_response(om_rung0_enforced_ilr, psi_full, s_chamber_D)
    _record(
        "1_Intrinsic_Single",
        "Tier1_Only_D_Catalytic_ClpP_Sink",
        mito_op.predict_driven_catalytic_sink_loocv_and_block(K_rung0, u_D0, s_chamber_D, y_obs),
        mito_op.predict_driven_catalytic_sink_loocv_and_block(
            K_rung0, u_D0, s_chamber_D, y_obs, masked_block_indices=sink_idx
        ),
    )

    # 6b. Clean Intrinsic Synergy A + B1 (Submitochondrial Membrane Insulation + Multi-Hop Polyharmonic, without B2/D shrinkage)
    om_AB1 = mito_op.build_multihop_polyharmonic_simplex_precision(W_insul_A, psi_full, tau=0.72, beta_2hop=0.28)
    K_AB1 = fact_mod._apply_ebi_and_get_clr(om_AB1, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
    p_AB1 = tensor_mod.predict_loocv_subsimplex(K_AB1, y_obs)
    blk_AB1 = tensor_mod.predict_block_masked_subsimplex(K_AB1, y_obs, sink_idx)
    _record("2_Intrinsic_Cumulative", "Tier1_Clean_AB1_Membrane_MultiHop", p_AB1, blk_AB1)

    # 7. Cumulative Intrinsic A + B (including B2 MS-variance & B3 dimers)
    om_AB = mito_op.build_multihop_polyharmonic_simplex_precision(W_insul_A, psi_full, tau=0.72, beta_2hop=0.28)
    K_AB = fact_mod._apply_ebi_and_get_clr(om_AB, psi_full, nodes, h_ebi_dimers_B3, lambda_rna=0.50)
    p_AB = mito_op.predict_heteroscedastic_subsimplex_loocv(K_AB, y_obs, obs_rel_B2)
    blk_AB = _predict_block_mask_with_degradome_prior(
        K_AB, y_obs, sink_idx, np.zeros(D), np.ones(D), np.zeros(D), 0.0, None, obs_rel_B2
    )
    _record("2_Intrinsic_Cumulative", "Tier1_Cum_AB_Membrane_PolyHarm_MS_Dimers", p_AB, blk_AB)

    # 8. Cumulative Full Intrinsic A + B + D (Pure Intrinsic Ceiling, Zero External Perturbation Data!)
    om_AB_enforced_ilr = psi_full @ K_AB @ psi_full.T
    u_ABD = mito_op.compute_manifold_sink_response(om_AB_enforced_ilr, psi_full, s_chamber_D)
    p_ABD = mito_op.predict_driven_catalytic_sink_loocv_and_block(
        K_AB, u_ABD, s_chamber_D, y_obs, obs_reliability=obs_rel_B2
    )
    blk_ABD = mito_op.predict_driven_catalytic_sink_loocv_and_block(
        K_AB, u_ABD, s_chamber_D, y_obs, obs_reliability=obs_rel_B2, masked_block_indices=sink_idx
    )
    _record("2_Intrinsic_Cumulative", "Tier1_Cum_ABD_Full_Intrinsic_TCM", p_ABD, blk_ABD)

    # =========================================================================
    # TIER 2: EXTERNAL POST-TRANSLATIONAL HUMAN ClpP DEGRADOME (PRIDE PXD067842)
    # =========================================================================
    # 9. Standalone PXD067842 Degradome Prior Alone (Zero VSMC Network!)
    _record(
        "3_External_Degradome_Alone",
        "Tier2_Standalone_PXD067842_ClpP_Degradome_Alone",
        deg_prior.mu_degradome,
        deg_prior.mu_degradome[sink_idx],
    )

    # 10. Fair Controls: Linear Diffusion (OptKatz & SymNorm) + Option C (PXD067842)
    gamma_deg = 0.22
    p_katz_C, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        np.empty((0, 0)),
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_env=gamma_deg,
        precomputed_net_loocv=p_katz,
        precomputed_net_diag=diag_katz,
    )
    # Block sink-masking for LinearDiff + C: precision fusion of blk_katz and OOB-calibrated mu_deg
    o_non_sink = np.setdiff1d(np.arange(D), sink_idx)
    has_p_o = phi_deg[o_non_sink] > 0
    xo_c = deg_prior.mu_degradome[o_non_sink][has_p_o]
    yo_c = y_obs[o_non_sink][has_p_o]
    wo_c = phi_deg[o_non_sink][has_p_o]
    xm_c = float(np.sum(wo_c * xo_c) / np.sum(wo_c))
    ym_c = float(np.sum(wo_c * yo_c) / np.sum(wo_c))
    beta_c = max(0.0, float(np.sum(wo_c * (xo_c - xm_c) * (yo_c - ym_c)) / (np.sum(wo_c * (xo_c - xm_c) ** 2) + 2.0)))
    alpha_c = ym_c - beta_c * xm_c
    y_deg_sink_oob = alpha_c + beta_c * deg_prior.mu_degradome[sink_idx]
    med_sig_c = float(np.median(deg_prior.sigma_degradome[phi_deg > 0]))
    tau_sink_k = gamma_deg * float(np.median(diag_katz)) * phi_deg[sink_idx] / ((deg_prior.sigma_degradome[sink_idx] / med_sig_c) ** 2 + 0.25)
    blk_katz_C = (diag_katz[sink_idx] * blk_katz + tau_sink_k * y_deg_sink_oob) / (diag_katz[sink_idx] + tau_sink_k)
    _record("4_LinearDiff_Plus_Degradome", "Tier2_Control_LinearDiff_OptKatz_Plus_PXD067842", p_katz_C, blk_katz_C)

    p_sym_C, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        np.empty((0, 0)),
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_deg,
        precomputed_net_loocv=p_sym,
        precomputed_net_diag=diag_sym,
    )
    tau_sink_s = gamma_deg * float(np.median(diag_sym)) * phi_deg[sink_idx] / ((deg_prior.sigma_degradome[sink_idx] / med_sig_c) ** 2 + 0.25)
    blk_sym_C = (diag_sym[sink_idx] * blk_sym + tau_sink_s * y_deg_sink_oob) / (diag_sym[sink_idx] + tau_sink_s)
    _record("4_LinearDiff_Plus_Degradome", "Tier2_Control_LinearDiff_SymNorm_Plus_PXD067842", p_sym_C, blk_sym_C)

    # 11. Rung 0 TCM + Option C (PXD067842)
    p_rung0_C, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        K_rung0,
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_env=gamma_deg,
    )
    blk_rung0_C = _predict_block_mask_with_degradome_prior(
        K_rung0, y_obs, sink_idx, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg, gamma_deg
    )
    _record("5_TCM_Plus_Degradome", "Tier2_Rung0_TCM_Plus_PXD067842", p_rung0_C, blk_rung0_C)

    # 11b. Clean Intrinsic A + Option C (PXD067842)
    p_A_C, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        K_A,
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_env=gamma_deg,
    )
    blk_A_C = _predict_block_mask_with_degradome_prior(
        K_A, y_obs, sink_idx, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg, gamma_deg
    )
    _record("5_TCM_Plus_Degradome", "Tier2_Clean_TCM_A_Plus_PXD067842", p_A_C, blk_A_C)

    # 11c. Clean Intrinsic (A + B1) + Option C (PXD067842)
    p_AB1_C, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        K_AB1,
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_env=gamma_deg,
    )
    blk_AB1_C = _predict_block_mask_with_degradome_prior(
        K_AB1, y_obs, sink_idx, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg, gamma_deg
    )
    _record("5_TCM_Plus_Degradome", "Tier2_Clean_TCM_AB1_Plus_PXD067842", p_AB1_C, blk_AB1_C)

    # 12. Full Combined Model: TCM_Opt2 + Intrinsic (A + B + D) + Option C (PXD067842)
    diag_AB = np.maximum(np.diag(K_AB).copy(), 1e-12)
    p_ABDC, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        np.empty((0, 0)),
        y_obs,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_env=gamma_deg,
        precomputed_net_loocv=p_ABD,
        precomputed_net_diag=diag_AB,
    )
    blk_ABDC = _predict_block_mask_with_degradome_prior(
        K_AB,
        y_obs,
        sink_idx,
        deg_prior.mu_degradome,
        deg_prior.sigma_degradome,
        phi_deg,
        gamma_deg,
        u_sink_clr=u_ABD,
        obs_reliability=obs_rel_B2,
    )
    _record("5_TCM_Plus_Degradome", "Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842", p_ABDC, blk_ABDC)

    res_df = pd.DataFrame(results_rows)
    res_df.to_csv(OUT_DIR / "phase5_ablation_ladder_results.csv", index=False)

    print("\n==========================================================================================")
    print("PHASE 5 TWO-TIER ABLATION LADDER SUMMARY (IMPROVING TCM_Simplex_Cell2_scRNA_EBI)")
    print("==========================================================================================")
    show_cols = [
        "model",
        "all2807_pearson_r",
        "all2807_disattenuated_r",
        "all2807_spearman_rho",
        "all2807_pi_ndcg",
        "core921_pearson_r",
        "mito541_pearson_r",
        "nonebi63_sig_mae",
        "sink192_block_mask_r",
    ]
    print(res_df[show_cols].to_string(index=False))

    # =========================================================================
    # PAIRED 2,000-BOOTSTRAP HYPOTHESIS TESTS
    # =========================================================================
    audit = {
        "pxd067842_degradome_summary": deg_prior.summary_stats,
        "ebi_heterodimer_stats": dimer_stats,
        "bootstrap_all2807_clean_AB1_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds["Tier1_Clean_AB1_Membrane_MultiHop"], stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"]
        ),
        "bootstrap_core921_clean_AB1_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds["Tier1_Clean_AB1_Membrane_MultiHop"][core_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][core_idx],
        ),
        "bootstrap_all2807_clean_AB1C_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Clean_TCM_AB1_Plus_PXD067842"],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"],
        ),
        "bootstrap_core921_clean_AB1C_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds["Tier2_Clean_TCM_AB1_Plus_PXD067842"][core_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][core_idx],
        ),
        "bootstrap_mito541_clean_AB1C_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[mito_idx],
            stored_preds["Tier2_Clean_TCM_AB1_Plus_PXD067842"][mito_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][mito_idx],
        ),
        "bootstrap_all2807_clean_AB1C_vs_degradome_alone": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Clean_TCM_AB1_Plus_PXD067842"],
            stored_preds["Tier2_Standalone_PXD067842_ClpP_Degradome_Alone"],
        ),
        "bootstrap_all2807_clean_AB1C_vs_symnorm_plus_degradome": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Clean_TCM_AB1_Plus_PXD067842"],
            stored_preds["Tier2_Control_LinearDiff_SymNorm_Plus_PXD067842"],
        ),
        "bootstrap_all2807_intrinsic_ABD_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds["Tier1_Cum_ABD_Full_Intrinsic_TCM"], stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"]
        ),
        "bootstrap_core921_intrinsic_ABD_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds["Tier1_Cum_ABD_Full_Intrinsic_TCM"][core_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][core_idx],
        ),
        "bootstrap_mito541_intrinsic_ABD_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[mito_idx],
            stored_preds["Tier1_Cum_ABD_Full_Intrinsic_TCM"][mito_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][mito_idx],
        ),
        "bootstrap_all2807_full_ABDC_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842"],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"],
        ),
        "bootstrap_core921_full_ABDC_vs_rung0": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds["Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842"][core_idx],
            stored_preds["Rung0_TCM_Simplex_Cell2_scRNA_EBI"][core_idx],
        ),
        "bootstrap_all2807_full_ABDC_vs_degradome_alone": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842"],
            stored_preds["Tier2_Standalone_PXD067842_ClpP_Degradome_Alone"],
        ),
        "bootstrap_all2807_full_ABDC_vs_symnorm_plus_degradome": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842"],
            stored_preds["Tier2_Control_LinearDiff_SymNorm_Plus_PXD067842"],
        ),
        "bootstrap_all2807_full_ABDC_vs_opt_katz": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds["Tier2_Full_TCM_Intrinsic_ABD_Plus_PXD067842"],
            stored_preds["Ref_LinearDiff_OptKatz_a0.3171"],
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "phase5_bootstrap_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== PHASE 5 PAIRED 2,000-BOOTSTRAP AUDIT ===")
    for k in [
        "bootstrap_all2807_clean_AB1_vs_rung0",
        "bootstrap_core921_clean_AB1_vs_rung0",
        "bootstrap_all2807_clean_AB1C_vs_rung0",
        "bootstrap_core921_clean_AB1C_vs_rung0",
        "bootstrap_mito541_clean_AB1C_vs_rung0",
        "bootstrap_all2807_clean_AB1C_vs_degradome_alone",
        "bootstrap_all2807_clean_AB1C_vs_symnorm_plus_degradome",
        "bootstrap_all2807_intrinsic_ABD_vs_rung0",
    ]:
        print(f"  {k}: {json.dumps(audit[k])}")


if __name__ == "__main__":
    main()
