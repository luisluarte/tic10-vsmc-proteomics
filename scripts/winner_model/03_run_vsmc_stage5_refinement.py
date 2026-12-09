"""
Phase 2 Anti-Sycophancy Step 1: Objective-Guided VSMC-Native Stage 5 &
Unbiased EMBL-EBI Complex Portal Stoichiometry Evaluation (ZERO PLOTTING).

Executes:
  1. Unbiased Proteome-Wide EBI Complex Portal (9606.tsv) vs. Hand-Curated 10-Complex
     vs. Selective VSMC GSE334841 vs. Negative-Control Cancer GSE221327 forward ablation
     across D = 2,807 STRING proteins (M = 900 GFlowNet charts AND Global Simplex Limit).
  2. VSMC Lineage Support & Canonical Target Feasibility Audit using GSE334841
     (12 primary human aortic VSMC replicates: Static, Stretch, Normotensive, Hypertensive).
  3. Basal VSMC Protein-to-mRNA Stability Calibration (Eq. 16: Control proteomics vs.
     GSE334841 Static VSMC RNA-seq) testing post-translational proteolytic enrichment
     among TIC10-collapsed proteins.
  4. Pathophysiological Alignment between TIC10 VSMC proteomic shifts and GSE334841
     Hypertensive (180/120 mmHg) vs. Normotensive (120/60 mmHg) / Static VSMC stress.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
bench_mod = importlib.import_module("scripts.winner_model.01_run_numerical_benchmarks")

OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


def load_gse334841_gene_matrix() -> tuple[pd.DataFrame, list[str], list[str], list[str], list[str]]:
    vsmc_path = REPO_ROOT / "data/external/geo_rnaseq/GSE334841_TPM_Matrix_ann.txt.gz"
    df = pd.read_csv(vsmc_path, sep="\t", compression="gzip")
    static_cols = [c for c in df.columns if c.startswith("Static_")]
    stretch_cols = [c for c in df.columns if c.startswith("Stretch_")]
    press_n_cols = [c for c in df.columns if c.startswith("Pressure_N_")]
    press_h_cols = [c for c in df.columns if c.startswith("Pressure_H_")]
    all_cols = static_cols + stretch_cols + press_n_cols + press_h_cols
    agg = df.dropna(subset=["gene_sym"]).groupby("gene_sym")[all_cols].max()
    return agg, static_cols, stretch_cols, press_n_cols, press_h_cols


def main() -> None:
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
    ctrl_cols = [f"Control_{i} Intensity" for i in range(1, 6)]
    trt_cols = [f"Tratamiento_{i} Intensity" for i in range(1, 6)]
    Y_ctrl = rep_indexed[ctrl_cols].to_numpy(dtype=np.float64)
    Y_trt = rep_indexed[trt_cols].to_numpy(dtype=np.float64)
    Y_within = np.hstack([
        Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True),
        Y_trt - Y_trt.mean(axis=1, keepdims=True),
    ])

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    fdr_map = dict(zip(de_df["ID"], de_df["adj.P.Val"]))
    ave_map = dict(zip(de_df["ID"], de_df["AveExpr"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    active_idx = np.flatnonzero(y_obs != 0.0)
    top20_mask = np.zeros(len(active_idx), dtype=bool)
    top20_mask[np.argsort(-pi_obs[active_idx])[:20]] = True

    P_A_names = [
        "TIC10", "TRAIL", "DRD2", "AKT", "ERK", "FOXO3", "CLPP", "ONC201",
        "AKT1", "MAPK1", "ATF4", "DDIT3", "TNFSF10",
    ]
    P_B_names = [
        g.strip()
        for g in (REPO_ROOT / "data/interim/top10_pathway_genes.txt").read_text().splitlines()
        if g.strip()
    ]
    sink_idx = np.array(
        sorted([node_idx[g] for g in P_B_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )
    bridge_idx = np.array(
        sorted([
            node_idx[g] for g in set(P_A_names).union(P_B_names)
            if g in node_idx and y_obs[node_idx[g]] != 0.0
        ]),
        dtype=np.int64,
    )

    # Load GSE334841 primary human aortic VSMC RNA-seq
    rna_agg, static_cols, stretch_cols, press_n_cols, press_h_cols = load_gse334841_gene_matrix()
    all_rna_cols = static_cols + stretch_cols + press_n_cols + press_h_cols

    # Build aligned VSMC RNA log2(TPM + 0.5) matrix for the 2,807 STRING nodes (12 replicates)
    rna_net_df = rna_agg.reindex(nodes).fillna(0.0)
    R_vsmc_log2 = np.log2(rna_net_df[all_rna_cols].to_numpy(dtype=np.float64) + 0.5)  # (2807, 12)
    R_static_log2 = np.log2(rna_net_df[static_cols].to_numpy(dtype=np.float64) + 0.5)  # (2807, 3)

    # =========================================================================
    # 1. Stage 5 Forward Ablation: EBI Complex Portal vs Hand-Curated vs GSE334841
    # =========================================================================
    print("=" * 80)
    print("PHASE 2.1: UNBIASED EBI COMPLEX PORTAL & VSMC-NATIVE GSE334841 STAGE 5 ABLATION")
    print("=" * 80)

    psi_glob = sbp_ilr.build_helmert_ilr_basis(D)
    umap = proj_mod.load_uniprot_to_hgnc_map()

    h_hand = proj_mod.build_stoichiometric_clr_rows(nodes)
    h_ebi_strict, st_strict = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=True, min_equiv_class_size=3
    )
    h_ebi_all, st_all = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    h_vsmc_sil, st_sil = proj_mod.build_vsmc_lineage_silenced_clr_rows(nodes)
    h_cancer_geo, st_cgeo = proj_mod.build_public_geo_rnaseq_clr_rows(nodes)

    print("Constraint Dimension Summary:")
    print(f"  Hand-curated 10 complexes : {h_hand.shape[0]} rows")
    print(f"  EBI Strict (ECO:0000353)  : {st_strict}")
    print(f"  EBI All Curated Obligate  : {st_all}")
    print(f"  VSMC GSE334841 Silenced   : {st_sil}")

    # Sample M = 900 GFlowNet charts (100% proteome coverage, deterministic seed=42)
    sampler = gfn_mod.InteractomeGFlowNetSampler(
        W_string, k_min=6, k_max=20, beta1=2.5, beta2=3.0, beta3=1.5, seed=42
    )
    sampler.train_trajectory_balance(n_steps=160, batch_size=8, lr=3e-3, lr_logz=3e-2)
    subs_900 = sampler.sample_subgraphs(n_subgraphs=900, ensure_coverage_passes=True)
    charts_900 = [sbp_ilr.build_sbp_chart(W_string, sg.nodes) for sg in subs_900]

    thetas_prot = []
    thetas_vsmc_hybrid = []
    for ch in charts_900:
        _, s_prot_w = sbp_ilr.log2_intensities_to_ilr_balances(Y_within[ch.nodes, :], ch.psi)
        _, s_rna_vsmc = sbp_ilr.log2_intensities_to_ilr_balances(R_vsmc_log2[ch.nodes, :], ch.psi)
        # Scale VSMC RNA balance covariance to match median trace scale of proteomic noise
        tr_p = float(np.trace(s_prot_w))
        tr_r = float(np.trace(s_rna_vsmc))
        s_rna_scaled = s_rna_vsmc * (tr_p / max(tr_r, 1e-8)) if tr_r > 0 else s_rna_vsmc
        s_blend = 0.80 * s_prot_w + 0.20 * s_rna_scaled

        thetas_prot.append(
            admm_mod.solve_local_precision_admm(
                s_prot_w, ch.l_bal, gamma1=0.50, gamma2=0.01, mode="frobenius_precision"
            ).theta
        )
        thetas_vsmc_hybrid.append(
            admm_mod.solve_local_precision_admm(
                s_blend, ch.l_bal, gamma1=0.50, gamma2=0.01, mode="frobenius_precision"
            ).theta
        )

    lay_prot = tensor_mod.assemble_global_precision_layer(
        charts_900, thetas_prot, psi_glob, mu_align=0.02, eps_ridge=5e-3
    )
    lay_vsmc_hyb = tensor_mod.assemble_global_precision_layer(
        charts_900, thetas_vsmc_hybrid, psi_glob, mu_align=0.02, eps_ridge=5e-3
    )

    # Also build Global Simplex Laplacian Limit (tau = 0.70) in ILR space so we can test Stage 5 EBI on it too!
    deg_s = np.asarray(W_string.sum(axis=1)).ravel()
    inv_sq_s = 1.0 / np.sqrt(np.maximum(deg_s, 1e-12))
    L_sym_glob = np.eye(D) - (inv_sq_s[:, None] * W_string.toarray()) * inv_sq_s[None, :]
    omega_glob_lap_ilr = psi_glob @ (0.30 * np.eye(D) + 0.70 * L_sym_glob) @ psi_glob.T
    omega_glob_lap_ilr = 0.5 * (omega_glob_lap_ilr + omega_glob_lap_ilr.T)

    h_ebi_plus_sil = np.vstack([m for m in [h_ebi_all, h_vsmc_sil] if m.shape[0] > 0])

    eval_configs = [
        ("5A_Unprojected_TCM_M900", lay_prot.omega_ilr, np.zeros((0, D)), 0.0),
        ("5B_HandCurated_10Complexes_M900", lay_prot.omega_ilr, h_hand, 10.0),
        ("5E_EBI_StrictPhysical_ECO353_M900", lay_prot.omega_ilr, h_ebi_strict, 10.0),
        ("5F_EBI_AllCurated_Obligate_M900", lay_prot.omega_ilr, h_ebi_all, 10.0),
        ("5G_VSMC_Selective_EBI_plus_GSE334841_Silenced_M900", lay_prot.omega_ilr, h_ebi_plus_sil, 10.0),
        ("5H_VSMC_GSE334841_CoExprPrior_plus_EBI_M900", lay_vsmc_hyb.omega_ilr, h_ebi_plus_sil, 10.0),
        ("5C_NegControl_Cancer_GSE221327_M900", lay_prot.omega_ilr, h_cancer_geo, 10.0),
        ("SimplexLimit_Unprojected_tau0.70", omega_glob_lap_ilr, np.zeros((0, D)), 0.0),
        ("SimplexLimit_plus_EBI_AllCurated_Obligate_tau0.70", omega_glob_lap_ilr, h_ebi_all, 0.50),
        ("SimplexLimit_plus_VSMC_Selective_EBI_GSE334841_tau0.70", omega_glob_lap_ilr, h_ebi_plus_sil, 0.50),
    ]

    stage5_rows = []
    for label, base_omega_ilr, h_clr_mat, lam_val in eval_configs:
        if h_clr_mat.shape[0] == 0 or lam_val == 0.0:
            K_clr = psi_glob.T @ base_omega_ilr @ psi_glob
            p_rank = 0
        else:
            pr = proj_mod.apply_transcriptomic_subspace_projection(
                base_omega_ilr,
                psi_glob,
                nodes,
                regime="custom_matrix",
                lambda_rna=lam_val,
                custom_H_ilr=h_clr_mat @ psi_glob.T,
            )
            K_clr = pr.omega_enforced_clr
            p_rank = pr.rank_p

        preds_act = tensor_mod.predict_loocv_subsimplex(K_clr, y_obs, eval_indices=active_idx)
        m = bench_mod.evaluate_forward_predictions(preds_act, y_obs[active_idx], pi_obs[active_idx], top20_mask)
        preds_br = tensor_mod.predict_loocv_subsimplex(K_clr, y_obs, eval_indices=bridge_idx)
        preds_sk = tensor_mod.predict_loocv_subsimplex(K_clr, y_obs, eval_indices=sink_idx)

        stage5_rows.append(
            {
                "config": label,
                "constraint_rank_p": p_rank,
                "lambda_rna": lam_val,
                "pearson_r": m["pearson_r"],
                "spearman_rho": m["spearman_rho"],
                "cal_nrmse_pct": m["cal_nrmse_pct"],
                "top20_effector_nrmse_pct": m["top20_effector_nrmse_pct"],
                "pi_ndcg": m["pi_ndcg"],
                "bridge_loocv_r": float(pearsonr(preds_br, y_obs[bridge_idx])[0]),
                "sink_single_loocv_r": float(pearsonr(preds_sk, y_obs[sink_idx])[0]),
            }
        )

    # Add Optimal Katz Linear Diffusion & HIMP reference rows for direct comparison
    cs = np.asarray(W_string.sum(axis=0)).ravel()
    cs[cs == 0] = 1.0
    M_rw = (W_string @ sp.diags(1.0 / cs)).tocsr()
    preds_katz = bench_mod.linear_diffusion_loocv_exact(M_rw, y_obs, 0.3171, active_idx)
    m_katz = bench_mod.evaluate_forward_predictions(preds_katz, y_obs[active_idx], pi_obs[active_idx], top20_mask)
    preds_katz_br = bench_mod.linear_diffusion_loocv_exact(M_rw, y_obs, 0.3171, bridge_idx, n_power_iters=15)
    preds_katz_sk = bench_mod.linear_diffusion_loocv_exact(M_rw, y_obs, 0.3171, sink_idx, n_power_iters=15)
    stage5_rows.append(
        {
            "config": "Ref_LinearDiffusion_OptKatz_a0.3171",
            "constraint_rank_p": 0,
            "lambda_rna": 0.0,
            "pearson_r": m_katz["pearson_r"],
            "spearman_rho": m_katz["spearman_rho"],
            "cal_nrmse_pct": m_katz["cal_nrmse_pct"],
            "top20_effector_nrmse_pct": m_katz["top20_effector_nrmse_pct"],
            "pi_ndcg": m_katz["pi_ndcg"],
            "bridge_loocv_r": float(pearsonr(preds_katz_br, y_obs[bridge_idx])[0]),
            "sink_single_loocv_r": float(pearsonr(preds_katz_sk, y_obs[sink_idx])[0]),
        }
    )

    df_s5 = pd.DataFrame(stage5_rows)
    df_s5.to_csv(OUT_DIR / "phase2_stage5_ebi_vsmc_ablation.csv", index=False)
    print("\n--- PHASE 2.1 FORWARD STAGE 5 ABLATION RESULTS ---")
    print(df_s5.to_string(index=False))

    # =========================================================================
    # 2. VSMC Lineage Support & Canonical Target Feasibility Audit (GSE334841)
    # =========================================================================
    audit_genes = [
        ("DRD2", "Oncology GPCR Target"),
        ("DRD5", "Oncology GPCR Target"),
        ("TNFSF10", "TRAIL Death Ligand"),
        ("CLPP", "Primary Mitochondrial Protease Target"),
        ("CLPX", "ClpP Cochaperone (Displaced by TIC10)"),
        ("SIRT1", "VSMC ClpP-SIRT1 Axis Regulator (Paredes 2024)"),
        ("SIRT2", "Cytosolic Sirtuin"),
        ("SIRT3", "Mitochondrial Matrix Sirtuin"),
        ("AKT1", "Canonical Dual Signaling Kinase"),
        ("MAPK1", "Canonical Dual Signaling Kinase (ERK2)"),
        ("FOXO3", "Downstream Stress/Quiescence TF"),
        ("ATF4", "Integrated Stress Response Master TF"),
        ("DDIT3", "Integrated Stress Response TF (CHOP)"),
        ("HSPA8", "Abundance-Silent Chaperone Hub"),
        ("HSPA9", "Mitochondrial Hsp70 Chaperone"),
        ("HSP90AA1", "Abundance-Silent Chaperone Hub"),
        ("SDHA", "Complex II Catalytic Core"),
        ("SDHB", "Complex II Iron-Sulfur Core"),
        ("GFM2", "Mitochondrial Translation Collapse Hub"),
        ("TXN2", "Top Downregulated Mitochondrial Redox Protein"),
    ]
    target_audit_rows = []
    for g, role in audit_genes:
        in_rna = g in rna_agg.index
        st_tpm = float(rna_agg.loc[g, static_cols].mean()) if in_rna else np.nan
        str_tpm = float(rna_agg.loc[g, stretch_cols].mean()) if in_rna else np.nan
        pn_tpm = float(rna_agg.loc[g, press_n_cols].mean()) if in_rna else np.nan
        ph_tpm = float(rna_agg.loc[g, press_h_cols].mean()) if in_rna else np.nan
        max_tpm = float(rna_agg.loc[g, all_rna_cols].max()) if in_rna else np.nan
        in_prot = g in ave_map
        status = (
            "Silenced in VSMCs (Exclude Target)"
            if (in_rna and max_tpm <= 0.5)
            else ("Expressed in VSMCs (MS-Undetected Latent Regulator)" if not in_prot else "Expressed & Quantified in VSMC Proteomics")
        )
        target_audit_rows.append(
            {
                "gene": g,
                "role": role,
                "vsmc_static_tpm": round(st_tpm, 3) if np.isfinite(st_tpm) else np.nan,
                "vsmc_stretch_tpm": round(str_tpm, 3) if np.isfinite(str_tpm) else np.nan,
                "vsmc_normotensive_tpm": round(pn_tpm, 3) if np.isfinite(pn_tpm) else np.nan,
                "vsmc_hypertensive_tpm": round(ph_tpm, 3) if np.isfinite(ph_tpm) else np.nan,
                "vsmc_max12_tpm": round(max_tpm, 3) if np.isfinite(max_tpm) else np.nan,
                "in_vsmc_proteomics": in_prot,
                "proteomics_AveExpr": round(float(ave_map[g]), 3) if in_prot else np.nan,
                "proteomics_log2FC": round(float(logfc_map[g]), 3) if in_prot else np.nan,
                "proteomics_FDR": float(fdr_map[g]) if in_prot else np.nan,
                "vsmc_feasibility_status": status,
            }
        )
    df_t_audit = pd.DataFrame(target_audit_rows)
    df_t_audit.to_csv(OUT_DIR / "phase2_vsmc_target_expression_audit.csv", index=False)
    print("\n--- PHASE 2.2 VSMC TARGET EXPRESSION & FEASIBILITY AUDIT (GSE334841) ---")
    print(
        df_t_audit[
            ["gene", "vsmc_static_tpm", "vsmc_hypertensive_tpm", "in_vsmc_proteomics", "proteomics_log2FC", "vsmc_feasibility_status"]
        ].to_string(index=False)
    )

    # =========================================================================
    # 3. Basal VSMC Stability Index tau_i^(0) (Control Proteomics vs Static RNA-seq)
    # =========================================================================
    rep_all_idx = rep_df.set_index("row_id")
    ctrl_means = rep_all_idx[ctrl_cols].mean(axis=1)
    matched_de = de_df[de_df["ID"].isin(rna_agg.index) & de_df["ID"].isin(ctrl_means.index)].copy()
    matched_de["ctrl_prot_log2"] = ctrl_means.loc[matched_de["ID"]].values
    matched_de["vsmc_static_tpm"] = rna_agg.loc[matched_de["ID"], static_cols].mean(axis=1).values
    matched_de["vsmc_static_log2_tpm"] = np.log2(matched_de["vsmc_static_tpm"] + 1.0)

    # OLS linear fit ctrl_prot_log2 ~ b0 + b1 * vsmc_static_log2_tpm -> residual = basal post-translational stability surplus!
    x_rna = matched_de["vsmc_static_log2_tpm"].to_numpy(dtype=np.float64)
    y_prt = matched_de["ctrl_prot_log2"].to_numpy(dtype=np.float64)
    b1, b0 = np.polyfit(x_rna, y_prt, deg=1)
    matched_de["basal_stability_residual_tau0"] = y_prt - (b0 + b1 * x_rna)
    matched_de["raw_prot_minus_rna_log2"] = y_prt - x_rna
    matched_de["de_group"] = np.where(
        (matched_de["adj.P.Val"] < 0.05) & (matched_de["logFC"] <= -1.0),
        "TIC10_Collapsed (FDR<0.05, log2FC<=-1)",
        np.where(
            (matched_de["adj.P.Val"] < 0.05) & (matched_de["logFC"] >= 1.0),
            "TIC10_Induced (FDR<0.05, log2FC>=1)",
            "Background_Proteome",
        ),
    )
    matched_de.to_csv(OUT_DIR / "phase2_vsmc_basal_turnover_full.csv", index=False)

    col_tau = matched_de.loc[matched_de["de_group"].str.startswith("TIC10_Collapsed"), "basal_stability_residual_tau0"].to_numpy()
    bg_tau = matched_de.loc[matched_de["de_group"] == "Background_Proteome", "basal_stability_residual_tau0"].to_numpy()
    col_rna = matched_de.loc[matched_de["de_group"].str.startswith("TIC10_Collapsed"), "vsmc_static_log2_tpm"].to_numpy()
    bg_rna = matched_de.loc[matched_de["de_group"] == "Background_Proteome", "vsmc_static_log2_tpm"].to_numpy()

    _, p_tau_two = mannwhitneyu(col_tau, bg_tau, alternative="two-sided")
    _, p_rna_two = mannwhitneyu(col_rna, bg_rna, alternative="two-sided")

    grp_summary = (
        matched_de.groupby("de_group")
        .agg(
            n_proteins=("ID", "count"),
            median_log2FC=("logFC", "median"),
            median_vsmc_static_tpm=("vsmc_static_tpm", "median"),
            median_basal_prot_log2=("ctrl_prot_log2", "median"),
            median_stability_surplus_tau0=("basal_stability_residual_tau0", "median"),
            mean_stability_surplus_tau0=("basal_stability_residual_tau0", "mean"),
        )
        .reset_index()
    )
    grp_summary.to_csv(OUT_DIR / "phase2_vsmc_basal_turnover_summary.csv", index=False)
    print("\n--- PHASE 2.3 BASAL VSMC PROTEIN-TO-mRNA STABILITY AUDIT (EQ. 16) ---")
    print(grp_summary.to_string(index=False))
    print(
        f"  Collapsed vs Background Mann-Whitney two-sided p: "
        f"stability_tau0 p = {p_tau_two:.4e} | basal_RNA_TPM p = {p_rna_two:.4e}"
    )

    # =========================================================================
    # 4. Pathophysiological Alignment: TIC10 vs Hypertensive (180/120 mmHg) VSMC Stress
    # =========================================================================
    rna_ph = np.log2(rna_net_df[press_h_cols].mean(axis=1).to_numpy(dtype=np.float64) + 1.0)
    rna_pn = np.log2(rna_net_df[press_n_cols].mean(axis=1).to_numpy(dtype=np.float64) + 1.0)
    rna_st = np.log2(rna_net_df[static_cols].mean(axis=1).to_numpy(dtype=np.float64) + 1.0)

    lfc_htn_vs_norm = rna_ph - rna_pn
    lfc_htn_vs_stat = rna_ph - rna_st

    dz_tic10 = psi_glob @ y_obs
    dz_htn_norm = psi_glob @ lfc_htn_vs_norm
    dz_htn_stat = psi_glob @ lfc_htn_vs_stat

    # Evaluate both Euclidean simplex cosine and TCM Riemannian metric cosine (<u, v>_Omega)
    pr_vsmc = proj_mod.apply_transcriptomic_subspace_projection(
        lay_prot.omega_ilr, psi_glob, nodes,
        regime="custom_matrix", lambda_rna=10.0, custom_H_ilr=h_ebi_plus_sil @ psi_glob.T,
    )
    Om = pr_vsmc.omega_enforced_ilr

    def _riemannian_cosine(u: np.ndarray, v: np.ndarray, G: np.ndarray) -> float:
        gu = G @ u
        gv = G @ v
        num = float(u @ gv)
        den = float(np.sqrt(max(u @ gu, 1e-15) * max(v @ gv, 1e-15)))
        return num / den

    euc_cos_norm = float(np.dot(dz_tic10, dz_htn_norm) / (np.linalg.norm(dz_tic10) * np.linalg.norm(dz_htn_norm)))
    riem_cos_norm = _riemannian_cosine(dz_tic10, dz_htn_norm, Om)
    euc_cos_stat = float(np.dot(dz_tic10, dz_htn_stat) / (np.linalg.norm(dz_tic10) * np.linalg.norm(dz_htn_stat)))
    riem_cos_stat = _riemannian_cosine(dz_tic10, dz_htn_stat, Om)

    # 1,000-permutation null p-value on node-permuted hypertensive vector
    rng = np.random.default_rng(2026)
    null_riem = np.empty(1000, dtype=np.float64)
    Om_dz_tic10 = Om @ dz_tic10
    norm_tic10_om = float(np.sqrt(dz_tic10 @ Om_dz_tic10))
    for b in range(1000):
        perm_v = psi_glob @ rng.permutation(lfc_htn_vs_norm)
        num_b = float(Om_dz_tic10 @ perm_v)
        den_b = norm_tic10_om * float(np.sqrt(max(perm_v @ (Om @ perm_v), 1e-15)))
        null_riem[b] = num_b / den_b
    p_perm_htn = float((1 + np.sum(np.abs(null_riem) >= abs(riem_cos_norm))) / 1001.0)

    # Also check correlation specifically on the 192 top-10 collapsed pathway sinks (P_B)
    r_sink_htn_norm = float(pearsonr(y_obs[sink_idx], lfc_htn_vs_norm[sink_idx])[0])
    r_sink_htn_stat = float(pearsonr(y_obs[sink_idx], lfc_htn_vs_stat[sink_idx])[0])

    htn_summary = {
        "basal_ols_slope_prot_on_rna": round(float(b1), 4),
        "basal_ols_intercept": round(float(b0), 4),
        "collapsed_vs_bg_stability_tau0_p": float(p_tau_two),
        "collapsed_vs_bg_basal_rna_tpm_p": float(p_rna_two),
        "global_ilr_euclidean_cosine_tic10_vs_htn_norm": round(euc_cos_norm, 5),
        "global_tcm_riemannian_cosine_tic10_vs_htn_norm": round(riem_cos_norm, 5),
        "riemannian_cosine_perm_p_two_sided": round(p_perm_htn, 4),
        "global_ilr_euclidean_cosine_tic10_vs_htn_static": round(euc_cos_stat, 5),
        "global_tcm_riemannian_cosine_tic10_vs_htn_static": round(riem_cos_stat, 5),
        "top10_sink_PB_pearson_r_tic10_vs_htn_norm": round(r_sink_htn_norm, 4),
        "top10_sink_PB_pearson_r_tic10_vs_htn_static": round(r_sink_htn_stat, 4),
    }
    (OUT_DIR / "phase2_vsmc_hypertensive_and_turnover_audit.json").write_text(
        json.dumps(htn_summary, indent=2), encoding="utf-8"
    )
    print("\n--- PHASE 2.4 HYPERTENSIVE VSMC STRESS ALIGNMENT & TURNOVER SUMMARY ---")
    print(json.dumps(htn_summary, indent=2))


if __name__ == "__main__":
    main()
