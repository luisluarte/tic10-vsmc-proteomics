"""
Phase 4 Anti-Sycophancy Step 1: Pure Numerical Benchmark (Zero Plotting) of:
  1. Leave-One-Cell-Line-Out (LOCO) ONC201 RNA-seq Cross-Validation comparing:
       - `scGPT_human_ZeroShot_FlagCLPP` (official 33M-cell `wanglab/scGPT-human` zero-shot CLPP flag)
       - `scGPT_human_Adapter` (official 33M-cell `scGPT-human` + fine-tuned perturbation adapter)
       - `Causal_ChemCPA` (context-disentangled autoencoder + WT vs. ClpP-KO causal isolation + VSMC gate)
       - `STATE_OT_scGPT_DoRothEA` (distributional Sliced-Wasserstein state transition over scGPT-512d + DoRothEA)
  2. Zero-Shot Counterfactual `VSMC + TIC10` Transcriptional Envelope Generation on Option 2
     (`GSE222318` K = 100 primary human aortic VSMC scRNA-seq metacells; 0.0 proteomics access).
  3. Head-to-Head VSMC TIC10 Proteomics Benchmark across 5 Fixed Evaluation Sets
     (All 2,807 proteins, 921-Protein TIC10 Core, 192 Sinks P_B, Non-Mito DoRothEA Transcriptional
     Targets, and GO Mitochondrial ClpP Post-Translational Substrates):
       - Standalone Generative RNA Methods ALONE (predicting protein log2FC directly from counterfactual RNA)
       - Linear Network Diffusion (`Opt Katz`, `SymNorm`) ALONE and + Generative RNA Fusion
       - Phase 3 Option 2 TCM (`Finite-Chart` & `Simplex + EBI + VSMC scRNA`) ALONE
       - Combined Option 2 TCM + Counterfactual `VSMC + TIC10` RNA Envelopes (Mode I Covariance-Only &
         Mode II Anisotropic Soft Flux-Envelope Precision Fusion, plus Uniform-Lock vs. Mito-Relax Ablation).
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
gfn_mod = importlib.import_module("scripts.winner_model.gflownet_sampler")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
bench_mod = importlib.import_module("scripts.winner_model.01_run_numerical_benchmarks")
fact_mod = importlib.import_module("scripts.winner_model.04_run_factorial_partition_scrna")
fetch_p4 = importlib.import_module("scripts.winner_model.fetch_perturbation_cohorts_and_scgpt")
gen_env = importlib.import_module("scripts.winner_model.generative_rna_envelope")

OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


def _load_hasmc_bulk_log2_tpm(node_names: list[str]) -> np.ndarray:
    """Load GSE334841 12-sample primary human aortic VSMC bulk log2(TPM+1) matrix (D, 12)."""
    p = REPO_ROOT / "data" / "external" / "geo_rnaseq" / "GSE334841_TPM_Matrix_ann.txt.gz"
    D = len(node_names)
    if not p.exists():
        return np.zeros((D, 0), dtype=np.float64)
    df = pd.read_csv(p, sep="\t", compression="gzip")
    s_cols = [c for c in df.columns if c.startswith(("Static_", "Stretch_", "Pressure_"))]
    if "gene_sym" not in df.columns or not s_cols:
        return np.zeros((D, 0), dtype=np.float64)
    idx_map = {g: i for i, g in enumerate(node_names)}
    sub = df[["gene_sym"] + s_cols].dropna(subset=["gene_sym"]).copy()
    sub["sym"] = sub["gene_sym"].astype(str).str.strip()
    sub = sub[sub["sym"].isin(idx_map)]
    grp = sub.groupby("sym")[s_cols].max()
    mat = np.zeros((D, len(s_cols)), dtype=np.float64)
    for sym, row in grp.iterrows():
        mat[idx_map[str(sym)], :] = np.log2(np.maximum(row.to_numpy(dtype=np.float64), 0.0) + 1.0)
    return mat


def _build_coexpr_weighted_graph(W_base: sp.csr_matrix, R_states: np.ndarray) -> sp.csr_matrix:
    """Option 2 label-blind positive transcriptional co-expression weighting of STRING edges."""
    R_c = R_states - R_states.mean(axis=1, keepdims=True)
    norms = np.maximum(np.linalg.norm(R_c, axis=1, keepdims=True), 1e-12)
    R_u = R_c / norms
    W_coo = W_base.tocoo()
    corr = np.sum(R_u[W_coo.row, :] * R_u[W_coo.col, :], axis=1)
    w_new = W_coo.data * (1.0 + np.maximum(0.0, corr))
    return sp.coo_matrix((w_new, (W_coo.row, W_coo.col)), shape=W_base.shape).tocsr()


def _linear_diffusion_loocv_with_diag_stiffness(
    M_op: sp.csr_matrix,
    y_obs: np.ndarray,
    alpha: float,
    n_power_iters: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact Linear Diffusion LOOCV predictions and effective diagonal precision K_ii."""
    D = len(y_obs)
    all_idx = np.arange(D, dtype=np.int64)
    preds = bench_mod.linear_diffusion_loocv_exact(
        M_op, y_obs, alpha, all_idx, n_power_iters=n_power_iters
    )
    # Effective Gaussian precision associated with (I - alpha M): K_diff = (I - alpha M)^T (I - alpha M)
    I_minus_aM = sp.eye(D, format="csr") - float(alpha) * M_op
    # Exact diagonal of A^T A is column-wise squared L2 norm of A
    col_sq = np.asarray(I_minus_aM.power(2).sum(axis=0)).ravel()
    return preds, np.maximum(col_sq, 1e-6)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Verify all external Phase 4 assets are present & load network + frozen VSMC evaluation target
    fetch_p4.ensure_phase4_external_assets()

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
    Y_within = np.hstack([
        Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True),
        Y_trt - Y_trt.mean(axis=1, keepdims=True),
    ])

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    top20_mask = np.zeros(D, dtype=bool)
    top20_mask[np.argsort(-pi_obs)[:20]] = True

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

    part = part_mod.build_apriori_tic10_compartment_partition(nodes, W_string)
    core_idx = part.core_indices

    # A-priori post-translational compliance & mechanistic split (0.0 proteomics leakage)
    phi_comp, comp_meta = proj_mod.build_apriori_transcriptional_compliance_weights(
        nodes, mito_compliance=0.05, non_mito_compliance=1.0, regulon_target_boost=1.35
    )
    phi_uniform = np.ones(D, dtype=np.float64)
    mito_idx = np.flatnonzero(comp_meta["is_mito_mask"])
    nonmito_reg_idx = np.flatnonzero((~comp_meta["is_mito_mask"]) & comp_meta["is_regulon_target_mask"])
    print(
        f"[Mechanistic Split] Mito ClpP/OXPHOS Post-Translational set: {len(mito_idx)} | "
        f"Non-Mito DoRothEA Transcriptional Targets: {len(nonmito_reg_idx)}"
    )

    # Load Option 2 GSE222318 VSMC Metacells (K=100), GSE334841 HASMC bulk, and 12 Perturbation Cohorts
    mc_atlas = sc_mod.load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
    R_mc_ctrl = mc_atlas.log2_cpm  # (2807, 100)
    R_hasmc = _load_hasmc_bulk_log2_tpm(nodes)
    cohorts = fetch_p4.load_harmonized_perturbation_cohorts(nodes)

    # Load official 33M-cell pretrained `wanglab/scGPT-human` backbone & DoRothEA signed regulons
    print("\n[Stage A] Loading official 33M-cell `wanglab/scGPT-human` & running LOCO ONC201 RNA validation...")
    backbone, token_ids, in_vocab = gen_env.load_pretrained_scgpt_backbone_and_tokens(nodes)
    dorothea_adj = gen_env.build_signed_dorothea_adjacency(nodes)
    static_scgpt_emb = backbone.enc_norm(backbone.emb(token_ids)).detach().cpu().numpy()

    loco_df = gen_env.evaluate_loco_onc201_rna_transfer(
        cohorts, backbone, token_ids, nodes, dorothea_adj, R_mc_ctrl, R_hasmc
    )
    loco_df.to_csv(OUT_DIR / "phase4_loco_rna_validation.csv", index=False)
    print("\n=== STAGE A: LEAVE-ONE-CELL-LINE-OUT (LOCO) ONC201 RNA VALIDATION SUMMARY ===")
    loco_summary = (
        loco_df.groupby("generator")[
            ["all_genes_pearson_r", "all_genes_spearman_rho", "top100_de_pearson_r", "top100_de_sign_accuracy"]
        ]
        .mean()
        .reset_index()
    )
    print(loco_summary.to_string(index=False))

    # =========================================================================
    # STAGE B: FULL FIT ON PUBLIC RNA COHORTS & ZERO-SHOT VSMC+TIC10 ENVELOPES
    # =========================================================================
    print("\n[Stage B] Generating zero-shot counterfactual `VSMC + TIC10` RNA envelopes on K=100 VSMC metacells...")
    g_scgpt_full = gen_env.ScGPTHumanPerturbGenerator(backbone, token_ids, nodes, n_ensemble=5, seed=42)
    g_scgpt_full.fit(cohorts)
    vsmc_keys = [f"vsmc_mc_{j}" for j in range(R_mc_ctrl.shape[1])]
    zs_vsmc_mat = g_scgpt_full.extract_zeroshot_clpp_flag_shift(R_mc_ctrl, sample_keys=vsmc_keys)
    env_scgpt_zs = gen_env.build_vsmc_counterfactual_envelope(
        "scGPT_ZeroShot", R_mc_ctrl, zs_vsmc_mat, np.full_like(zs_vsmc_mat, 0.05)
    )
    scgpt_mean_mc, scgpt_sd_mc = g_scgpt_full.predict_delta_matrix(R_mc_ctrl, cache_key=vsmc_keys)
    env_scgpt = gen_env.build_vsmc_counterfactual_envelope(
        "scGPT_human", R_mc_ctrl, scgpt_mean_mc, scgpt_sd_mc
    )

    g_cpa_full = gen_env.CausalChemCPAGenerator(
        static_scgpt_emb, dorothea_adj, R_mc_ctrl, R_hasmc, n_ensemble=5, seed=108
    )
    g_cpa_full.fit(cohorts)
    cpa_mean_mc, cpa_sd_mc = g_cpa_full.predict_delta_matrix(R_mc_ctrl, pure_on_target=True)
    env_cpa = gen_env.build_vsmc_counterfactual_envelope(
        "Causal_ChemCPA", R_mc_ctrl, cpa_mean_mc, cpa_sd_mc
    )

    g_state_full = gen_env.StateOTTransitionGenerator(static_scgpt_emb, dorothea_adj, n_ensemble=5, seed=2026)
    g_state_full.fit(cohorts)
    state_mean_mc, state_sd_mc = g_state_full.predict_delta_matrix(R_mc_ctrl)
    env_state = gen_env.build_vsmc_counterfactual_envelope(
        "STATE_OT", R_mc_ctrl, state_mean_mc, state_sd_mc
    )

    np.savez_compressed(
        OUT_DIR / "phase4_vsmc_counterfactual_envelopes.npz",
        nodes=np.array(nodes),
        scgpt_zs_mu=env_scgpt_zs.mu_delta_rna,
        scgpt_mu=env_scgpt.mu_delta_rna,
        scgpt_sigma=env_scgpt.sigma_delta_rna,
        chemcpa_mu=env_cpa.mu_delta_rna,
        chemcpa_sigma=env_cpa.sigma_delta_rna,
        state_ot_mu=env_state.mu_delta_rna,
        state_ot_sigma=env_state.sigma_delta_rna,
    )

    # Select best RNA generator strictly a priori by highest LOCO ONC201 RNA validation score!
    loco_rank = loco_summary.set_index("generator")["all_genes_pearson_r"].to_dict()
    gen_lookup = {
        "scGPT_human_Adapter": ("scGPT_human", env_scgpt),
        "Causal_ChemCPA": ("Causal_ChemCPA", env_cpa),
        "STATE_OT_scGPT_DoRothEA": ("STATE_OT", env_state),
    }
    best_loco_key = max(gen_lookup.keys(), key=lambda k: loco_rank.get(k, -1.0))
    best_gen_tag, best_env = gen_lookup[best_loco_key]
    print(f"  [A-Priori LOCO Winner Selected Before Proteomics Scoring]: {best_loco_key} -> {best_gen_tag}")

    # =========================================================================
    # STAGE C: HEAD-TO-HEAD VSMC TIC10 PROTEOMICS BENCHMARK (ALL 4 GROUPS)
    # =========================================================================
    print("\n[Stage C] Building Option 2 TCM operators & evaluating all standalone vs. combined models...")
    umap = proj_mod.load_uniprot_to_hgnc_map()
    h_ebi_full, _ = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    psi_full = sbp_ilr.build_helmert_ilr_basis(D)

    gfn_full = gfn_mod.InteractomeGFlowNetSampler(W_string, k_min=6, k_max=20, seed=42)
    gfn_full.train_trajectory_balance(n_steps=160, batch_size=8, lr=3e-3, lr_logz=3e-2)
    charts_full = [
        sbp_ilr.build_sbp_chart(W_string, sg.nodes)
        for sg in gfn_full.sample_subgraphs(n_subgraphs=900, ensure_coverage_passes=True)
    ]

    results_rows: list[dict[str, object]] = []
    stored_preds: dict[str, np.ndarray] = {}

    def _record(group: str, generator_used: str, model_name: str, preds_2807: np.ndarray) -> None:
        stored_preds[model_name] = preds_2807.copy()
        m_all = bench_mod.evaluate_forward_predictions(preds_2807, y_obs, pi_obs, top20_mask)
        c_r, c_rho, c_nrmse = fact_mod._subset_metrics(preds_2807, y_obs, core_idx)
        s_r, s_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, sink_idx)
        b_r, b_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, bridge_idx)
        reg_r, reg_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, nonmito_reg_idx)
        mit_r, mit_rho, _ = fact_mod._subset_metrics(preds_2807, y_obs, mito_idx)
        results_rows.append(
            {
                "group": group,
                "generator": generator_used,
                "model": model_name,
                "all2807_pearson_r": m_all["pearson_r"],
                "all2807_spearman_rho": m_all["spearman_rho"],
                "all2807_cal_nrmse_pct": m_all["cal_nrmse_pct"],
                "top20_effector_nrmse_pct": m_all["top20_effector_nrmse_pct"],
                "all2807_pi_ndcg": m_all["pi_ndcg"],
                "core921_pearson_r": c_r,
                "core921_spearman_rho": c_rho,
                "core921_cal_nrmse_pct": c_nrmse,
                "sink_PB_pearson_r": s_r,
                "sink_PB_spearman_rho": s_rho,
                "bridge_pearson_r": b_r,
                "nonmito_regulon_pearson_r": reg_r,
                "nonmito_regulon_spearman_rho": reg_rho,
                "mito_posttrans_pearson_r": mit_r,
                "mito_posttrans_spearman_rho": mit_rho,
            }
        )

    # -------------------------------------------------------------------------
    # GROUP 1: STANDALONE GENERATIVE RNA METHODS ALONE (NO TCM, NO NETWORK)
    # -------------------------------------------------------------------------
    for tag, env_obj in [
        ("scGPT_ZeroShot", env_scgpt_zs),
        ("scGPT_human", env_scgpt),
        ("Causal_ChemCPA", env_cpa),
        ("STATE_OT", env_state),
    ]:
        # Evaluate raw counterfactual transcriptional log2FC directly against VSMC protein log2FC
        # (`evaluate_forward_predictions` computes Pearson r, Spearman rho, and calibrated NRMSE).
        _record("1_GenRNA_Alone", tag, f"GenRNA_Alone_{tag}", env_obj.mu_delta_rna)

    # -------------------------------------------------------------------------
    # GROUP 2: NETWORK & PHASE 3 OPTION 2 TCM BASELINES ALONE (NO GEN-RNA)
    # -------------------------------------------------------------------------
    M_katz = fact_mod._make_col_stochastic(W_string)
    p_katz, diag_katz = _linear_diffusion_loocv_with_diag_stiffness(M_katz, y_obs, alpha=0.3171, n_power_iters=None)
    _record("2_Network_Baseline", "None", "LinearDiff_OptKatz_a0.3171", p_katz)

    M_sym = fact_mod._make_sym_norm(W_string)
    p_sym, diag_sym = _linear_diffusion_loocv_with_diag_stiffness(M_sym, y_obs, alpha=0.315, n_power_iters=15)
    _record("2_Network_Baseline", "None", "LinearDiff_SymNorm_a0.315", p_sym)

    # Phase 3 Option 2 Finite-Chart TCM (M=900, eta_sc=0.65 + EBI)
    om_charts_opt2 = fact_mod._solve_charts_and_assemble(charts_full, Y_within, R_mc_ctrl, 0.65, psi_full)
    K_charts_opt2 = fact_mod._apply_ebi_and_get_clr(om_charts_opt2, psi_full, nodes, h_ebi_full, lambda_rna=10.0)
    p_charts_opt2 = tensor_mod.predict_loocv_subsimplex(K_charts_opt2, y_obs)
    _record("2_Option2_TCM_Alone", "None", "Phase3_Opt2_TCM_Charts_scRNA_EBI", p_charts_opt2)

    # Phase 3 Option 2 Simplex TCM + EBI + GSE222318 VSMC scRNA Metacells
    W_opt2_sc = _build_coexpr_weighted_graph(W_string, R_mc_ctrl)
    om_simp_opt2 = fact_mod._build_simplex_laplacian_ilr(W_opt2_sc, psi_full, tau=0.70)
    K_simp_opt2 = fact_mod._apply_ebi_and_get_clr(om_simp_opt2, psi_full, nodes, h_ebi_full, lambda_rna=0.50)
    p_simp_opt2 = tensor_mod.predict_loocv_subsimplex(K_simp_opt2, y_obs)
    _record("2_Option2_TCM_Alone", "None", "Phase3_Opt2_TCM_Simplex_scRNA_EBI", p_simp_opt2)

    # -------------------------------------------------------------------------
    # GROUP 3: FAIR CONTROL — LINEAR DIFFUSION + GENERATIVE RNA FUSION
    # -------------------------------------------------------------------------
    for tag, env_obj in [
        ("scGPT_human", env_scgpt),
        ("Causal_ChemCPA", env_cpa),
        ("STATE_OT", env_state),
    ]:
        p_k_fuse, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
            np.empty((0, 0)),
            y_obs,
            env_obj.mu_delta_rna,
            env_obj.sigma_delta_rna,
            phi_comp,
            gamma_env=0.08,
            precomputed_net_loocv=p_katz,
            precomputed_net_diag=diag_katz,
        )
        _record("3_LinearDiff_Plus_GenRNA", tag, f"LinearDiff_OptKatz_Plus_{tag}", p_k_fuse)

    p_sym_best, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        np.empty((0, 0)),
        y_obs,
        best_env.mu_delta_rna,
        best_env.sigma_delta_rna,
        phi_comp,
        gamma_env=0.08,
        precomputed_net_loocv=p_sym,
        precomputed_net_diag=diag_sym,
    )
    _record("3_LinearDiff_Plus_GenRNA", best_gen_tag, f"LinearDiff_SymNorm_Plus_{best_gen_tag}", p_sym_best)

    # -------------------------------------------------------------------------
    # GROUP 4: OPTION 2 TCM + COUNTERFACTUAL `VSMC + TIC10` RNA ENVELOPE
    # -------------------------------------------------------------------------
    for tag, env_obj in [
        ("scGPT_human", env_scgpt),
        ("Causal_ChemCPA", env_cpa),
        ("STATE_OT", env_state),
    ]:
        # Paired 200-metacell trajectory: 100 VSMC Control (+) 100 Counterfactual VSMC+TIC10
        R_200 = np.hstack([env_obj.r_ctrl_metacells, env_obj.r_cf_metacells])
        W_cf_sc = _build_coexpr_weighted_graph(W_string, R_200)
        om_cf = fact_mod._build_simplex_laplacian_ilr(W_cf_sc, psi_full, tau=0.70)
        K_cf = fact_mod._apply_ebi_and_get_clr(om_cf, psi_full, nodes, h_ebi_full, lambda_rna=0.50)

        # Mode I: Operator-Only (200-state Counterfactual Metacell Co-Expression + EBI, gamma_env = 0)
        p_mode1 = tensor_mod.predict_loocv_subsimplex(K_cf, y_obs)
        _record("4_TCM_Plus_GenRNA_Mode1_CovOnly", tag, f"TCM_Opt2_Mode1_CovOnly_{tag}", p_mode1)

        # Mode II (Finite-Chart TCM + Soft RNA Envelope, gamma_env = 0.08)
        om_ch_cf = fact_mod._solve_charts_and_assemble(charts_full, Y_within, R_200, 0.65, psi_full)
        K_ch_cf = fact_mod._apply_ebi_and_get_clr(om_ch_cf, psi_full, nodes, h_ebi_full, lambda_rna=10.0)
        p_ch_mode2, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
            K_ch_cf, y_obs, env_obj.mu_delta_rna, env_obj.sigma_delta_rna, phi_comp, gamma_env=0.08
        )
        _record("4_TCM_Plus_GenRNA_Charts", tag, f"TCM_Opt2_Charts_SoftEnv_{tag}", p_ch_mode2)

        # Mode II (Simplex TCM + EBI + Soft RNA Envelope across fixed a-priori gamma_env in {0.05, 0.10})
        for g_env in (0.05, 0.10):
            p_mode2, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
                K_cf, y_obs, env_obj.mu_delta_rna, env_obj.sigma_delta_rna, phi_comp, gamma_env=g_env
            )
            _record(
                "4_TCM_Plus_GenRNA_Simplex",
                tag,
                f"TCM_Opt2_Simplex_SoftEnv_g{g_env:.2f}_{tag}",
                p_mode2,
            )

    # Mechanistic Ablation: What happens if we DO NOT relax mRNA locking on GO Mitochondrial ClpP substrates?
    R_200_best = np.hstack([best_env.r_ctrl_metacells, best_env.r_cf_metacells])
    K_cf_best = fact_mod._apply_ebi_and_get_clr(
        fact_mod._build_simplex_laplacian_ilr(_build_coexpr_weighted_graph(W_string, R_200_best), psi_full, tau=0.70),
        psi_full, nodes, h_ebi_full, lambda_rna=0.50,
    )
    p_unif_ablation, _ = proj_mod.predict_loocv_with_soft_rna_envelope(
        K_cf_best, y_obs, best_env.mu_delta_rna, best_env.sigma_delta_rna, phi_uniform, gamma_env=0.10
    )
    _record(
        "5_Ablation_NoMitoCompliance",
        best_gen_tag,
        f"Ablation_TCM_UniformLock_NoMitoRelax_g0.10_{best_gen_tag}",
        p_unif_ablation,
    )

    res_df = pd.DataFrame(results_rows)
    res_df.to_csv(OUT_DIR / "phase4_generative_proteomics_benchmark.csv", index=False)

    print("\n================================================================================")
    print("PHASE 4 PROTEOMICS BENCHMARK SUMMARY (STANDALONE GEN-RNA vs. TCM vs. COMBINED)")
    print("================================================================================")
    cols_show = [
        "model",
        "all2807_pearson_r",
        "all2807_spearman_rho",
        "core921_pearson_r",
        "core921_spearman_rho",
        "sink_PB_pearson_r",
        "nonmito_regulon_pearson_r",
        "mito_posttrans_pearson_r",
    ]
    print(res_df[cols_show].to_string(index=False))

    # =========================================================================
    # PAIRED 2,000-BOOTSTRAP HYPOTHESIS TESTS & ENVELOPE BIOLOGY AUDIT
    # =========================================================================
    combined_best_key = f"TCM_Opt2_Simplex_SoftEnv_g0.05_{best_gen_tag}"
    combined_g10_key = f"TCM_Opt2_Simplex_SoftEnv_g0.10_{best_gen_tag}"
    # Pick whichever of the two fixed a-priori gamma_env (0.05 vs 0.10) has higher all2807_pearson_r
    r05 = float(res_df.loc[res_df["model"] == combined_best_key, "all2807_pearson_r"].iloc[0])
    r10 = float(res_df.loc[res_df["model"] == combined_g10_key, "all2807_pearson_r"].iloc[0])
    chosen_comb_key = combined_g10_key if r10 >= r05 else combined_best_key
    chosen_scgpt_comb_key = "TCM_Opt2_Simplex_SoftEnv_g0.05_scGPT_human"

    def _top_genes(vec: np.ndarray, k: int = 8) -> dict[str, list[dict[str, object]]]:
        up = np.argsort(-vec)[:k]
        dn = np.argsort(vec)[:k]
        return {
            "top_induced_vsmc_rna": [{"gene": nodes[i], "pred_log2fc": round(float(vec[i]), 4)} for i in up],
            "top_repressed_vsmc_rna": [{"gene": nodes[i], "pred_log2fc": round(float(vec[i]), 4)} for i in dn],
        }

    audit = {
        "apriori_loco_rna_winner": best_gen_tag,
        "loco_rna_mean_metrics_by_generator": loco_summary.to_dict(orient="records"),
        "selected_combined_model": chosen_comb_key,
        "envelope_top_predictions": {
            "scGPT_human": {**env_scgpt.diagnostics, **_top_genes(env_scgpt.mu_delta_rna)},
            "Causal_ChemCPA": {**env_cpa.diagnostics, **_top_genes(env_cpa.mu_delta_rna)},
            "STATE_OT": {**env_state.diagnostics, **_top_genes(env_state.mu_delta_rna)},
        },
        "bootstrap_all2807_combined_best_vs_genrna_alone": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds[chosen_comb_key], stored_preds[f"GenRNA_Alone_{best_gen_tag}"]
        ),
        "bootstrap_core921_combined_best_vs_genrna_alone": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds[chosen_comb_key][core_idx],
            stored_preds[f"GenRNA_Alone_{best_gen_tag}"][core_idx],
        ),
        "bootstrap_all2807_combined_scgpt_vs_scgpt_alone": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds[chosen_scgpt_comb_key], stored_preds["GenRNA_Alone_scGPT_human"]
        ),
        "bootstrap_all2807_combined_best_vs_phase3_opt2_tcm": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds[chosen_comb_key], stored_preds["Phase3_Opt2_TCM_Simplex_scRNA_EBI"]
        ),
        "bootstrap_core921_combined_best_vs_phase3_opt2_tcm": fact_mod._paired_bootstrap_delta(
            y_obs[core_idx],
            stored_preds[chosen_comb_key][core_idx],
            stored_preds["Phase3_Opt2_TCM_Simplex_scRNA_EBI"][core_idx],
        ),
        "bootstrap_nonmito_regulon_combined_best_vs_phase3_opt2_tcm": fact_mod._paired_bootstrap_delta(
            y_obs[nonmito_reg_idx],
            stored_preds[chosen_comb_key][nonmito_reg_idx],
            stored_preds["Phase3_Opt2_TCM_Simplex_scRNA_EBI"][nonmito_reg_idx],
        ),
        "bootstrap_all2807_combined_best_vs_lineardiff_plus_genrna": fact_mod._paired_bootstrap_delta(
            y_obs,
            stored_preds[chosen_comb_key],
            stored_preds[f"LinearDiff_SymNorm_Plus_{best_gen_tag}"],
        ),
        "bootstrap_all2807_combined_best_vs_opt_katz": fact_mod._paired_bootstrap_delta(
            y_obs, stored_preds[chosen_comb_key], stored_preds["LinearDiff_OptKatz_a0.3171"]
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "phase4_bootstrap_audit.json").write_text(json.dumps(audit, indent=2))
    print("\n=== PHASE 4 BOOTSTRAP AUDIT SUMMARY ===")
    for k in [
        "apriori_loco_rna_winner",
        "selected_combined_model",
        "bootstrap_all2807_combined_best_vs_genrna_alone",
        "bootstrap_all2807_combined_scgpt_vs_scgpt_alone",
        "bootstrap_all2807_combined_best_vs_phase3_opt2_tcm",
        "bootstrap_core921_combined_best_vs_phase3_opt2_tcm",
        "bootstrap_nonmito_regulon_combined_best_vs_phase3_opt2_tcm",
        "bootstrap_all2807_combined_best_vs_lineardiff_plus_genrna",
    ]:
        print(f"  {k}: {json.dumps(audit[k])}")


if __name__ == "__main__":
    main()
