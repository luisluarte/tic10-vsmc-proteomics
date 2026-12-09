"""
Phase 3 Anti-Sycophancy Step 1: 2x2 Factorial Benchmark of
  (1) A-Priori TIC10 Biological Compartment Sub-Simplex Partitioning,
  (2) Human Aortic VSMC Single-Cell RNA-seq Metacell Integration (GSE222318, K=100),
  (3) Combined Partitioning + VSMC scRNA-seq Metacells,
against Phase 2 TCM and Linear Network Diffusion across THREE fixed, identical
evaluation sets (All 2,807 proteins, Fixed Core Compartment proteins, and Top-10
Pathway Sinks P_B / Bridges) with zero plotting.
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
admm_mod = importlib.import_module("scripts.winner_model.local_precision_admm")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
bench_mod = importlib.import_module("scripts.winner_model.01_run_numerical_benchmarks")

OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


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


def _paired_bootstrap_delta(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired node-resampling bootstrap test for (Model A - Model B) in r and rho."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    dr = np.empty(n_boot, dtype=np.float64)
    drho = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        yb = y_true[ix]
        pa = preds_a[ix]
        pb = preds_b[ix]
        dr[b] = pearsonr(pa, yb)[0] - pearsonr(pb, yb)[0]
        drho[b] = spearmanr(pa, yb)[0] - spearmanr(pb, yb)[0]
    return {
        "delta_r_mean": round(float(dr.mean()), 5),
        "delta_r_ci95_low": round(float(np.percentile(dr, 2.5)), 5),
        "delta_r_ci95_high": round(float(np.percentile(dr, 97.5)), 5),
        "delta_r_p_one_sided": round(float(np.mean(dr <= 0.0)), 5),
        "delta_rho_mean": round(float(drho.mean()), 5),
        "delta_rho_ci95_low": round(float(np.percentile(drho, 2.5)), 5),
        "delta_rho_ci95_high": round(float(np.percentile(drho, 97.5)), 5),
        "delta_rho_p_one_sided": round(float(np.mean(drho <= 0.0)), 5),
    }


def _make_col_stochastic(W_mat: sp.csr_matrix) -> sp.csr_matrix:
    cs = np.asarray(W_mat.sum(axis=0)).ravel()
    cs[cs == 0.0] = 1.0
    return (W_mat @ sp.diags(1.0 / cs)).tocsr()


def _make_sym_norm(W_mat: sp.csr_matrix) -> sp.csr_matrix:
    d = np.asarray(W_mat.sum(axis=1)).ravel()
    d[d == 0.0] = 1.0
    inv_sq = sp.diags(1.0 / np.sqrt(d))
    return (inv_sq @ W_mat @ inv_sq).tocsr()


def _build_simplex_laplacian_ilr(W_mat: sp.csr_matrix, psi_basis: np.ndarray, tau: float = 0.70) -> np.ndarray:
    d_sz = W_mat.shape[0]
    deg = np.asarray(W_mat.sum(axis=1)).ravel()
    inv_sq = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    W_d = W_mat.toarray()
    L_sym = np.eye(d_sz) - (inv_sq[:, None] * W_d) * inv_sq[None, :]
    om = psi_basis @ ((1.0 - tau) * np.eye(d_sz) + tau * L_sym) @ psi_basis.T
    return 0.5 * (om + om.T)


def _solve_charts_and_assemble(
    charts: list,
    Y_prot_within: np.ndarray,
    R_sc_metacells: np.ndarray | None,
    eta_sc: float,
    psi_basis: np.ndarray,
    gamma1: float = 0.50,
    gamma2: float = 0.01,
) -> np.ndarray:
    """Solve local ADMM precision charts (with optional VSMC scRNA metacell prior) and assemble omega_ilr."""
    thetas = []
    for ch in charts:
        _, s_prot = sbp_ilr.log2_intensities_to_ilr_balances(Y_prot_within[ch.nodes, :], ch.psi)
        if R_sc_metacells is not None and eta_sc > 0.0:
            _, s_sc = sbp_ilr.log2_intensities_to_ilr_balances(R_sc_metacells[ch.nodes, :], ch.psi)
            tr_p = float(np.trace(s_prot))
            tr_s = float(np.trace(s_sc))
            s_sc_scaled = s_sc * (tr_p / max(tr_s, 1e-8)) if tr_s > 0.0 else s_sc
            s_use = (1.0 - eta_sc) * s_prot + eta_sc * s_sc_scaled
        else:
            s_use = s_prot
        th = admm_mod.solve_local_precision_admm(
            s_use, ch.l_bal, gamma1=gamma1, gamma2=gamma2, mode="frobenius_precision"
        ).theta
        thetas.append(th)
    lay = tensor_mod.assemble_global_precision_layer(
        charts, thetas, psi_basis, mu_align=0.02, eps_ridge=5e-3
    )
    return lay.omega_ilr


def _apply_ebi_and_get_clr(
    omega_ilr: np.ndarray,
    psi_basis: np.ndarray,
    sub_node_names: list[str],
    h_ebi_clr: np.ndarray,
    lambda_rna: float,
) -> np.ndarray:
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
    Y_within = np.hstack([
        Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True),
        Y_trt - Y_trt.mean(axis=1, keepdims=True),
    ])

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    all_idx = np.arange(D, dtype=np.int64)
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

    # 1. Build A-Priori TIC10 Compartment Partition (0.0 label leakage)
    part = part_mod.build_apriori_tic10_compartment_partition(nodes, W_string)
    core_idx = part.core_indices
    periph_idx = part.periph_indices
    core_names = [nodes[i] for i in core_idx]
    periph_names = [nodes[i] for i in periph_idx]
    print("=== A-PRIORI COMPARTMENT PARTITION SUMMARY ===")
    print(json.dumps(part.source_counts, indent=2))
    print(
        f"  Top-10 Pathway Sinks (192) inside V_core: "
        f"{int(np.sum(np.isin(sink_idx, core_idx)))} / {len(sink_idx)}"
    )

    # 2. Load K = 100 GSE222318 Human Aortic VSMC Metacells
    mc_atlas = sc_mod.load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
    R_mc_full = mc_atlas.log2_cpm  # (2807, 100)
    R_mc_core = R_mc_full[core_idx, :]
    R_mc_periph = R_mc_full[periph_idx, :]

    # 3. Unbiased EMBL-EBI Complex Portal Stoichiometries on Global, Core, and Periphery
    umap = proj_mod.load_uniprot_to_hgnc_map()
    h_ebi_full, _ = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    h_ebi_core, st_ebi_core = proj_mod.build_ebi_complex_portal_clr_rows(
        core_names, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    h_ebi_periph, st_ebi_periph = proj_mod.build_ebi_complex_portal_clr_rows(
        periph_names, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    print(f"  EBI Obligate rows -> Core: {st_ebi_core['ebi_stoich_rows']} | Periphery: {st_ebi_periph['ebi_stoich_rows']}")

    psi_full = sbp_ilr.build_helmert_ilr_basis(D)
    psi_core = sbp_ilr.build_helmert_ilr_basis(len(core_idx))
    psi_periph = sbp_ilr.build_helmert_ilr_basis(len(periph_idx))

    # 4. Sample GFlowNet Charts: M=900 on Full Graph vs Matched Budget (450 Core + 450 Periphery = 900)
    print("\n[GFlowNet] Sampling 900 full-graph charts vs. 450 core + 450 periphery charts...")
    gfn_full = gfn_mod.InteractomeGFlowNetSampler(W_string, k_min=6, k_max=20, seed=42)
    gfn_full.train_trajectory_balance(n_steps=160, batch_size=8, lr=3e-3, lr_logz=3e-2)
    charts_full = [
        sbp_ilr.build_sbp_chart(W_string, sg.nodes)
        for sg in gfn_full.sample_subgraphs(n_subgraphs=900, ensure_coverage_passes=True)
    ]

    gfn_core = gfn_mod.InteractomeGFlowNetSampler(part.W_core, k_min=6, k_max=20, seed=42)
    gfn_core.train_trajectory_balance(n_steps=140, batch_size=8, lr=3e-3, lr_logz=3e-2)
    charts_core = [
        sbp_ilr.build_sbp_chart(part.W_core, sg.nodes)
        for sg in gfn_core.sample_subgraphs(n_subgraphs=450, ensure_coverage_passes=True)
    ]

    # Filter periphery to non-isolated component nodes or handle isolated via eps_ridge
    gfn_periph = gfn_mod.InteractomeGFlowNetSampler(part.W_periph, k_min=6, k_max=20, seed=43)
    gfn_periph.train_trajectory_balance(n_steps=120, batch_size=8, lr=3e-3, lr_logz=3e-2)
    charts_periph = [
        sbp_ilr.build_sbp_chart(part.W_periph, sg.nodes)
        for sg in gfn_periph.sample_subgraphs(n_subgraphs=450, ensure_coverage_passes=True)
    ]

    results_rows: list[dict] = []
    stored_preds: dict[str, np.ndarray] = {}

    def _record_model(
        family: str,
        cell: str,
        partitioned: bool,
        scrna_used: bool,
        model_name: str,
        preds_2807: np.ndarray,
    ) -> None:
        stored_preds[model_name] = preds_2807.copy()
        m_all = bench_mod.evaluate_forward_predictions(preds_2807, y_obs, pi_obs, top20_mask)
        c_r, c_rho, c_nrmse = _subset_metrics(preds_2807, y_obs, core_idx)
        s_r, s_rho, _ = _subset_metrics(preds_2807, y_obs, sink_idx)
        b_r, b_rho, _ = _subset_metrics(preds_2807, y_obs, bridge_idx)
        results_rows.append(
            {
                "family": family,
                "factorial_cell": cell,
                "partitioned": partitioned,
                "scrna_metacells": scrna_used,
                "model": model_name,
                "all2807_pearson_r": m_all["pearson_r"],
                "all2807_spearman_rho": m_all["spearman_rho"],
                "all2807_cal_nrmse_pct": m_all["cal_nrmse_pct"],
                "top20_effector_nrmse_pct": m_all["top20_effector_nrmse_pct"],
                "all2807_pi_ndcg": m_all["pi_ndcg"],
                "core_set_pearson_r": c_r,
                "core_set_spearman_rho": c_rho,
                "core_set_cal_nrmse_pct": c_nrmse,
                "sink_PB_pearson_r": s_r,
                "sink_PB_spearman_rho": s_rho,
                "bridge_pearson_r": b_r,
                "bridge_spearman_rho": b_rho,
            }
        )

    # =========================================================================
    # FAMILY 1: LINEAR NETWORK DIFFUSION (Unpartitioned vs. Partitioned)
    # =========================================================================
    print("\n[Family 1] Evaluating Linear Diffusion (Cell 0 Unpartitioned vs. Cell 1 Partitioned)...")
    for diff_tag, make_op, alpha_v, n_it in [
        ("OptKatz_a0.3171", _make_col_stochastic, 0.3171, None),
        ("SymNorm_a0.315", _make_sym_norm, 0.315, 15),
    ]:
        # Cell 0: Full 2,807 Graph
        p_full = bench_mod.linear_diffusion_loocv_exact(
            make_op(W_string), y_obs, alpha_v, all_idx, n_power_iters=n_it
        )
        _record_model(
            "Linear_Diffusion", "Cell0_Base", False, False,
            f"LinearDiff_{diff_tag}_Full", p_full,
        )
        # Cell 1: Block-Partitioned Graph (giving Linear Diffusion exact same compartment split!)
        p_part = bench_mod.linear_diffusion_loocv_exact(
            make_op(part.W_block_global), y_obs, alpha_v, all_idx, n_power_iters=n_it
        )
        _record_model(
            "Linear_Diffusion", "Cell1_PartitionOnly", True, False,
            f"LinearDiff_{diff_tag}_Partitioned", p_part,
        )

    # =========================================================================
    # FAMILY 2: FINITE-CHART SAMPLE-COVARIANCE TCM + EBI STOICHIOMETRY (All 4 Cells)
    # =========================================================================
    print("\n[Family 2] Evaluating Finite-Chart TCM + EBI across 2x2 Factorial Cells...")
    # Cell 0: Unpartitioned, No scRNA
    om_c0 = _solve_charts_and_assemble(charts_full, Y_within, None, 0.0, psi_full)
    K_c0 = _apply_ebi_and_get_clr(om_c0, psi_full, nodes, h_ebi_full, lambda_rna=10.0)
    _record_model(
        "FiniteChart_TCM", "Cell0_Base", False, False,
        "TCM_Charts_Cell0_Base_EBI", tensor_mod.predict_loocv_subsimplex(K_c0, y_obs),
    )

    # Cell 1: Partitioned Only, No scRNA
    om_c1_core = _solve_charts_and_assemble(charts_core, Y_within[core_idx, :], None, 0.0, psi_core)
    om_c1_per = _solve_charts_and_assemble(charts_periph, Y_within[periph_idx, :], None, 0.0, psi_periph)
    K_c1_core = _apply_ebi_and_get_clr(om_c1_core, psi_core, core_names, h_ebi_core, lambda_rna=10.0)
    K_c1_per = _apply_ebi_and_get_clr(om_c1_per, psi_periph, periph_names, h_ebi_periph, lambda_rna=10.0)
    p_c1 = part_mod.predict_two_block_subsimplex_loocv(K_c1_core, core_idx, K_c1_per, periph_idx, y_obs)
    _record_model(
        "FiniteChart_TCM", "Cell1_PartitionOnly", True, False,
        "TCM_Charts_Cell1_Partition_EBI", p_c1,
    )

    # Cell 2: Unpartitioned + GSE222318 VSMC scRNA Metacell Covariance Prior (eta_sc in {0.35, 0.65})
    for eta in (0.35, 0.65):
        om_c2 = _solve_charts_and_assemble(charts_full, Y_within, R_mc_full, eta, psi_full)
        K_c2 = _apply_ebi_and_get_clr(om_c2, psi_full, nodes, h_ebi_full, lambda_rna=10.0)
        _record_model(
            "FiniteChart_TCM", "Cell2_scRNAOnly", False, True,
            f"TCM_Charts_Cell2_scRNA_eta{eta:.2f}_EBI",
            tensor_mod.predict_loocv_subsimplex(K_c2, y_obs),
        )

    # Cell 3: Combined Partitioned + GSE222318 VSMC scRNA Metacell Covariance Prior
    for eta in (0.35, 0.65):
        om_c3_core = _solve_charts_and_assemble(charts_core, Y_within[core_idx, :], R_mc_core, eta, psi_core)
        om_c3_per = _solve_charts_and_assemble(charts_periph, Y_within[periph_idx, :], R_mc_periph, eta, psi_periph)
        K_c3_core = _apply_ebi_and_get_clr(om_c3_core, psi_core, core_names, h_ebi_core, lambda_rna=10.0)
        K_c3_per = _apply_ebi_and_get_clr(om_c3_per, psi_periph, periph_names, h_ebi_periph, lambda_rna=10.0)
        p_c3 = part_mod.predict_two_block_subsimplex_loocv(K_c3_core, core_idx, K_c3_per, periph_idx, y_obs)
        _record_model(
            "FiniteChart_TCM", "Cell3_Combined_Partition_scRNA", True, True,
            f"TCM_Charts_Cell3_Combined_eta{eta:.2f}_EBI", p_c3,
        )

    # =========================================================================
    # FAMILY 3: HIGH-GAMMA1 TCM SIMPLEX LIMIT + EBI STOICHIOMETRY (All 4 Cells)
    #   For Cell 2 & Cell 3, couples the topological balance Laplacian with a
    #   co-expression weighted VSMC scRNA-seq metacell precision boost on edges
    #   whose genes co-fluctuate positively across the K=100 primary human VSMC metacells!
    # =========================================================================
    print("\n[Family 3] Evaluating High-gamma1 TCM Simplex + EBI across 2x2 Factorial Cells...")
    # Build VSMC scRNA-seq metacell positive co-expression weighted STRING adjacency W_sc_weighted:
    # W_sc_{ij} = W_{ij} * (1 + max(0, corr_metacell(i, j))) -> strictly label-blind to proteomics!
    R_mc_centered = R_mc_full - R_mc_full.mean(axis=1, keepdims=True)
    R_mc_norms = np.maximum(np.linalg.norm(R_mc_centered, axis=1, keepdims=True), 1e-12)
    R_mc_unit = R_mc_centered / R_mc_norms

    W_coo = W_string.tocoo()
    edge_sc_corr = np.sum(R_mc_unit[W_coo.row, :] * R_mc_unit[W_coo.col, :], axis=1)
    sc_weights = W_coo.data * (1.0 + np.maximum(0.0, edge_sc_corr))
    W_string_sc = sp.coo_matrix((sc_weights, (W_coo.row, W_coo.col)), shape=(D, D)).tocsr()

    # Cell 0: Unpartitioned High-gamma1 Simplex + EBI
    om_s0 = _build_simplex_laplacian_ilr(W_string, psi_full, tau=0.70)
    K_s0 = _apply_ebi_and_get_clr(om_s0, psi_full, nodes, h_ebi_full, lambda_rna=0.50)
    _record_model(
        "SimplexLimit_TCM", "Cell0_Base", False, False,
        "TCM_Simplex_Cell0_Base_EBI", tensor_mod.predict_loocv_subsimplex(K_s0, y_obs),
    )

    # Cell 1: Partitioned High-gamma1 Simplex + EBI
    om_s1_core = _build_simplex_laplacian_ilr(part.W_core, psi_core, tau=0.70)
    om_s1_per = _build_simplex_laplacian_ilr(part.W_periph, psi_periph, tau=0.70)
    K_s1_core = _apply_ebi_and_get_clr(om_s1_core, psi_core, core_names, h_ebi_core, lambda_rna=0.50)
    K_s1_per = _apply_ebi_and_get_clr(om_s1_per, psi_periph, periph_names, h_ebi_periph, lambda_rna=0.50)
    p_s1 = part_mod.predict_two_block_subsimplex_loocv(K_s1_core, core_idx, K_s1_per, periph_idx, y_obs)
    _record_model(
        "SimplexLimit_TCM", "Cell1_PartitionOnly", True, False,
        "TCM_Simplex_Cell1_Partition_EBI", p_s1,
    )

    # Cell 2: Unpartitioned High-gamma1 Simplex + VSMC scRNA Metacell Co-Expression + EBI
    om_s2 = _build_simplex_laplacian_ilr(W_string_sc, psi_full, tau=0.70)
    K_s2 = _apply_ebi_and_get_clr(om_s2, psi_full, nodes, h_ebi_full, lambda_rna=0.50)
    _record_model(
        "SimplexLimit_TCM", "Cell2_scRNAOnly", False, True,
        "TCM_Simplex_Cell2_scRNA_EBI", tensor_mod.predict_loocv_subsimplex(K_s2, y_obs),
    )

    # Cell 3: Combined Partitioned High-gamma1 Simplex + VSMC scRNA Metacell Co-Expression + EBI
    W_core_sc = W_string_sc[core_idx, :][:, core_idx].tocsr()
    W_periph_sc = W_string_sc[periph_idx, :][:, periph_idx].tocsr()
    om_s3_core = _build_simplex_laplacian_ilr(W_core_sc, psi_core, tau=0.70)
    om_s3_per = _build_simplex_laplacian_ilr(W_periph_sc, psi_periph, tau=0.70)
    K_s3_core = _apply_ebi_and_get_clr(om_s3_core, psi_core, core_names, h_ebi_core, lambda_rna=0.50)
    K_s3_per = _apply_ebi_and_get_clr(om_s3_per, psi_periph, periph_names, h_ebi_periph, lambda_rna=0.50)
    p_s3 = part_mod.predict_two_block_subsimplex_loocv(K_s3_core, core_idx, K_s3_per, periph_idx, y_obs)
    _record_model(
        "SimplexLimit_TCM", "Cell3_Combined_Partition_scRNA", True, True,
        "TCM_Simplex_Cell3_Combined_EBI", p_s3,
    )

    df_res = pd.DataFrame(results_rows)
    df_res.to_csv(OUT_DIR / "phase3_factorial_results.csv", index=False)
    print("\n" + "=" * 80)
    print("PHASE 3 2x2 FACTORIAL BENCHMARK SUMMARY")
    print("=" * 80)
    show_cols = [
        "model", "all2807_pearson_r", "all2807_spearman_rho", "all2807_cal_nrmse_pct",
        "core_set_pearson_r", "core_set_spearman_rho", "sink_PB_pearson_r", "bridge_pearson_r",
    ]
    print(df_res[show_cols].to_string(index=False))

    # =========================================================================
    # Paired Bootstrap Tests & In-Vivo Human Aortic Dissection VSMC Trajectory Audit
    # =========================================================================
    best_tcm_row = df_res[df_res["family"].str.contains("TCM")].sort_values(
        "core_set_pearson_r", ascending=False
    ).iloc[0]
    best_tcm_name = str(best_tcm_row["model"])

    boot_core_vs_katz = _paired_bootstrap_delta(
        y_obs[core_idx],
        stored_preds[best_tcm_name][core_idx],
        stored_preds["LinearDiff_OptKatz_a0.3171_Full"][core_idx],
    )
    boot_all_vs_katz = _paired_bootstrap_delta(
        y_obs,
        stored_preds[best_tcm_name],
        stored_preds["LinearDiff_OptKatz_a0.3171_Full"],
    )

    # In-vivo Human Aortic Dissection vs Normal VSMC phenotypic trajectory alignment (GSE222318)
    lfc_diss = mc_atlas.dissection_vs_normal_lfc
    dz_tic_core = psi_core @ y_obs[core_idx]
    dz_diss_core = psi_core @ lfc_diss[core_idx]
    euc_cos_diss_core = float(
        np.dot(dz_tic_core, dz_diss_core)
        / max(np.linalg.norm(dz_tic_core) * np.linalg.norm(dz_diss_core), 1e-12)
    )
    r_sink_diss = float(pearsonr(y_obs[sink_idx], lfc_diss[sink_idx])[0])
    rho_sink_diss = float(spearmanr(y_obs[sink_idx], lfc_diss[sink_idx])[0])
    _, p_sink_diss = pearsonr(y_obs[sink_idx], lfc_diss[sink_idx])

    audit_out = {
        "compartment_partition": part.source_counts,
        "gse222318_vsmc_metacell_qc": mc_atlas.qc_summary,
        "best_core_tcm_model": best_tcm_name,
        "paired_bootstrap_core_best_tcm_vs_opt_katz": boot_core_vs_katz,
        "paired_bootstrap_all2807_best_tcm_vs_opt_katz": boot_all_vs_katz,
        "in_vivo_dissection_vs_normal_vsmc_alignment": {
            "core_ilr_cosine_tic10_vs_aortic_dissection_vsmcs": round(euc_cos_diss_core, 5),
            "sink_PB_pearson_r_tic10_vs_aortic_dissection_vsmcs": round(r_sink_diss, 4),
            "sink_PB_spearman_rho_tic10_vs_aortic_dissection_vsmcs": round(rho_sink_diss, 4),
            "sink_PB_two_sided_p": float(p_sink_diss),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "phase3_vsmc_scrna_trajectory_audit.json").write_text(
        json.dumps(audit_out, indent=2), encoding="utf-8"
    )
    print("\n--- PHASE 3 STATISTICAL & IN-VIVO AORTIC DISSECTION VSMC AUDIT ---")
    print(json.dumps(audit_out["paired_bootstrap_core_best_tcm_vs_opt_katz"], indent=2))
    print(json.dumps(audit_out["in_vivo_dissection_vs_normal_vsmc_alignment"], indent=2))


if __name__ == "__main__":
    main()
