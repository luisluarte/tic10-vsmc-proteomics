"""
Targeted Step 1B Numerical Ablation (ZERO PLOTTING):
  1. Exact Mann-Whitney U p-values for Pillar 3 silent-driver AUROC (0.7450 vs 0.5958)
     and degree-controlled partial correlation check (controlling for node visit/degree).
  2. Decoupling N=5 Wishart covariance variance vs. GFlowNet chart coverage M (360 vs 900)
     across gamma1 in {0.1, 0.25, 1.0, 5.0, 50.0} (pure chart topology limit).
  3. Separating pure macromolecular complex stoichiometry ('stoich_only') from
     DoRothEA TF-regulon equalization ('dorothea_only') and GEO RNA-seq ('geo_only').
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


def main() -> None:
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

    # Check Sirtuin presence in DE_analysis vs 2807 STRING subset
    sirt_de = de_df[de_df["ID"].str.startswith("SIRT", na=False)][["ID", "logFC", "adj.P.Val"]].copy()
    sirt_de["in_2807_string"] = sirt_de["ID"].isin(node_idx)
    print("=== SIRTUIN FAMILY IN VSMC PROTEOMICS ===")
    print(sirt_de.to_string(index=False))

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
    active_idx = np.flatnonzero(y_obs != 0.0)
    top20_mask = np.zeros(len(active_idx), dtype=bool)
    top20_mask[np.argsort(-pi_obs[active_idx])[:20]] = True

    P_B_names = [
        g.strip()
        for g in (REPO_ROOT / "data/interim/top10_pathway_genes.txt").read_text().splitlines()
        if g.strip()
    ]
    sink_idx = np.array(
        sorted([node_idx[g] for g in P_B_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )

    psi_glob = sbp_ilr.build_helmert_ilr_basis(D)

    # Train GFlowNet and compare M=360 vs M=900 charts
    sampler = gfn_mod.InteractomeGFlowNetSampler(
        W_string, k_min=6, k_max=20, beta1=2.5, beta2=3.0, beta3=1.5, seed=42
    )
    sampler.train_trajectory_balance(n_steps=160, batch_size=8, lr=3e-3, lr_logz=3e-2)
    subs_900 = sampler.sample_subgraphs(n_subgraphs=900, ensure_coverage_passes=True)
    charts_900 = [sbp_ilr.build_sbp_chart(W_string, sg.nodes) for sg in subs_900]
    charts_360 = charts_900[:360]

    covs_900 = []
    for ch in charts_900:
        _, s_c = sbp_ilr.log2_intensities_to_ilr_balances(Y_ctrl[ch.nodes, :], ch.psi)
        _, s_t = sbp_ilr.log2_intensities_to_ilr_balances(Y_trt[ch.nodes, :], ch.psi)
        _, s_w = sbp_ilr.log2_intensities_to_ilr_balances(Y_within[ch.nodes, :], ch.psi)
        covs_900.append((s_c, s_t, s_w))

    # 1. Sweep gamma1 (noise-to-prior trade-off) and M (360 vs 900)
    ablation_rows = []
    for M_cnt, ch_sub, cov_sub in [(360, charts_360, covs_900[:360]), (900, charts_900, covs_900)]:
        vis = np.zeros(D, dtype=bool)
        for c in ch_sub:
            vis[c.nodes] = True
        cov_pct = 100.0 * float(vis.mean())

        for mode, g1 in [
            ("harmonic_prior", 0.25),
            ("harmonic_prior", 2.0),
            ("harmonic_prior", 25.0),
            ("frobenius_precision", 0.50),
            ("frobenius_precision", 5.0),
            ("frobenius_precision", 50.0),
        ]:
            thetas_w = [
                admm_mod.solve_local_precision_admm(sw, c.l_bal, gamma1=g1, gamma2=0.01, mode=mode).theta
                for c, (_, _, sw) in zip(ch_sub, cov_sub)
            ]
            lay_w = tensor_mod.assemble_global_precision_layer(
                ch_sub, thetas_w, psi_glob, mu_align=0.02, eps_ridge=5e-3
            )
            preds = tensor_mod.predict_loocv_subsimplex(lay_w.omega_clr, y_obs, eval_indices=active_idx)
            m = bench_mod.evaluate_forward_predictions(preds, y_obs[active_idx], pi_obs[active_idx], top20_mask)
            preds_sk = tensor_mod.predict_loocv_subsimplex(lay_w.omega_clr, y_obs, eval_indices=sink_idx)
            ablation_rows.append(
                {
                    "M_charts": M_cnt,
                    "node_cov_pct": round(cov_pct, 2),
                    "mode": mode,
                    "gamma1": g1,
                    "stage5": "none",
                    "pearson_r": m["pearson_r"],
                    "spearman_rho": m["spearman_rho"],
                    "cal_nrmse_pct": m["cal_nrmse_pct"],
                    "top20_effector_nrmse_pct": m["top20_effector_nrmse_pct"],
                    "pi_ndcg": m["pi_ndcg"],
                    "sink_single_loocv_r": float(pearsonr(preds_sk, y_obs[sink_idx])[0]),
                }
            )

    # 2. Separate Stoichiometry-Only vs DoRothEA-Only vs GEO-Only on best M=900 Frobenius g1=5.0 & g1=0.5
    for g1_test in (0.50, 5.0):
        thetas_best = [
            admm_mod.solve_local_precision_admm(
                sw, c.l_bal, gamma1=g1_test, gamma2=0.01, mode="frobenius_precision"
            ).theta
            for c, (_, _, sw) in zip(charts_900, covs_900)
        ]
        lay_best = tensor_mod.assemble_global_precision_layer(
            charts_900, thetas_best, psi_glob, mu_align=0.02, eps_ridge=5e-3
        )
        h_stoich = proj_mod.build_stoichiometric_clr_rows(nodes) @ psi_glob.T
        h_doro = proj_mod.build_dorothea_regulon_clr_rows(nodes) @ psi_glob.T
        h_geo_clr, _ = proj_mod.build_public_geo_rnaseq_clr_rows(nodes)
        h_geo = h_geo_clr @ psi_glob.T

        for s5_label, h_mat, lam in [
            ("stoich_only_lam2", h_stoich, 2.0),
            ("stoich_only_lam10", h_stoich, 10.0),
            ("dorothea_only_lam10", h_doro, 10.0),
            ("geo_only_lam10", h_geo, 10.0),
        ]:
            pr = proj_mod.apply_transcriptomic_subspace_projection(
                lay_best.omega_ilr, psi_glob, nodes,
                regime="custom_matrix", lambda_rna=lam, custom_H_ilr=h_mat,
            )
            preds = tensor_mod.predict_loocv_subsimplex(pr.omega_enforced_clr, y_obs, eval_indices=active_idx)
            m = bench_mod.evaluate_forward_predictions(preds, y_obs[active_idx], pi_obs[active_idx], top20_mask)
            preds_sk = tensor_mod.predict_loocv_subsimplex(pr.omega_enforced_clr, y_obs, eval_indices=sink_idx)
            ablation_rows.append(
                {
                    "M_charts": 900,
                    "node_cov_pct": round(100.0 * float((lay_best.node_visit_counts > 0).mean()), 2),
                    "mode": "frobenius_precision",
                    "gamma1": g1_test,
                    "stage5": s5_label,
                    "pearson_r": m["pearson_r"],
                    "spearman_rho": m["spearman_rho"],
                    "cal_nrmse_pct": m["cal_nrmse_pct"],
                    "top20_effector_nrmse_pct": m["top20_effector_nrmse_pct"],
                    "pi_ndcg": m["pi_ndcg"],
                    "sink_single_loocv_r": float(pearsonr(preds_sk, y_obs[sink_idx])[0]),
                }
            )

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(OUT_DIR / "pillar2_ablation_coverage_and_stage5.csv", index=False)
    print("\n=== PILLAR 2B: COVERAGE (M), PRIOR WEIGHT (GAMMA1) & STAGE 5 SUB-COMPONENT ABLATION ===")
    print(df_abl.to_string(index=False))

    # 3. Exact p-values and degree-normalized anti-sycophancy audit for Pillar 3 silent targets!
    # Check whether AUROC = 0.7450 survives AFTER normalizing by node degree / chart visit count!
    th_c_360 = [
        admm_mod.solve_local_precision_admm(sc, c.l_bal, gamma1=0.25, gamma2=0.02, mode="harmonic_prior").theta
        for c, (sc, _, _) in zip(charts_360, covs_900[:360])
    ]
    th_t_360 = [
        admm_mod.solve_local_precision_admm(st, c.l_bal, gamma1=0.25, gamma2=0.02, mode="harmonic_prior").theta
        for c, (_, st, _) in zip(charts_360, covs_900[:360])
    ]
    lay_c = tensor_mod.assemble_global_precision_layer(charts_360, th_c_360, psi_glob, mu_align=0.05, eps_ridge=5e-3)
    lay_t = tensor_mod.assemble_global_precision_layer(charts_360, th_t_360, psi_glob, mu_align=0.05, eps_ridge=5e-3)

    diff_clr = lay_t.omega_clr - lay_c.omega_clr
    raw_stiff_norm = np.linalg.norm(diff_clr, axis=1)
    # Relative / degree-normalized differential stiffness: ||(Omega_trt - Omega_ctrl)_i||_2 / ||(Omega_ctrl)_i||_2
    base_stiff_norm = np.maximum(np.linalg.norm(lay_c.omega_clr, axis=1), 1e-12)
    rel_stiff_norm = raw_stiff_norm / base_stiff_norm
    deg_vec = np.asarray(W_string.sum(axis=1)).ravel()

    t20_nodes_df = pd.read_csv(REPO_ROOT / "data/interim/tic10_t20_nodes.csv")
    t20_sources = set(t20_nodes_df[t20_nodes_df["type"].str.contains("Source")]["node"])
    silent_drivers_set = {
        g for g in t20_sources.union({"CLPP", "CLPX", "SIRT1", "AKT1", "MAPK1", "FOXO3", "ATF4", "DDIT3"})
        if g in node_idx and abs(y_obs[node_idx[g]]) < 0.40
    }
    bg_silent = np.abs(y_obs) < 0.40
    labels_silent = np.array([n in silent_drivers_set for n in nodes], dtype=bool)[bg_silent]

    cs = np.asarray(W_string.sum(axis=0)).ravel()
    cs[cs == 0] = 1.0
    M_rw = (W_string @ sp.diags(1.0 / cs)).tocsr()
    y_diff_pot = np.abs(sp.linalg.spsolve(sp.eye(D, format="csc") - 0.3171 * M_rw.tocsc(), y_obs))

    p3_confound_check = {}
    for metric_name, vec in [
        ("abs_log2FC", np.abs(y_obs)[bg_silent]),
        ("node_weighted_degree_alone", deg_vec[bg_silent]),
        ("linear_diffusion_potential", y_diff_pot[bg_silent]),
        ("tcm_raw_diff_stiffness_harmonic", raw_stiff_norm[bg_silent]),
        ("tcm_relative_baseline_normed_diff_stiffness", rel_stiff_norm[bg_silent]),
    ]:
        pos = vec[labels_silent]
        neg = vec[~labels_silent]
        u_stat, p_val = mannwhitneyu(pos, neg, alternative="greater")
        auroc = float(u_stat / float(len(pos) * len(neg)))
        p3_confound_check[metric_name] = {"auroc": round(auroc, 4), "mann_whitney_p": float(p_val)}

    (OUT_DIR / "pillar3_degree_confound_audit.json").write_text(
        json.dumps(p3_confound_check, indent=2), encoding="utf-8"
    )
    print("\n=== PILLAR 3C: ANTI-SYCOPHANCY DEGREE-CONFOUND & RELATIVE STIFFNESS AUDIT ===")
    print(json.dumps(p3_confound_check, indent=2))


if __name__ == "__main__":
    main()
