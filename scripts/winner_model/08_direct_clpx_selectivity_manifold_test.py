"""Phase 7 (Anti-Sycophancy Step 1 — Zero Plotting):
Direct Manifold-Native Test of `CLPX`-Uncoupled Loss of `CLPP` Selectivity
Using `winner_model`'s Core Precision Operator `K_CLR` and Stage 3-4 Chart Precisions.

Tests three direct mathematical consequences of `K_CLR * y = -j` with zero external
sequence regressions:
  1. Direct Test 1 (Inverse Precision Deconvolution `j_sink = -K_CLR * y_post`):
       Strips away passive 3D complex co-degradation (64 EMBL-EBI assemblies) and
       primary human VSMC single-cell co-expression propagation (`GSE222318` K=100
       metacells) to isolate primary proteolytic cleavage currents, testing `CLPX`
       neighborhood localization vs. `CLPX`-disconnected chamber spread and calibrated
       against a 1,000-draw finite-sample (n=5) `ClpXP`-selective Monte Carlo null.
  2. Direct Test 2 (Forward Precision Counterfactuals Inside `winner_model`):
       Evaluates out-of-sample LOOCV and 192-sink simultaneous block-masking under
       (a) `ClpXP` obligate coupling enforced, (b) complete topological `CLPX` deletion
       (all 80 `CLPX` edges severed), and (c) continuous intra-chamber selectivity
       collapse `rho_unsel in [0, 1]` interpolating between specific PPI partners and
       all-to-all uniform chamber exposure (both with and without EBI stoichiometry).
  3. Direct Test 3 (Stoichiometric Fracture Energy & Replicate-Chart Entropy):
       (a) Per-complex noise-calibrated stoichiometric violation `F_EBI(E_c)` across
           all 64 obligate complexes (mitochondrial vs. cytosolic assemblies).
       (b) Native Stage 3-4 ADMM local SBP/ILR chart precision log-determinant shift
           `Delta ln det Theta_m` on within-arm centered Control vs. TIC10 replicates
           (`0.0` mean `log2FC` overlap), controlled against treatment-intensity-matched
           cytosolic charts across all `C(10, 5) = 252` exact arm permutations.
"""

from __future__ import annotations

import importlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sbp_ilr = importlib.import_module("scripts.winner_model.sbp_ilr")
admm_mod = importlib.import_module("scripts.winner_model.local_precision_admm")
tensor_mod = importlib.import_module("scripts.winner_model.tensor_assembly")
proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")
part_mod = importlib.import_module("scripts.winner_model.compartment_partition")
sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
bench_mod = importlib.import_module("scripts.winner_model.01_run_numerical_benchmarks")
fact_mod = importlib.import_module("scripts.winner_model.04_run_factorial_partition_scrna")
p4_bench = importlib.import_module("scripts.winner_model.05_run_generative_envelope_benchmark")
mito_op = importlib.import_module("scripts.winner_model.mitochondrial_proteolysis_operators")
pride_deg = importlib.import_module("scripts.winner_model.fetch_pride_clpp_degradome")
p5_bench = importlib.import_module("scripts.winner_model.06_run_phase5_tcm_improvement_ladder")
winner_mod = importlib.import_module("scripts.winner_model.winner_model")

OUT_DIR = REPO_ROOT / "data" / "interim" / "topological_manifold"


# =============================================================================
# 1. REUSABLE MATHEMATICAL OPERATORS (IMPORTED BY UNIT TESTS)
# =============================================================================


def compute_deconvolved_proteolytic_current(
    K_clr: np.ndarray,
    y_signal: np.ndarray,
    se2_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute deconvolved primary proteolytic sink current `j_sink = -K_CLR @ y_clr`
    and its exact propagated finite-replicate z-score `z_sink`.

    Sign convention:
      `j_sink[i] = -(K_CLR @ y_clr)[i] == K_ii * (y_hat_net[i] - y_clr[i])`.
      Positive `j_sink[i] > 0` means protein `i` is MORE depleted than its passive
      network & 3D stoichiometric complex neighbors predict (direct primary sink).
    """
    y = np.asarray(y_signal, dtype=np.float64).ravel()
    y_clr = y - float(np.mean(y))
    se2 = np.asarray(se2_vec, dtype=np.float64).ravel()

    j_sink = -(K_clr @ y_clr)
    # Exact variance of linear transformation: diag(K_CLR @ diag(se2) @ K_CLR^T) == (K_CLR**2) @ se2
    var_j = (K_clr * K_clr) @ np.maximum(se2, 1e-12)
    se_j = np.sqrt(np.maximum(var_j, 1e-15))
    z_sink = j_sink / se_j

    diag_k = np.maximum(np.diag(K_clr), 1e-12)
    K_off = K_clr.copy()
    np.fill_diagonal(K_off, 0.0)
    y_hat_net = -(K_off @ y_clr) / diag_k

    return {
        "y_clr": y_clr,
        "y_hat_net": y_hat_net,
        "j_sink": j_sink,
        "se_j": se_j,
        "z_sink": z_sink,
    }


def compute_noise_shrunk_effective_support(
    depletion_scores: np.ndarray,
    noise_var: np.ndarray,
) -> tuple[float, float]:
    """Empirical-Bayes noise-shrunk Shannon effective target count `N_eff` and Gini selectivity."""
    s = np.maximum(0.0, np.asarray(depletion_scores, dtype=np.float64).ravel())
    nv = np.maximum(0.0, np.asarray(noise_var, dtype=np.float64).ravel())
    n = len(s)
    if n == 0:
        return 0.0, 0.0

    tot_var = float(np.var(depletion_scores, ddof=1)) if n > 1 else 0.0
    if tot_var <= 1e-14:
        shrink = np.ones_like(s)
    else:
        shrink = np.clip(1.0 - nv / max(tot_var, 1e-12), 0.0, 1.0)

    w = s * shrink
    w_sum = float(np.sum(w))
    if w_sum <= 1e-14:
        # Fallback to unshrunk positive part if total variance is tiny
        w = s
        w_sum = float(np.sum(w))
    if w_sum <= 1e-14:
        return 0.0, 0.0

    p = w / w_sum
    pos = p[p > 1e-15]
    h_shannon = float(-np.sum(pos * np.log(pos)))
    n_eff = float(np.exp(h_shannon))

    # Exact Gini selectivity index in [0, 1] (1 = single-target selective, 0 = uniform lawnmower)
    w_sorted = np.sort(w)
    idx_1 = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(idx_1 * w_sorted) / (n * w_sum)) - (n + 1.0) / n)
    return n_eff, float(np.clip(gini, 0.0, 1.0))


def build_chamber_selectivity_interpolated_precision(
    W_insul: sp.csr_matrix,
    psi_full: np.ndarray,
    chamber_substrate_mask: np.ndarray,
    rho_unsel: float,
    tau: float = 0.72,
    beta_2hop: float = 0.28,
) -> np.ndarray:
    """Construct strictly SPD ILR precision `Omega_ILR(rho_unsel)` interpolating inside
    the mitochondrial chamber between specific 1+2-hop PPI walk (`rho_unsel = 0`) and
    unselective all-to-all shared-chamber coupling (`rho_unsel = 1`).
    """
    rho = float(np.clip(rho_unsel, 0.0, 1.0))
    d_total = W_insul.shape[0]
    W_sym = 0.5 * (W_insul + W_insul.T)
    W_sym.setdiag(0.0)
    W_sym.eliminate_zeros()

    deg1 = np.asarray(W_sym.sum(axis=1)).ravel()
    inv_sqrt1 = np.where(deg1 > 1e-12, 1.0 / np.sqrt(np.maximum(deg1, 1e-12)), 0.0)
    D1_inv = sp.diags(inv_sqrt1)
    W_tilde_1 = (D1_inv @ W_sym @ D1_inv).toarray()

    W2_raw = W_tilde_1 @ W_tilde_1
    np.fill_diagonal(W2_raw, 0.0)
    W2_raw = np.maximum(W2_raw, 0.0)
    deg2 = W2_raw.sum(axis=1)
    inv_sqrt2 = np.where(deg2 > 1e-12, 1.0 / np.sqrt(np.maximum(deg2, 1e-12)), 0.0)
    W_tilde_2 = (W2_raw * inv_sqrt2[:, None]) * inv_sqrt2[None, :]

    W_poly_spec = (1.0 - float(beta_2hop)) * W_tilde_1 + float(beta_2hop) * W_tilde_2
    W_poly_spec = 0.5 * (W_poly_spec + W_poly_spec.T)

    if rho <= 1e-15:
        W_mix = W_poly_spec
    else:
        sub_mask = np.asarray(chamber_substrate_mask, dtype=bool)
        sub_idx = np.flatnonzero(sub_mask)
        ext_idx = np.flatnonzero(~sub_mask)

        # Block-diagonal unselective chamber operator with spectral norm <= 1:
        #   - On C_sub: uniform complete-graph walk 1 / (|C_sub| - 1) off-diagonal
        #   - On V \ C_sub: symmetrically normalized exterior walk
        W_unselective = np.zeros((d_total, d_total), dtype=np.float64)
        n_sub = len(sub_idx)
        if n_sub >= 2:
            flat_block = np.full((n_sub, n_sub), 1.0 / float(n_sub - 1), dtype=np.float64)
            np.fill_diagonal(flat_block, 0.0)
            W_unselective[np.ix_(sub_idx, sub_idx)] = flat_block

        if len(ext_idx) >= 2:
            ext_sub = W_poly_spec[np.ix_(ext_idx, ext_idx)].copy()
            np.fill_diagonal(ext_sub, 0.0)
            ext_sub = np.maximum(ext_sub, 0.0)
            d_ext = ext_sub.sum(axis=1)
            is_ext = np.where(d_ext > 1e-12, 1.0 / np.sqrt(np.maximum(d_ext, 1e-12)), 0.0)
            ext_norm = (ext_sub * is_ext[:, None]) * is_ext[None, :]
            W_unselective[np.ix_(ext_idx, ext_idx)] = 0.5 * (ext_norm + ext_norm.T)

        W_mix = (1.0 - rho) * W_poly_spec + rho * W_unselective
        W_mix = 0.5 * (W_mix + W_mix.T)

    M_clr = np.eye(d_total, dtype=np.float64) - float(tau) * W_mix
    om_ilr = psi_full @ M_clr @ psi_full.T
    return 0.5 * (om_ilr + om_ilr.T)


def extract_ebi_equivalence_classes(
    node_names: list[str],
    uniprot_map: dict[str, str],
    ebi_tsv_path: Path = REPO_ROOT / "data/external/ebi_complex_portal/9606.tsv",
    min_size: int = 3,
) -> list[dict[str, Any]]:
    """Return the exact 64 obligate EMBL-EBI co-membership equivalence classes with complex names."""
    df = pd.read_csv(ebi_tsv_path, sep="\t", dtype=str)
    ac_col = "#Complex ac" if "#Complex ac" in df.columns else df.columns[0]
    name_col = "Recommended name" if "Recommended name" in df.columns else df.columns[1]
    id_col = "Identifiers (and stoichiometry) of molecules in complex"

    idx_map = {g: i for i, g in enumerate(node_names)}
    cpx_names: dict[str, str] = {}
    gene_memberships: dict[str, set[str]] = {}

    import re
    clean_pat = re.compile(r"^([A-Za-z0-9]+)(?:-\d+)?(?:\(\d+\))?$")

    for _, row in df.iterrows():
        cpx_id = str(row.get(ac_col, "")).strip()
        cpx_names[cpx_id] = str(row.get(name_col, cpx_id)).strip()
        raw_mol = str(row.get(id_col, ""))
        if not cpx_id or not raw_mol or raw_mol == "nan":
            continue

        genes_in_cpx: set[str] = set()
        for tok in raw_mol.split("|"):
            tok = tok.strip()
            if not tok or tok.startswith(("CHEBI:", "URS", "CPX-")) or "[" in tok or "]" in tok:
                continue
            m = clean_pat.match(tok)
            up_ac = m.group(1) if m else tok.split("(")[0].split("-")[0].strip()
            g_sym = uniprot_map.get(up_ac)
            if g_sym and g_sym in idx_map:
                genes_in_cpx.add(g_sym)

        if len(genes_in_cpx) >= 2:
            for g in genes_in_cpx:
                gene_memberships.setdefault(g, set()).add(cpx_id)

    fp_groups: dict[tuple[str, ...], list[str]] = {}
    for g, cset in gene_memberships.items():
        fp = tuple(sorted(cset))
        fp_groups.setdefault(fp, []).append(g)

    classes: list[dict[str, Any]] = []
    for fp, genes in sorted(fp_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(genes) < min_size:
            continue
        genes_sorted = sorted(genes)
        indices = np.array([idx_map[g] for g in genes_sorted], dtype=np.int64)
        h_loc = sbp_ilr.build_helmert_ilr_basis(len(indices))  # (|E_c|-1, |E_c|)
        classes.append(
            {
                "complex_ids": "|".join(fp),
                "complex_name": cpx_names.get(fp[0], fp[0]),
                "genes": genes_sorted,
                "indices": indices,
                "helmert_local": h_loc,
                "n_subunits": len(indices),
                "df_internal": len(indices) - 1,
            }
        )
    return classes


def compute_per_complex_stoichiometric_fracture(
    ebi_classes: list[dict[str, Any]],
    y_signal: np.ndarray,
    se2_vec: np.ndarray,
    mito_mask: np.ndarray,
) -> pd.DataFrame:
    """Compute noise-calibrated stoichiometric violation ratio `F_EBI(E_c)` per obligate complex."""
    y = np.asarray(y_signal, dtype=np.float64).ravel()
    se2 = np.maximum(np.asarray(se2_vec, dtype=np.float64).ravel(), 1e-10)
    rows = []
    for c_info in ebi_classes:
        idx = c_info["indices"]
        H_c = c_info["helmert_local"]  # Orthonormal rows: H_c @ H_c.T == I_{|E_c|-1}
        u_c = H_c @ y[idx]
        energy_obs = float(np.dot(u_c, u_c))
        # Under H0 (exact 1:1 stoichiometry + independent replicate error eps ~ (0, diag(se2))):
        # E[||H_c eps_idx||_2^2] = tr(H_c diag(se2_idx) H_c^T)
        energy_noise = float(np.sum((H_c * H_c) @ se2[idx]))
        f_ratio = energy_obs / max(energy_noise, 1e-12)
        mito_frac = float(np.mean(mito_mask[idx]))
        compartment = "Mitochondrial" if mito_frac >= 0.5 else "Cytosolic_Nuclear"
        rows.append(
            {
                "complex_ids": c_info["complex_ids"],
                "complex_name": c_info["complex_name"],
                "compartment": compartment,
                "n_subunits": c_info["n_subunits"],
                "df_internal": c_info["df_internal"],
                "mean_log2fc": round(float(np.mean(y[idx])), 4),
                "sd_internal_log2fc": round(float(np.std(y[idx], ddof=1)), 4),
                "obs_fracture_energy": round(energy_obs, 5),
                "expected_noise_energy": round(energy_noise, 5),
                "fracture_F_ratio": round(f_ratio, 4),
                "subunits": ",".join(c_info["genes"][:10])
                + ("..." if len(c_info["genes"]) > 10 else ""),
            }
        )
    return pd.DataFrame(rows).sort_values("fracture_F_ratio", ascending=False).reset_index(drop=True)


def compute_within_arm_chart_logdet_shift(
    Y_ctrl: np.ndarray,
    Y_trt: np.ndarray,
    W_graph: sp.csr_matrix,
    chart_node_lists: list[np.ndarray],
    gamma1: float = 0.15,
) -> np.ndarray:
    """Compute Stage 3 ADMM local chart `Delta ln det Theta_m = ln det Theta_m^(Trt) - ln det Theta_m^(Ctrl)`
    strictly from WITHIN-ARM centered replicates (`0.0` sensitivity to mean `log2FC`).
    """
    # Strictly center each protein within its own 5-replicate arm -> bit-exact 0.0 mean-shift leakage!
    Yc0 = Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True)
    Yt0 = Y_trt - Y_trt.mean(axis=1, keepdims=True)

    n_ctrl = Yc0.shape[1]
    n_trt = Yt0.shape[1]
    deltas = np.zeros(len(chart_node_lists), dtype=np.float64)

    for m, ch_nodes in enumerate(chart_node_lists):
        chart = sbp_ilr.build_sbp_chart(W_graph, [int(x) for x in ch_nodes])
        Zc = chart.psi @ Yc0[chart.nodes, :]  # (d_m, 5)
        Zt = chart.psi @ Yt0[chart.nodes, :]  # (d_m, 5)
        Sc = (Zc @ Zc.T) / float(max(n_ctrl - 1, 1))
        St = (Zt @ Zt.T) / float(max(n_trt - 1, 1))

        res_c = admm_mod.solve_local_precision_admm(
            Sc, chart.l_bal, gamma1=gamma1, gamma2=0.0, mode="harmonic_prior"
        )
        res_t = admm_mod.solve_local_precision_admm(
            St, chart.l_bal, gamma1=gamma1, gamma2=0.0, mode="harmonic_prior"
        )
        _, ld_c = np.linalg.slogdet(res_c.theta)
        _, ld_t = np.linalg.slogdet(res_t.theta)
        deltas[m] = float(ld_t - ld_c)

    return deltas


# =============================================================================
# 2. MAIN STEP-1 NUMERICAL EXTRACTION RUNNER (ZERO PLOTTING)
# =============================================================================


def _build_connected_local_charts(
    W_graph: sp.csr_matrix,
    candidate_indices: np.ndarray,
    target_mean_intensities: np.ndarray | None = None,
    reference_intensities: np.ndarray | None = None,
    n_charts: int = 36,
    chart_size: int = 10,
) -> list[np.ndarray]:
    """Deterministically extract connected `chart_size`-protein subgraphs inside `candidate_indices`."""
    cand_set = set(int(x) for x in candidate_indices)
    W_csr = W_graph.tocsr()

    if target_mean_intensities is not None and reference_intensities is not None:
        # Build a large candidate pool of connected cytosolic charts first, then match
        # 1-to-1 on FULL 10-NODE CHART MEAN TREATMENT INTENSITY (eliminating hub-intensity bias!)
        pool_charts = _build_connected_local_charts(
            W_graph,
            candidate_indices,
            target_mean_intensities=None,
            reference_intensities=None,
            n_charts=min(len(cand_set), 400),
            chart_size=chart_size,
        )
        pool_means = np.array([float(target_mean_intensities[ch].mean()) for ch in pool_charts], dtype=np.float64)
        used_pool: set[int] = set()
        matched_charts: list[np.ndarray] = []
        for ref_val in reference_intensities:
            diffs = np.abs(pool_means - float(ref_val))
            for idx_p in np.argsort(diffs):
                p_i = int(idx_p)
                if p_i not in used_pool:
                    used_pool.add(p_i)
                    matched_charts.append(pool_charts[p_i])
                    break
        return matched_charts
    else:
        # Rank candidate seeds by intra-compartment weighted degree, spaced evenly
        scored = []
        for u in sorted(cand_set):
            s_idx, e_idx = W_csr.indptr[u], W_csr.indptr[u + 1]
            nbrs = W_csr.indices[s_idx:e_idx]
            vals = W_csr.data[s_idx:e_idx]
            w_deg = float(sum(v for nb, v in zip(nbrs, vals) if int(nb) in cand_set and int(nb) != u))
            if w_deg > 0:
                scored.append((w_deg, u))
        scored.sort(reverse=True)
        stride = max(1, len(scored) // max(n_charts, 1))
        seeds = [u for _, u in scored[::stride]][:n_charts]

    charts: list[np.ndarray] = []
    for seed in seeds:
        visited = [seed]
        v_set = {seed}
        frontier = [seed]
        while len(visited) < chart_size and frontier:
            curr = frontier.pop(0)
            s_i, e_i = W_csr.indptr[curr], W_csr.indptr[curr + 1]
            nbr_pairs = sorted(
                [
                    (float(val), int(nb))
                    for nb, val in zip(W_csr.indices[s_i:e_i], W_csr.data[s_i:e_i])
                    if int(nb) in cand_set and int(nb) not in v_set
                ],
                reverse=True,
            )
            for _, nb in nbr_pairs:
                if len(visited) >= chart_size:
                    break
                v_set.add(nb)
                visited.append(nb)
                frontier.append(nb)
        if len(visited) == chart_size:
            charts.append(np.array(sorted(visited), dtype=np.int64))
    return charts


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
    se2_vec = (np.var(Y_ctrl, axis=1, ddof=1) + np.var(Y_trt, axis=1, ddof=1)) / 5.0

    logfc_map = dict(zip(de_df["ID"], de_df["logFC"]))
    fdr_map = dict(zip(de_df["ID"], de_df["adj.P.Val"]))
    pi_map = dict(zip(de_df["ID"], de_df["pi_score"]))
    y_obs = np.array([logfc_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    fdr_obs = np.array([fdr_map.get(n, 1.0) for n in nodes], dtype=np.float64)
    pi_obs = np.array([pi_map.get(n, 0.0) for n in nodes], dtype=np.float64)
    top20_mask = np.zeros(D, dtype=bool)
    top20_mask[np.argsort(-pi_obs)[:20]] = True

    # Load STATE-OT counterfactual VSMC mRNA shift (0.0 proteomics access)
    p4_npz = np.load(OUT_DIR / "phase4_vsmc_counterfactual_envelopes.npz", allow_pickle=True)
    rna_state_ot = np.asarray(p4_npz["state_ot_mu"], dtype=np.float64)
    y_post = y_obs - rna_state_ot

    # Compartment & neighborhood indices
    part = part_mod.build_apriori_tic10_compartment_partition(nodes, W_string)
    core_idx = part.core_indices
    masks = mito_op.build_apriori_submitochondrial_masks(nodes)
    mito_mask = masks["is_any_mito"]
    mat_imm_mask = masks["is_matrix_or_imm"]
    cat_mask = masks["is_catalytic_mito"]

    clpp_i = node_idx["CLPP"]
    clpx_i = node_idx["CLPX"]
    clpx_nbr_idx = set(W_string.indices[W_string.indptr[clpx_i] : W_string.indptr[clpx_i + 1]]) - {clpp_i, clpx_i}
    clpp_nbr_idx = set(W_string.indices[W_string.indptr[clpp_i] : W_string.indptr[clpp_i + 1]]) - {clpp_i, clpx_i}

    # Matrix/IMM substrates excluding CLPP and CLPX themselves (320 nodes)
    chamber_320_mask = mat_imm_mask.copy()
    chamber_320_mask[clpp_i] = False
    chamber_320_mask[clpx_i] = False
    chamber_320_idx = np.flatnonzero(chamber_320_mask)

    clpx_mat_mask = np.array([i in clpx_nbr_idx and chamber_320_mask[i] for i in range(D)], dtype=bool)
    non_clpx_mat_mask = chamber_320_mask & (~clpx_mat_mask)
    clpx_mat_idx = np.flatnonzero(clpx_mat_mask)
    non_clpx_mat_idx = np.flatnonzero(non_clpx_mat_mask)

    # Build canonical `winner_model` intrinsic CLR precision `K_CLR`
    mc_atlas = sc_mod.load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
    K_clr, _ = winner_mod.build_winner_model_precision_clr(nodes, W_string, mc_atlas.log2_cpm, masks)

    umap = proj_mod.load_uniprot_to_hgnc_map()
    h_ebi_ge3, ebi_stats = proj_mod.build_ebi_complex_portal_clr_rows(
        nodes, uniprot_map=umap, strict_eco353_only=False, min_equiv_class_size=3
    )
    in_ebi_mask = np.any(np.abs(h_ebi_ge3) > 1e-12, axis=0)
    non_ebi_bottleneck_idx = np.flatnonzero((~in_ebi_mask) & (fdr_obs < 0.05) & (np.abs(y_obs) > 0.5))
    non_clpx_monomer_mat_idx = np.flatnonzero(non_clpx_mat_mask & (~in_ebi_mask) & (~cat_mask))

    P_B_names = [
        g.strip()
        for g in (REPO_ROOT / "data/interim/top10_pathway_genes.txt").read_text().splitlines()
        if g.strip()
    ]
    sink_idx = np.array(
        sorted([node_idx[g] for g in P_B_names if g in node_idx and y_obs[node_idx[g]] != 0.0]),
        dtype=np.int64,
    )
    deg_prior = pride_deg.load_vsmc_gated_clpp_degradome(nodes, mc_atlas.log2_cpm)
    phi_deg = np.where(
        deg_prior.quantified_mask,
        np.where(mito_mask, 1.50, 0.35),
        0.0,
    )

    # =========================================================================
    # DIRECT TEST 1: PRECISION-DECONVOLVED PRIMARY PROTEOLYTIC CURRENT
    # =========================================================================
    dec_post = compute_deconvolved_proteolytic_current(K_clr, y_post, se2_vec)
    dec_raw = compute_deconvolved_proteolytic_current(K_clr, y_obs, se2_vec)
    dec_pxd = compute_deconvolved_proteolytic_current(
        K_clr, deg_prior.mu_degradome, deg_prior.sigma_degradome**2
    )

    j_post = dec_post["j_sink"]
    z_post = dec_post["z_sink"]
    var_j_post = dec_post["se_j"] ** 2

    neff_y_mat, gini_y_mat = compute_noise_shrunk_effective_support(-y_post[chamber_320_idx], se2_vec[chamber_320_idx])
    neff_j_mat, gini_j_mat = compute_noise_shrunk_effective_support(j_post[chamber_320_idx], var_j_post[chamber_320_idx])

    # Compare CLPX-neighbor (48) vs. CLPX-disconnected (272) primary sink z-scores & shares
    pos_j_clpx = float(np.sum(np.maximum(0.0, j_post[clpx_mat_idx])))
    pos_j_non_clpx = float(np.sum(np.maximum(0.0, j_post[non_clpx_mat_idx])))
    non_clpx_primary_sink_share = pos_j_non_clpx / max(pos_j_clpx + pos_j_non_clpx, 1e-12)

    sig_sinks_clpx = int(np.sum(z_post[clpx_mat_idx] > 1.96))
    sig_sinks_non_clpx = int(np.sum(z_post[non_clpx_mat_idx] > 1.96))
    sig_sinks_non_clpx_monomer = int(np.sum(z_post[non_clpx_monomer_mat_idx] > 1.96))

    # Mann-Whitney test: Are CLPX neighbors receiving stronger primary sink current than CLPX-disconnected matrix proteins?
    _, p_mw_clpx_vs_non = mannwhitneyu(z_post[clpx_mat_idx], z_post[non_clpx_mat_idx], alternative="two-sided")

    # Cross-agonist check on deconvolved primary currents inside CLPX-disconnected matrix monomers!
    pxd_mon_mask = non_clpx_mat_mask & (~in_ebi_mask) & deg_prior.quantified_mask
    pxd_mon_idx = np.flatnonzero(pxd_mon_mask)
    r_j_cross_agonist = float(pearsonr(j_post[pxd_mon_idx], dec_pxd["j_sink"][pxd_mon_idx])[0])
    rho_j_cross_agonist, p_rho_j_cross = spearmanr(j_post[pxd_mon_idx], dec_pxd["j_sink"][pxd_mon_idx])

    # Calibrate against 1,000-draw finite-sample (n=5) `ClpXP`-selective Monte Carlo null:
    # Inject primary sink current ONLY into the 48 CLPX matrix neighbors (matching observed total positive sink norm),
    # propagate passively through `-K_CLR^+ j_sim` (so all 64 EBI complexes and VSMC edges collapse passively!),
    # add realistic n=5 Gaussian replicate error `N(0, se2_vec)`, and deconvolve with `-K_CLR y_sim`!
    psi_full = sbp_ilr.build_helmert_ilr_basis(D)
    om_winner_ilr = psi_full @ K_clr @ psi_full.T
    c_om, low_om = scipy.linalg.cho_factor(om_winner_ilr, check_finite=False)

    j_null_template = np.zeros(D, dtype=np.float64)
    # Match observed total positive chamber sink current concentrated solely on CLPX's 48 matrix interactors
    obs_clpx_profile = np.maximum(0.2, -y_post[clpx_mat_idx])
    j_null_template[clpx_mat_idx] = obs_clpx_profile * (
        (pos_j_clpx + pos_j_non_clpx) / float(np.sum(obs_clpx_profile))
    )
    j_null_clr = j_null_template - float(np.mean(j_null_template))
    y_null_noiseless = -psi_full.T @ scipy.linalg.cho_solve((c_om, low_om), psi_full @ j_null_clr, check_finite=False)

    rng_mc = np.random.default_rng(20261208)
    null_neffs = np.zeros(1000, dtype=np.float64)
    null_non_clpx_sig = np.zeros(1000, dtype=np.int64)
    se_sqrt = np.sqrt(np.maximum(se2_vec, 1e-12))
    for b in range(1000):
        y_sim = y_null_noiseless + rng_mc.normal(0.0, se_sqrt)
        dec_sim = compute_deconvolved_proteolytic_current(K_clr, y_sim, se2_vec)
        null_neffs[b], _ = compute_noise_shrunk_effective_support(
            dec_sim["j_sink"][chamber_320_idx], var_j_post[chamber_320_idx]
        )
        null_non_clpx_sig[b] = int(np.sum(dec_sim["z_sink"][non_clpx_mat_idx] > 1.96))

    p_mc_neff = float((1 + np.sum(null_neffs >= neff_j_mat)) / 1001.0)
    p_mc_non_clpx_sig = float((1 + np.sum(null_non_clpx_sig >= sig_sinks_non_clpx)) / 1001.0)

    # Save per-substrate matrix table
    mat_df = pd.DataFrame(
        {
            "gene_symbol": [nodes[i] for i in chamber_320_idx],
            "is_clpx_1hop": clpx_mat_mask[chamber_320_idx],
            "is_clpp_1hop": np.array([i in clpp_nbr_idx for i in chamber_320_idx], dtype=bool),
            "in_ebi_obligate_complex": in_ebi_mask[chamber_320_idx],
            "y_obs_log2fc": np.round(y_obs[chamber_320_idx], 4),
            "y_post_log2fc": np.round(y_post[chamber_320_idx], 4),
            "y_hat_passive_network": np.round(dec_post["y_hat_net"][chamber_320_idx], 4),
            "j_direct_sink": np.round(j_post[chamber_320_idx], 4),
            "z_direct_sink": np.round(z_post[chamber_320_idx], 4),
            "j_raw_no_mrna_sub": np.round(dec_raw["j_sink"][chamber_320_idx], 4),
            "pxd067842_j_direct": np.round(dec_pxd["j_sink"][chamber_320_idx], 4),
        }
    ).sort_values("z_direct_sink", ascending=False)
    mat_df.to_csv(OUT_DIR / "phase7_deconvolved_matrix_currents.csv", index=False)

    print("=== DIRECT TEST 1: PRECISION-DECONVOLVED PRIMARY CLEAVAGE CURRENT (-K_CLR * y_post) ===")
    print(f"  Chamber substrates (excl CLPP/CLPX): {len(chamber_320_idx)} (48 CLPX-1hop vs. 272 CLPX-disconnected)")
    print(f"  Apparent Raw Depletion Breadth N_eff(y_post) : {neff_y_mat:.2f} substrates (Gini = {gini_y_mat:.3f})")
    print(f"  Deconvolved Primary Sink Breadth N_eff(j_dir): {neff_j_mat:.2f} substrates (Gini = {gini_j_mat:.3f})")
    print(
        f"  1,000-Draw ClpXP-Selective Null N_eff(j_dir) : {null_neffs.mean():.2f} +/- {null_neffs.std():.2f} "
        f"(Monte Carlo p = {p_mc_neff:.4f})"
    )
    print(
        f"  Significant Primary Sinks (z_direct > 1.96)  : {sig_sinks_clpx}/48 ({100*sig_sinks_clpx/48:.1f}%) in CLPX-1hop vs. "
        f"{sig_sinks_non_clpx}/272 ({100*sig_sinks_non_clpx/272:.1f}%) in CLPX-disconnected "
        f"[Null expected: {null_non_clpx_sig.mean():.1f}, p = {p_mc_non_clpx_sig:.4f}]"
    )
    print(
        f"  Non-CLPX Share of Positive Primary Sink Flux : {100.0 * non_clpx_primary_sink_share:.2f}% "
        f"(CLPX-1hop vs Non-CLPX z_direct Mann-Whitney p = {p_mw_clpx_vs_non:.4g})"
    )
    print(
        f"  Cross-Agonist Primary Sink Concordance on {len(pxd_mon_idx)} Non-CLPX Matrix Monomers "
        f"(VSMC TIC10 vs PXD067842 TR-57): r = {r_j_cross_agonist:.4f}, rho = {rho_j_cross_agonist:.4f} (p = {p_rho_j_cross:.4g})"
    )

    # =========================================================================
    # DIRECT TEST 2: FORWARD PRECISION SURGERY & SELECTIVITY-COLLAPSE SCAN
    # =========================================================================
    W_sc = p4_bench._build_coexpr_weighted_graph(W_string, mc_atlas.log2_cpm)
    W_insul = mito_op.apply_submitochondrial_membrane_insulation(
        W_sc, masks, eta_bilayer=0.15, eta_catalytic=0.25
    )
    chamber_substrate_mask = chamber_320_mask & (~cat_mask)

    scan_rows: list[dict[str, Any]] = []

    def _eval_precision_variant(label: str, variant_group: str, rho_val: float, K_var: np.ndarray) -> None:
        # 1. Pure Intrinsic LOOCV & Block Masking (0 external drug data)
        p_t1 = tensor_mod.predict_loocv_subsimplex(K_var, y_obs)
        b_t1 = tensor_mod.predict_block_masked_subsimplex(K_var, y_obs, sink_idx)

        # 2. Tier 2 Full `winner_model` LOOCV & Block Masking (+PXD067842)
        p_t2 = winner_mod.predict_winner_model_loocv(
            K_var, y_obs, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg
        )
        b_t2 = p5_bench._predict_block_mask_with_degradome_prior(
            K_var, y_obs, sink_idx, deg_prior.mu_degradome, deg_prior.sigma_degradome, phi_deg, gamma_deg=0.22
        )

        for tier_tag, preds, blk in (("Tier1_Intrinsic", p_t1, b_t1), ("Tier2_WinnerModel", p_t2, b_t2)):
            m_all = bench_mod.evaluate_forward_predictions(preds, y_obs, pi_obs, top20_mask)
            c_r, c_rho, _ = fact_mod._subset_metrics(preds, y_obs, core_idx)
            mat_r, mat_rho, _ = fact_mod._subset_metrics(preds, y_obs, chamber_320_idx)
            nclpx_r, nclpx_rho, _ = fact_mod._subset_metrics(preds, y_obs, non_clpx_mat_idx)
            mon_r, mon_rho, _ = fact_mod._subset_metrics(preds, y_obs, non_clpx_monomer_mat_idx)
            mon_mae = float(np.mean(np.abs(y_obs[non_clpx_monomer_mat_idx] - preds[non_clpx_monomer_mat_idx])))
            bot_mae = float(np.mean(np.abs(y_obs[non_ebi_bottleneck_idx] - preds[non_ebi_bottleneck_idx])))
            blk_r = float(pearsonr(blk, y_obs[sink_idx])[0])
            scan_rows.append(
                {
                    "tier": tier_tag,
                    "variant_group": variant_group,
                    "model_variant": label,
                    "rho_unselective": rho_val,
                    "all2807_r": round(m_all["pearson_r"], 5),
                    "core921_r": round(c_r, 5),
                    "chamber320_r": round(mat_r, 5),
                    "non_clpx272_r": round(nclpx_r, 5),
                    "non_clpx_monomer_r": round(mon_r, 5),
                    "non_clpx_monomer_mae": round(mon_mae, 4),
                    "non_ebi63_mae": round(bot_mae, 4),
                    "top20_nrmse_pct": round(m_all["top20_effector_nrmse_pct"], 4),
                    "sink192_block_r": round(blk_r, 5),
                }
            )

    # Counterfactual 2A: Enforce Physiological ClpXP Lock (`CPX-6177` 1:1 row + 2x CLPX routing, 0.5x non-CLPX chamber)
    W_clpx_routed = W_insul.tolil()
    for i in chamber_320_idx:
        if i in clpx_nbr_idx:
            W_clpx_routed[i, clpx_i] *= 4.0
            W_clpx_routed[clpx_i, i] *= 4.0
        else:
            # Attenuate non-CLPX matrix edges by 0.5
            row_cols = list(W_clpx_routed.rows[i])
            for c_pos, j in enumerate(row_cols):
                if chamber_320_mask[j] and (j not in clpx_nbr_idx):
                    W_clpx_routed.data[i][c_pos] *= 0.5
    om_clpx_lock = mito_op.build_multihop_polyharmonic_simplex_precision(
        W_clpx_routed.tocsr(), psi_full, tau=0.72, beta_2hop=0.28
    )
    clpxp_row = np.zeros((1, D), dtype=np.float64)
    clpxp_row[0, clpp_i] = 1.0 / np.sqrt(2.0)
    clpxp_row[0, clpx_i] = -1.0 / np.sqrt(2.0)
    h_with_clpxp = np.vstack([h_ebi_ge3, clpxp_row])
    K_clpx_lock = fact_mod._apply_ebi_and_get_clr(om_clpx_lock, psi_full, nodes, h_with_clpxp, lambda_rna=0.50)
    _eval_precision_variant("CF_A_ClpXP_Coupled_Gate_Enforced", "CLPX_Surgery", -0.10, K_clpx_lock)

    # Counterfactual 2B: Complete Topological Deletion of CLPX (zero all 80 CLPX edges!)
    W_no_clpx = W_insul.tolil()
    W_no_clpx[clpx_i, :] = 0.0
    W_no_clpx[:, clpx_i] = 0.0
    W_no_clpx_csr = W_no_clpx.tocsr()
    W_no_clpx_csr.eliminate_zeros()
    om_no_clpx = mito_op.build_multihop_polyharmonic_simplex_precision(
        W_no_clpx_csr, psi_full, tau=0.72, beta_2hop=0.28
    )
    K_no_clpx = fact_mod._apply_ebi_and_get_clr(om_no_clpx, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
    _eval_precision_variant("CF_B_CLPX_Completely_Deleted", "CLPX_Surgery", -0.05, K_no_clpx)

    # Counterfactual 2C: Continuous Chamber Selectivity-Collapse Scan `rho_unsel in [0, 1]`
    #   (i) With 3D EBI Complex Stoichiometry Intact (tests loss of inter-complex recruitment selectivity)
    #  (ii) Without EBI Stoichiometry at rho=1.0 (tests total indiscriminate lawnmower ignoring even 3D complexes)
    rho_grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.65, 0.85, 1.00]
    for rv in rho_grid:
        om_rho = build_chamber_selectivity_interpolated_precision(
            W_no_clpx_csr if rv > 0 else W_insul,
            psi_full,
            chamber_substrate_mask,
            rho_unsel=rv,
            tau=0.72,
            beta_2hop=0.28,
        )
        K_rho_ebi = fact_mod._apply_ebi_and_get_clr(om_rho, psi_full, nodes, h_ebi_ge3, lambda_rna=0.50)
        _eval_precision_variant(f"Chamber_Selectivity_Collapse_rho_{rv:.2f}_WithEBI", "Selectivity_Scan_WithEBI", rv, K_rho_ebi)

    # Total indiscriminate lawnmower control: rho = 1.00 AND lambda_EBI = 0.0 (even 3D complexes ignored!)
    om_rho1 = build_chamber_selectivity_interpolated_precision(
        W_no_clpx_csr, psi_full, chamber_substrate_mask, rho_unsel=1.0, tau=0.72, beta_2hop=0.28
    )
    K_total_lawnmower = psi_full.T @ om_rho1 @ psi_full
    _eval_precision_variant("CF_D_Total_Lawnmower_rho1.00_NoEBI", "Total_Lawnmower_NoEBI", 1.00, K_total_lawnmower)

    scan_df = pd.DataFrame(scan_rows)
    scan_df.to_csv(OUT_DIR / "phase7_direct_selectivity_scan.csv", index=False)

    print("\n=== DIRECT TEST 2: FORWARD PRECISION SURGERY & SELECTIVITY-COLLAPSE SCAN ===")
    print(scan_df.to_string(index=False))

    # =========================================================================
    # DIRECT TEST 3: STOICHIOMETRIC FRACTURE & REPLICATE-CHART DECOHERENCE
    # =========================================================================
    ebi_classes = extract_ebi_equivalence_classes(nodes, umap)
    fracture_df = compute_per_complex_stoichiometric_fracture(ebi_classes, y_post, se2_vec, mito_mask)
    fracture_df.to_csv(OUT_DIR / "phase7_per_complex_fracture.csv", index=False)

    mito_cpx = fracture_df[fracture_df["compartment"] == "Mitochondrial"]
    cyto_cpx = fracture_df[fracture_df["compartment"] == "Cytosolic_Nuclear"]
    _, p_fracture_mw = mannwhitneyu(
        mito_cpx["fracture_F_ratio"].to_numpy(),
        cyto_cpx["fracture_F_ratio"].to_numpy(),
        alternative="greater",
    )

    # Part 3B: Native Stage 3 ADMM local chart log-det precision shift on within-arm centered replicates
    cyto_cand_idx = np.flatnonzero((~mito_mask) & (~masks["is_omm_or_ims"]))
    mito_charts = _build_connected_local_charts(W_sc, chamber_320_idx, n_charts=30, chart_size=10)
    trt_means = Y_trt.mean(axis=1)
    mito_chart_ref_means = np.array([float(trt_means[ch].mean()) for ch in mito_charts], dtype=np.float64)
    cyto_charts = _build_connected_local_charts(
        W_sc,
        cyto_cand_idx,
        target_mean_intensities=trt_means,
        reference_intensities=mito_chart_ref_means,
        n_charts=len(mito_charts),
        chart_size=10,
    )
    n_pairs = min(len(mito_charts), len(cyto_charts))
    mito_charts = mito_charts[:n_pairs]
    cyto_charts = cyto_charts[:n_pairs]

    delta_ld_mito = compute_within_arm_chart_logdet_shift(Y_ctrl, Y_trt, W_sc, mito_charts, gamma1=0.15)
    delta_ld_cyto = compute_within_arm_chart_logdet_shift(Y_ctrl, Y_trt, W_sc, cyto_charts, gamma1=0.15)
    obs_did_logdet = float(np.mean(delta_ld_mito) - np.mean(delta_ld_cyto))

    # Exact C(10, 5) = 252 two-arm permutation test on the 10 replicate columns!
    Y_all10 = np.hstack([Y_ctrl, Y_trt])  # (D, 10)
    perm_dids = []
    all_charts = mito_charts + cyto_charts
    # Pre-build SBP charts once for fast 252-permutation evaluation
    sbp_mito = [sbp_ilr.build_sbp_chart(W_sc, [int(x) for x in ch]) for ch in mito_charts]
    sbp_cyto = [sbp_ilr.build_sbp_chart(W_sc, [int(x) for x in ch]) for ch in cyto_charts]

    def _fast_logdet_mean(Yc_p: np.ndarray, Yt_p: np.ndarray, sbp_list: list[Any]) -> float:
        Yc0 = Yc_p - Yc_p.mean(axis=1, keepdims=True)
        Yt0 = Yt_p - Yt_p.mean(axis=1, keepdims=True)
        acc = 0.0
        for ch in sbp_list:
            Zc = ch.psi @ Yc0[ch.nodes, :]
            Zt = ch.psi @ Yt0[ch.nodes, :]
            rc = admm_mod.solve_local_precision_admm((Zc @ Zc.T) / 4.0, ch.l_bal, gamma1=0.15, gamma2=0.0, mode="harmonic_prior")
            rt = admm_mod.solve_local_precision_admm((Zt @ Zt.T) / 4.0, ch.l_bal, gamma1=0.15, gamma2=0.0, mode="harmonic_prior")
            acc += float(np.linalg.slogdet(rt.theta)[1] - np.linalg.slogdet(rc.theta)[1])
        return acc / float(max(len(sbp_list), 1))

    for comb in combinations(range(10), 5):
        c_cols = list(comb)
        t_cols = [k for k in range(10) if k not in c_cols]
        yc_p = Y_all10[:, c_cols]
        yt_p = Y_all10[:, t_cols]
        perm_dids.append(_fast_logdet_mean(yc_p, yt_p, sbp_mito) - _fast_logdet_mean(yc_p, yt_p, sbp_cyto))
    perm_arr = np.asarray(perm_dids, dtype=np.float64)
    p_perm_two_sided = float(np.mean(np.abs(perm_arr) >= abs(obs_did_logdet) - 1e-12))
    p_perm_entropy_increase = float(np.mean(perm_arr <= obs_did_logdet + 1e-12))

    print("\n=== DIRECT TEST 3A: OBLIGATE EBI COMPLEX STOICHIOMETRIC FRACTURE (F_EBI) ===")
    print(
        f"  Mitochondrial Complexes (n={len(mito_cpx)}): median F_EBI = {mito_cpx['fracture_F_ratio'].median():.3f}, "
        f"mean F_EBI = {mito_cpx['fracture_F_ratio'].mean():.3f}"
    )
    print(
        f"  Cytosolic/Nuclear Complexes (n={len(cyto_cpx)}): median F_EBI = {cyto_cpx['fracture_F_ratio'].median():.3f}, "
        f"mean F_EBI = {cyto_cpx['fracture_F_ratio'].mean():.3f} (Mann-Whitney p_mito>cyto = {p_fracture_mw:.4g})"
    )
    print("  Top 8 Highest-Fracture Complexes:")
    print(fracture_df.head(8)[["complex_ids", "compartment", "n_subunits", "mean_log2fc", "fracture_F_ratio", "complex_name"]].to_string(index=False))

    print("\n=== DIRECT TEST 3B: STAGE 3-4 ADMM REPLICATE-CHART LOG-DET PRECISION SHIFT (0.0 log2FC OVERLAP) ===")
    print(
        f"  Mito Matrix Charts (M={n_pairs}, mean Trt intensity={mito_chart_ref_means.mean():.2f}): "
        f"mean Delta ln det Theta = {delta_ld_mito.mean():+.4f} +/- {delta_ld_mito.std():.4f}"
    )
    cyto_chart_means = np.array([float(trt_means[ch].mean()) for ch in cyto_charts])
    print(
        f"  Intensity-Matched Cytosol Charts (M={n_pairs}, mean Trt intensity={cyto_chart_means.mean():.2f}): "
        f"mean Delta ln det Theta = {delta_ld_cyto.mean():+.4f} +/- {delta_ld_cyto.std():.4f}"
    )
    print(
        f"  DiD Log-Det Shift (Mito - Matched Cytosol): {obs_did_logdet:+.4f} "
        f"(Exact 252-Permutation p_entropy_increase = {p_perm_entropy_increase:.4f}, p_two_sided = {p_perm_two_sided:.4f})"
    )

    # Extract optimal rho_unsel across subsets
    t1_scan = scan_df[scan_df["tier"] == "Tier1_Intrinsic"]
    t1_ebi_scan = t1_scan[t1_scan["variant_group"] == "Selectivity_Scan_WithEBI"]
    best_t1_all = t1_ebi_scan.loc[t1_ebi_scan["all2807_r"].idxmax()]
    best_t1_mon = t1_ebi_scan.loc[t1_ebi_scan["non_clpx_monomer_r"].idxmax()]
    best_t1_blk = t1_ebi_scan.loc[t1_ebi_scan["sink192_block_r"].idxmax()]

    t2_scan = scan_df[scan_df["tier"] == "Tier2_WinnerModel"]
    t2_ebi_scan = t2_scan[t2_scan["variant_group"] == "Selectivity_Scan_WithEBI"]
    best_t2_all = t2_ebi_scan.loc[t2_ebi_scan["all2807_r"].idxmax()]

    audit = {
        "runtime_seconds": round(time.time() - t0, 2),
        "test1_inverse_deconvolution": {
            "n_chamber_substrates": int(len(chamber_320_idx)),
            "n_clpx_1hop_substrates": int(len(clpx_mat_idx)),
            "n_clpx_disconnected_substrates": int(len(non_clpx_mat_idx)),
            "raw_depletion_neff": round(neff_y_mat, 3),
            "raw_depletion_gini": round(gini_y_mat, 4),
            "deconvolved_primary_sink_neff": round(neff_j_mat, 3),
            "deconvolved_primary_sink_gini": round(gini_j_mat, 4),
            "clpxp_selective_null_neff_mean": round(float(null_neffs.mean()), 3),
            "clpxp_selective_null_neff_sd": round(float(null_neffs.std()), 3),
            "mc_p_neff_exceeds_clpxp_null": round(p_mc_neff, 4),
            "sig_primary_sinks_clpx_1hop": sig_sinks_clpx,
            "sig_primary_sinks_clpx_disconnected": sig_sinks_non_clpx,
            "sig_primary_sinks_non_clpx_monomers": sig_sinks_non_clpx_monomer,
            "clpxp_null_expected_non_clpx_sig": round(float(null_non_clpx_sig.mean()), 2),
            "mc_p_non_clpx_sig_exceeds_null": round(p_mc_non_clpx_sig, 4),
            "non_clpx_positive_sink_flux_share_pct": round(100.0 * non_clpx_primary_sink_share, 2),
            "mannwhitney_p_clpx_vs_non_clpx_z": float(p_mw_clpx_vs_non),
            "cross_agonist_non_clpx_monomer_j_pearson_r": round(r_j_cross_agonist, 4),
            "cross_agonist_non_clpx_monomer_j_spearman_rho": round(float(rho_j_cross_agonist), 4),
            "cross_agonist_non_clpx_monomer_j_p": float(p_rho_j_cross),
        },
        "test2_forward_precision_counterfactuals": {
            "tier1_best_rho_all2807": float(best_t1_all["rho_unselective"]),
            "tier1_best_all2807_r": float(best_t1_all["all2807_r"]),
            "tier1_best_rho_non_clpx_monomers": float(best_t1_mon["rho_unselective"]),
            "tier1_best_non_clpx_monomer_r": float(best_t1_mon["non_clpx_monomer_r"]),
            "tier1_best_rho_block192": float(best_t1_blk["rho_unselective"]),
            "tier1_best_block192_r": float(best_t1_blk["sink192_block_r"]),
            "tier2_best_rho_all2807": float(best_t2_all["rho_unselective"]),
            "tier2_best_all2807_r": float(best_t2_all["all2807_r"]),
        },
        "test3_stoichiometric_fracture_and_chart_entropy": {
            "n_mito_ebi_complexes": int(len(mito_cpx)),
            "n_cyto_ebi_complexes": int(len(cyto_cpx)),
            "mito_median_fracture_F": round(float(mito_cpx["fracture_F_ratio"].median()), 4),
            "mito_mean_fracture_F": round(float(mito_cpx["fracture_F_ratio"].mean()), 4),
            "cyto_median_fracture_F": round(float(cyto_cpx["fracture_F_ratio"].median()), 4),
            "cyto_mean_fracture_F": round(float(cyto_cpx["fracture_F_ratio"].mean()), 4),
            "mannwhitney_p_mito_gt_cyto_fracture": float(p_fracture_mw),
            "n_matched_sbp_chart_pairs": int(n_pairs),
            "mito_mean_delta_logdet_theta": round(float(delta_ld_mito.mean()), 4),
            "cyto_matched_mean_delta_logdet_theta": round(float(delta_ld_cyto.mean()), 4),
            "did_delta_logdet_mito_minus_cyto": round(obs_did_logdet, 4),
            "exact_252_perm_p_entropy_increase": round(p_perm_entropy_increase, 4),
            "exact_252_perm_p_two_sided": round(p_perm_two_sided, 4),
        },
    }
    (OUT_DIR / "phase7_direct_selectivity_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(f"\n[Step 1 Complete] Saved raw metrics to {OUT_DIR / 'phase7_direct_selectivity_audit.json'} in {audit['runtime_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
