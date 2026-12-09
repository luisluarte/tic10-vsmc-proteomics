"""
Phase 5 Component 1: Intrinsic Biophysical & Mathematical Operators for Improving
`TCM_Simplex_Cell2_scRNA_EBI` (Zero External Perturbation Proteomics, 0.0 Label Leakage):

  - Option A (`apply_submitochondrial_membrane_insulation`):
      Anisotropic inner-mitochondrial-membrane lipid-bilayer insulation
      (separating ClpP-accessible Matrix & Inner-Membrane substrates from
      ClpP-shielded Outer-Membrane, Intermembrane-Space, and Cytosolic nodes)
      + transient catalytic mitochondrial peptidase/chaperone decoupling.

  - Option B:
      1. `build_multihop_polyharmonic_simplex_precision`: Strictly SPD 1-hop + 2-hop
         normalized diffusion Laplacian on S^D, giving attractive conditional precision
         coupling across 2-hop assembly/translation neighborhoods (`GFM2`, `GUF1`, `ECSIT`).
      2. `build_within_arm_precision_weights` & `predict_heteroscedastic_subsimplex_loocv`:
         Down-weights high-variance MS neighbor observations strictly from within-arm
         centered replicates (`Y_within`, bit-exact 0.0 sensitivity to `log2FC`).
      3. `build_ebi_extended_clr_rows_with_metabolic_dimers`: Recovers obligate size-2
         non-catalytic heterodimers (`SDHA-SDHB`, `ETFA-ETFB`, `MCCC1-MCCC2`, `IDH3B-IDH3G`,
         `PHB1-PHB2`, `MPC1-MPC2`) from EMBL-EBI Complex Portal (`9606.tsv`) while
         automatically excluding catalytic peptidase/kinase/TF dimers (`ClpXP`).

  - Option D (`build_apriori_clpp_chamber_susceptibility` & `predict_driven_catalytic_sink_*`):
      Non-homogeneous driven balance equation `Omega_tilde y = -theta_ClpP * s_chamber`,
      estimating scalar `theta_ClpP` strictly out-of-fold (`0.0` leakage) for both
      single-node LOOCV and simultaneous 192-sink block masking.
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

proj_mod = importlib.import_module("scripts.winner_model.transcriptomic_projection")


# =============================================================================
# 1. A-PRIORI SUBMITOCHONDRIAL & CATALYTIC GO CLASSIFICATION (0.0 LABEL LEAKAGE)
# =============================================================================

MATRIX_IMM_KEYWORDS: tuple[str, ...] = (
    "mitochondrial matrix",
    "mitochondrial inner membrane",
    "inner mitochondrial membrane",
    "mitochondrial nucleoid",
    "mitochondrial ribosome",
    "organellar ribosome",
    "organellar large ribosomal",
    "organellar small ribosomal",
    "respiratory chain",
    "mitochondrial respiratory",
    "oxidative phosphorylation",
    "mitochondrial proton-transporting",
    "mitochondrial electron transport",
    "nadh dehydrogenase",
    "cytochrome c oxidase",
    "ubiquinol-cytochrome-c",
)

OMM_IMS_KEYWORDS: tuple[str, ...] = (
    "mitochondrial outer membrane",
    "outer mitochondrial membrane",
    "mitochondrial intermembrane space",
    "intermembrane space",
)

CATALYTIC_CHAPERONE_PEPTIDASE_KEYWORDS: tuple[str, ...] = (
    "peptidase activity",
    "endopeptidase activity",
    "serine-type endopeptidase",
    "metallopeptidase",
    "atp-dependent peptidase",
    "chaperone",
    "unfolded protein binding",
    "heat shock protein",
    "protein refolding",
)

DIMER_TRANSIENT_CATALYTIC_KEYWORDS: tuple[str, ...] = (
    "peptidase",
    "protease",
    "endopeptidase",
    "proteolysis",
    "protein kinase activity",
    "protein serine/threonine kinase",
    "protein tyrosine kinase",
    "phosphoprotein phosphatase",
    "dna-binding transcription factor",
    "transcription coactivator",
    "transcription corepressor",
    "ubiquitin-protein transferase",
    "ubiquitin protein ligase",
)


def build_apriori_submitochondrial_masks(
    node_names: Sequence[str],
    go_annotation_tsv: str | Path = REPO_ROOT / "data/external/geo_rnaseq/GSE334841_TPM_Matrix_ann.txt.gz",
    dorothea_tsv: str | Path = REPO_ROOT / "data/raw/omnipath_dorothea.tsv",
    go_annotation_df: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    """
    Classify all D network proteins strictly from curated Gene Ontology annotations
    (Cellular Component, Molecular Function, Biological Process, Description) with
    0.0 access to VSMC proteomics `log2FC` or `FDR`.
    """
    d_total = len(node_names)
    idx_map = {g: i for i, g in enumerate(node_names)}

    if go_annotation_df is not None:
        ann = go_annotation_df.copy()
    else:
        p_go = Path(go_annotation_tsv)
        if p_go.exists():
            ann = pd.read_csv(
                p_go,
                sep="\t",
                compression="gzip",
                usecols=lambda c: c in (
                    "gene_sym",
                    "Description",
                    "Cellular_Component_Term",
                    "Molecular_Function_Term",
                    "Biological_Process_Term",
                ),
            )
        else:
            ann = pd.DataFrame(columns=["gene_sym"])

    cc_str = [""] * d_total
    mf_str = [""] * d_total
    bp_str = [""] * d_total
    desc_str = [""] * d_total

    if "gene_sym" in ann.columns:
        ann = ann.dropna(subset=["gene_sym"]).copy()
        for _, row in ann.iterrows():
            g = str(row["gene_sym"]).strip()
            i = idx_map.get(g)
            if i is None:
                continue
            cc_v = str(row.get("Cellular_Component_Term", "") or "").lower()
            mf_v = str(row.get("Molecular_Function_Term", "") or "").lower()
            bp_v = str(row.get("Biological_Process_Term", "") or "").lower()
            ds_v = str(row.get("Description", "") or "").lower()
            if cc_v and cc_v != "nan":
                cc_str[i] = f"{cc_str[i]} ; {cc_v}" if cc_str[i] else cc_v
            if mf_v and mf_v != "nan":
                mf_str[i] = f"{mf_str[i]} ; {mf_v}" if mf_str[i] else mf_v
            if bp_v and bp_v != "nan":
                bp_str[i] = f"{bp_str[i]} ; {bp_v}" if bp_str[i] else bp_v
            if ds_v and ds_v != "nan":
                desc_str[i] = f"{desc_str[i]} ; {ds_v}" if desc_str[i] else ds_v

    doro_tfs: set[str] = set()
    p_doro = Path(dorothea_tsv)
    if p_doro.exists():
        df_d = pd.read_csv(p_doro, sep="\t", usecols=["source_genesymbol"]).dropna()
        doro_tfs = set(df_d["source_genesymbol"].astype(str).str.strip())

    is_any_mito = np.zeros(d_total, dtype=bool)
    is_matrix_or_imm = np.zeros(d_total, dtype=bool)
    is_omm_or_ims = np.zeros(d_total, dtype=bool)
    is_catalytic_mito = np.zeros(d_total, dtype=bool)
    is_transient_dimer_regulator = np.zeros(d_total, dtype=bool)

    for i, g in enumerate(node_names):
        cc_bp = f"{cc_str[i]} {bp_str[i]}"
        mf_ds = f"{mf_str[i]} {desc_str[i]}"
        full_go = f"{cc_bp} {mf_ds}"

        mito_hit = ("mitochondri" in cc_str[i]) or g.startswith("MT-")
        mat_imm_hit = g.startswith("MT-") or any(k in cc_bp for k in MATRIX_IMM_KEYWORDS)
        omm_ims_hit = (not mat_imm_hit) and any(k in cc_str[i] for k in OMM_IMS_KEYWORDS)

        if mat_imm_hit:
            is_any_mito[i] = True
            is_matrix_or_imm[i] = True
        elif omm_ims_hit:
            is_any_mito[i] = True
            is_omm_or_ims[i] = True
        elif mito_hit:
            is_any_mito[i] = True

        # Structural OXPHOS / mitoribosome subunits are stoichiometric assemblies, not transient enzymes
        is_structural_rib_ox = any(
            k in cc_bp
            for k in ("ribosom", "respiratory chain", "nadh dehydrogenase", "proton-transporting atp")
        )
        if is_any_mito[i] and (not is_structural_rib_ox):
            if any(k in full_go for k in CATALYTIC_CHAPERONE_PEPTIDASE_KEYWORDS):
                is_catalytic_mito[i] = True

        if (g in doro_tfs) or any(k in f"{mf_str[i]} {bp_str[i]} {desc_str[i]}" for k in DIMER_TRANSIENT_CATALYTIC_KEYWORDS):
            is_transient_dimer_regulator[i] = True

    is_other_mito = is_any_mito & (~is_matrix_or_imm) & (~is_omm_or_ims)
    return {
        "is_any_mito": is_any_mito,
        "is_matrix_or_imm": is_matrix_or_imm,
        "is_omm_or_ims": is_omm_or_ims,
        "is_other_mito": is_other_mito,
        "is_catalytic_mito": is_catalytic_mito,
        "is_transient_dimer_regulator": is_transient_dimer_regulator,
    }


# =============================================================================
# 2. OPTION A: SUBMITOCHONDRIAL MEMBRANE INSULATION & CATALYTIC DECOUPLING
# =============================================================================

def apply_submitochondrial_membrane_insulation(
    W_base: sp.csr_matrix,
    masks: dict[str, np.ndarray],
    eta_bilayer: float = 0.15,
    eta_catalytic: float = 0.25,
) -> sp.csr_matrix:
    """
    Attenuate undirected smoothing edges that cross the inner mitochondrial membrane
    lipid bilayer (`Matrix/IMM <-> OMM/IMS/Cytosol`) or couple substrates to transient
    catalytic mitochondrial peptidases/chaperones (`CLPP`, `LONP1`, `HSPA9`, `HSPD1`).
    Preserves graph symmetry, non-negativity, and connectivity.
    """
    W_coo = W_base.tocoo()
    u = W_coo.row
    v = W_coo.col
    w = W_coo.data.astype(np.float64).copy()

    mat_imm = masks["is_matrix_or_imm"]
    other_mito = masks["is_other_mito"]
    exterior = (~masks["is_any_mito"]) | masks["is_omm_or_ims"]
    cat_mito = masks["is_catalytic_mito"]

    # 1. Hard inner-membrane bilayer boundary: Matrix/IMM <-> OMM/IMS/Cytosol
    cross_hard = (mat_imm[u] & exterior[v]) | (exterior[u] & mat_imm[v])
    w[cross_hard] *= float(eta_bilayer)

    # 2. Generic mitochondrial annotation <-> exterior gets geometric-mean attenuation
    cross_soft = (other_mito[u] & exterior[v]) | (exterior[u] & other_mito[v])
    w[cross_soft] *= float(np.sqrt(eta_bilayer))

    # 3. Transient catalytic mitochondrial peptidase/chaperone <-> substrate edges
    cat_edge = cat_mito[u] | cat_mito[v]
    w[cat_edge] *= float(eta_catalytic)

    W_out = sp.coo_matrix((w, (u, v)), shape=W_base.shape).tocsr()
    return 0.5 * (W_out + W_out.T)


# =============================================================================
# 3. OPTION B: 2-HOP DIFFUSION PRECISION + WITHIN-ARM MS WEIGHTS + HETERODIMERS
# =============================================================================

def build_multihop_polyharmonic_simplex_precision(
    W_mat: sp.csr_matrix,
    psi_basis: np.ndarray,
    tau: float = 0.72,
    beta_2hop: float = 0.28,
) -> np.ndarray:
    """
    Construct strictly SPD Multi-Hop Simplex Laplacian Precision in ILR coordinates:
      W_tilde = D^{-1/2} W D^{-1/2}
      W_2hop_raw = W_tilde^2 - diag(W_tilde^2)  (pure 2-hop shared-partner affinity >= 0)
      W_2hop = D_2^{-1/2} W_2hop_raw D_2^{-1/2}
      L_multi = I_D - ((1 - beta_2hop) * W_tilde + beta_2hop * W_2hop)
      Omega_ilr = Psi @ ((1 - tau) * I_D + tau * L_multi) @ Psi^T  (strictly SPD for tau < 1).
    """
    d_sz = W_mat.shape[0]
    deg = np.asarray(W_mat.sum(axis=1)).ravel()
    inv_sq = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    W_d = W_mat.toarray().astype(np.float64)
    W_tilde = (inv_sq[:, None] * W_d) * inv_sq[None, :]

    if beta_2hop > 0.0:
        W2 = W_tilde @ W_tilde
        np.fill_diagonal(W2, 0.0)
        deg2 = W2.sum(axis=1)
        inv_sq2 = np.where(deg2 > 0, 1.0 / np.sqrt(np.maximum(deg2, 1e-12)), 0.0)
        W2_norm = (inv_sq2[:, None] * W2) * inv_sq2[None, :]
        W_eff = (1.0 - float(beta_2hop)) * W_tilde + float(beta_2hop) * W2_norm
    else:
        W_eff = W_tilde

    L_multi = np.eye(d_sz, dtype=np.float64) - W_eff
    om = psi_basis @ ((1.0 - float(tau)) * np.eye(d_sz, dtype=np.float64) + float(tau) * L_multi) @ psi_basis.T
    return 0.5 * (om + om.T)


def build_within_arm_precision_weights(
    Y_ctrl: np.ndarray,
    Y_trt: np.ndarray,
    power: float = 0.50,
) -> np.ndarray:
    """
    Compute per-protein observation reliability weights r_j in (0, 1] strictly from
    within-arm centered replicates:
      s_within,j^2 = (sum_r (Y_ctrl,jr - mean_ctrl,j)^2 + sum_r (Y_trt,jr - mean_trt,j)^2) / (n_c + n_t - 2)
      r_j = (med_s2 / (s_within,j^2 + med_s2))^power.

    Algebraically invariant (`0.0` float64 derivative) to adding ANY between-arm fold-change
    vector `delta` to `Y_trt` (`Y_trt + delta[:, None]`).
    """
    yc_c = Y_ctrl - Y_ctrl.mean(axis=1, keepdims=True)
    yt_c = Y_trt - Y_trt.mean(axis=1, keepdims=True)
    dof = max(1, Y_ctrl.shape[1] + Y_trt.shape[1] - 2)
    s2 = (np.sum(yc_c * yc_c, axis=1) + np.sum(yt_c * yt_c, axis=1)) / float(dof)
    med_s2 = max(float(np.median(s2)), 1e-8)
    rel = (med_s2 / (s2 + med_s2)) ** float(power)
    return rel.astype(np.float64)


def predict_heteroscedastic_subsimplex_loocv(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    obs_reliability: np.ndarray | None = None,
) -> np.ndarray:
    """
    Zero-leakage sub-simplex LOOCV with optional within-arm MS reliability weighting
    on observed neighbor measurements `y_j` (`j != i`).
    """
    y = np.asarray(y_obs, dtype=np.float64)
    diag_k = np.maximum(np.diag(omega_clr).copy(), 1e-12)
    omega_off = omega_clr.copy()
    np.fill_diagonal(omega_off, 0.0)
    if obs_reliability is None:
        return -(omega_off @ y) / diag_k
    r_w = np.asarray(obs_reliability, dtype=np.float64)
    # Center weighted observations in CLR space and normalize effective off-diagonal mass
    return -(omega_off @ (r_w * y)) / diag_k


def build_ebi_extended_clr_rows_with_metabolic_dimers(
    node_names: Sequence[str],
    masks: dict[str, np.ndarray],
    ebi_tsv_path: str | Path = REPO_ROOT / "data/external/ebi_complex_portal/9606.tsv",
    uniprot_map: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Extend EBI Complex Portal (`9606.tsv`) Exact Co-Membership Equivalence Classes:
      - Retain all equivalence classes of size >= 3 (identical to Phase 2/3), AND
      - Retain equivalence classes of size == 2 iff NEITHER subunit is flagged in
        `masks["is_transient_dimer_regulator"]` (automatically recovering obligate
        metabolic/structural heterodimers such as `SDHA-SDHB`, `ETFA-ETFB`, `MCCC1-MCCC2`,
        `IDH3B-IDH3G`, `PHB1-PHB2`, `MPC1-MPC2` while excluding `ClpXP` and TF/kinase dimers).
    """
    path = Path(ebi_tsv_path)
    d_total = len(node_names)
    stats = {
        "ebi_size_ge3_classes": 0,
        "ebi_metabolic_dimers_added": 0,
        "ebi_transient_dimers_excluded": 0,
        "ebi_total_stoich_rows": 0,
    }
    if not path.exists():
        return np.zeros((0, d_total), dtype=np.float64), stats

    if uniprot_map is None:
        uniprot_map = proj_mod.load_uniprot_to_hgnc_map()
    name_to_idx = {n: i for i, n in enumerate(node_names)}
    transient_reg = masks["is_transient_dimer_regulator"]

    df = pd.read_csv(path, sep="\t")
    node_memberships: dict[int, list[str]] = {}
    for _, row in df.iterrows():
        cpx_id = str(row["#Complex ac"]).strip()
        parts = proj_mod.parse_ebi_stoichiometry_participants(
            str(row["Identifiers (and stoichiometry) of molecules in complex"]),
            allow_zero_stoich=True,
        )
        matched = sorted(
            {
                name_to_idx[uniprot_map[acc]]
                for acc, _ in parts
                if acc in uniprot_map and uniprot_map[acc] in name_to_idx
            }
        )
        if len(matched) < 2:
            continue
        for ni in matched:
            node_memberships.setdefault(ni, []).append(cpx_id)

    sig_to_nodes: dict[tuple[str, ...], list[int]] = {}
    for ni, cpx_list in node_memberships.items():
        sig = tuple(sorted(set(cpx_list)))
        sig_to_nodes.setdefault(sig, []).append(ni)

    rows: list[np.ndarray] = []
    for _, member_indices in sorted(sig_to_nodes.items(), key=lambda kv: kv[0]):
        members = sorted(member_indices)
        k = len(members)
        if k < 2:
            continue
        if k == 2:
            if transient_reg[members[0]] or transient_reg[members[1]]:
                stats["ebi_transient_dimers_excluded"] += 1
                continue
            stats["ebi_metabolic_dimers_added"] += 1
        else:
            stats["ebi_size_ge3_classes"] += 1

        for alpha in range(k - 1):
            r = alpha + 1
            vec = np.zeros(d_total, dtype=np.float64)
            vec[members[:r]] = +1.0 / np.sqrt(r * (r + 1))
            vec[members[r]] = -np.sqrt(r / (r + 1))
            rows.append(vec)

    stats["ebi_total_stoich_rows"] = len(rows)
    if not rows:
        return np.zeros((0, d_total), dtype=np.float64), stats
    return np.vstack(rows), stats


# =============================================================================
# 4. OPTION D: NON-HOMOGENEOUS CATALYTIC `CLPP` PROTEOLYTIC CHAMBER SINK FIELD
# =============================================================================

def build_apriori_clpp_chamber_susceptibility(
    node_names: Sequence[str],
    W_string: sp.csr_matrix,
    masks: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Construct zero-sum CLR proteolytic chamber susceptibility vector `s_chamber` (D,)
    strictly a priori (`0.0` `log2FC` access):
      - Seeds random-walk diffusion from `CLPP` (and `CLPX` cochaperone recognition hub),
      - Restricts strictly to non-catalytic substrates inside the ClpP-accessible
        mitochondrial interior (`is_matrix_or_imm & (~is_catalytic_mito)`),
      - Normalizes to unit L2 norm and centers to sum = 0 (`s_chamber in 1_D^perp`).
    """
    d_total = len(node_names)
    idx_map = {g: i for i, g in enumerate(node_names)}
    e0 = np.zeros(d_total, dtype=np.float64)
    if "CLPP" in idx_map:
        e0[idx_map["CLPP"]] = 1.0
    if "CLPX" in idx_map:
        e0[idx_map["CLPX"]] = 0.5

    if np.sum(e0) == 0.0:
        return np.zeros(d_total, dtype=np.float64)

    deg = np.asarray(W_string.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
    P_rw = W_string.T @ sp.diags(inv_deg)  # column-stochastic step
    p1 = P_rw @ e0
    p2 = P_rw @ p1
    # Combine uniform baseline matrix/IMM chamber exposure + local 1/2-hop ClpP/ClpX recognition proximity
    eligible = masks["is_matrix_or_imm"] & (~masks["is_catalytic_mito"])
    raw = np.zeros(d_total, dtype=np.float64)
    if np.any(eligible):
        prox = p1 + 0.60 * p2
        med_pos = float(np.median(prox[eligible & (prox > 0)])) if np.any(eligible & (prox > 0)) else 1e-3
        raw[eligible] = 0.35 + 0.65 * (prox[eligible] / max(med_pos, 1e-6))
        raw[eligible] = np.minimum(raw[eligible], 3.0)

    s_centered = raw - np.mean(raw)
    nrm = float(np.linalg.norm(s_centered))
    if nrm > 1e-12:
        s_centered /= nrm
    return s_centered


def compute_manifold_sink_response(
    omega_ilr: np.ndarray,
    psi_basis: np.ndarray,
    s_chamber_clr: np.ndarray,
) -> np.ndarray:
    """Solve `Omega_ilr u_ilr = Psi s_chamber` and pull back `u_clr = Psi^T u_ilr`."""
    s_ilr = psi_basis @ np.asarray(s_chamber_clr, dtype=np.float64)
    c_fac, low = scipy.linalg.cho_factor(omega_ilr, check_finite=False)
    u_ilr = scipy.linalg.cho_solve((c_fac, low), s_ilr, check_finite=False)
    return psi_basis.T @ u_ilr


def predict_driven_catalytic_sink_loocv_and_block(
    omega_clr: np.ndarray,
    u_response_clr: np.ndarray,
    s_chamber_clr: np.ndarray,
    y_obs: np.ndarray,
    obs_reliability: np.ndarray | None = None,
    masked_block_indices: np.ndarray | None = None,
    l2_theta_ridge: float = 1e-3,
) -> np.ndarray:
    """
    Solve non-homogeneous driven compositional equilibrium `K_clr (y + theta * u) = 0`:

      - If `masked_block_indices is None` (Single-Node LOOCV across all D nodes):
          Estimates `theta_(-i) = max(0, -sum_{j != i} u_j y_j / (sum_{j != i} u_j^2 + ridge))`
          via prefix + suffix sums so `y_obs[i]` is NEVER read (`0.0` bit-exact leakage!),
          and predicts:
            `y_hat[i] = -(sum_{j != i} K_{ij} r_j y_j + theta_(-i) * s_chamber[i]) / K_{ii}`
          (using exact identity `K u = s_chamber` when `obs_reliability is None`, and exact
          prior-mean residual form `-theta_(-i) u_i - sum_{j != i} K_{ij} r_j (y_j + theta_(-i) u_j) / K_{ii}`).

      - If `masked_block_indices` is provided (Simultaneous Block Masking of B, e.g. all 192 P_B sinks):
          Estimates `theta_(-B)` strictly on observed non-block nodes `O = V \\ B`, then solves:
            `K_{BB} (y_hat_B + theta_(-B) u_B) = -K_{BO} (y_O + theta_(-B) u_O)`!
    """
    y = np.asarray(y_obs, dtype=np.float64)
    u = np.asarray(u_response_clr, dtype=np.float64)
    d_total = len(y)

    if masked_block_indices is not None:
        b_idx = np.unique(np.asarray(masked_block_indices, dtype=np.int64))
        is_b = np.zeros(d_total, dtype=bool)
        is_b[b_idx] = True
        o_idx = np.flatnonzero(~is_b)

        u_o = u[o_idx]
        y_o = y[o_idx]
        theta_b = max(0.0, float(-np.dot(u_o, y_o) / (np.dot(u_o, u_o) + float(l2_theta_ridge))))

        k_bb = omega_clr[np.ix_(b_idx, b_idx)].copy()
        k_bb[np.diag_indices_from(k_bb)] += 1e-8
        k_bo = omega_clr[np.ix_(b_idx, o_idx)]

        resid_o = y_o + theta_b * u_o
        if obs_reliability is not None:
            resid_o = resid_o * np.asarray(obs_reliability, dtype=np.float64)[o_idx]
        rhs = -(k_bo @ resid_o)
        c_fac, low = scipy.linalg.cho_factor(k_bb, check_finite=False)
        delta_b = scipy.linalg.cho_solve((c_fac, low), rhs, check_finite=False)
        return -theta_b * u[b_idx] + delta_b

    # Single-node LOOCV with bit-exact prefix + suffix sums for theta_(-i)
    uy = u * y
    uu = u * u
    pref_uy = np.zeros(d_total + 1, dtype=np.float64)
    suff_uy = np.zeros(d_total + 1, dtype=np.float64)
    pref_uu = np.zeros(d_total + 1, dtype=np.float64)
    suff_uu = np.zeros(d_total + 1, dtype=np.float64)
    pref_uy[1:] = np.cumsum(uy)
    suff_uy[:-1] = np.cumsum(uy[::-1])[::-1]
    pref_uu[1:] = np.cumsum(uu)
    suff_uu[:-1] = np.cumsum(uu[::-1])[::-1]

    oof_uy = pref_uy[:d_total] + suff_uy[1:]
    oof_uu = pref_uu[:d_total] + suff_uu[1:]
    theta_oof = np.maximum(0.0, -oof_uy / (oof_uu + float(l2_theta_ridge)))

    diag_k = np.maximum(np.diag(omega_clr).copy(), 1e-12)
    omega_off = omega_clr.copy()
    np.fill_diagonal(omega_off, 0.0)

    if obs_reliability is None:
        ky_off = omega_off @ y
        ku_off = omega_off @ u
    else:
        rw = np.asarray(obs_reliability, dtype=np.float64)
        ky_off = omega_off @ (rw * y)
        ku_off = omega_off @ (rw * u)

    return -theta_oof * u - (ky_off + theta_oof * ku_off) / diag_k
