"""
Stage 5: Transcriptomic Subspace Projection via RNA-seq Flux Bounds and
Stoichiometric Conservation Laws (Section 7, Eqs. 16-19 & Remark 7.1).

Supports 4 evaluation regimes:
  - Regime 5A ('none')             : Unprojected Stages 1-4 proteomics manifold (Pi_l = I_{D-1}).
  - Regime 5B ('stoich_dorothea')  : Core macromolecular 1:1 stoichiometric complexes
                                     + OmniPath/DoRothEA Level A/B regulon subspace bounds.
  - Regime 5C ('public_geo_rnaseq'): Stoichiometry + public GEO RNA-seq flux bounds
                                     combining GSE334841 (primary human aortic VSMC baseline TPM)
                                     and GSE221327 (ClpP-dependent ONC201 vs DMSO TPM).
  - Regime 5D ('custom_matrix')    : Exact active constraint matrix H^{(l)} supplied by
                                     synthetic paired mass-balance ODE ground-truth benchmark.

Implements BOTH:
  1. Intrinsic tangent congruence projection (Eq. 18):
       Omega_tilde^{(l)} = Pi_l Omega^{(l)} Pi_l
  2. Ambient Schur-complement enforced precision (Eq. 19 & Remark 7.1):
       Omega_enforced^{(l)}(lambda_RNA) = Omega^{(l)} + lambda_RNA * (I_{D-1} - Pi_l),
     whose inverse converges as lambda_RNA -> inf to exact feasible covariance
       Sigma_feasible^{(l)} = Q_l (Q_l^T Omega^{(l)} Q_l)^{-1} Q_l^T.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg


# Obligate macromolecular complex cores with conserved internal stoichiometry
CORE_STOICHIOMETRIC_COMPLEXES: dict[str, list[str]] = {
    "OXPHOS_Complex_I_Core": [
        "NDUFS1", "NDUFS2", "NDUFS3", "NDUFS7", "NDUFS8", "NDUFV1", "NDUFV2",
    ],
    "OXPHOS_Complex_II_Catalytic": ["SDHA", "SDHB"],
    "OXPHOS_Complex_III_Core": ["UQCRC1", "UQCRC2", "CYC1"],
    "OXPHOS_Complex_IV_Core": ["COX4I1", "COX5A", "COX5B"],
    "OXPHOS_Complex_V_F1_Core": ["ATP5F1A", "ATP5F1B", "ATP5F1C"],
    "Mitoribosome_39S_Core": [
        "MRPL2", "MRPL12", "MRPL13", "MRPL24", "MRPL52", "MRPL53",
    ],
    "Mitoribosome_28S_Core": ["MRPS7", "MRPS9", "MRPS15", "MRPS22"],
    "Cytosolic_Proteasome_20S_Alpha": [
        "PSMA1", "PSMA2", "PSMA3", "PSMA4", "PSMA5", "PSMA6", "PSMA7",
    ],
    "Cytosolic_Proteasome_20S_Beta": [
        "PSMB1", "PSMB2", "PSMB3", "PSMB4", "PSMB5",
    ],
    "Chaperonin_HSP60_HSP10": ["HSPD1", "HSPE1"],
}


@dataclass
class SubspaceProjectionResult:
    regime: str
    n_constraints_raw: int
    rank_p: int                         # Rank p_l = rank(H^{(l)}) < D - 1
    null_dim: int                       # D - 1 - p_l
    u_perp: np.ndarray                  # Orthonormal basis U_H in R^{(D-1) x p_l} for row(H^{(l)})
    omega_congruence_ilr: np.ndarray    # Eq. 18: Pi_l Omega^{(l)} Pi_l
    omega_enforced_ilr: np.ndarray      # Eq. 19 ambient precision: Omega^{(l)} + lambda_RNA * U_H U_H^T
    omega_enforced_clr: np.ndarray      # CLR pullback of omega_enforced_ilr for sub-simplex conditioning
    constraint_sources: dict[str, int]  # Breakdown of constraint row counts


def _orthonormal_row_basis(H_ilr: np.ndarray, svd_tol: float = 1e-8) -> np.ndarray:
    """
    Extract orthonormal basis U_H in R^{(D-1) x p_l} spanning row(H_ilr) via thin SVD,
    so I_{D-1} - Pi_l = U_H U_H^T and Pi_l = I_{D-1} - U_H U_H^T.
    """
    if H_ilr.size == 0 or H_ilr.shape[0] == 0:
        return np.zeros((H_ilr.shape[1], 0), dtype=np.float64)
    # H_ilr has shape (q, D-1) with q << D-1 typically
    _, svals, vt = scipy.linalg.svd(H_ilr, full_matrices=False)
    keep = svals > svd_tol * max(float(svals[0]), 1.0)
    U_H = vt[keep, :].T  # (D-1, p_l)
    # Cap p_l strictly below D - 2 so ker(H) remains non-trivial
    max_p = max(0, H_ilr.shape[1] - 5)
    if U_H.shape[1] > max_p:
        U_H = U_H[:, :max_p]
    return U_H


def build_stoichiometric_clr_rows(
    node_names: list[str],
    complexes: dict[str, list[str]] | None = None,
) -> np.ndarray:
    """
    Build stoichiometric conservation rows in protein log-space (each row sums to 0,
    so it lies in 1_D^perp and maps cleanly to ILR via H_ilr = H_prot @ Psi_glob^T).
    For a 1:1 stoichiometric complex {v_1, ..., v_c}, adjacent pairwise difference
    rows e_{v_j} - e_{v_{j+1}} enforce balanced subunit stoichiometry shifts.
    """
    if complexes is None:
        complexes = CORE_STOICHIOMETRIC_COMPLEXES
    name_to_idx = {n: i for i, n in enumerate(node_names)}
    d_total = len(node_names)
    rows: list[np.ndarray] = []

    for members in complexes.values():
        present = [name_to_idx[g] for g in members if g in name_to_idx]
        if len(present) < 2:
            continue
        # Orthonormal Helmert contrasts internal to the complex
        k = len(present)
        for alpha in range(k - 1):
            r = alpha + 1
            row = np.zeros(d_total, dtype=np.float64)
            row[present[:r]] = +1.0 / np.sqrt(r * (r + 1))
            row[present[r]] = -np.sqrt(r / (r + 1))
            rows.append(row)

    if not rows:
        return np.zeros((0, d_total), dtype=np.float64)
    return np.vstack(rows)


def build_dorothea_regulon_clr_rows(
    node_names: list[str],
    dorothea_tsv_path: str | Path = "data/raw/omnipath_dorothea.tsv",
    max_regulons: int = 40,
) -> np.ndarray:
    """
    Build transcriptional co-regulation balance constraints from high-confidence
    DoRothEA Level A/B signed regulons (omnipath_dorothea.tsv): targets co-activated
    by the same Level A/B TF without opposing inhibition share upstream transcriptional
    drive capacity envelopes.
    """
    path = Path(dorothea_tsv_path)
    if not path.exists():
        return np.zeros((0, len(node_names)), dtype=np.float64)

    df = pd.read_csv(path, sep="\t")
    df = df[df["dorothea_level"].isin(["A", "B"])].copy()
    df = df[df["consensus_stimulation"] & (~df["consensus_inhibition"])]

    name_to_idx = {n: i for i, n in enumerate(node_names)}
    d_total = len(node_names)
    rows: list[np.ndarray] = []

    grouped = df.groupby("source_genesymbol")["target_genesymbol"].apply(list)
    # Sort regulons deterministically by target overlap count
    reg_items = []
    for tf, targets in grouped.items():
        present_targets = sorted({name_to_idx[t] for t in targets if t in name_to_idx and t != tf})
        if tf in name_to_idx and len(present_targets) >= 3:
            reg_items.append((len(present_targets), tf, name_to_idx[tf], present_targets))
    reg_items.sort(key=lambda x: (-x[0], x[1]))

    for _, _, tf_idx, t_indices in reg_items[:max_regulons]:
        # Flux coupling row: contrast TF transcript/protein capacity against mean of its stimulated regulon
        k_t = len(t_indices)
        row = np.zeros(d_total, dtype=np.float64)
        # Scale to unit L2 norm and zero sum
        row[tf_idx] = np.sqrt(k_t / (k_t + 1.0))
        row[t_indices] = -1.0 / np.sqrt(k_t * (k_t + 1.0))
        rows.append(row)

    if not rows:
        return np.zeros((0, d_total), dtype=np.float64)
    return np.vstack(rows)


def build_public_geo_rnaseq_clr_rows(
    node_names: list[str],
    geo_dir: str | Path = "data/external/geo_rnaseq",
    max_vsmc_floor_genes: int = 80,
    max_onc201_locked_pairs: int = 80,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Construct empirical RNA-seq flux-boundary rows B_flux (Eq. 17) from:
      1. GSE334841 (Primary Human Aortic VSMC bulk RNA-seq TPM): identifies network
         proteins at the VSMC transcriptional floor (low basal mRNA synthesis capacity
         in human aortic smooth muscle cells), locking their mutual low-flux floor subspace.
      2. GSE221327 (Human WT vs ClpP-KO ONC201/TIC10 RNA-seq TPM & DE): identifies
         mitochondrial/cellular transcripts whose mRNA ratio remains transcriptionally
         invariant under ONC201 (|log2FC_RNA| < 0.08, high basal TPM > 25, non-ISR)
         or tightly co-saturated along the ClpP-dependent transcriptional boundary.
    """
    gdir = Path(geo_dir)
    d_total = len(node_names)
    name_to_idx = {n: i for i, n in enumerate(node_names)}
    rows: list[np.ndarray] = []
    stats = {"vsmc_floor_constraints": 0, "onc201_transcript_flux_constraints": 0}

    # 1. Primary human aortic VSMC baseline TPM (GSE334841)
    vsmc_path = gdir / "GSE334841_TPM_Matrix_ann.txt.gz"
    if vsmc_path.exists():
        vsmc_df = pd.read_csv(vsmc_path, sep="\t", compression="gzip")
        tpm_cols = [
            c for c in vsmc_df.columns
            if c.startswith(("Static_", "Stretch_")) and pd.api.types.is_numeric_dtype(vsmc_df[c])
        ]
        if "gene_sym" in vsmc_df.columns and len(tpm_cols) > 0:
            sub_vsmc = vsmc_df[["gene_sym"] + tpm_cols].dropna(subset=["gene_sym"]).copy()
            sub_vsmc["sym"] = sub_vsmc["gene_sym"].astype(str)
            sub_vsmc = sub_vsmc[sub_vsmc["sym"].isin(name_to_idx)]
            # Use basal unstimulated HASMC Static_1..3 replicates if present, else all HASMC TPM cols
            static_cols = [c for c in tpm_cols if c.startswith("Static_")] or tpm_cols
            sub_vsmc["median_tpm"] = sub_vsmc[static_cols].median(axis=1)
            agg_vsmc = sub_vsmc.groupby("sym")["median_tpm"].max()

            # Low-capacity / saturated-floor transcripts in primary human aortic VSMCs (TPM <= 1.0)
            floor_genes = (
                agg_vsmc[agg_vsmc <= 1.0]
                .sort_values()
                .index.tolist()[:max_vsmc_floor_genes]
            )
            floor_idx = [name_to_idx[g] for g in floor_genes]
            if len(floor_idx) >= 2:
                k_f = len(floor_idx)
                for alpha in range(k_f - 1):
                    r = alpha + 1
                    row = np.zeros(d_total, dtype=np.float64)
                    row[floor_idx[:r]] = +1.0 / np.sqrt(r * (r + 1))
                    row[floor_idx[r]] = -np.sqrt(r / (r + 1))
                    rows.append(row)
                stats["vsmc_floor_constraints"] = k_f - 1
            stats["vsmc_matched_network_genes"] = int(len(agg_vsmc))

    # 2. ClpP-dependent ONC201/TIC10 human RNA-seq DE & baseMean (GSE221327_ONC201_TR57_processed.csv.gz)
    onc_de_path = gdir / "GSE221327_ONC201_TR57_processed.csv.gz"
    if onc_de_path.exists():
        onc_df = pd.read_csv(onc_de_path, compression="gzip")
        sym_col = "Row.names"
        bm_col = "baseMean_WT ONC201  vs. DMSO"
        lfc_wt_col = "log2FoldChange_WT ONC201 vs. DMSO"
        padj_wt_col = "padj_WT ONC201 vs. DMSO"
        if all(c in onc_df.columns for c in [sym_col, bm_col, lfc_wt_col, padj_wt_col]):
            onc_sub = onc_df[[sym_col, bm_col, lfc_wt_col, padj_wt_col]].dropna().copy()
            onc_sub["sym"] = onc_sub[sym_col].astype(str)
            onc_sub = onc_sub[onc_sub["sym"].isin(name_to_idx)]
            onc_agg = onc_sub.groupby("sym")[[bm_col, lfc_wt_col, padj_wt_col]].mean()

            # High-expression transcripts whose mRNA synthesis flux is statistically
            # invariant under ONC201 (|log2FC_RNA| < 0.04, padj > 0.75, baseMean >= 500),
            # defining tight empirical transcriptomic flux conservation planes.
            locked_mask = (
                (onc_agg[lfc_wt_col].abs() < 0.04)
                & (onc_agg[padj_wt_col] > 0.75)
                & (onc_agg[bm_col] >= 500.0)
            )
            locked_genes = (
                onc_agg.loc[locked_mask, lfc_wt_col]
                .abs()
                .sort_values()
                .index.tolist()[: max_onc201_locked_pairs + 1]
            )
            locked_idx = [name_to_idx[g] for g in locked_genes]
            if len(locked_idx) >= 2:
                k_l = len(locked_idx)
                for alpha in range(k_l - 1):
                    r = alpha + 1
                    row = np.zeros(d_total, dtype=np.float64)
                    row[locked_idx[:r]] = +1.0 / np.sqrt(r * (r + 1))
                    row[locked_idx[r]] = -np.sqrt(r / (r + 1))
                    rows.append(row)
                stats["onc201_transcript_flux_constraints"] = k_l - 1
            stats["gse221327_matched_network_genes"] = int(len(onc_agg))

    if not rows:
        return np.zeros((0, d_total), dtype=np.float64), stats
    return np.vstack(rows), stats


def apply_transcriptomic_subspace_projection(
    omega_ilr: np.ndarray,
    psi_glob: np.ndarray,
    node_names: list[str],
    regime: str = "none",
    lambda_rna: float = 25.0,
    dorothea_tsv_path: str | Path = "data/raw/omnipath_dorothea.tsv",
    geo_dir: str | Path = "data/external/geo_rnaseq",
    custom_H_ilr: np.ndarray | None = None,
) -> SubspaceProjectionResult:
    """
    Project global stiffness matrix Omega^{(l)} onto biologically valid subspace F_RNA^{(l)}.

    Computes both:
      - Eq. (18) tangent congruence operator: Pi_l Omega^{(l)} Pi_l
      - Eq. (19) / Remark 7.1 enforced ambient precision: Omega^{(l)} + lambda_RNA (I - Pi_l),
        which confines conditional Gaussian predictions to ker(H^{(l)}).
    """
    d_minus_1, d_total = psi_glob.shape
    sources: dict[str, int] = {}

    if regime == "none":
        H_ilr = np.zeros((0, d_minus_1), dtype=np.float64)
    elif regime == "stoich_dorothea":
        h_stoich = build_stoichiometric_clr_rows(node_names)
        h_doro = build_dorothea_regulon_clr_rows(node_names, dorothea_tsv_path=dorothea_tsv_path)
        sources["stoichiometric_rows"] = int(h_stoich.shape[0])
        sources["dorothea_regulon_rows"] = int(h_doro.shape[0])
        H_clr = np.vstack([m for m in [h_stoich, h_doro] if m.shape[0] > 0]) if (h_stoich.shape[0] + h_doro.shape[0]) > 0 else np.zeros((0, d_total))
        H_ilr = H_clr @ psi_glob.T
    elif regime == "public_geo_rnaseq":
        h_stoich = build_stoichiometric_clr_rows(node_names)
        h_doro = build_dorothea_regulon_clr_rows(node_names, dorothea_tsv_path=dorothea_tsv_path)
        h_geo, geo_stats = build_public_geo_rnaseq_clr_rows(node_names, geo_dir=geo_dir)
        sources["stoichiometric_rows"] = int(h_stoich.shape[0])
        sources["dorothea_regulon_rows"] = int(h_doro.shape[0])
        sources.update(geo_stats)
        blocks = [m for m in [h_stoich, h_doro, h_geo] if m.shape[0] > 0]
        H_clr = np.vstack(blocks) if blocks else np.zeros((0, d_total))
        H_ilr = H_clr @ psi_glob.T
    elif regime in ("ebi_strict_physical", "ebi_all_obligate", "vsmc_selective_ebi_gse334841"):
        strict_eco = regime == "ebi_strict_physical"
        h_ebi, ebi_stats = build_ebi_complex_portal_clr_rows(
            node_names,
            strict_eco353_only=strict_eco,
            min_equiv_class_size=3,
        )
        sources.update(ebi_stats)
        blocks = [h_ebi] if h_ebi.shape[0] > 0 else []
        if regime == "vsmc_selective_ebi_gse334841":
            h_sil, sil_stats = build_vsmc_lineage_silenced_clr_rows(node_names, geo_dir=geo_dir)
            sources.update(sil_stats)
            if h_sil.shape[0] > 0:
                blocks.append(h_sil)
        H_clr = np.vstack(blocks) if blocks else np.zeros((0, d_total))
        H_ilr = H_clr @ psi_glob.T
    elif regime == "custom_matrix":
        if custom_H_ilr is None:
            raise ValueError("custom_H_ilr must be provided when regime='custom_matrix'.")
        H_ilr = np.asarray(custom_H_ilr, dtype=np.float64)
        sources["custom_ilr_rows"] = int(H_ilr.shape[0])
    else:
        raise ValueError(f"Unknown transcriptomic projection regime: {regime}")

    U_H = _orthonormal_row_basis(H_ilr)  # (D-1, p_l)
    p_rank = int(U_H.shape[1])

    if p_rank == 0:
        omega_cong = omega_ilr.copy()
        omega_enf = omega_ilr.copy()
    else:
        # Fast O(p_l * D^2) congruence Pi_l Omega Pi_l = (I - U U^T) Omega (I - U U^T)
        ut_omega = U_H.T @ omega_ilr                 # (p_l, D-1)
        u_ut_omega = U_H @ ut_omega                  # (D-1, D-1)
        ut_omega_u = ut_omega @ U_H                  # (p_l, p_l)
        omega_cong = (
            omega_ilr
            - u_ut_omega
            - u_ut_omega.T
            + U_H @ (ut_omega_u @ U_H.T)
        )
        omega_cong = 0.5 * (omega_cong + omega_cong.T)

        # Ambient subspace-enforced precision (Schur-complement dual, Remark 7.1):
        omega_enf = omega_ilr + lambda_rna * (U_H @ U_H.T)
        omega_enf = 0.5 * (omega_enf + omega_enf.T)

    omega_enf_clr = psi_glob.T @ omega_enf @ psi_glob
    omega_enf_clr = 0.5 * (omega_enf_clr + omega_enf_clr.T)

    return SubspaceProjectionResult(
        regime=regime,
        n_constraints_raw=int(H_ilr.shape[0]),
        rank_p=p_rank,
        null_dim=d_minus_1 - p_rank,
        u_perp=U_H,
        omega_congruence_ilr=omega_cong,
        omega_enforced_ilr=omega_enf,
        omega_enforced_clr=omega_enf_clr,
        constraint_sources=sources,
    )


def compute_explicit_reduced_precision(
    omega_ilr: np.ndarray,
    u_perp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Form explicit orthonormal nullspace basis Q_l in R^{(D-1) x (D-1-p_l)}
    and strictly SPD reduced precision Omega_red^{(l)} = Q_l^T Omega^{(l)} Q_l (Eq. 19).
    Intended for small/medium D or unit verification tests.
    """
    d_minus_1 = omega_ilr.shape[0]
    if u_perp.shape[1] == 0:
        Q_l = np.eye(d_minus_1, dtype=np.float64)
    else:
        Q_l = scipy.linalg.null_space(u_perp.T)
    omega_red = Q_l.T @ omega_ilr @ Q_l
    omega_red = 0.5 * (omega_red + omega_red.T)
    return Q_l, omega_red


# =============================================================================
# Phase 2 Objective-Guided VSMC-Native & EMBL-EBI Complex Portal Builders
# =============================================================================
def parse_ebi_stoichiometry_participants(
    raw_field: str,
    allow_zero_stoich: bool = True,
) -> list[tuple[str, int]]:
    """
    Parse EBI ComplexTab participant string, e.g.:
      'CHEBI:49601(0)|O14949(1)|[P12345,P67890](1)|P21912-1(2)'
    Excludes:
      - Paralog OR-groups '[...]' (where alternative isoforms substitute non-obligately),
      - Non-protein tokens ('CHEBI:', 'URS', 'CPX-', 'ENSEMBL:').
    """
    if not isinstance(raw_field, str) or not raw_field.strip():
        return []
    out: list[tuple[str, int]] = []
    for token in raw_field.split("|"):
        token = token.strip()
        if not token or "[" in token or "]" in token:
            continue
        if token.startswith(("CHEBI:", "URS", "CPX-", "RNACENTRAL:", "ENSEMBL:")):
            continue
        if "(" not in token or not token.endswith(")"):
            continue
        acc_raw, cnt_str = token[:-1].split("(", 1)
        acc = acc_raw.split("-")[0].strip()
        if not acc or not cnt_str.isdigit():
            continue
        cnt = int(cnt_str)
        if cnt >= 1 or (allow_zero_stoich and cnt == 0):
            out.append((acc, cnt))
    return out


def load_uniprot_to_hgnc_map(
    raw_protein_tsv: str | Path = "data/raw/combined_protein.tsv",
    de_final_csv: str | Path = "data/processed/de/DE_results_FINAL.csv",
) -> dict[str, str]:
    """Build verified UniProt accession -> HGNC gene symbol map from repository tables."""
    mapping: dict[str, str] = {}
    p_raw = Path(raw_protein_tsv)
    if p_raw.exists():
        df_r = pd.read_csv(p_raw, sep="\t", usecols=["Protein ID", "Gene"]).dropna()
        for acc, gene in zip(df_r["Protein ID"].astype(str), df_r["Gene"].astype(str)):
            acc_clean = acc.split("-")[0].strip()
            g_clean = gene.strip()
            if acc_clean and g_clean:
                mapping[acc_clean] = g_clean
    p_de = Path(de_final_csv)
    if p_de.exists():
        df_d = pd.read_csv(p_de, usecols=["Protein ID", "Gene Name"]).dropna()
        for acc, gene in zip(df_d["Protein ID"].astype(str), df_d["Gene Name"].astype(str)):
            acc_clean = acc.split("-")[0].strip()
            g_clean = gene.strip()
            if acc_clean and g_clean:
                mapping[acc_clean] = g_clean
    return mapping


def build_ebi_complex_portal_clr_rows(
    node_names: list[str],
    ebi_tsv_path: str | Path = "data/external/ebi_complex_portal/9606.tsv",
    uniprot_map: dict[str, str] | None = None,
    strict_eco353_only: bool = False,
    min_equiv_class_size: int = 3,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Derive unbiased proteome-wide stoichiometric conservation rows A_stoich from
    EMBL-EBI Complex Portal (9606.tsv) via Exact Co-Membership Equivalence Classes:

      Two subunits A and B belong to the same stoichiometric equivalence class iff
      they co-occur across the exact same non-empty set of curated EBI complexes
      (and share proportional stoichiometry ratios across cap-variants, e.g. 20S vs 26S).
      Requiring equivalence-class size >= 3 mathematically excludes moonlighting
      subunits AND excludes binary transient signaling/protease dimers (e.g. ClpXP,
      ATF4-CREB1) with zero hand-picked gene exceptions.
    """
    path = Path(ebi_tsv_path)
    d_total = len(node_names)
    stats = {
        "ebi_complexes_parsed": 0,
        "ebi_equiv_classes_retained": 0,
        "ebi_subunits_constrained": 0,
        "ebi_stoich_rows": 0,
    }
    if not path.exists():
        return np.zeros((0, d_total), dtype=np.float64), stats

    if uniprot_map is None:
        uniprot_map = load_uniprot_to_hgnc_map()
    name_to_idx = {n: i for i, n in enumerate(node_names)}

    df = pd.read_csv(path, sep="\t")
    if strict_eco353_only:
        df = df[df["Evidence Code"].astype(str).str.startswith("ECO:0000353")].copy()

    # Record for each network node the set of EBI complex IDs it participates in
    node_memberships: dict[int, list[str]] = {}
    allow_zero = not strict_eco353_only

    for _, row in df.iterrows():
        cpx_id = str(row["#Complex ac"]).strip()
        parts = parse_ebi_stoichiometry_participants(
            str(row["Identifiers (and stoichiometry) of molecules in complex"]),
            allow_zero_stoich=allow_zero,
        )
        matched_nodes = sorted(
            {
                name_to_idx[uniprot_map[acc]]
                for acc, _ in parts
                if acc in uniprot_map and uniprot_map[acc] in name_to_idx
            }
        )
        if len(matched_nodes) < 2:
            continue
        stats["ebi_complexes_parsed"] += 1
        for ni in matched_nodes:
            node_memberships.setdefault(ni, []).append(cpx_id)

    # Partition proteins by exact co-membership signature tuple(sorted(cpx_ids))
    sig_to_nodes: dict[tuple[str, ...], list[int]] = {}
    for ni, cpx_list in node_memberships.items():
        sig = tuple(sorted(set(cpx_list)))
        sig_to_nodes.setdefault(sig, []).append(ni)

    rows: list[np.ndarray] = []
    for sig, member_indices in sorted(sig_to_nodes.items(), key=lambda kv: kv[0]):
        members = sorted(member_indices)
        if len(members) < min_equiv_class_size:
            continue
        stats["ebi_equiv_classes_retained"] += 1
        stats["ebi_subunits_constrained"] += len(members)
        k = len(members)
        for alpha in range(k - 1):
            r = alpha + 1
            vec = np.zeros(d_total, dtype=np.float64)
            vec[members[:r]] = +1.0 / np.sqrt(r * (r + 1))
            vec[members[r]] = -np.sqrt(r / (r + 1))
            rows.append(vec)

    stats["ebi_stoich_rows"] = len(rows)
    if not rows:
        return np.zeros((0, d_total), dtype=np.float64), stats
    return np.vstack(rows), stats


def build_vsmc_lineage_silenced_clr_rows(
    node_names: list[str],
    geo_dir: str | Path = "data/external/geo_rnaseq",
    static_tpm_max: float = 0.2,
    all12_tpm_max: float = 0.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Selective VSMC-native GSE334841 gate: restricts ONLY genes that are strictly
    transcriptionally silenced across ALL 12 human aortic VSMC replicates
    (Static_TPM <= 0.2 AND Max_12State_TPM <= 0.5), never constraining expressed
    or drug-inducible VSMC transcripts.
    """
    vsmc_path = Path(geo_dir) / "GSE334841_TPM_Matrix_ann.txt.gz"
    d_total = len(node_names)
    stats = {"vsmc_silenced_network_genes": 0, "vsmc_silenced_rows": 0}
    if not vsmc_path.exists():
        return np.zeros((0, d_total), dtype=np.float64), stats

    name_to_idx = {n: i for i, n in enumerate(node_names)}
    vsmc_df = pd.read_csv(vsmc_path, sep="\t", compression="gzip")
    static_cols = [c for c in vsmc_df.columns if c.startswith("Static_")]
    all_sample_cols = [
        c for c in vsmc_df.columns
        if c.startswith(("Static_", "Stretch_", "Pressure_"))
    ]
    if "gene_sym" not in vsmc_df.columns or not static_cols:
        return np.zeros((0, d_total), dtype=np.float64), stats

    sub = vsmc_df[["gene_sym"] + all_sample_cols].dropna(subset=["gene_sym"]).copy()
    sub["sym"] = sub["gene_sym"].astype(str)
    sub = sub[sub["sym"].isin(name_to_idx)]
    # Use maximum isoform/row TPM per gene symbol so a gene is only called silenced if ALL entries are silenced
    grp = sub.groupby("sym")[all_sample_cols].max()
    static_mean = grp[static_cols].mean(axis=1)
    all12_max = grp[all_sample_cols].max(axis=1)

    silenced_syms = sorted(
        grp.index[(static_mean <= static_tpm_max) & (all12_max <= all12_tpm_max)].tolist()
    )
    sil_idx = [name_to_idx[g] for g in silenced_syms]
    stats["vsmc_silenced_network_genes"] = len(sil_idx)

    if len(sil_idx) < 2:
        return np.zeros((0, d_total), dtype=np.float64), stats

    rows: list[np.ndarray] = []
    k = len(sil_idx)
    for alpha in range(k - 1):
        r = alpha + 1
        vec = np.zeros(d_total, dtype=np.float64)
        vec[sil_idx[:r]] = +1.0 / np.sqrt(r * (r + 1))
        vec[sil_idx[r]] = -np.sqrt(r / (r + 1))
        rows.append(vec)
    stats["vsmc_silenced_rows"] = len(rows)
    return np.vstack(rows), stats


# =============================================================================
# PHASE 4: ANISOTROPIC SOFT FLUX-POLYTOPE ENVELOPE COUPLING (EQ. 17 DUAL)
# =============================================================================

def build_apriori_transcriptional_compliance_weights(
    node_names: list[str],
    go_annotation_tsv: str | Path = "data/external/geo_rnaseq/GSE334841_TPM_Matrix_ann.txt.gz",
    dorothea_tsv: str | Path = "data/raw/omnipath_dorothea.tsv",
    mito_compliance: float = 0.05,
    non_mito_compliance: float = 1.0,
    regulon_target_boost: float = 1.35,
    go_annotation_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """
    Build 100% label-blind per-gene transcriptional coupling weights phi_comp(i) > 0:
      - GO Mitochondrial proteins (`Cellular_Component_Term` containing 'mitochondri')
        undergo direct post-translational ClpP proteolysis (Delta ln k_deg >> 0 with
        near-flat nuclear mRNA), receiving relaxed mRNA locking `mito_compliance`.
      - Non-mitochondrial proteins receive `non_mito_compliance`, boosted to
        `regulon_target_boost` if documented as a direct DoRothEA Level A/B/C TF target.
    Returns:
      - phi_comp: (D,) float64 weights
      - meta: summary counts and boolean masks (`is_mito`, `is_regulon_target`)
    """
    d_total = len(node_names)
    name_to_idx = {g: i for i, g in enumerate(node_names)}
    is_mito = np.zeros(d_total, dtype=bool)

    if go_annotation_df is not None:
        ann = go_annotation_df
    else:
        p_go = Path(go_annotation_tsv)
        if p_go.exists():
            ann = pd.read_csv(
                p_go,
                sep="\t",
                compression="gzip",
                usecols=lambda c: c in ("gene_sym", "Cellular_Component_Term"),
            )
        else:
            ann = pd.DataFrame(columns=["gene_sym", "Cellular_Component_Term"])

    if "gene_sym" in ann.columns and "Cellular_Component_Term" in ann.columns:
        sub = ann.dropna(subset=["gene_sym", "Cellular_Component_Term"]).copy()
        mito_rows = sub[
            sub["Cellular_Component_Term"].astype(str).str.lower().str.contains("mitochondri", na=False)
        ]
        for sym in mito_rows["gene_sym"].astype(str).unique():
            idx = name_to_idx.get(sym.strip())
            if idx is not None:
                is_mito[idx] = True
    # Ensure canonical mtDNA-encoded subunits (`MT-*`) are always marked mitochondrial
    for i, g in enumerate(node_names):
        if g.startswith("MT-"):
            is_mito[i] = True

    is_reg_target = np.zeros(d_total, dtype=bool)
    p_doro = Path(dorothea_tsv)
    if p_doro.exists():
        df_d = pd.read_csv(p_doro, sep="\t")
        df_d = df_d[df_d["dorothea_level"].isin(["A", "B", "C"])]
        for tgt in df_d["target_genesymbol"].astype(str).unique():
            idx = name_to_idx.get(tgt.strip())
            if idx is not None:
                is_reg_target[idx] = True

    phi = np.where(is_mito, float(mito_compliance), float(non_mito_compliance))
    phi = np.where((~is_mito) & is_reg_target, float(regulon_target_boost), phi)
    meta = {
        "n_mito_genes": int(is_mito.sum()),
        "n_non_mito_regulon_targets": int(((~is_mito) & is_reg_target).sum()),
        "n_other_non_mito_genes": int(((~is_mito) & (~is_reg_target)).sum()),
        "is_mito_mask": is_mito,
        "is_regulon_target_mask": is_reg_target,
    }
    return phi.astype(np.float64), meta


def _exact_oof_weighted_linear_calibration(
    x_rna: np.ndarray,
    y_obs: np.ndarray,
    weights: np.ndarray,
    l2_ridge: float = 1.0,
    non_negative_slope: bool = True,
) -> np.ndarray:
    """
    Compute out-of-fold calibrated RNA prior `y_rna_hat[i] = alpha_(-i) + beta_(-i) * x_rna[i]`
    using prefix + suffix sums so `y_obs[i]` is NEVER read when computing `y_rna_hat[i]`
    (achieving bit-exact `0.0` float64 sensitivity to arbitrary shocks on `y_obs[i]`).
    """
    n = len(y_obs)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)
    x = np.asarray(x_rna, dtype=np.float64)
    y = np.asarray(y_obs, dtype=np.float64)

    wx = w * x
    wy = w * y
    wxx = wx * x
    wxy = wx * y

    def _oof_sum(arr: np.ndarray) -> np.ndarray:
        pref = np.zeros(n + 1, dtype=np.float64)
        suff = np.zeros(n + 1, dtype=np.float64)
        pref[1:] = np.cumsum(arr)
        suff[:-1] = np.cumsum(arr[::-1])[::-1]
        return pref[:n] + suff[1:]

    sw = _oof_sum(w)
    swx = _oof_sum(wx)
    swy = _oof_sum(wy)
    swxx = _oof_sum(wxx)
    swxy = _oof_sum(wxy)

    x_mean = swx / np.maximum(sw, 1e-12)
    y_mean = swy / np.maximum(sw, 1e-12)
    cov_xy = swxy - sw * x_mean * y_mean
    var_x = (swxx - sw * x_mean * x_mean) + float(l2_ridge)
    beta = cov_xy / np.maximum(var_x, 1e-12)
    if non_negative_slope:
        beta = np.maximum(0.0, beta)
    alpha = y_mean - beta * x_mean
    return alpha + beta * x


def predict_loocv_with_soft_rna_envelope(
    omega_clr: np.ndarray,
    y_obs: np.ndarray,
    mu_delta_rna: np.ndarray,
    sigma_delta_rna: np.ndarray,
    phi_compliance: np.ndarray,
    gamma_env: float = 0.15,
    l2_calib_ridge: float = 2.0,
    precomputed_net_loocv: np.ndarray | None = None,
    precomputed_net_diag: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Anisotropic Soft Inequality Flux-Envelope Precision Fusion (Eq. 17 Gaussian Dual):

      y_hat_i = (K_ii * y_hat_i^{net,-i} + tau_{RNA,i} * y_hat_i^{RNA,-i}) / (K_ii + tau_{RNA,i}),

    where:
      - `y_hat_i^{net,-i}` is exact diagonal-zeroed sub-simplex (or linear diffusion) LOOCV,
      - `y_hat_i^{RNA,-i}` is bit-exact prefix/suffix leave-one-out amplitude-calibrated
        counterfactual RNA prediction,
      - `tau_{RNA,i} = gamma_env * median(K_dd) * phi_compliance[i] / ((sigma_i / med_sigma)^2 + 0.25)`.

    Guarantees:
      1. Exact 0.0 float64 leakage of `y_obs[i]` into `y_hat_i`.
      2. `gamma_env == 0.0` reproduces `y_hat^{net,-i}` identically.
      3. `gamma_env -> inf` (on `phi_compliance > 0`) converges to `y_hat^{RNA,-i}`.
    Returns:
      - y_fused: (D,) LOOCV predictions
      - tau_rna: (D,) effective transcriptional precision per node
    """
    y = np.asarray(y_obs, dtype=np.float64)
    if precomputed_net_loocv is not None and precomputed_net_diag is not None:
        y_net = np.asarray(precomputed_net_loocv, dtype=np.float64)
        diag_k = np.maximum(np.asarray(precomputed_net_diag, dtype=np.float64), 1e-12)
    else:
        diag_k = np.maximum(np.diag(omega_clr).copy(), 1e-12)
        omega_off = omega_clr.copy()
        np.fill_diagonal(omega_off, 0.0)
        y_net = -(omega_off @ y) / diag_k

    if gamma_env <= 0.0:
        return y_net.copy(), np.zeros_like(y_net)

    sig = np.maximum(np.asarray(sigma_delta_rna, dtype=np.float64), 1e-6)
    med_sig = max(float(np.median(sig)), 1e-6)
    med_k = max(float(np.median(diag_k)), 1e-8)
    phi = np.maximum(np.asarray(phi_compliance, dtype=np.float64), 0.0)

    inv_env_var = 1.0 / ((sig / med_sig) ** 2 + 0.25)
    tau_rna = float(gamma_env) * med_k * phi * inv_env_var

    y_rna_oof = _exact_oof_weighted_linear_calibration(
        mu_delta_rna, y, weights=np.maximum(phi, 1e-3), l2_ridge=l2_calib_ridge
    )
    y_fused = (diag_k * y_net + tau_rna * y_rna_oof) / (diag_k + tau_rna)
    return y_fused, tau_rna
