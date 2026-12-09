"""
Phase 3 Option 1: A-Priori Leakage-Free TIC10 Biological Compartment
Sub-Simplex Partitioning (S^D -> S_core (+) S_periphery).

Defines V_core strictly from Gene Ontology cellular-component / biological-process
annotations and high-confidence physical STRING neighborhoods of expressed VSMC
canonical targets—reading ZERO fold-change (log2FC) or p-value (FDR) information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .tensor_assembly import predict_loocv_subsimplex


EXPRESSED_VSMC_CANONICAL_SEEDS: tuple[str, ...] = (
    "CLPP", "CLPX", "SIRT1", "SIRT2", "SIRT3",
    "AKT1", "MAPK1", "FOXO3", "ATF4", "DDIT3",
    "HSPA8", "HSPA9", "HSP90AA1",
)


@dataclass
class CompartmentPartition:
    core_indices: np.ndarray        # Sorted global indices of V_core (connected)
    periph_indices: np.ndarray      # Sorted global indices of V_periph = V \ V_core
    core_mask: np.ndarray           # Boolean mask of length D
    W_core: sp.csr_matrix           # Induced adjacency on V_core
    W_periph: sp.csr_matrix         # Induced adjacency on V_periph
    W_block_global: sp.csr_matrix   # Block-diagonal global adjacency (severing core-periphery bleed)
    source_counts: dict[str, int]   # Audit breakdown of compartment membership


def build_apriori_tic10_compartment_partition(
    node_names: list[str],
    W_global: sp.csr_matrix,
    go_annotation_df: pd.DataFrame | None = None,
    gse334841_ann_path: str | Path = "data/external/geo_rnaseq/GSE334841_TPM_Matrix_ann.txt.gz",
    seed_hop_min_weight: float = 0.70,
) -> CompartmentPartition:
    """
    Partition the D-protein interactome a priori (0.0 label leakage) into:
      - V_core: GO Mitochondrion U GO Smooth-Muscle/UPR/ER-Stress/Autophagy/OXPHOS
                U 1-hop high-confidence (p_ij >= 0.70) physical partners of expressed
                VSMC canonical targets (restricted to its giant connected component).
      - V_periph: Complementary proteome V \\ V_core.
    """
    D = len(node_names)
    name_to_idx = {n: i for i, n in enumerate(node_names)}
    W_csr = W_global.tocsr()

    if go_annotation_df is None:
        ann_path = Path(gse334841_ann_path)
        if not ann_path.exists():
            raise FileNotFoundError(f"GO annotation source not found: {ann_path}")
        go_annotation_df = pd.read_csv(
            ann_path,
            sep="\t",
            compression="gzip",
            usecols=["gene_sym", "Cellular_Component_Term", "Biological_Process_Term"],
        )

    ann = (
        go_annotation_df.dropna(subset=["gene_sym"])
        .drop_duplicates(subset=["gene_sym"])
        .copy()
    )
    ann["gene_sym"] = ann["gene_sym"].astype(str)
    ann = ann[ann["gene_sym"].isin(name_to_idx)].set_index("gene_sym")

    cc_str = ann["Cellular_Component_Term"].astype(str)
    bp_str = ann["Biological_Process_Term"].astype(str)

    mito_syms = set(ann.index[cc_str.str.contains("mitochondri", case=False, na=False)])
    stress_smc_syms = set(
        ann.index[
            bp_str.str.contains(
                "smooth muscle|unfolded protein|endoplasmic reticulum stress|autophagy|oxidative phosphorylation",
                case=False,
                na=False,
            )
        ]
    )

    # 1-hop high-confidence physical STRING partners of expressed VSMC canonical seeds
    seed_indices = [name_to_idx[g] for g in EXPRESSED_VSMC_CANONICAL_SEEDS if g in name_to_idx]
    hop_syms: set[str] = {node_names[i] for i in seed_indices}
    for si in seed_indices:
        row_s, row_e = W_csr.indptr[si], W_csr.indptr[si + 1]
        for nb, wt in zip(W_csr.indices[row_s:row_e], W_csr.data[row_s:row_e]):
            if float(wt) >= seed_hop_min_weight:
                hop_syms.add(node_names[int(nb)])

    union_syms = mito_syms | stress_smc_syms | hop_syms
    cand_idx = np.array(sorted(name_to_idx[g] for g in union_syms), dtype=np.int64)

    # Ensure V_core forms a single connected induced graph for clean SBP-ILR & GFlowNet
    W_cand = W_csr[cand_idx, :][:, cand_idx]
    n_comp, labels = connected_components(W_cand, directed=False)
    if n_comp > 1:
        counts = np.bincount(labels)
        giant_lbl = int(np.argmax(counts))
        core_idx = cand_idx[labels == giant_lbl]
    else:
        core_idx = cand_idx

    core_mask = np.zeros(D, dtype=bool)
    core_mask[core_idx] = True
    periph_idx = np.flatnonzero(~core_mask).astype(np.int64)

    W_core = W_csr[core_idx, :][:, core_idx].tocsr()
    W_periph = W_csr[periph_idx, :][:, periph_idx].tocsr()

    # Construct global block-diagonal adjacency (zeroing core <-> periphery cross-edges)
    W_coo = W_csr.tocoo()
    same_block = core_mask[W_coo.row] == core_mask[W_coo.col]
    W_block = sp.coo_matrix(
        (W_coo.data[same_block], (W_coo.row[same_block], W_coo.col[same_block])),
        shape=(D, D),
    ).tocsr()

    counts_dict = {
        "go_mitochondria_count": len(mito_syms),
        "go_smc_upr_autophagy_count": len(stress_smc_syms),
        "canonical_seed_1hop_p70_count": len(hop_syms),
        "union_before_gcc": int(len(cand_idx)),
        "core_connected_size": int(len(core_idx)),
        "periphery_size": int(len(periph_idx)),
        "global_edges_total": int(W_csr.nnz // 2),
        "block_retained_edges": int(W_block.nnz // 2),
        "severed_cross_compartment_edges": int((W_csr.nnz - W_block.nnz) // 2),
    }

    return CompartmentPartition(
        core_indices=core_idx,
        periph_indices=periph_idx,
        core_mask=core_mask,
        W_core=W_core,
        W_periph=W_periph,
        W_block_global=W_block,
        source_counts=counts_dict,
    )


def predict_two_block_subsimplex_loocv(
    omega_core_clr: np.ndarray,
    core_indices: np.ndarray,
    omega_periph_clr: np.ndarray,
    periph_indices: np.ndarray,
    y_obs: np.ndarray,
) -> np.ndarray:
    """
    Assemble full D-dimensional zero-leakage LOOCV predictions from decoupled
    compositional sub-manifolds S_core (+) S_periph.
    """
    y = np.asarray(y_obs, dtype=np.float64).ravel()
    preds_full = np.zeros_like(y)
    preds_full[core_indices] = predict_loocv_subsimplex(omega_core_clr, y[core_indices])
    preds_full[periph_indices] = predict_loocv_subsimplex(omega_periph_clr, y[periph_indices])
    return preds_full
