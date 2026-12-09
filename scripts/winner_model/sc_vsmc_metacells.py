"""
Phase 3 Option 2: Human Aortic VSMC Single-Cell RNA-seq Streamer &
Stratified Metacell Builder (NCBI GEO GSE222318: 124,901 primary human aortic cells).

Eliminates single-cell UMI zero-inflation via balanced SVD-bisected VSMC metacells
(K = 100 primary human aortic VSMC metacells spanning Normal vs. Acute/Subacute/Chronic
aortic dissection), providing:
  1. Full-rank (K = 100 >> d_m) empirical human VSMC balance covariance priors S_{m,sc},
  2. In-vivo Contractile <-> Modulated/Aneurysmal VSMC phenotypic switching vector.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg


GSE222318_FILES = [
    {
        "filename": "GSE222318_Cell_metadata.csv.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222318/suppl/GSE222318_Cell_metadata.csv.gz",
    },
    {
        "filename": "GSE222318_Raw_gene_counts_matrix.csv.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE222nnn/GSE222318/suppl/GSE222318_Raw_gene_counts_matrix.csv.gz",
    },
]

SMC_POS_MARKERS: tuple[str, ...] = ("ACTA2", "TAGLN", "MYH11", "CNN1", "MYLK")
NON_SMC_NEG_MARKERS: tuple[str, ...] = ("PTPRC", "CD3D", "CD68", "PECAM1", "VWF")


@dataclass
class VSMCMetacellAtlas:
    node_names: list[str]
    log2_cpm: np.ndarray                # (D, K) log2(CPM + 1) across K VSMC metacells
    metacell_stages: list[str]          # Stage label per metacell ('Normal', 'Acute', ...)
    metacell_cell_counts: np.ndarray    # Number of gated VSMCs aggregated in each metacell
    dissection_vs_normal_lfc: np.ndarray  # (D,) in-vivo pathological vs normal VSMC log2FC
    qc_summary: dict                    # Full audit counts


def _sha256_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_gse222318_downloaded(raw_dir: str | Path = "data/external/geo_scrnaseq") -> Path:
    """Stream-download GSE222318 metadata & raw UMI count matrix using < 5 MB RAM."""
    tdir = Path(raw_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    manifest = {"accession": "GSE222318", "files": []}

    for item in GSE222318_FILES:
        dest = tdir / item["filename"]
        if not dest.exists() or dest.stat().st_size == 0:
            print(f"Streaming download {item['filename']} -> {dest} ...")
            req = urllib.request.Request(
                item["url"],
                headers={"User-Agent": "proteomics-topological-manifold-benchmark/1.0"},
            )
            tmp_dest = dest.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_dest.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
            tmp_dest.rename(dest)
        sz = dest.stat().st_size
        digest = _sha256_stream(dest)
        print(f"  Verified {dest.name}: {sz:,} bytes | sha256={digest[:16]}...")
        manifest["files"].append(
            {"filename": item["filename"], "size_bytes": sz, "sha256": digest}
        )

    (tdir / "provenance_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return tdir


def balanced_pc1_bisect_clusters(X_genes_by_cells: np.ndarray, k_clusters: int) -> list[np.ndarray]:
    """
    Deterministically partition N_c cells into k_clusters balanced metacell groups
    by recursively bisecting along the top right singular vector (PC1) of centered
    gene profiles. Guarantees every metacell has ~N_c / k_clusters cells.
    """
    n_cells = X_genes_by_cells.shape[1]
    if k_clusters <= 1 or n_cells <= 1:
        return [np.arange(n_cells, dtype=np.int64)]

    def _split(cell_idx: np.ndarray, k_rem: int) -> list[np.ndarray]:
        if k_rem <= 1 or len(cell_idx) <= 1:
            return [cell_idx]
        sub = X_genes_by_cells[:, cell_idx]
        sub_c = sub - sub.mean(axis=1, keepdims=True)
        # Fast top singular vector via Gram or thin SVD depending on aspect ratio
        if sub_c.shape[1] <= sub_c.shape[0]:
            gram = sub_c.T @ sub_c
            _, evecs = scipy.linalg.eigh(
                gram, subset_by_index=[max(0, gram.shape[0] - 1), gram.shape[0] - 1]
            )
            scores = evecs[:, -1]
        else:
            cov = sub_c @ sub_c.T
            _, u_top = scipy.linalg.eigh(
                cov, subset_by_index=[max(0, cov.shape[0] - 1), cov.shape[0] - 1]
            )
            scores = (u_top[:, -1] @ sub_c).ravel()

        # Deterministic sign convention
        nz = np.flatnonzero(np.abs(scores) > 1e-12)
        if len(nz) > 0 and scores[nz[0]] < 0:
            scores = -scores

        order = np.argsort(scores, kind="mergesort")
        k_left = k_rem // 2
        k_right = k_rem - k_left
        split_pos = int(round(len(cell_idx) * (k_left / float(k_rem))))
        split_pos = max(1, min(len(cell_idx) - 1, split_pos))
        left_cells = cell_idx[order[:split_pos]]
        right_cells = cell_idx[order[split_pos:]]
        return _split(left_cells, k_left) + _split(right_cells, k_right)

    return _split(np.arange(n_cells, dtype=np.int64), k_clusters)


def build_metacells_from_cell_matrix(
    umi_network: np.ndarray,
    cell_total_umis: np.ndarray,
    cell_stages: np.ndarray,
    k_total: int = 100,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """
    Aggregate gated VSMCs (D x N_vsmc) into K stratified metacells across clinical
    stages, returning log2(CPM + 1) of shape (D, K), stage labels, and cell counts.
    """
    unique_stages = sorted(set(cell_stages.tolist()))
    n_vsmc = umi_network.shape[1]
    if n_vsmc < k_total:
        raise ValueError(f"Too few gated VSMCs ({n_vsmc}) for {k_total} metacells.")

    # Allocate metacells proportionally per clinical stage (at least 1 per present stage)
    stage_indices = {st: np.flatnonzero(cell_stages == st) for st in unique_stages}
    raw_alloc = {
        st: max(1, int(round(k_total * len(idx) / float(n_vsmc))))
        for st, idx in stage_indices.items()
    }
    # Adjust largest stage so sum(alloc) == k_total
    diff = k_total - sum(raw_alloc.values())
    largest_st = max(unique_stages, key=lambda s: len(stage_indices[s]))
    raw_alloc[largest_st] += diff

    # Normalized log-CPM for PC1 recursive bisection
    scale = 1.0e6 / np.maximum(cell_total_umis.astype(np.float64), 1.0)
    cell_log_cpm = np.log2(umi_network.astype(np.float64) * scale[None, :] + 1.0)

    mc_cols: list[np.ndarray] = []
    mc_stages: list[str] = []
    mc_counts: list[int] = []

    for st in unique_stages:
        idx_st = stage_indices[st]
        k_st = raw_alloc[st]
        clusters_local = balanced_pc1_bisect_clusters(cell_log_cpm[:, idx_st], k_st)
        for loc_c in clusters_local:
            glob_c = idx_st[loc_c]
            sum_umi = umi_network[:, glob_c].astype(np.float64).sum(axis=1)
            tot_umi = float(cell_total_umis[glob_c].astype(np.float64).sum())
            cpm = 1.0e6 * sum_umi / max(tot_umi, 1.0)
            mc_cols.append(np.log2(cpm + 1.0))
            mc_stages.append(st)
            mc_counts.append(int(len(glob_c)))

    log2_cpm_mat = np.column_stack(mc_cols)
    return log2_cpm_mat, mc_stages, np.array(mc_counts, dtype=np.int64)


def load_or_build_gse222318_vsmc_metacells(
    node_names: list[str],
    k_metacells: int = 100,
    raw_dir: str | Path = "data/external/geo_scrnaseq",
    cache_dir: str | Path = "data/interim/topological_manifold",
) -> VSMCMetacellAtlas:
    """
    Load cached GSE222318 human aortic VSMC metacell atlas if present; otherwise
    stream-parse GSE222318_Raw_gene_counts_matrix.csv.gz, gate pure VSMCs, build
    K = 100 stratified metacells, and persist compact cache files.
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    npz_cache = cdir / f"gse222318_vsmc_metacells_k{k_metacells}.npz"
    json_cache = cdir / f"gse222318_vsmc_qc_k{k_metacells}.json"

    if npz_cache.exists() and json_cache.exists():
        dat = np.load(npz_cache, allow_pickle=False)
        cached_nodes = dat["node_names"].tolist()
        if cached_nodes == list(node_names):
            qc = json.loads(json_cache.read_text(encoding="utf-8"))
            return VSMCMetacellAtlas(
                node_names=list(node_names),
                log2_cpm=dat["log2_cpm"],
                metacell_stages=dat["metacell_stages"].tolist(),
                metacell_cell_counts=dat["metacell_cell_counts"],
                dissection_vs_normal_lfc=dat["dissection_vs_normal_lfc"],
                qc_summary=qc,
            )

    tdir = ensure_gse222318_downloaded(raw_dir)
    meta_df = pd.read_csv(tdir / "GSE222318_Cell_metadata.csv.gz", compression="gzip")
    meta_df = meta_df.rename(columns={meta_df.columns[0]: "barcode"}).set_index("barcode")

    D = len(node_names)
    target_genes = list(
        dict.fromkeys(list(node_names) + list(SMC_POS_MARKERS) + list(NON_SMC_NEG_MARKERS))
    )
    gene_to_row = {g: i for i, g in enumerate(target_genes)}

    counts_path = tdir / "GSE222318_Raw_gene_counts_matrix.csv.gz"
    print(f"Streaming {counts_path.name} for {len(target_genes)} network & lineage marker genes...")

    with gzip.open(counts_path, "rt", encoding="utf-8", errors="ignore") as gz:
        header_line = gz.readline().rstrip("\r\n")
        barcodes = [tok.strip('"') for tok in header_line.split(",")[1:]]
        n_cells = len(barcodes)

        # Pre-filter QC cell mask directly from metadata aligned to barcodes
        meta_aligned = meta_df.reindex(barcodes)
        n_feat = meta_aligned["nFeature_RNA"].fillna(0).to_numpy(dtype=np.float64)
        pct_mt = meta_aligned["percent.mt"].fillna(100.0).to_numpy(dtype=np.float64)
        n_cnt = meta_aligned["nCount_RNA"].fillna(1.0).to_numpy(dtype=np.float64)
        stages_all = meta_aligned["Group2"].fillna("Unknown").astype(str).to_numpy()
        qc_cell_mask = (n_feat >= 500.0) & (pct_mt <= 20.0) & (n_cnt >= 1000.0)
        qc_idx = np.flatnonzero(qc_cell_mask)
        print(f"  Total cells: {n_cells:,} | Passing basic RNA QC: {len(qc_idx):,}")

        # Allocate compact uint16 matrix ONLY for QC-passing cells!
        umi_qc = np.zeros((len(target_genes), len(qc_idx)), dtype=np.uint16)
        matched_gene_count = 0

        for line in gz:
            comma_pos = line.find(",")
            if comma_pos <= 0:
                continue
            g_sym = line[:comma_pos].strip('"')
            r_idx = gene_to_row.get(g_sym)
            if r_idx is None:
                continue
            vals = np.fromstring(line[comma_pos + 1 :], dtype=np.int32, sep=",")
            if len(vals) == n_cells:
                umi_qc[r_idx, :] = np.clip(vals[qc_idx], 0, 65535).astype(np.uint16)
                matched_gene_count += 1

    print(f"  Matched {matched_gene_count:,} / {len(target_genes):,} target genes in GSE222318.")

    # Gate pure primary human aortic VSMCs using contractile vs immune/endothelial markers
    qc_tot_umi = n_cnt[qc_idx]
    qc_stages = stages_all[qc_idx]

    pos_rows = [gene_to_row[g] for g in SMC_POS_MARKERS if g in gene_to_row]
    neg_immune = [gene_to_row[g] for g in ("PTPRC", "CD3D") if g in gene_to_row]
    neg_endo_mac = [gene_to_row[g] for g in ("PECAM1", "VWF", "CD68") if g in gene_to_row]

    smc_umi_sum = umi_qc[pos_rows, :].astype(np.int32).sum(axis=0)
    smc_cpm_mean = (
        np.log2(
            1.0e6 * umi_qc[pos_rows, :].astype(np.float64) / np.maximum(qc_tot_umi[None, :], 1.0)
            + 1.0
        ).mean(axis=0)
    )
    imm_sum = umi_qc[neg_immune, :].astype(np.int32).sum(axis=0)
    endo_mac_sum = umi_qc[neg_endo_mac, :].astype(np.int32).sum(axis=0)

    vsmc_mask = (
        (smc_umi_sum >= 5)
        & (smc_cpm_mean >= 3.5)
        & (imm_sum == 0)
        & (endo_mac_sum <= 1)
    )
    vsmc_local_idx = np.flatnonzero(vsmc_mask)
    print(f"  Gated pure primary human aortic VSMCs: {len(vsmc_local_idx):,} cells.")

    umi_net_vsmc = umi_qc[:D, vsmc_local_idx]
    vsmc_tot_umi = qc_tot_umi[vsmc_local_idx]
    vsmc_stages = qc_stages[vsmc_local_idx]

    # Measure zero-inflation before vs after metacell aggregation
    raw_zero_frac = float(np.mean(umi_net_vsmc == 0))

    log2_cpm, mc_stages, mc_counts = build_metacells_from_cell_matrix(
        umi_net_vsmc, vsmc_tot_umi, vsmc_stages, k_total=k_metacells
    )
    mc_zero_frac = float(np.mean(log2_cpm == 0.0))

    # Compute in-vivo Dissection vs Normal human aortic VSMC log2FC vector
    mc_stages_arr = np.array(mc_stages)
    norm_mask = mc_stages_arr == "Normal"
    diss_mask = mc_stages_arr != "Normal"
    if norm_mask.any() and diss_mask.any():
        diss_vs_norm_lfc = log2_cpm[:, diss_mask].mean(axis=1) - log2_cpm[:, norm_mask].mean(axis=1)
    else:
        diss_vs_norm_lfc = np.zeros(D, dtype=np.float64)

    stage_cell_breakdown = {
        st: int(np.sum(vsmc_stages == st)) for st in sorted(set(vsmc_stages.tolist()))
    }
    stage_mc_breakdown = {
        st: int(np.sum(mc_stages_arr == st)) for st in sorted(set(mc_stages))
    }

    qc_summary = {
        "accession": "GSE222318",
        "total_cells_in_atlas": int(n_cells),
        "cells_passing_rna_qc": int(len(qc_idx)),
        "gated_pure_aortic_vsmcs": int(len(vsmc_local_idx)),
        "matched_string_2807_genes": int(np.sum(umi_qc[:D, :].sum(axis=1) > 0)),
        "k_metacells": int(k_metacells),
        "median_cells_per_metacell": float(np.median(mc_counts)),
        "single_cell_zero_fraction": round(raw_zero_frac, 4),
        "metacell_zero_fraction": round(mc_zero_frac, 4),
        "vsmc_cells_by_stage": stage_cell_breakdown,
        "metacells_by_stage": stage_mc_breakdown,
    }
    print("  VSMC Metacell QC Summary:", json.dumps(qc_summary, indent=2))

    np.savez_compressed(
        npz_cache,
        node_names=np.array(node_names),
        log2_cpm=log2_cpm,
        metacell_stages=np.array(mc_stages),
        metacell_cell_counts=mc_counts,
        dissection_vs_normal_lfc=diss_vs_norm_lfc,
    )
    json_cache.write_text(json.dumps(qc_summary, indent=2), encoding="utf-8")

    return VSMCMetacellAtlas(
        node_names=list(node_names),
        log2_cpm=log2_cpm,
        metacell_stages=mc_stages,
        metacell_cell_counts=mc_counts,
        dissection_vs_normal_lfc=diss_vs_norm_lfc,
        qc_summary=qc_summary,
    )


if __name__ == "__main__":
    edges = pd.read_csv(
        "data/processed/spine/spine_edges_partitioned.csv", usecols=["ProtA", "ProtB"]
    )
    nodes = sorted(set(edges["ProtA"]).union(set(edges["ProtB"])))
    load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
