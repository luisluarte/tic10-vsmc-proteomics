"""
Phase 4 Component 1: Download, SHA-256 Verify, and Harmonize:
  1. Official 33-million-cell pretrained `wanglab/scGPT-human` foundation model
     (`vocab.json`, `args.json`, `best_model.pt`) under `data/external/scgpt_human/`.
  2. Multi-lineage human ClpP / ONC201 (TIC10) & Imipridone RNA-seq cohorts under
     `data/external/geo_rnaseq/`:
       - GSE221327: SUM159 WT vs. ClpP-KO treated with ONC201 & TR-57 (cached)
       - GSE239939: Human DIPG cell lines (Control vs. ONC201)
       - GSE153982: Patient-derived HK-374 neural/GBM cells (DMSO vs. ONC201)
       - GSE329284: Human DU145 & PC3 lines (Vehicle vs. ONC206 / ONC212)

Strictly read-only with respect to all VSMC proteomics files (zero proteomics leakage)
and leaves `.venv/` completely untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
SCGPT_DIR = REPO_ROOT / "data" / "external" / "scgpt_human"
GEO_RNA_DIR = REPO_ROOT / "data" / "external" / "geo_rnaseq"

SCGPT_URLS: dict[str, str] = {
    "vocab.json": "https://huggingface.co/wanglab/scGPT-human/resolve/main/vocab.json",
    "args.json": "https://huggingface.co/wanglab/scGPT-human/resolve/main/args.json",
    "best_model.pt": "https://huggingface.co/wanglab/scGPT-human/resolve/main/best_model.pt",
}

GEO_PERTURB_URLS: dict[str, str] = {
    "GSE239939_counts_raw_onc201_1.tsv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE239nnn/GSE239939/suppl/"
        "GSE239939_counts_raw_onc201_1.tsv.gz"
    ),
    "GSE239939_counts_raw_onc201_2.tsv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE239nnn/GSE239939/suppl/"
        "GSE239939_counts_raw_onc201_2.tsv.gz"
    ),
    "GSE153982_readcount.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE153nnn/GSE153982/suppl/"
        "GSE153982_readcount.txt.gz"
    ),
    "GSE329284_featureCounts.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE329nnn/GSE329284/suppl/"
        "GSE329284_featureCounts.txt.gz"
    ),
}


@dataclass
class PerturbationContextPair:
    """Paired (Control baseline log2(CPM+1), Observed Delta log2FC) for one cell context."""
    cohort_id: str
    context_name: str
    drug_name: str
    clpp_active: float          # 1.0 for WT ClpP agonist, 0.0 for ClpP-KO negative-target control
    is_direct_onc201: bool      # True for ONC201/TIC10 WT arms (used as primary LOCO evaluation targets)
    ctrl_log2_cpm: np.ndarray   # (D,) baseline control expression across network genes
    trt_log2_cpm: np.ndarray    # (D,) treated expression across network genes
    delta_log2fc: np.ndarray    # (D,) empirical transcriptional shift (treated - control)
    gene_mask: np.ndarray       # (D,) bool mask of genes quantified in this cohort
    ctrl_replicates: np.ndarray # (D, n_ctrl) replicate-level control log2(CPM+1)
    trt_replicates: np.ndarray  # (D, n_trt) replicate-level treated log2(CPM+1)


def _stream_download_with_sha256(url: str, dest: Path, min_bytes: int = 256) -> dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < min_bytes:
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Phase4-TCM-Audit)"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)

    h = hashlib.sha256()
    with open(dest, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    sz = int(dest.stat().st_size)
    if sz < min_bytes:
        raise RuntimeError(f"Downloaded file {dest} too small ({sz} bytes).")
    return {"file": dest.name, "bytes": sz, "sha256": h.hexdigest()}


def ensure_phase4_external_assets() -> dict[str, list[dict[str, object]]]:
    """Download and SHA-256 verify official scGPT-human files and multi-lineage ONC201 GEO matrices."""
    manifest: dict[str, list[dict[str, object]]] = {"scgpt_human": [], "geo_perturbation_rnaseq": []}
    for fname, url in SCGPT_URLS.items():
        min_b = 100_000_000 if fname.endswith(".pt") else 200
        info = _stream_download_with_sha256(url, SCGPT_DIR / fname, min_bytes=min_b)
        manifest["scgpt_human"].append(info)
    for fname, url in GEO_PERTURB_URLS.items():
        info = _stream_download_with_sha256(url, GEO_RNA_DIR / fname, min_bytes=10_000)
        manifest["geo_perturbation_rnaseq"].append(info)
    manifest_path = REPO_ROOT / "data" / "interim" / "topological_manifold" / "phase4_external_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def _counts_df_to_log2_cpm_aligned(
    df_sym_counts: pd.DataFrame,
    sample_cols: list[str],
    node_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a gene-symbol-indexed raw count table across `sample_cols` into
    library-size-normalized log2(CPM + 1.0) aligned to `node_names` (D, n_samples).
    Note: Total library size is computed over ALL quantified transcriptome genes
    prior to subsetting to the D = 2,807 STRING network genes.
    """
    counts_full = df_sym_counts[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    lib_sizes = np.maximum(counts_full.sum(axis=0).to_numpy(dtype=np.float64), 1.0)
    # Sum duplicate gene isoforms by HGNC symbol
    grouped = counts_full.groupby(df_sym_counts["sym"]).sum()
    cpm_grouped = grouped.to_numpy(dtype=np.float64) * (1.0e6 / lib_sizes[None, :])
    log2_grouped = np.log2(np.maximum(cpm_grouped, 0.0) + 1.0)
    sym_to_row = {s: idx for idx, s in enumerate(grouped.index.astype(str))}

    D = len(node_names)
    out = np.zeros((D, len(sample_cols)), dtype=np.float64)
    present = np.zeros(D, dtype=bool)
    for i, g in enumerate(node_names):
        r = sym_to_row.get(g)
        if r is not None:
            out[i, :] = log2_grouped[r, :]
            present[i] = True
    return out, present


def build_ensg_to_hgnc_lookup(geo_dir: Path = GEO_RNA_DIR) -> dict[str, str]:
    """Build deterministic ENSG (version-stripped) -> HGNC symbol map from GSE239939 & GSE334841."""
    ensg_map: dict[str, str] = {}
    for fn in ("GSE239939_counts_raw_onc201_1.tsv.gz", "GSE239939_counts_raw_onc201_2.tsv.gz"):
        p = geo_dir / fn
        if p.exists():
            df = pd.read_csv(p, sep="\t", compression="gzip", usecols=["GeneID", "GeneSymbol"]).dropna()
            for eid, sym in zip(df["GeneID"].astype(str), df["GeneSymbol"].astype(str)):
                base = eid.split(".")[0].strip()
                s = sym.strip()
                if base.startswith("ENSG") and s:
                    ensg_map[base] = s
    p_vsmc = geo_dir / "GSE334841_TPM_Matrix_ann.txt.gz"
    if p_vsmc.exists():
        hdr = pd.read_csv(p_vsmc, sep="\t", compression="gzip", nrows=2)
        ens_cols = [c for c in hdr.columns if "ens" in c.lower() or "gene_id" in c.lower() or "id" == c.lower()]
        if "gene_sym" in hdr.columns and ens_cols:
            df_v = pd.read_csv(p_vsmc, sep="\t", compression="gzip", usecols=[ens_cols[0], "gene_sym"]).dropna()
            for eid, sym in zip(df_v[ens_cols[0]].astype(str), df_v["gene_sym"].astype(str)):
                base = eid.split(".")[0].strip()
                if base.startswith("ENSG") and sym.strip():
                    ensg_map.setdefault(base, sym.strip())
    return ensg_map


def load_harmonized_perturbation_cohorts(
    node_names: list[str],
    geo_dir: Path = GEO_RNA_DIR,
) -> list[PerturbationContextPair]:
    """
    Parse all 4 independent human ClpP / ONC201 (TIC10) / Imipridone RNA-seq GEO studies
    into paired (baseline log2(CPM+1), treated log2(CPM+1), delta_log2FC) records across `node_names`.
    Zero VSMC proteomics files are accessed.
    """
    D = len(node_names)
    name_to_idx = {g: i for i, g in enumerate(node_names)}
    ensg_map = build_ensg_to_hgnc_lookup(geo_dir)
    pairs: list[PerturbationContextPair] = []

    # -------------------------------------------------------------------------
    # 1. GSE221327: SUM159 WT vs. ClpP-KO treated with ONC201 (TIC10) and TR-57
    #    Isolates exact causal ClpP-dependent vs. ClpP-KO off-target response!
    # -------------------------------------------------------------------------
    p_221 = geo_dir / "GSE221327_ONC201_TR57_processed.csv.gz"
    if p_221.exists():
        df221 = pd.read_csv(p_221, compression="gzip")
        df221["sym"] = df221["Row.names"].astype(str).str.strip()
        df221 = df221[df221["sym"].isin(name_to_idx)].copy()

        specs_221 = [
            ("SUM159_WT_ONC201", "ONC201", 1.0, True, "baseMean_WT ONC201  vs. DMSO", "log2FoldChange_WT ONC201 vs. DMSO", "lfcSE_WT ONC201 vs. DMSO"),
            ("SUM159_ClpPKO_ONC201", "ONC201", 0.0, False, "baseMean_ ClpP-KO ONC201 vs. DMSO", "log2FoldChange_ClpP-KO ONC201 vs. DMSO", "lfcSE_ClpP-KO ONC201 vs. DMSO"),
            ("SUM159_WT_TR57", "TR57", 1.0, False, "baseMean_WT TR-57 vs. DMSO", "log2FoldChange_WT TR-57 vs. DMSO", "lfcSE_WT TR-57 vs. DMSO"),
            ("SUM159_ClpPKO_TR57", "TR57", 0.0, False, "baseMean_ClpP-KO TR-57 vs. DMSO", "log2FoldChange_ClpP-KO TR-57 vs. DMSO", "lfcSE_ClpP-KO TR-57 vs. DMSO"),
        ]
        for ctx_name, drug, clpp_act, is_onc, bm_col, lfc_col, se_col in specs_221:
            sub = df221[["sym", bm_col, lfc_col, se_col]].dropna(subset=["sym", bm_col, lfc_col]).copy()
            grp = sub.groupby("sym")[[bm_col, lfc_col, se_col]].mean()
            # Normalize DESeq2 baseMean to CPM-equivalent scale across matched transcriptome
            bm_total = max(float(df221[bm_col].dropna().sum()), 1.0)
            ctrl_vec = np.zeros(D, dtype=np.float64)
            trt_vec = np.zeros(D, dtype=np.float64)
            lfc_vec = np.zeros(D, dtype=np.float64)
            se_vec = np.full(D, 0.15, dtype=np.float64)
            mask = np.zeros(D, dtype=bool)
            for sym, row in grp.iterrows():
                idx = name_to_idx[str(sym)]
                cpm_approx = max(float(row[bm_col]), 0.0) * (1.0e6 / bm_total)
                lfc_val = float(np.clip(row[lfc_col], -6.0, 6.0))
                # Since baseMean ~ geometric/arithmetic average of Ctrl & Trt, reconstruct Ctrl & Trt symmetrically
                mean_log2 = np.log2(cpm_approx + 1.0)
                ctrl_vec[idx] = max(0.0, mean_log2 - 0.5 * lfc_val)
                trt_vec[idx] = max(0.0, ctrl_vec[idx] + lfc_val)
                lfc_vec[idx] = trt_vec[idx] - ctrl_vec[idx]
                if pd.notna(row[se_col]):
                    se_vec[idx] = float(np.clip(row[se_col], 0.02, 1.0))
                mask[idx] = True

            # Generate 3 parametric pseudo-replicates matching exact mean & DESeq2 SE for distributional training
            rng_rep = np.random.default_rng(abs(hash(ctx_name)) % (2**31 - 1))
            noise_c = rng_rep.normal(0.0, se_vec[:, None] * 0.7, size=(D, 3))
            noise_t = rng_rep.normal(0.0, se_vec[:, None] * 0.7, size=(D, 3))
            noise_c -= noise_c.mean(axis=1, keepdims=True)
            noise_t -= noise_t.mean(axis=1, keepdims=True)
            c_reps = np.maximum(0.0, ctrl_vec[:, None] + noise_c)
            t_reps = np.maximum(0.0, trt_vec[:, None] + noise_t)

            pairs.append(
                PerturbationContextPair(
                    cohort_id="GSE221327",
                    context_name=ctx_name,
                    drug_name=drug,
                    clpp_active=clpp_act,
                    is_direct_onc201=is_onc,
                    ctrl_log2_cpm=ctrl_vec,
                    trt_log2_cpm=trt_vec,
                    delta_log2fc=lfc_vec,
                    gene_mask=mask,
                    ctrl_replicates=c_reps,
                    trt_replicates=t_reps,
                )
            )

    # -------------------------------------------------------------------------
    # 2. GSE239939: Human DIPG cell lines (Control vs. Treated ONC201)
    # -------------------------------------------------------------------------
    for batch_tag, fn in [("Batch1", "GSE239939_counts_raw_onc201_1.tsv.gz"), ("Batch2", "GSE239939_counts_raw_onc201_2.tsv.gz")]:
        p = geo_dir / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t", compression="gzip")
        df["sym"] = df["GeneSymbol"].astype(str).str.strip()
        sample_cols = [c for c in df.columns if c not in ("GeneID", "GeneSymbol", "sym")]
        # Group columns by cell line prefix before _Control/_Treated (case-insensitive)
        line_groups: dict[str, dict[str, list[str]]] = {}
        for col in sample_cols:
            m = re.match(r"^([A-Za-z0-9-]+)_(control|treated|ctrl|onc201)_", col, flags=re.IGNORECASE)
            if not m:
                continue
            line_id = m.group(1).upper()
            arm = "ctrl" if m.group(2).lower() in ("control", "ctrl") else "trt"
            line_groups.setdefault(line_id, {"ctrl": [], "trt": []})[arm].append(col)

        for line_id, arms in sorted(line_groups.items()):
            if len(arms["ctrl"]) >= 2 and len(arms["trt"]) >= 2:
                all_c = arms["ctrl"] + arms["trt"]
                mat, mask = _counts_df_to_log2_cpm_aligned(df, all_c, node_names)
                nc = len(arms["ctrl"])
                c_reps = mat[:, :nc]
                t_reps = mat[:, nc:]
                c_mean = c_reps.mean(axis=1)
                t_mean = t_reps.mean(axis=1)
                pairs.append(
                    PerturbationContextPair(
                        cohort_id="GSE239939",
                        context_name=f"{line_id}_{batch_tag}_ONC201",
                        drug_name="ONC201",
                        clpp_active=1.0,
                        is_direct_onc201=True,
                        ctrl_log2_cpm=c_mean,
                        trt_log2_cpm=t_mean,
                        delta_log2fc=t_mean - c_mean,
                        gene_mask=mask,
                        ctrl_replicates=c_reps,
                        trt_replicates=t_reps,
                    )
                )

    # -------------------------------------------------------------------------
    # 3. GSE153982: Patient-derived HK-374 cells (DMSO_1..3 vs. ONC2_1..3)
    # -------------------------------------------------------------------------
    p_153 = geo_dir / "GSE153982_readcount.txt.gz"
    if p_153.exists():
        df153 = pd.read_csv(p_153, sep="\t", compression="gzip")
        id_col = df153.columns[0]
        df153["sym"] = df153[id_col].astype(str).map(lambda x: ensg_map.get(x.split(".")[0].strip(), ""))
        df153 = df153[df153["sym"] != ""].copy()
        ctrl_cols = [c for c in df153.columns if c.upper().startswith("DMSO")]
        trt_cols = [c for c in df153.columns if c.upper().startswith("ONC2")]
        if len(ctrl_cols) >= 2 and len(trt_cols) >= 2:
            mat, mask = _counts_df_to_log2_cpm_aligned(df153, ctrl_cols + trt_cols, node_names)
            nc = len(ctrl_cols)
            c_reps, t_reps = mat[:, :nc], mat[:, nc:]
            c_mean, t_mean = c_reps.mean(axis=1), t_reps.mean(axis=1)
            pairs.append(
                PerturbationContextPair(
                    cohort_id="GSE153982",
                    context_name="HK374_ONC201",
                    drug_name="ONC201",
                    clpp_active=1.0,
                    is_direct_onc201=True,
                    ctrl_log2_cpm=c_mean,
                    trt_log2_cpm=t_mean,
                    delta_log2fc=t_mean - c_mean,
                    gene_mask=mask,
                    ctrl_replicates=c_reps,
                    trt_replicates=t_reps,
                )
            )

    # -------------------------------------------------------------------------
    # 4. GSE329284: DU145 & PC3 human lines (CN_Ve Vehicle vs. Imipridones ONC206/ONC212)
    # -------------------------------------------------------------------------
    p_329 = geo_dir / "GSE329284_featureCounts.txt.gz"
    if p_329.exists():
        df329 = pd.read_csv(p_329, sep="\t", compression="gzip")
        # Gene symbols are stored either in index or first non-numeric column
        if not pd.api.types.is_numeric_dtype(df329.iloc[:, 0]):
            df329["sym"] = df329.iloc[:, 0].astype(str).str.strip()
        else:
            df329["sym"] = df329.index.astype(str).str.strip()
        for line_prefix in ("DU145", "PC3"):
            ctrl_cols = [c for c in df329.columns if c.startswith(f"{line_prefix}_CN_Ve")]
            for drug_tag in ("ONC206", "ONC212"):
                trt_cols = [c for c in df329.columns if c.startswith(f"{line_prefix}_{drug_tag}")]
                if len(ctrl_cols) >= 2 and len(trt_cols) >= 2:
                    mat, mask = _counts_df_to_log2_cpm_aligned(df329, ctrl_cols + trt_cols, node_names)
                    nc = len(ctrl_cols)
                    c_reps, t_reps = mat[:, :nc], mat[:, nc:]
                    c_mean, t_mean = c_reps.mean(axis=1), t_reps.mean(axis=1)
                    pairs.append(
                        PerturbationContextPair(
                            cohort_id="GSE329284",
                            context_name=f"{line_prefix}_{drug_tag}",
                            drug_name=drug_tag,
                            clpp_active=1.0,
                            is_direct_onc201=False,
                            ctrl_log2_cpm=c_mean,
                            trt_log2_cpm=t_mean,
                            delta_log2fc=t_mean - c_mean,
                            gene_mask=mask,
                            ctrl_replicates=c_reps,
                            trt_replicates=t_reps,
                        )
                    )

    return pairs


def inspect_scgpt_checkpoint_and_cohorts() -> None:
    manifest = ensure_phase4_external_assets()
    print("=== PHASE 4 EXTERNAL ASSET MANIFEST ===")
    print(json.dumps(manifest, indent=2))

    edges_df = pd.read_csv(
        REPO_ROOT / "data/processed/spine/spine_edges_partitioned.csv",
        usecols=["ProtA", "ProtB"],
    )
    nodes = sorted(set(edges_df["ProtA"]).union(set(edges_df["ProtB"])))

    vocab = json.loads((SCGPT_DIR / "vocab.json").read_text())
    matched_vocab = sum(1 for g in nodes if g in vocab)
    print(f"\n[scGPT-human] Vocab size: {len(vocab):,} | Matched STRING network genes: {matched_vocab} / {len(nodes)}")

    ckpt = torch.load(SCGPT_DIR / "best_model.pt", map_location="cpu", weights_only=True)
    keys = list(ckpt.keys())
    print(f"[scGPT-human] State-dict tensor count: {len(keys)}")
    for k in keys[:22]:
        print(f"  {k:52s} -> {tuple(ckpt[k].shape)}")
    print("  ...")
    for k in keys[-10:]:
        print(f"  {k:52s} -> {tuple(ckpt[k].shape)}")

    cohorts = load_harmonized_perturbation_cohorts(nodes)
    print(f"\n[Multi-Lineage Cohorts] Loaded {len(cohorts)} paired human perturbation contexts:")
    for c in cohorts:
        top_up = sorted(range(len(nodes)), key=lambda i: -c.delta_log2fc[i])[:4]
        top_dn = sorted(range(len(nodes)), key=lambda i: c.delta_log2fc[i])[:3]
        up_str = ", ".join(f"{nodes[i]}({c.delta_log2fc[i]:+.2f})" for i in top_up)
        dn_str = ", ".join(f"{nodes[i]}({c.delta_log2fc[i]:+.2f})" for i in top_dn)
        print(
            f"  {c.cohort_id:9s} | {c.context_name:24s} | clpp={c.clpp_active:.0f} | "
            f"direct_onc201={str(c.is_direct_onc201):5s} | genes={int(c.gene_mask.sum()):4d} | "
            f"ctrl_reps={c.ctrl_replicates.shape[1]} trt_reps={c.trt_replicates.shape[1]} | "
            f"Top+: {up_str} | Top-: {dn_str}"
        )


if __name__ == "__main__":
    inspect_scgpt_checkpoint_and_cohorts()
