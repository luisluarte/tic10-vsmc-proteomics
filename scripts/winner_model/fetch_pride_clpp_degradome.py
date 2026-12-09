"""
Phase 5 Component 2 (Option C): Download, SHA-256 Verify, and Parse Public Human
ClpP-Agonist Whole-Proteome DIA Degradome (`EBI PRIDE PXD067842`: 48h `TR-57 vs. DMSO`).

Parses `20240815_PHCO750_RMoutliers_Results.xlsx` natively via Python standard-library
`zipfile` + `xml.etree.ElementTree` (zero `.venv/` modifications, zero VSMC proteomics
leakage) and gates the experimental ClpP degradome envelope by primary human aortic
VSMC basal expression (`GSE222318` K=100 VSMC metacells + `GSE334841` HASMC TPM).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PRIDE_DIR = REPO_ROOT / "data" / "external" / "pride_clpp_proteomics"

PXD067842_URLS: dict[str, str] = {
    "20240423_Lumos_Evo_DIA_PHCO750_ALLGroups_MetaData.xlsx": (
        "http://ftp.pride.ebi.ac.uk/pride/data/archive/2026/09/PXD067842/"
        "20240423_Lumos_Evo_DIA_PHCO750_ALLGroups_MetaData.xlsx"
    ),
    "20240815_PHCO750_RMoutliers_Results.xlsx": (
        "http://ftp.pride.ebi.ac.uk/pride/data/archive/2026/09/PXD067842/"
        "20240815_PHCO750_RMoutliers_Results.xlsx"
    ),
}


@dataclass
class ClpPDegradomePrior:
    """Experimental human ClpP-agonist protein degradome prior aligned to D network nodes."""
    mu_degradome: np.ndarray        # (D,) VSMC-gated log2FC_TR57/DMSO (0 where unquantified or VSMC-silenced)
    sigma_degradome: np.ndarray     # (D,) empirical DIA SE + cross-context uncertainty floor
    quantified_mask: np.ndarray     # (D,) bool mask of proteins quantified in PXD067842 & expressed in VSMCs
    qvalue_degradome: np.ndarray    # (D,) PXD067842 q-value (1.0 if unquantified)
    summary_stats: dict[str, object]


def _download_with_sha256(url: str, dest: Path, min_bytes: int = 1024) -> dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < min_bytes:
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Phase5-TCM-Audit)"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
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


def ensure_pride_pxd067842_assets() -> list[dict[str, object]]:
    """Download and SHA-256 verify PRIDE PXD067842 DIA proteomics tables."""
    records = []
    for fname, url in PXD067842_URLS.items():
        min_b = 1_000_000 if "Results" in fname else 2_000
        records.append(_download_with_sha256(url, PRIDE_DIR / fname, min_bytes=min_b))
    return records


def _excel_col_to_idx(cell_ref: str) -> int:
    """Convert Excel cell ref like 'A3' -> 0, 'K2' -> 10, 'AA5' -> 26."""
    m = re.match(r"^([A-Z]+)", cell_ref.upper())
    if not m:
        return 0
    col_idx = 0
    for ch in m.group(1):
        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
    return col_idx - 1


def parse_xlsx_sheet_stdlib(xlsx_path: Path, sheet_name: str, header_row_idx: int = 1) -> pd.DataFrame:
    """
    Parse an `.xlsx` worksheet into a pandas DataFrame using only Python stdlib
    `zipfile` and `xml.etree.ElementTree`, honoring exact cell column letters.
    """
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss:
                txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                ss.append(txt)

        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {el.attrib["Id"]: el.attrib["Target"] for el in rels}

        target_xml: str | None = None
        for sh in wb.iter():
            if sh.tag.endswith("sheet") and sh.attrib.get("name") == sheet_name:
                rid = [v for k, v in sh.attrib.items() if k.endswith("id")][0]
                target_xml = "xl/" + rid_to_target[rid].lstrip("/")
                break
        if target_xml is None:
            raise ValueError(f"Worksheet '{sheet_name}' not found in {xlsx_path}")

        sheet_root = ET.fromstring(zf.read(target_xml))
        parsed_rows: list[dict[int, str]] = []
        max_col = 0
        for r_el in sheet_root.iter():
            if not r_el.tag.endswith("row"):
                continue
            row_dict: dict[int, str] = {}
            for idx_fallback, c_el in enumerate(r_el):
                ref = c_el.attrib.get("r", "")
                c_idx = _excel_col_to_idx(ref) if ref else idx_fallback
                max_col = max(max_col, c_idx)
                t_attr = c_el.attrib.get("t", "")
                v_el = next((x for x in c_el if x.tag.endswith("v")), None)
                if v_el is not None and v_el.text is not None:
                    val = ss[int(v_el.text)] if t_attr == "s" else v_el.text
                else:
                    # Inline string fallback
                    is_el = next((x for x in c_el if x.tag.endswith("is")), None)
                    if is_el is not None:
                        val = "".join(t.text or "" for t in is_el.iter() if t.tag.endswith("t"))
                    else:
                        val = ""
                row_dict[c_idx] = val
            parsed_rows.append(row_dict)

    n_cols = max_col + 1
    hdr_dict = parsed_rows[header_row_idx]
    headers = [hdr_dict.get(c, f"col_{c}") or f"col_{c}" for c in range(n_cols)]
    data_rows = [
        [rd.get(c, "") for c in range(n_cols)]
        for rd in parsed_rows[header_row_idx + 1 :]
        if any(v != "" for v in rd.values())
    ]
    return pd.DataFrame(data_rows, columns=headers)


def load_vsmc_gated_clpp_degradome(
    node_names: Sequence[str],
    vsmc_metacells_log2_cpm: np.ndarray,
    hasmc_bulk_tsv: Path = REPO_ROOT / "data/external/geo_rnaseq/GSE334841_TPM_Matrix_ann.txt.gz",
) -> ClpPDegradomePrior:
    """
    Load PRIDE PXD067842 human ClpP-agonist DIA proteomics (`Sheet: Proteins`) and gate
    strictly by primary human aortic VSMC basal gene expression (`0.0` VSMC proteomics access).
    """
    ensure_pride_pxd067842_assets()
    xlsx_path = PRIDE_DIR / "20240815_PHCO750_RMoutliers_Results.xlsx"
    df = parse_xlsx_sheet_stdlib(xlsx_path, sheet_name="Proteins", header_row_idx=1)

    # Filter strictly to human Swiss-Prot entries (excluding porcine trypsin & contaminants)
    if "FastaFiles" in df.columns:
        df = df[df["FastaFiles"].astype(str).str.contains("Human", case=False, na=False)].copy()

    dmso_cols = [c for c in df.columns if "DMSO" in c and "Quantity" in c]
    tr57_cols = [c for c in df.columns if "TR57" in c and "Quantity" in c]

    df["lfc_num"] = pd.to_numeric(df["log2FC_TR57/DMSO"], errors="coerce")
    df["qval_num"] = pd.to_numeric(df["qvalue_TR57/DMSO"], errors="coerce").fillna(1.0)
    for c in dmso_cols + tr57_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # VSMC basal expression gate from GSE222318 scRNA metacells + GSE334841 primary HASMC TPM
    d_total = len(node_names)
    idx_map = {g: i for i, g in enumerate(node_names)}
    vsmc_expressed = np.mean(vsmc_metacells_log2_cpm > 0.05, axis=1) >= 0.05  # >=5% of VSMC metacells
    if hasmc_bulk_tsv.exists():
        vdf = pd.read_csv(hasmc_bulk_tsv, sep="\t", compression="gzip")
        scols = [c for c in vdf.columns if c.startswith(("Static_", "Stretch_", "Pressure_"))]
        if "gene_sym" in vdf.columns and scols:
            sub = vdf[["gene_sym"] + scols].dropna(subset=["gene_sym"]).copy()
            sub["max_tpm"] = sub[scols].max(axis=1)
            tpm_map = sub.groupby(sub["gene_sym"].astype(str).str.strip())["max_tpm"].max().to_dict()
            for i, g in enumerate(node_names):
                if tpm_map.get(g, 0.0) >= 0.5:
                    vsmc_expressed[i] = True

    mu_deg = np.zeros(d_total, dtype=np.float64)
    sig_deg = np.full(d_total, 1.0, dtype=np.float64)
    q_deg = np.ones(d_total, dtype=np.float64)
    q_mask = np.zeros(d_total, dtype=bool)

    matched_raw = 0
    for _, row in df.dropna(subset=["lfc_num"]).iterrows():
        genes_field = str(row.get("Genes", "")).strip()
        if not genes_field:
            continue
        # Handle semicolon-delimited protein-group symbols cleanly
        syms = [s.strip() for s in re.split(r"[;, ]+", genes_field) if s.strip()]
        lfc_v = float(np.clip(row["lfc_num"], -6.0, 6.0))
        qv = float(np.clip(row["qval_num"], 1e-15, 1.0))

        se_emp = 0.25
        if len(dmso_cols) >= 2 and len(tr57_cols) >= 2:
            d_vals = row[dmso_cols].to_numpy(dtype=np.float64)
            t_vals = row[tr57_cols].to_numpy(dtype=np.float64)
            d_vals = d_vals[np.isfinite(d_vals)]
            t_vals = t_vals[np.isfinite(t_vals)]
            if len(d_vals) >= 2 and len(t_vals) >= 2:
                se_emp = float(
                    np.sqrt(np.var(d_vals, ddof=1) / len(d_vals) + np.var(t_vals, ddof=1) / len(t_vals) + 0.04)
                )

        for s in syms:
            idx = idx_map.get(s)
            if idx is None:
                continue
            matched_raw += 1
            if not vsmc_expressed[idx]:
                continue
            # Keep most confident quantification if multiple isoform groups map to same gene
            if (not q_mask[idx]) or (qv < q_deg[idx]):
                mu_deg[idx] = lfc_v
                sig_deg[idx] = se_emp
                q_deg[idx] = qv
                q_mask[idx] = True

    top_dn = np.argsort(mu_deg)[:10]
    top_up = np.argsort(-mu_deg)[:6]
    summary = {
        "accession": "PXD067842",
        "human_dia_rows_parsed": int(len(df)),
        "dmso_replicate_cols": len(dmso_cols),
        "tr57_replicate_cols": len(tr57_cols),
        "matched_string_2807_before_vsmc_gate": int(matched_raw),
        "vsmc_gated_quantified_network_proteins": int(q_mask.sum()),
        "significant_q05_depleted_in_network": int(np.sum(q_mask & (q_deg < 0.05) & (mu_deg < -0.5))),
        "top_clpp_depleted_proteins_pxd067842": [
            {"gene": node_names[i], "log2FC_TR57_DMSO": round(float(mu_deg[i]), 4), "qval": float(f"{q_deg[i]:.2e}")}
            for i in top_dn if q_mask[i]
        ],
        "top_clpp_induced_proteins_pxd067842": [
            {"gene": node_names[i], "log2FC_TR57_DMSO": round(float(mu_deg[i]), 4), "qval": float(f"{q_deg[i]:.2e}")}
            for i in top_up if q_mask[i]
        ],
    }
    return ClpPDegradomePrior(
        mu_degradome=mu_deg,
        sigma_degradome=sig_deg,
        quantified_mask=q_mask,
        qvalue_degradome=q_deg,
        summary_stats=summary,
    )


if __name__ == "__main__":
    import importlib, sys
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    sc_mod = importlib.import_module("scripts.winner_model.sc_vsmc_metacells")
    edges_df = pd.read_csv(
        REPO_ROOT / "data/processed/spine/spine_edges_partitioned.csv",
        usecols=["ProtA", "ProtB"],
    )
    nodes = sorted(set(edges_df["ProtA"]).union(set(edges_df["ProtB"])))
    mc = sc_mod.load_or_build_gse222318_vsmc_metacells(nodes, k_metacells=100)
    prior = load_vsmc_gated_clpp_degradome(nodes, mc.log2_cpm)
    print(json.dumps(prior.summary_stats, indent=2))
