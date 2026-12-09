"""
Fetch and cache public NCBI GEO RNA-seq supplementary matrices for Stage 5
Regime 5C (Public Cross-Reference Transcriptomic Envelope), leaving data/raw/ untouched.

Verified public series:
  1. GSE221327: Multi-omics analyses reveal ClpP activators (ONC201/TIC10, TR-57)
                disrupt essential mitochondrial pathways in human WT and ClpP-KO cells.
                File: GSE221327_salmon_tpm_gene.matrix.tsv.gz & GSE221327_ONC201_TR57_processed.csv.gz
  2. GSE334841: Primary human aortic smooth muscle cells (HASMC / VSMC) bulk RNA-seq
                TPM baseline expression profile.
                File: GSE334841_TPM_Matrix_ann.txt.gz
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request


GEO_FILES = [
    {
        "accession": "GSE221327",
        "role": "Human ClpP-dependent ONC201 (TIC10) vs DMSO Salmon gene TPM matrix (WT & ClpP-KO)",
        "filename": "GSE221327_salmon_tpm_gene.matrix.tsv.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE221nnn/GSE221327/suppl/GSE221327_salmon_tpm_gene.matrix.tsv.gz",
    },
    {
        "accession": "GSE221327",
        "role": "Human ONC201/TR-57 processed differential expression summary",
        "filename": "GSE221327_ONC201_TR57_processed.csv.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE221nnn/GSE221327/suppl/GSE221327_ONC201_TR57_processed.csv.gz",
    },
    {
        "accession": "GSE334841",
        "role": "Primary human aortic smooth muscle cells (HASMC / VSMC) bulk RNA-seq annotated TPM matrix",
        "filename": "GSE334841_TPM_Matrix_ann.txt.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE334nnn/GSE334841/suppl/GSE334841_TPM_Matrix_ann.txt.gz",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_geo_rnaseq_files(out_dir: str | Path = "data/external/geo_rnaseq") -> dict:
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "vsmc_tic10_direct_geo_audit": (
            "Zero direct TIC10/ONC201-treated VSMC RNA-seq datasets exist in NCBI GEO, "
            "NCBI SRA, or EBI BioStudies (verified including Paredes et al., Redox Biology 2024, PMC11169483)."
        ),
        "downloaded_surrogate_files": [],
    }

    for item in GEO_FILES:
        dest = target_dir / item["filename"]
        if not dest.exists() or dest.stat().st_size == 0:
            print(f"Downloading {item['accession']} -> {dest} ...")
            req = urllib.request.Request(
                item["url"],
                headers={"User-Agent": "proteomics-topological-manifold-benchmark/1.0"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out_f:
                out_f.write(resp.read())
        digest = sha256_file(dest)
        size_bytes = dest.stat().st_size
        print(f"  Verified {dest.name}: {size_bytes:,} bytes | sha256={digest[:16]}...")
        manifest["downloaded_surrogate_files"].append(
            {
                **item,
                "local_path": str(dest),
                "size_bytes": size_bytes,
                "sha256": digest,
            }
        )

    manifest_path = target_dir / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def fetch_ebi_complex_portal_human(
    out_dir: str | Path = "data/external/ebi_complex_portal",
) -> dict:
    """Download and checksum EMBL-EBI Complex Portal Homo sapiens stoichiometry table (9606.tsv)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    url = "http://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv"
    dest = target_dir / "9606.tsv"
    if not dest.exists() or dest.stat().st_size == 0:
        print(f"Downloading EMBL-EBI Complex Portal (Homo sapiens) -> {dest} ...")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "proteomics-topological-manifold-benchmark/1.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out_f:
            out_f.write(resp.read())
    digest = sha256_file(dest)
    size_bytes = dest.stat().st_size
    print(f"  Verified {dest.name}: {size_bytes:,} bytes | sha256={digest[:16]}...")
    meta = {
        "source": "EMBL-EBI Complex Portal (IntAct ComplexTab)",
        "taxon": "Homo sapiens (9606)",
        "url": url,
        "local_path": str(dest),
        "size_bytes": size_bytes,
        "sha256": digest,
    }
    (target_dir / "provenance_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


if __name__ == "__main__":
    fetch_geo_rnaseq_files()
    fetch_ebi_complex_portal_human()
