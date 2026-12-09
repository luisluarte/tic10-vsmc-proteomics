# `winner_model` Conceptual Script Architecture

This document categorizes all scripts required by [`winner_model.py`](../scripts/winner_model/winner_model.py) (`Tier2_Clean_TCM_AB1_Plus_PXD067842`: Post-Translational Topological Compositional Manifold) into **5 conceptual layers**.

- **Runtime footprint (with existing `data/`):** **8 Python scripts** in `scripts/winner_model/` (plus package marker `__init__.py`).
- **End-to-end from raw data:** **16 scripts total** (8 runtime Python + 1 offline Python fetcher + 7 upstream R scripts).

---

## Architecture & Data-Flow Overview

```mermaid
flowchart TD
    subgraph C1["1. Upstream Proteomics & Interactome Prep (7 R, offline)"]
        DE["DE_analysis.R"] --> DECSV["DE_analysis.csv"]
        PE["pathway_enrichment.R"] --> TOP10["get_top10_genes.R"] --> SINK["top10_pathway_genes.txt"]
        S1["spine_1_network_builder.R"] --> S2["spine_2_flux_scoring.R"] --> S2K["spine_2_kegg_ablation.R"] --> S3["spine_3_partition_tree.R"] --> SPINE["spine_edges_partitioned.csv"]
    end

    subgraph C2["2. External Biological Priors & Ingestion (3 Py)"]
        EXT["fetch_external_rnaseq.py (offline)"] --> BULK["GSE334841 & EBI 9606.tsv"]
        SC["sc_vsmc_metacells.py"] --> MC["GSE222318 K=100 VSMC Metacells"]
        DEG["fetch_pride_clpp_degradome.py"] --> PXD["PXD067842 VSMC-Gated Degradome"]
    end

    subgraph C3["3. Compositional & Manifold Geometry (3 Py)"]
        ILR["sbp_ilr.py"]
        PART["compartment_partition.py"]
        TENS["tensor_assembly.py"]
        PART --> TENS
    end

    subgraph C4["4. Biophysical & Stoichiometric Operators (2 Py)"]
        MITO["mitochondrial_proteolysis_operators.py"]
        PROJ["transcriptomic_projection.py"]
        MITO --> PROJ
    end

    subgraph C5["5. Model Assembly, Inference & Evaluation (1 Py)"]
        WIN["winner_model.py"]
    end

    DECSV --> WIN
    SINK --> WIN
    SPINE --> WIN
    BULK --> MITO
    BULK --> PROJ
    BULK --> PART
    BULK --> DEG
    MC --> WIN
    MC --> DEG
    PXD --> WIN
    ILR --> WIN
    PART --> WIN
    MITO --> WIN
    PROJ --> WIN
```

---

## Conceptual Categories

### 1. Upstream Proteomics & Interactome Preparation *(7 R scripts — offline)*
Generates the processed VSMC TIC10 proteomics outcomes, pathway sink set, and STRING v12.0 interactome edges from raw MaxLFQ measurements (`data/raw/combined_protein.tsv`):

| Script | Output Artifact | Role |
|---|---|---|
| `scripts/upstream/01_differential_expression/DE_analysis.R` | `data/processed/de/DE_analysis.csv` | Filters 6,040 → 5,252 proteins, applies `QFeatures` normalization/MinProb imputation, fits `limma` eBayes DE. |
| `scripts/upstream/02_pathway_enrichment/pathway_enrichment.R` | `data/processed/enrichment/lesi_results.rds` | Runs ORA/GSEA and $B=1000$ parametric bootstrap $S_{\text{lesi}}$ pathway scoring. |
| `scripts/upstream/02_pathway_enrichment/get_top10_genes.R` | `data/interim/top10_pathway_genes.txt` | Extracts the top-10 enriched pathway sink genes ($P_B$, 192 matched proteins). |
| `scripts/upstream/03_spine_network/spine_1_network_builder.R` | `spine_edges_scored.rds` | Queries STRING v12.0 (`score >= 400`) and builds the $D = 2{,}807$ interactome edge table (`ProtA`, `ProtB`, `p_ij`). |
| `scripts/upstream/03_spine_network/spine_2_flux_scoring.R` | `spine_edges_flux.rds` | Computes Katz diffusion flux scores over the STRING backbone. |
| `scripts/upstream/03_spine_network/spine_2_kegg_ablation.R` | *(in-memory $\Delta E$)* | Computes 10-edge KEGG knockout $\Delta E$ values. |
| `scripts/upstream/03_spine_network/spine_3_partition_tree.R` | `data/processed/spine/spine_edges_partitioned.csv` | Fits `rpart` partition tree and exports the edge table read by `winner_model.py` (`ProtA`, `ProtB`, `p_ij`). |

---

### 2. External Biological Priors & Data Ingestion *(3 Python scripts — 1 offline, 2 runtime)*
Downloads, SHA-256 verifies, parses, and caches leakage-free external human biological priors (`0.0` VSMC TIC10 label leakage):

| Script | Mode | External Dataset | Symbols Used by `winner_model.py` |
|---|---|---|---|
| `scripts/winner_model/fetch_external_rnaseq.py` | Offline | `GSE334841` (HASMC bulk TPM + GO annotations) & EMBL-EBI Complex Portal `9606.tsv` | Pre-populates `data/external/geo_rnaseq/` and `data/external/ebi_complex_portal/` |
| `scripts/winner_model/sc_vsmc_metacells.py` | Runtime | `GSE222318` (8,626 pure primary human aortic VSMCs → $K=100$ metacells) | `load_or_build_gse222318_vsmc_metacells` |
| `scripts/winner_model/fetch_pride_clpp_degradome.py` | Runtime | `EBI PRIDE PXD067842` (5,143 DIA proteins, TR-57 vs. DMSO, VSMC-gated) | `load_vsmc_gated_clpp_degradome` |

---

### 3. Compositional & Manifold Geometry Primitives *(3 Python scripts — runtime)*
Provides Aitchison simplex orthonormal coordinates, biological compartment partitioning, and sub-simplex tensor primitives:

| Script | Role | Symbols Used |
|---|---|---|
| `scripts/winner_model/sbp_ilr.py` | Constructs the $(D-1) \times D$ Helmert ILR orthonormal contrast matrix $\Psi$. | `build_helmert_ilr_basis` (called by `winner_model.py`) |
| `scripts/winner_model/compartment_partition.py` | Builds the a-priori leakage-free 921-protein TIC10 biological core partition (`core_indices`). | `build_apriori_tic10_compartment_partition` (called by `winner_model.py`) |
| `scripts/winner_model/tensor_assembly.py` | Sub-simplex conditional prediction and precision-layer assembly utilities. | Imported by `compartment_partition.py` |

---

### 4. Biophysical & Stoichiometric Precision Operators *(2 Python scripts — runtime)*
Constructs the domain-specific physics and macromolecular stoichiometry encoded in the CLR precision operator $K_{\text{CLR}}$ and solves the zero-leakage dual-precision LOOCV system:

| Script | Role | Symbols Used by `winner_model.py` |
|---|---|---|
| `scripts/winner_model/mitochondrial_proteolysis_operators.py` | Builds a-priori GO submitochondrial masks, attenuates inner-membrane bilayer (`eta_bilayer=0.15`) and catalytic peptidase/chaperone (`eta_catalytic=0.25`) edges (Option A), and constructs the 2-hop polyharmonic simplex precision (`tau=0.72`, `beta_2hop=0.28`, Option B1). | `build_apriori_submitochondrial_masks`, `apply_submitochondrial_membrane_insulation`, `build_multihop_polyharmonic_simplex_precision` |
| `scripts/winner_model/transcriptomic_projection.py` | Maps UniProt IDs to HGNC symbols, builds exact EBI Complex Portal stoichiometric equivalence-class constraints (Remark 7.1, `lambda_ebi=0.50`), projects them onto the ambient CLR precision, and runs bit-exact zero-leakage prefix/suffix LOOCV with the degradome envelope (`gamma_deg=0.22`). | `load_uniprot_to_hgnc_map`, `build_ebi_complex_portal_clr_rows`, `apply_transcriptomic_subspace_projection`, `predict_loocv_with_soft_rna_envelope` |

---

### 5. Model Assembly, Inference & Evaluation Entrypoint *(1 Python script — runtime)*
- `scripts/winner_model/winner_model.py` — Defines canonical `WINNER_MODEL_SPEC`, co-expression edge weighting (`_build_coexpr_weighted_graph`), EBI CLR projection (`_apply_ebi_and_get_clr`), full precision construction (`build_winner_model_precision_clr`), single-node LOOCV (`predict_winner_model_loocv`), simultaneous sink block-masking (`predict_winner_model_block_mask`), forward metric evaluation (`evaluate_forward_predictions`, `compute_bidirectional_pi_ndcg`, `_subset_metrics`), and the end-to-end runner (`run_winner_model`).

---

## Verification Commands

```bash
# 1. Run canonical winner_model and print verified metrics
.venv/bin/python scripts/winner_model/winner_model.py

# 2. Run topological manifold unit tests (including zero-leakage & reproducibility)
.venv/bin/python -m unittest scripts/winner_model/tests/test_topological_manifold.py
```
