# TIC10-VSMC Proteomics — `winner_model`

Canonical codebase, data, figures, and manuscript for **`winner_model`** (`Tier2_Clean_TCM_AB1_Plus_PXD067842`: Post-Translational Topological Compositional Manifold) modeling the whole-proteome response of primary human aortic vascular smooth muscle cells (VSMCs) to the ClpP agonist **TIC10 / ONC201**.

## Verified Benchmark Performance (`winner_model`)

Evaluated on VSMC TIC10 proteomics ($n = 5$ Control vs. $n = 5$ TIC10) with strict zero label leakage ($\partial \hat{y}_i / \partial y_i = 0$):

| Evaluation Subset | Pearson $r$ | Spearman $\rho$ | Calibrated NRMSE |
|---|---:|---:|---:|
| **All 2,807 STRING Proteins** | `0.5702` | `0.3269` | `6.44%` (Top-20 Effectors: `30.38%`) |
| **921-Protein TIC10 Biological Core** | `0.6262` | `0.5577` | `8.94%` |
| **545 GO Mitochondrial Proteins** | `0.5906` | `0.6313` | — |
| **192 Top-10 Pathway Sinks ($P_B$, LOOCV)** | `0.4275` | `0.4845` | — |
| **192 Top-10 Pathway Sinks ($P_B$, Block-Mask)** | `0.2291` | `0.2351` | — |

---

## Folder Structure

```text
.
├── README.md                                  # Project overview, quickstart, and folder layout
├── .gitignore                                 # Excludes .venv/, caches, LaTeX build artifacts
├── .dvc/                                      # DVC configuration (Google Drive remote for large files)
│
├── scripts/                                   # All analysis & modeling code
│   ├── __init__.py
│   ├── winner_model/                          # PRIMARY PROJECT (8-script runtime + ablations & tests)
│   │   ├── winner_model.py                    # Canonical entrypoint (SPEC, K_CLR, LOOCV, block-mask)
│   │   ├── sbp_ilr.py                         # Helmert/SBP ILR orthonormal simplex basis
│   │   ├── compartment_partition.py           # A-priori leakage-free TIC10 core partition
│   │   ├── tensor_assembly.py                 # Sub-simplex conditional prediction primitives
│   │   ├── mitochondrial_proteolysis_operators.py # Submitochondrial bilayer/catalytic insulation & 2-hop precision
│   │   ├── transcriptomic_projection.py       # EBI Complex Portal stoichiometry & dual-precision LOOCV solver
│   │   ├── sc_vsmc_metacells.py               # GSE222318 K=100 primary human aortic VSMC scRNA metacells
│   │   ├── fetch_pride_clpp_degradome.py      # EBI PRIDE PXD067842 VSMC-gated ClpP degradome prior
│   │   ├── fetch_external_rnaseq.py           # Offline downloader for GSE334841 & EBI Complex Portal 9606.tsv
│   │   ├── 00_symbolic_derivations.py         # Symbolic derivations, Phase 1–5 ablation ladders,
│   │   ├── 01_run_numerical_benchmarks.py ... # CLPX selectivity audit, long-term forecast, audio-paper
│   │   ├── 02_generate_diagnostics_and_plots.R# Publication figure generator (fig1–fig12)
│   │   └── tests/
│   │       └── test_topological_manifold.py   # 18 automated unit & zero-leakage reproducibility tests
│   ├── upstream/                              # Offline R preprocessing feeding winner_model
│   │   ├── 01_differential_expression/        # DE_analysis.R -> data/processed/de/DE_analysis.csv
│   │   ├── 02_pathway_enrichment/             # pathway_enrichment.R, get_top10_genes.R -> top10_pathway_genes.txt
│   │   └── 03_spine_network/                  # spine_1..3*.R -> data/processed/spine/spine_edges_partitioned.csv
│   └── legacy/                                # Archived prior SPINE/HIMP/benchmark/visualization/app scripts
│       ├── 04_himp_inverse_optimization/
│       ├── 05_forward_benchmarks/
│       ├── visualization/
│       └── app/
│
├── manuscripts/                               # LaTeX sources, compiled PDFs, and audio-paper
│   ├── winner_model/                          # Primary manuscript (winner_model.{tex,pdf}, audio script & .mp3.dvc)
│   └── legacy_spine_himp/                     # Earlier SPINE/HIMP manuscript (main.{tex,pdf})
│
├── figures/                                   # Publication-ready figures
│   ├── winner_model/                          # Primary figures (fig1–fig12 PDF/PNG)
│   └── legacy/                                # Archived DE audit, enrichment, SPINE, HIMP, benchmark figures
│
├── data/                                      # Proteomics inputs, processed tables & external priors
│   ├── raw/                                   # Raw MaxLFQ proteomics (combined_protein.tsv) & DoRothEA
│   ├── processed/                             # DE results, enrichment objects, STRING/SPINE edge tables
│   ├── interim/                               # Top-10 pathway sink genes & topological manifold caches
│   ├── external/                              # Large external atlases (tracked via data/external.dvc on Google Drive)
│   └── external.dvc                           # DVC pointer for data/external/
│
└── docs/                                      # Technical documentation & presentations
    ├── winner_model_architecture.md           # 5-category conceptual taxonomy & symbol-level dependency map
    ├── topological_manifold_approach.pdf      # Mathematical derivation of the TCM framework
    ├── topological_manifold_evaluation.md     # Numerical benchmark & ablation evaluation log
    ├── DATA_DICTIONARY.md                     # Column-level schema of project datasets
    ├── REPRODUCIBILITY.md                     # Software environments & historical pipeline execution notes
    ├── DIRECTORY_STRUCTURE.md                 # Legacy archive directory notes
    ├── CITATION.cff                           # Citation metadata
    └── presentations/                         # Slide decks & reference literature
```

---

## Quickstart

### 1. Restore Large External Assets (DVC + Google Drive)
Large external datasets (`data/external/`, ~808 MB) and the audio-paper (`manuscripts/winner_model/winner_model_audio_paper.mp3`, 61 MB) are tracked with [DVC](https://dvc.org/) backed by Google Drive:

```bash
dvc pull
```

*(Alternatively, `scripts/winner_model/fetch_external_rnaseq.py`, `sc_vsmc_metacells.py`, and `fetch_pride_clpp_degradome.py` automatically download and SHA-256 verify `GSE334841`, `9606.tsv`, `GSE222318`, and `PXD067842` directly from NCBI GEO / EMBL-EBI / PRIDE.)*

### 2. Run `winner_model` & Unit Tests

```bash
# Run canonical winner_model and print all 14 verified metrics
.venv/bin/python scripts/winner_model/winner_model.py

# Run all 18 unit & zero-leakage reproducibility tests
.venv/bin/python -m unittest scripts/winner_model/tests/test_topological_manifold.py
```

For the full 5-category conceptual breakdown of `winner_model` scripts, see [docs/winner_model_architecture.md](docs/winner_model_architecture.md).
