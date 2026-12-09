# Directory Structure & Migration Guide

## 1. Open-Science Organizational Standard

The `/home/nicoluarte/projects/proteomics` repository follows an adapted **The Turing Way / TIER Protocol / Cookiecutter Open Science** structure tailored to computational proteomics and network inference:

1. **Strict Separation of Data Tiers (`data/`)**: Immutable raw experimental/database inputs (`data/raw/`), primary reproducible analytical outputs (`data/processed/`), and intermediate optimization/subnetwork artifacts (`data/interim/`) are isolated from code and figures.
2. **Stage-Ordered Source Modules (`src/`)**: Computational scripts are grouped sequentially by pipeline stage (`01_differential_expression` $\to$ `05_forward_benchmarks`), followed by standalone plotting (`visualization/`) and the interactive R Shiny explorer (`app/`).
3. **Thematic Figure Grouping (`figures/`)**: All 45 generated `.png` and `.pdf` analytical figures are grouped by analytical domain (`de_audit/`, `enrichment/`, `spine/`, `inverse_network/`, `benchmarks/`).
4. **Authored Documentation & Provenance (`docs/`, `paper/`, root metadata)**: Formal methodological write-ups, statistical audit reports, and OmniPathR execution logs reside in `docs/`; the bioRxiv manuscript deliverables reside in `paper/`; and standard open-science root descriptors (`README.md`, `DIRECTORY_STRUCTURE.md`, `DATA_DICTIONARY.md`, `REPRODUCIBILITY.md`, `CITATION.cff`) sit at the repository root.
5. **Separation of Non-Open-Science & Non-Paper Artifacts (`presentations/`)**: Slide decks, third-party reference literature, ad-hoc utility/scratch scripts, R session histories, and LaTeX auxiliary build files are segregated inside `presentations/`.

---

## 2. Complete Directory Hierarchy

```text
/home/nicoluarte/projects/proteomics/
├── README.md
├── CITATION.cff
├── DIRECTORY_STRUCTURE.md
├── DATA_DICTIONARY.md
├── REPRODUCIBILITY.md
├── .venv/                                      # Untouched Python 3.14.8 virtual environment
├── data/                                       # 28 data files
│   ├── raw/                                    # 2 immutable input files
│   ├── processed/                              # 17 primary analytical outputs
│   │   ├── de/                                 # 7 differential expression & audit files
│   │   ├── enrichment/                         # 3 LESI & Boruta feature-selection files
│   │   └── spine/                              # 7 STRING v12.0 S.P.I.N.E. & rewiring files
│   └── interim/                                # 9 HIMP, Pareto sweep, & T=20 subnetwork files
├── src/                                        # 93 analytical, visualization, & app scripts
│   ├── 01_differential_expression/             # 2 R scripts (DE & imputation audit)
│   ├── 02_pathway_enrichment/                  # 6 R scripts (ORA, GSEA/LESI, DAG, Boruta)
│   ├── 03_spine_network/                       # 9 scripts (8 R, 1 Python GPU rewiring)
│   ├── 04_himp_inverse_optimization/           # 18 scripts (3 R, 15 Python HIMP/inverse/MC)
│   ├── 05_forward_benchmarks/                  # 37 scripts (11 R, 26 Python forward baselines)
│   ├── visualization/                          # 20 scripts (17 R, 3 Python plotting scripts)
│   └── app/                                    # 1 R Shiny application (app.R)
├── figures/                                    # 45 analytical & diagnostic figures
│   ├── de_audit/                               # 7 files
│   ├── enrichment/                             # 7 files
│   ├── spine/                                  # 12 files
│   ├── inverse_network/                        # 9 files
│   └── benchmarks/                             # 10 files
├── docs/                                       # 10 authored methodological docs & logs
│   ├── DE_analysis_audit.md
│   ├── Proteomics_Pipeline_Formalization.pdf
│   ├── SPINE_Methodology.{tex,pdf}
│   ├── methods.{tex,pdf}
│   └── omnipathr-log/                          # 4 OmniPathR session provenance logs
├── paper/                                      # bioRxiv manuscript (main.tex, references.bib, main.pdf)
└── presentations/                              # 33 non-open-science / non-paper files
    ├── slides/                                 # Beamer presentation.tex/.pdf & build files (8 files)
    ├── reference_literature/                   # Third-party textbook & GFlowNet PDFs (3 files)
    └── scratch_archive/                        # 16 archived scratch files + 6 LaTeX build files
        ├── scripts/                            # 14 ad-hoc/utility/install/crashed scripts
        ├── r_history/                          # 2 .Rhistory files
        └── latex_build/                        # 6 .aux/.log/.out files from docs/*.tex
```

---

## 3. Open-Science Assets vs. `presentations/` Separation

| Directory | Purpose & Inclusion Rationale |
| :--- | :--- |
| `data/`, `src/`, `figures/`, `docs/` | Project-authored open-science inputs, derived datasets, analytical pipelines, figures, formal methodology notes, statistical audits, and database provenance logs. |
| `paper/` | Synthesized bioRxiv manuscript source (`main.tex`, `references.bib`) and compiled PDF (`main.pdf`). |
| `presentations/slides/` | Beamer slide deck (`presentation.tex`, `presentation.pdf`, plus `.aux`, `.log`, `.nav`, `.out`, `.snm`, `.toc`) prepared for presentation rather than archival publication. |
| `presentations/reference_literature/` | Third-party reference works (*Computational and Statistical Methods for Protein*, Wiley; Deleu et al. `2202.13903v2.pdf`; Bengio et al. `22-0364.pdf`) not authored by this project. |
| `presentations/scratch_archive/` | Non-analytical file-transfer/network utilities (`fetch_paramiko.py`, `receive_file.py`, `proxy_mss.py`), crashed/test/install scratch scripts (`HIMP_pipeline_crashed.R`, `temp_plot_runner.R`, `test_plots.R`, `test_omnipath.R`, `count.R`, `check.R`, `test_fn.R`, `run_cmaes.R`, `install_himp.R`, `install_op.R`, `scratch_install.R`), R session histories (`scripts_.Rhistory`, `scripts_app_.Rhistory`), and LaTeX build artifacts (`methods.{aux,log,out}`, `SPINE_Methodology.{aux,log,out}`). |

---

## 4. Legacy-to-Current Path Mapping Summary (All 210 Pre-Reorganization Files)

All 210 pre-reorganization files outside `.venv/` were migrated without loss (`28 data + 45 figures + 27 documentation + 1 README.md + 93 src + 16 scripts -> presentations/scratch_archive = 210`):

### 4.1 Data Files (28 files)
| Legacy Path | Current Path |
| :--- | :--- |
| `data/combined_protein.tsv`, `data/omnipath_dorothea.tsv` | `data/raw/{combined_protein.tsv, omnipath_dorothea.tsv}` |
| `data/{DE_analysis.csv, DE_results_FINAL.csv, fts.rds, normalized_centered_data.rds, audit_*.csv}` | `data/processed/de/*` |
| `data/{lesi_df.rds, lesi_results.rds, protein_importance_v1.csv}` | `data/processed/enrichment/*` |
| `data/SPINE/{spine_edges_scored.rds, spine_edges_flux.rds, spine_edges_partitioned.{rds,csv}, tic10_rewiring_results.csv, tic10_rewiring_results_gpu.csv}`, `data/tic10_rewiring_flux_results.csv` | `data/processed/spine/*` |
| `data/scratch/{himp_optimized_network.csv, Theta_I.rds, target_sweep_results.csv, tic10_t20_nodes.csv, tic10_t20_edges.csv, top10_pathway_genes.txt, lbfgs_rewiring_results.csv, lbfgs_signed_rewiring.csv, null_dist.log}` | `data/interim/*` |

### 4.2 Scripts (109 files from `scripts/`)
| Legacy Path | Current Path |
| :--- | :--- |
| `scripts/{DE_analysis.R, DE_audit_diagnostics.R}` | `src/01_differential_expression/*` |
| `scripts/{pathway_enrichment.R, DAG.R, feature_selection.R}`, `scripts/scratch/{pathway_methods.R, plot_pathways.R, get_top10_genes.R}` | `src/02_pathway_enrichment/*` |
| `scripts/SPINE/*` (9 files) | `src/03_spine_network/*` |
| `scripts/scratch/{HIMP_pipeline.R, prove_*.py, normalize_sweep.py, inverse_optimizer*.py, extract_subnetwork*.py, get_top20.py, compute_metrics.py, cluster_*.R, edge_*.py, hypothesis_tester.py, test_clpp.py}` | `src/04_himp_inverse_optimization/*` |
| `scripts/scratch/{linear_sweep_1..9.py, alternative_*.py, advanced_gnn_pipeline.py, appnp_spine_oob.py, nextgen_spine_gat.py, bayesian_*.py, calculate_*.py, optimize_alpha_ndcg.py, ablation_*.py, evaluate_subnetwork.py, hierarchical_diffusion.R, partitioned_diffusion.R, hbo_t_test.R, joint_hbo_t_test.R, paired_t_test.R, local_loocv_eval.R, sink_masking_loocv.R, check_perf.R, micro_omnipath_logcosh.R, optimize_lbfgs_alpha_edges.R, optimize_signed_lbfgs.R}`, `scripts/root_scripts/{nrmse_calc.py, print_spearman.py}` | `src/05_forward_benchmarks/*` |
| `scripts/{generate_plots.R, generate_himp_rewiring.R, generate_inverse_plot.R}`, `scripts/scratch/{plot_*.R, plot_ndcg_*.py}` | `src/visualization/*` |
| `scripts/app/app.R` | `src/app/app.R` |
| `scripts/scratch/{fetch_paramiko.py, receive_file.py, proxy_mss.py, HIMP_pipeline_crashed.R, temp_plot_runner.R, test_plots.R, test_omnipath.R, count.R, install.R}`, `scripts/root_scripts/{check.R, test_fn.R, run_cmaes.R, install_himp.R, install_op.R}`, `scripts/.Rhistory`, `scripts/app/.Rhistory` | `presentations/scratch_archive/{scripts,r_history}/*` |

*(Note: The legacy `README.md` erroneously referred to `scripts/root_scripts/DE_analysis.R` and `scripts/scratch/himp_optimization.R`; the actual files were `scripts/DE_analysis.R` -> `src/01_differential_expression/DE_analysis.R` and `scripts/scratch/HIMP_pipeline.R` -> `src/04_himp_inverse_optimization/HIMP_pipeline.R`.)*

### 4.3 Figures & Documentation (45 figures + 27 documentation files)
| Legacy Path | Current Path |
| :--- | :--- |
| `figures/{1..5_*.png, volcano.pdf, volcano_plot_DE.pdf}` | `figures/de_audit/*` |
| `figures/{ORA_GO.pdf, GSEA_GO.pdf, rank_01..05_*.pdf}` | `figures/enrichment/*` |
| `figures/spine_*.pdf`, `figures/SPINE/*.png` | `figures/spine/*` |
| `figures/{himp_loocv.*, himp_rewiring.pdf, inverse_targets.pdf, loocv_alpha_only.*}`, `figures/scratch/{target_sweep_optimality.png, tic10_t20_ggraph_logfc.*}` | `figures/inverse_network/*` |
| `figures/{bridge_local_loocv.png, sink_masking_loocv.png, *_gam.png}` | `figures/benchmarks/*` |
| `documentation/DE_analysis_audit.md`, `documentation/SPINE/{methods.*, SPINE_Methodology.*}.{tex,pdf}`, `documentation/ideas/Proteomics Pipeline Formalization.pdf`, `documentation/omnipathr-log/*.log` | `docs/*` (with `Proteomics_Pipeline_Formalization.pdf` underscores normalized) |
| `documentation/presentation.*`, `documentation/Computational and Statistical Methods for Protein.pdf`, `documentation/papers/*.pdf`, `documentation/SPINE/*.{aux,log,out}` | `presentations/{slides,reference_literature,scratch_archive/latex_build}/*` |

---

## 5. Legacy Relative-Path Contract (Important for Re-Execution)

- **Frozen Analytical & Visualization Scripts (`src/01_differential_expression/` through `src/05_forward_benchmarks/`, `src/visualization/`)**: All 92 analytical and visualization scripts retain their **original pre-reorganization relative I/O paths byte-for-byte** (e.g., `../data/combined_protein.tsv`, `data/DE_analysis.csv`, `data/scratch/himp_optimized_network.csv`, `../../data/SPINE/spine_edges_scored.rds`, `SPINE/data/spine_edges_scored.rds`, `figures/scratch/...`), and `docs/DE_analysis_audit.md` retains its original local Windows image links (`file:///c:/Users/DCCS5/...`). This guarantees byte-for-byte provenance parity with the originally executed codebase.
- **Interactive App Exception (`src/app/app.R`)**: Only `src/app/app.R` had its path-lookup candidate lists updated (`load_lesi_data()` checks `data/processed/enrichment/` and `../../data/processed/enrichment/`; `doc_candidates` checks `presentations/slides/` and `../../presentations/slides/`) while leaving all analytical, UI, and statistical logic untouched.
- **Re-running frozen scripts**: Do not execute frozen scripts directly against the new hierarchy without either updating their I/O paths in a working branch or mounting compatibility symlinks matching the pre-reorganization paths (documented in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)).
