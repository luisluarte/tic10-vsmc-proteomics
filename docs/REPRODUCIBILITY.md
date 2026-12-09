# Reproducibility Guide

This document records the exact software environments verified from disk, the pipeline execution sequence, path-compatibility instructions for re-running frozen analytical scripts, stochastic seed caveats, encoding quirks, and a transparent inventory of unpersisted intermediate outputs.

---

## 1. Software Environments (Verified from Disk)

### 1.1 Python Environment (`.venv/`)
Verified directly via `.venv/bin/python --version` and `.venv/bin/pip list`:
- **Python**: `3.14.8`
- **Core scientific & optimization packages**:
  - `torch 2.14.1+cpu`, `torchvision 0.29.1+cpu`
  - `scipy 1.18.1`
  - `numpy 2.5.4`
  - `pandas 3.0.6`
  - `networkx 3.6.1`
  - `matplotlib 3.11.2`
  - `sympy 1.14.0`, `mpmath 1.3.0`
- **Supporting packages in `.venv/`**: `contourpy 1.4.0`, `cycler 0.12.1`, `filelock 3.32.3`, `fonttools 4.66.1`, `fsspec 2026.7.0`, `Jinja2 3.1.6`, `kiwisolver 1.5.1`, `MarkupSafe 3.0.3`, `packaging 26.3`, `pillow 12.3.0`, `pip 26.2.1`, `pyparsing 3.3.3`, `python-dateutil 2.9.0.post0`, `setuptools 78.1.0`, `six 1.17.0`, `typing_extensions 4.16.0`.

### 1.2 R Environment
Verified directly from the historical execution logs in `docs/omnipathr-log/omnipathr-*.log` (2026-09-28 / 2026-09-29, Windows 11 x64) and package imports (`pacman::p_load`, `library`, `::`) across `src/**/*.R`:
- **Logged execution runtime (`docs/omnipathr-log/*.log`)**: `R version 4.5.1 (2025-06-13 ucrt)`, **Bioconductor `3.21`** *(local Linux host also has `Rscript 4.6.1` installed)*.
- **Exact logged R package versions (`docs/omnipathr-log/*.log`)**:
  - `OmnipathR 3.16.2`, `igraph 2.3.3`, `Matrix 1.7-6`, `ggplot2 4.0.3`, `dplyr 1.2.1`, `tibble 3.3.1`, `tidyr 1.3.2`, `readr 2.2.0`, `purrr 1.2.2`, `stringr 1.6.0`, `forcats 1.0.1`, `lubridate 1.9.5`, `tidyverse 2.0.0`, `Rcpp 1.1.2`, `BiocManager 1.30.27`, `pacman 0.5.1`, `scales 1.4.0`, `ggrepel 0.9.8`, `RColorBrewer 1.1-3`, `readxl 1.5.0`, `httr 1.4.8`, `httr2 1.3.0`, `curl 7.1.0`/`8.0.0`, `jsonlite 2.0.0`, `XML 3.99-0.23`/`3.99-0.25`, `xml2 1.6.0`, `RSQLite 3.53.3`, `logger 0.4.3`, `rmarkdown 2.31`, `knitr 1.51`.
- **Additional CRAN/Bioconductor packages imported in `src/**/*.R` headers**:
  - **Stage 01 (DE & Audit)**: `QFeatures`, `limma`, `EnhancedVolcano`, `imputeLCMD`, `clusterProfiler`, `org.Hs.eg.db`, `this.path`, `patchwork`.
  - **Stage 02 (Enrichment, DAG & Boruta)**: `clusterProfiler`, `fgsea`, `org.Hs.eg.db`, `GO.db`, `AnnotationDbi`, `GOSemSim`, `BiocParallel`, `furrr`, `ape`, `cluster`, `plotly`, `Boruta`, `ranger`, `janitor`, `caret`, `pROC`, `rsample`, `logistf`.
  - **Stage 03–05 & Visualization**: `STRINGdb`, `parallel`, `doParallel`, `rpart`, `rpart.plot`, `cmaes`, `optimParallel`, `mgcv`, `tidygraph`, `ggraph`, `graphlayouts`, `ggpubr`, `viridis`, `latex2exp`, `zoo`.
  - **Shiny App (`src/app/app.R`)**: `shiny`, `shinyTree`, `plotly`, `tidyverse`, `GO.db`, `AnnotationDbi`, `this.path`.

---

## 2. Canonical Pipeline Execution Sequence

1. **Stage 1 — Differential Expression & Sensitivity Audit (`src/01_differential_expression/`)**:
   - `DE_analysis.R`: Reads raw MaxLFQ proteomics (`combined_protein.tsv`), filters 6,040 $\to$ 5,252 proteins, applies `QFeatures` ($\log_2$, median centering, `MinProb`), fits `limma` (`eBayes(trend=TRUE, robust=TRUE)`), and writes `DE_analysis.csv`, `normalized_centered_data.rds`, `fts.rds`.
   - `DE_audit_diagnostics.R`: Benchmarks `MinProb` vs `NA-Aware Limma`, `QRILC`, and `KNN`, writing `audit_*.csv` and `figures/de_audit/1..5_*.png`.
2. **Stage 2 — Pathway Enrichment, $S_{\text{lesi}}$, DAG & Boruta (`src/02_pathway_enrichment/`)**:
   - `pathway_enrichment.R`: Runs `enrichGO` (ORA), `gseGO` (GSEA), and $B=1000$ parametric bootstrap $S_{\text{lesi}}$, writing `lesi_results.rds`, `lesi_df.rds`, `ORA_GO.pdf`, `GSEA_GO.pdf`.
   - `get_top10_genes.R`: Extracts the 194 sink genes (`top10_pathway_genes.txt`).
   - `DAG.R`: Builds Lin semantic similarity manifold, PAM ($k=10$), PCoA ($k=3$), and downhill potential $U(K_i)$ DAG (interactive outputs only).
   - `feature_selection.R`: Runs Boruta (`protein_importance_v1.csv`, 34 confirmed features) and nested $10\times 5$-fold CV with `ranger` + `logistf` Platt calibration.
3. **Stage 3 — S.P.I.N.E. Forward Physics & Autograd Rewiring (`src/03_spine_network/`)**:
   - `spine_1_network_builder.R`: Queries STRING v12.0 (`score >= 400`), computes $W_{AB}$, writes `spine_edges_scored.rds`.
   - `spine_2_flux_scoring.R`: Solves $(I - \alpha M)^{-1}\mathbf{y}_{\text{obs}}$ ($\alpha=0.7$), computes Taylor flux $\Phi_{ij}$ and $S_{ij}$, writes `spine_edges_flux.rds`.
   - `spine_2_kegg_ablation.R` $\to$ `spine_3_partition_tree.R`: Computes 10-edge knockout $\Delta E$, fits `rpart`, writes `spine_edges_partitioned.rds` (exported to `.csv`), `spine_partition_tree.png`, `spine_2d_quadrants.png`.
   - `spine_4_tic10_rewiring_gpu.py` & `spine_5_tic10_rewiring_flux.R`: Runs PyTorch L-BFGS-B rewiring across 962 target-incident edges (`tic10_rewiring_results_gpu.csv`) and computes suppression/induction flux (`tic10_rewiring_flux_results.csv`).
4. **Stage 4 — HIMP Deconvolution & Pareto Inverse Optimization (`src/04_himp_inverse_optimization/`)**:
   - `HIMP_pipeline.R`: Runs Level I L-BFGS-B ($\alpha=0.315$) + Level P sep-CMA-ES ($\gamma=0.3$), writing `Theta_I.rds` and `himp_optimized_network.csv`.
   - `prove_subgraph_size.py` & `prove_target_count.py` / `prove_target_count_gpu.py`: Performs hyperbolic spectral shrinkage, retains $K=150$ edges, sweeps $T \in [1, 100]$ vs $N_{\text{null}}=50$, writing `target_sweep_results.csv` and `target_sweep_optimality.png`.
   - `inverse_optimizer_gpu.py` & `extract_subnetwork_t20.py`: Solves Log-Cosh + Elastic-Net ($\alpha=0.1, \rho_{\text{L1}}=0.95$) at $T=20$, writing `tic10_t20_nodes.csv` (72 nodes) and `tic10_t20_edges.csv` (75 edges).
   - `cluster_subnetwork.R`, `cluster_topology.R`, `edge_uncertainty_dropout.py`, `edge_permutation_test.py`, `hypothesis_tester.py`: PAM $K=2$ vs $K=8$ clustering, 500-iteration 10% Monte Carlo dropout, and 500-null hypothesis injection tests.
5. **Stage 5 — Forward Model Benchmarks & Visualization (`src/05_forward_benchmarks/`, `src/visualization/`, `src/app/`)**:
   - Linear $\alpha$-sweeps, GraphSAGE/GAT/APPNP/HBO/GAM benchmarks demonstrating the forward ceiling, plus plotting scripts in `src/visualization/` and the interactive Shiny app (`src/app/app.R`).

---

## 3. Re-Running Frozen Scripts After Reorganization

All scripts in `src/01_differential_expression/` through `src/05_forward_benchmarks/` and `src/visualization/` are **frozen byte-for-byte** with their pre-reorganization relative I/O paths (only `src/app/app.R` was updated for path lookup). To re-run any frozen analytical script in a clean clone or working branch without modifying the frozen repository files:

1. **Recommended**: Copy the script to an isolated working branch/directory and update its `read_*`/`write_*` paths to point to `data/raw/`, `data/processed/{de,enrichment,spine}/`, `data/interim/`, and `figures/{de_audit,enrichment,spine,inverse_network,benchmarks}/`.
2. **Compatibility Symlink Layout (Throwaway Execution Sandbox)**: In a temporary sandbox directory (never committed to open-science data/src), mirror the legacy relative expectations (`data/combined_protein.tsv` $\to$ `data/raw/combined_protein.tsv`, `data/DE_analysis.csv` $\to$ `data/processed/de/DE_analysis.csv`, `data/SPINE/` $\to$ `data/processed/spine/`, `data/scratch/` $\to$ `data/interim/`, and script working directories `scripts/`, `scripts/SPINE/`, `scripts/scratch/`). Note also that `HIMP_pipeline.R` references `SPINE/data/spine_edges_scored.rds` and `compute_metrics.py` / `cluster_subnetwork.R` require `tic10_t20_metrics.csv`.

---

## 4. Stochastic Seed, Encoding & Unpersisted Output Caveats

### 4.1 Unseeded Stochastic Routines
- **`DE_analysis.R` & `DE_audit_diagnostics.R` (`MinProb` / `QRILC`)**: Neither script calls `set.seed()` prior to `QFeatures::impute(..., method = "MinProb")`. Because `MinProb` draws left-censored Gaussian random values, exact hit counts and $\lambda$ vary slightly across runs (`185` FDR $< 0.05$ hits in `DE_analysis.csv` vs `181` hits with $\lambda = 1.5735$ in `audit_lambda_summary.csv` and $\lambda = 1.566$ in `docs/DE_analysis_audit.md`; `DE_results_FINAL.csv` records `141` hits from an earlier run).
- **`pathway_enrichment.R` ($S_{\text{lesi}}$ bootstrap)**: Passes `.options = furrr_options(seed = TRUE)` to `future_map` (line 286), though because no `set.seed(...)` is called prior to `future_map`, the $B=1,000$ parametric bootstrap Gaussian noise draws still depend on the initial session RNG state. (Note also that the function default parameter is `B = 100`, while the documented/executed run used $B = 1,000$.)
- **`spine_bootstrap.R`**: Uses `runif()` inside `parallel::mclapply()` without `set.seed()` or `RNGkind("L'Ecuyer-CMRG")`.
- **Seeded steps**: `feature_selection.R` sets `set.seed(420)`; `prove_target_count.py` sets `np.random.seed(42 + T)`; `cluster_*.R` sets `set.seed(42)`; `edge_uncertainty_dropout.py` sets `np.random.seed(seed)` for `seed in range(500)`; `edge_permutation_test.py` sets `np.random.seed(42)`.

### 4.2 File Encoding Quirk (`plot_loocv_alpha_only.R`)
- `src/visualization/plot_loocv_alpha_only.R` (`2,955` bytes) is preserved byte-for-byte with a **trailing UTF-16LE line** (`write_csv(df_plot, "data/loocv_alpha_predictions.csv")`) containing **56 NUL (`0x00`) bytes**. If re-sourcing this script in R, strip or re-encode the final line to UTF-8 first, as `source()` in R rejects embedded NUL bytes.

### 4.3 Unpersisted Intermediate & Summary Outputs
The following scripts execute computations or write to legacy paths whose outputs were **not persisted on disk** prior to archival (every claim referencing them in `README.md` or `paper/main.tex` traces strictly to `docs/methods.tex`, `spine_edges_partitioned.rds`, or persisted figures—never fabricated numbers):
- `src/02_pathway_enrichment/DAG.R`: Produces in-memory/interactive `plotly` and `igraph` plots; writes zero `.rds`, `.csv`, or static image files.
- `src/02_pathway_enrichment/feature_selection.R`: Persists only `data/processed/enrichment/protein_importance_v1.csv` (34 Boruta-confirmed proteins). Outer $10\times 5$-fold CV AUC, Brier scores, log-loss, and `logistf` Platt calibration objects are printed/held in memory and not saved to disk.
- `src/03_spine_network/spine_2_kegg_ablation.R`: Intended to write `spine_edges_ablated.rds` (not persisted separately, though its 10 `Delta_E` values are carried forward inside `data/processed/spine/spine_edges_partitioned.rds`/`.csv`).
- `src/03_spine_network/spine_bootstrap.R`: Intended to write `spine_bootstrap_results.rds` (not persisted on disk).
- `src/04_himp_inverse_optimization/compute_metrics.py`, `cluster_subnetwork.R`, `cluster_topology.R`: Intended to write `tic10_t20_metrics.csv`, `tic10_t20_topology_metrics.csv`, `tic10_t20_clusters.png`, and `tic10_t20_topology_clusters.png` (not persisted on disk; $K=2$ vs $K=8$ Silhouette findings trace to `docs/methods.tex`).
- `src/04_himp_inverse_optimization/edge_uncertainty_dropout.py`, `edge_permutation_test.py`, `hypothesis_tester.py`: Intended to write `tic10_t20_edges_uncertainty.csv`, `edge_significance_results.csv`, `null_deltas.csv`, and `hypothesis_results.csv` (not persisted on disk; the $\eta = 67.69\%$ hypothesis-injection variance traces to `docs/methods.tex`).
- `src/04_himp_inverse_optimization/prove_subgraph_size.py`, `prove_subgraph_null.py`, `normalize_sweep.py`, `extract_subnetwork.py` and `src/05_forward_benchmarks/{ablation_mean_se.py, ablation_tracing.py, ablation_zoom.py, advanced_gnn_pipeline.py, bayesian_subgraphs.py, bayesian_topology.py, evaluate_subnetwork.py}`: Intermediate scratch CSVs/PNGs (`ablation_raw_results.csv`, `gnn_oob_predictions.csv`, `hbo_predictions.csv`, etc.) are not persisted, while their downstream GAM benchmark plots (`figures/benchmarks/*_gam.png`) and the $T=20$ sweep (`data/interim/target_sweep_results.csv`) are persisted.
