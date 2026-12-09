# Data Dictionary

This document specifies the exact file-by-file schemas, dimensions, variable names, data types, value ranges/NA counts, units, and provenance for **all 28 data files** under `data/raw/`, `data/processed/`, and `data/interim/`, verified directly from disk.

---

## Summary Inventory (28 Files)

| # | Path | Format | Dimensions / Size | Provenance / Producing Stage |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `data/raw/combined_protein.tsv` | TSV | 6,040 rows $\times$ 65 cols | Raw MaxLFQ label-free proteomics export (5 Control, 5 TIC10 Treatment) |
| 2 | `data/raw/omnipath_dorothea.tsv` | TSV | 15,267 rows $\times$ 11 cols | Raw OmniPath / DoRothEA signed TF–target prior (`OmnipathR`) |
| 3 | `data/processed/de/DE_analysis.csv` | CSV | 5,252 rows $\times$ 7 cols | `src/01_differential_expression/DE_analysis.R` |
| 4 | `data/processed/de/DE_results_FINAL.csv` | CSV | 5,252 rows $\times$ 10 cols | Secondary DE reference export (`limma` + imputation flags) |
| 5 | `data/processed/de/fts.rds` | RDS (`QFeatures`) | 4 assays $\times$ 5,252 $\times$ 10 | `src/01_differential_expression/DE_analysis.R` |
| 6 | `data/processed/de/normalized_centered_data.rds` | RDS (`tbl_df`) | 5,252 rows $\times$ 11 cols | `src/01_differential_expression/DE_analysis.R` |
| 7 | `data/processed/de/audit_artifact_summary.csv` | CSV | 3 rows $\times$ 4 cols | `src/01_differential_expression/DE_audit_diagnostics.R` |
| 8 | `data/processed/de/audit_lambda_summary.csv` | CSV | 4 rows $\times$ 5 cols | `src/01_differential_expression/DE_audit_diagnostics.R` |
| 9 | `data/processed/de/audit_wide_comparison.csv` | CSV | 5,252 rows $\times$ 18 cols | `src/01_differential_expression/DE_audit_diagnostics.R` |
| 10 | `data/processed/enrichment/lesi_df.rds` | RDS (`tbl_df`) | 15,556 rows $\times$ 10 cols | `src/02_pathway_enrichment/pathway_enrichment.R` |
| 11 | `data/processed/enrichment/lesi_results.rds` | RDS (`vctrs_list_of`) | 104 pathway tibbles | `src/02_pathway_enrichment/pathway_enrichment.R` |
| 12 | `data/processed/enrichment/protein_importance_v1.csv` | CSV | 34 rows $\times$ 7 cols | `src/02_pathway_enrichment/feature_selection.R` |
| 13 | `data/processed/spine/spine_edges_scored.rds` | RDS (`data.frame`) | 109,584 rows $\times$ 20 cols | `src/03_spine_network/spine_1_network_builder.R` |
| 14 | `data/processed/spine/spine_edges_flux.rds` | RDS (`data.frame`) | 109,584 rows $\times$ 24 cols | `src/03_spine_network/spine_2_flux_scoring.R` |
| 15 | `data/processed/spine/spine_edges_partitioned.rds` | RDS (`data.frame`) | 109,584 rows $\times$ 23 cols | `src/03_spine_network/spine_3_partition_tree.R` |
| 16 | `data/processed/spine/spine_edges_partitioned.csv` | CSV | 109,584 rows $\times$ 23 cols | CSV export of `spine_edges_partitioned.rds` |
| 17 | `data/processed/spine/tic10_rewiring_results.csv` | CSV | 10 rows $\times$ 8 cols | `src/03_spine_network/spine_4_tic10_rewiring.R` |
| 18 | `data/processed/spine/tic10_rewiring_results_gpu.csv` | CSV | 962 rows $\times$ 8 cols | `src/03_spine_network/spine_4_tic10_rewiring_gpu.py` |
| 19 | `data/processed/spine/tic10_rewiring_flux_results.csv` | CSV | 962 rows $\times$ 27 cols | `src/03_spine_network/spine_5_tic10_rewiring_flux.R` |
| 20 | `data/interim/himp_optimized_network.csv` | CSV | 109,584 rows $\times$ 17 cols | `src/04_himp_inverse_optimization/HIMP_pipeline.R` |
| 21 | `data/interim/Theta_I.rds` | RDS (`numeric`) | length 57 | `src/04_himp_inverse_optimization/HIMP_pipeline.R` |
| 22 | `data/interim/target_sweep_results.csv` | CSV | 13 rows $\times$ 4 cols | `src/04_himp_inverse_optimization/prove_target_count.py` |
| 23 | `data/interim/tic10_t20_nodes.csv` | CSV | 72 rows $\times$ 3 cols | `src/04_himp_inverse_optimization/extract_subnetwork_t20.py` |
| 24 | `data/interim/tic10_t20_edges.csv` | CSV | 75 rows $\times$ 3 cols | `src/04_himp_inverse_optimization/extract_subnetwork_t20.py` |
| 25 | `data/interim/top10_pathway_genes.txt` | Text | 194 lines | `src/02_pathway_enrichment/get_top10_genes.R` |
| 26 | `data/interim/lbfgs_rewiring_results.csv` | CSV | 30 rows $\times$ 5 cols | `src/05_forward_benchmarks/optimize_lbfgs_alpha_edges.R` |
| 27 | `data/interim/lbfgs_signed_rewiring.csv` | CSV | 30 rows $\times$ 6 cols | `src/05_forward_benchmarks/optimize_signed_lbfgs.R` |
| 28 | `data/interim/null_dist.log` | Log | 15 lines | Power-iteration null distribution execution log |

---

## 1. Raw Data (`data/raw/`)

### 1.1 `data/raw/combined_protein.tsv`
- **Format / Size**: Tab-separated text (`2,500,765` bytes), **6,040 rows $\times$ 65 columns**.
- **Description**: FragPipe / MSFragger label-free quantification protein matrix across 5 Control (`Control_1`..`Control_5`) and 5 TIC10 Treatment (`Tratamiento_1`..`Tratamiento_5`) biological replicates (*Homo sapiens*).
- **Schema**:
  - `Protein` (`str`, 0 NAs): UniProt FASTA identifier (e.g., `sp|A0A1B0GTW7|CIROP_HUMAN`).
  - `Protein ID` (`str`, 0 NAs): UniProt accession (e.g., `A0A1B0GTW7`).
  - `Entry Name` (`str`, 0 NAs): UniProt entry name (e.g., `CIROP_HUMAN`).
  - `Gene` (`str`, 2 NAs): HGNC gene symbol.
  - `Protein Length` (`int64`, 0 NAs): Amino-acid residue length.
  - `Organism` (`str`, 0 NAs): Species label (`Homo sapiens`).
  - `Protein Existence` (`str`, 0 NAs): UniProt protein existence level.
  - `Description` (`str`, 0 NAs): Protein functional description.
  - `Protein Probability` (`float64`, 0 NAs), `Top Peptide Probability` (`float64`, 0 NAs): Identification confidence probabilities in $[0, 1]$.
  - `Combined Total Peptides`, `Combined Spectral Count`, `Combined Unique Spectral Count`, `Combined Total Spectral Count` (`int64`, 0 NAs): Experiment-wide peptide and PSM counts.
  - `Control_{1..5} Spectral Count`, `Tratamiento_{1..5} Spectral Count` (`int64`, 0 NAs): Per-sample spectral counts (10 columns).
  - `Control_{1..5} Unique Spectral Count`, `Tratamiento_{1..5} Unique Spectral Count` (`int64`, 0 NAs): Per-sample unique spectral counts (10 columns).
  - `Control_{1..5} Total Spectral Count`, `Tratamiento_{1..5} Total Spectral Count` (`int64`, 0 NAs): Per-sample total spectral counts (10 columns).
  - `Control_{1..5} Intensity`, `Tratamiento_{1..5} Intensity` (`float64`, 0 NAs; zeros encode missingness): Raw precursor intensities used as input quant columns by `DE_analysis.R` (10 columns).
  - `Control_{1..5} MaxLFQ Intensity`, `Tratamiento_{1..5} MaxLFQ Intensity` (`float64`, 0 NAs; zeros encode missingness): MaxLFQ normalized linear intensities (10 columns).
  - `Indistinguishable Proteins` (`str`, 5,986 NAs): Co-grouped UniProt accessions when peptides are shared.

### 1.2 `data/raw/omnipath_dorothea.tsv`
- **Format / Size**: Tab-separated text (`932,496` bytes), **15,267 rows $\times$ 11 columns**.
- **Description**: Signed, directed transcriptional regulatory interactions from OmniPath / DoRothEA (`OmnipathR`) used by `src/05_forward_benchmarks/appnp_spine_oob.py`.
- **Schema**:
  - `source` (`str`, 0 NAs), `target` (`str`, 0 NAs): UniProt accessions of transcription factor and target gene.
  - `source_genesymbol` (`str`, 0 NAs), `target_genesymbol` (`str`, 0 NAs): HGNC gene symbols.
  - `is_directed` (`bool`), `is_stimulation` (`bool`), `is_inhibition` (`bool`): Raw interaction sign/direction flags.
  - `consensus_direction` (`bool`), `consensus_stimulation` (`bool`), `consensus_inhibition` (`bool`): OmniPath consensus sign/direction flags.
  - `dorothea_level` (`str`, 0 NAs): DoRothEA confidence tier (`A`–`D`).

---

## 2. Processed Differential Expression & Audit (`data/processed/de/`)

### 2.1 `data/processed/de/DE_analysis.csv`
- **Format / Size**: CSV (`644,621` bytes), **5,252 rows $\times$ 7 columns** (0 NAs).
- **Provenance**: Primary `limma` empirical Bayes output (`eBayes(trend=TRUE, robust=TRUE)`) from `src/01_differential_expression/DE_analysis.R`.
- **Schema**:
  - `ID` (`str`, 5,248 unique): Gene symbol (or UniProt Protein ID fallback if missing).
  - `logFC` (`float64`, range `[-4.1664, 2.5421]`): $\log_2$ fold change (`Treatment - Control`).
  - `AveExpr` (`float64`, range `[-4.9533, 8.5646]`): Average normalized $\log_2$ intensity across all 10 samples.
  - `t` (`float64`, range `[-16.2203, 11.2564]`): Moderated `limma` $t$-statistic.
  - `P.Value` (`float64`, range `[5.5676e-9, 0.9999]`): Raw two-sided $p$-value.
  - `adj.P.Val` (`float64`, range `[1.5224e-5, 0.9999]`): Benjamini–Hochberg FDR-adjusted $p$-value (185 features $< 0.05$).
  - `B` (`float64`, range `[-6.9113, 11.0252]`): Log-odds of differential expression.

### 2.2 `data/processed/de/DE_results_FINAL.csv`
- **Format / Size**: CSV (`490,321` bytes), **5,252 rows $\times$ 10 columns** (0 NAs).
- **Provenance**: Secondary `limma` reference table recording missingness and imputation flags (141 `significant == TRUE`, 548 `imputed == TRUE`).
- **Schema**:
  - `Protein ID` (`str`, 5,252 unique): UniProt accession.
  - `Gene Name` (`str`, 5,248 unique): HGNC symbol.
  - `Tratamiento_vs_Control_log2 fold change` (`float64`, `[-4.00, 2.54]`): $\log_2$ fold change.
  - `Tratamiento_vs_Control_p.val` (`float64`, `[4.65e-9, 1.00]`): Raw $p$-value.
  - `Tratamiento_vs_Control_p.adj` (`float64`, `[2.44e-5, 1.00]`): Benjamini–Hochberg FDR.
  - `significant` (`bool`), `Tratamiento_vs_Control_significant` (`bool`): Significance indicators.
  - `imputed` (`bool`): `TRUE` if at least one replicate intensity was imputed.
  - `num_NAs` (`int64`, `[0, 2]`): Number of missing sample intensities before imputation.
  - `Description` (`str`, 5,251 unique): Protein description.

### 2.3 `data/processed/de/fts.rds`
- **Format / Size**: R serialized object (`14,901,821` bytes), **`QFeatures` instance (bulk)** with **4 `SummarizedExperiment` assays**, each **5,252 rows $\times$ 10 columns**.
- **Provenance**: `src/01_differential_expression/DE_analysis.R`.
- **Assays**: `raw_maxlfq` (filtered intensities with NAs), `log2maxlfq` ($\log_2$ transformed), `normalized_maxlfq` (sample-wise median centered), `imputed_maxlfq` (`MinProb`-imputed). `colData` encodes `sample_id` and `condition` (`Control`, `Treatment`).

### 2.4 `data/processed/de/normalized_centered_data.rds`
- **Format / Size**: R serialized `tbl_df` (`489,933` bytes), **5,252 rows $\times$ 11 columns**.
- **Provenance**: `src/01_differential_expression/DE_analysis.R` (`imputed_maxlfq` assay exported with gene/protein row IDs).
- **Schema**:
  - `row_id` (`chr`, length 5,252): Gene symbol (or UniProt accession fallback).
  - `Control_{1..5} Intensity`, `Tratamiento_{1..5} Intensity` (`num`, 10 columns): Normalized, median-centered, `MinProb`-imputed $\log_2$ intensities.

### 2.5 `data/processed/de/audit_artifact_summary.csv`
- **Format / Size**: CSV (`192` bytes), **3 rows $\times$ 4 columns** (0 NAs).
- **Provenance**: `src/01_differential_expression/DE_audit_diagnostics.R`.
- **Schema & Contents**:
  - `Category` (`str`): `Robust Hits (Both)`, `MinProb-Only Hits`, `NA-Aware Only Hits`.
  - `Count` (`int64`): `177`, `4`, `6`.
  - `Mean_NAs` (`float64`): `0.079096`, `1.250000`, `1.500000`.
  - `Mean_LogFC_MinProb` (`float64`): Mean $|\log_2\text{FC}|$ under MinProb (`1.118950`, `1.394403`, `1.436613`).

### 2.6 `data/processed/de/audit_lambda_summary.csv`
- **Format / Size**: CSV (`258` bytes), **4 rows $\times$ 5 columns** (0 NAs).
- **Provenance**: `src/01_differential_expression/DE_audit_diagnostics.R`.
- **Schema**:
  - `pipeline` (`str`): `KNN Imputation`, `MinProb (Current)`, `NA-Aware (No Imp)`, `QRILC Imputation`.
  - `total_proteins` (`int64`): `5252` across all rows.
  - `raw_p_lt_05` (`int64`): `671`, `653`, `670`, `634`.
  - `fdr_lt_05` (`int64`): `185`, `181`, `183`, `167`.
  - `lambda_inflation` (`float64`): Genomic inflation factor $\lambda = \mathrm{median}(\chi^2_1) / \chi^2_{1, 0.5}$ (`1.5753`, `1.5735`, `1.5786`, `1.5975`).

### 2.7 `data/processed/de/audit_wide_comparison.csv`
- **Format / Size**: CSV (`1,411,404` bytes), **5,252 rows $\times$ 18 columns** (0 NAs).
- **Provenance**: `src/01_differential_expression/DE_audit_diagnostics.R`.
- **Schema**:
  - `protein` (`str`, 5,252 unique; `make.unique` applied).
  - `logFC_{MinProb (Current), NA-Aware (No Imp), QRILC Imputation, KNN Imputation}` (`float64`, 4 columns).
  - `P.Value_{MinProb (Current), NA-Aware (No Imp), QRILC Imputation, KNN Imputation}` (`float64`, 4 columns).
  - `adj.P.Val_{MinProb (Current), NA-Aware (No Imp), QRILC Imputation, KNN Imputation}` (`float64`, 4 columns).
  - `mean_intensity` (`float64`, `[-5.0805, 8.5646]`): Mean pre-imputation $\log_2$ intensity.
  - `na_count` (`int64`, `[0, 2]`), `na_prop` (`float64`, `[0.0, 0.2]`), `ctrl_na` (`int64`, `[0, 2]`), `trat_na` (`int64`, `[0, 2]`): Sample-level missingness counts/proportions.

---

## 3. Processed Pathway Enrichment & Feature Selection (`data/processed/enrichment/`)

### 3.1 `data/processed/enrichment/lesi_df.rds`
- **Format / Size**: R serialized `tbl_df` (`2,273,878` bytes), **15,556 rows $\times$ 10 columns** across **104 GO BP pathways** and **2,833 unique proteins**.
- **Provenance**: `src/02_pathway_enrichment/pathway_enrichment.R` ($B = 1000$ parametric noise-injection bootstraps).
- **Schema**:
  - `pathway` (`chr`): GO Biological Process ID (e.g., `GO:0002181`).
  - `Pathway_Name` (`chr`): GO term description.
  - `SYMBOL` (`chr`): HGNC gene symbol.
  - `S_lesi` (`num`, $[0, 1]$): Leading-Edge Stability Index.
  - `stability_tier` (`chr`): `core_driver` ($S_{\text{lesi}} \ge 0.80$, $n=3,412$), `context_dependent` ($0.50 \le S_{\text{lesi}} < 0.80$, $n=1,395$), `border_rider` ($S_{\text{lesi}} < 0.50$, $n=10,749$).
  - `ENTREZID` (`chr`): NCBI Entrez Gene ID.
  - `logFC` (`num`), `SE` (`num`), `P.Value` (`num`): Differential expression statistics from `DE_analysis.csv` ($\mathrm{SE} = |\log_2\text{FC}/t|$).
  - `Ontology` (`chr`): `"BP"`.

### 3.2 `data/processed/enrichment/lesi_results.rds`
- **Format / Size**: R serialized `vctrs_list_of` (`1,522,035` bytes), **length 104** (named by GO ID `GO:0002181`..`GO:1905952`).
- **Provenance**: `src/02_pathway_enrichment/pathway_enrichment.R`; primary input to `src/app/app.R`.
- **Schema**: Each list element is an 8-column `tbl_df` with columns `pathway`, `SYMBOL`, `ENTREZID`, `S_lesi`, `stability_tier`, `logFC`, `SE`, `P.Value`.

### 3.3 `data/processed/enrichment/protein_importance_v1.csv`
- **Format / Size**: CSV (`3,344` bytes), **34 rows $\times$ 7 columns** (0 NAs).
- **Provenance**: `src/02_pathway_enrichment/feature_selection.R` (Boruta `getImpFruZ`, `maxRuns = 200`, filtered to `decision == "Confirmed"`).
- **Schema**:
  - `protein` (`str`, 34 unique): Cleaned gene identifier (e.g., `MRPL13`).
  - `meanImp` (`float64`, `[0.0874, 0.1025]`), `medianImp` (`float64`, `[0.0949, 0.1116]`), `minImp` (`int64`, `0`), `maxImp` (`float64`, `[0.1459, 0.1838]`): Boruta Z-score importance summary statistics.
  - `normHits` (`float64`, `[0.6683, 0.7839]`): Normalized hit fraction across shadow runs.
  - `decision` (`str`): `"Confirmed"` for all 34 rows.

---

## 4. Processed S.P.I.N.E. Network & Rewiring (`data/processed/spine/`)

### 4.1 `data/processed/spine/spine_edges_scored.rds`
- **Format / Size**: R serialized `data.frame` (`29,439,324` bytes), **109,584 rows $\times$ 20 columns** across **2,807 proteins** (76,826 inter-pathway, 32,758 intra-pathway).
- **Provenance**: `src/03_spine_network/spine_1_network_builder.R` (STRING v12.0 *Homo sapiens*, `score_threshold = 400`).
- **Schema**:
  - `from`, `to` (`chr`): STRING ENSP IDs (`9606.ENSP...`).
  - `combined_score` (`int`, `[400, 999]`): Raw STRING combined score.
  - `from_name`, `to_name`, `ProtA`, `ProtB` (`chr`): HGNC gene symbols.
  - `ENTREZID.x`, `ENTREZID.y` (`chr`): Entrez Gene IDs.
  - `LESI_A`, `LESI_B` (`num`, `[0.001, 1.0]`): Max $S_{\text{lesi}}$ per protein.
  - `logFC_A`, `logFC_B` (`num`, `[-3.7522, 1.7406]`): Empirical $\log_2\text{FC}$.
  - `Pathway_A`, `Pathway_B` (`chr`): Primary GO ID per protein.
  - `p_ij` (`num`, `[0.400, 0.999]`): Physical interaction prior `combined_score / 1000`.
  - `edge_type` (`chr`): `"inter-pathway"` or `"intra-pathway"`.
  - `W_AB` (`num`, `[-3.0211, 9.3702]`), `abs_W_AB` (`num`, `[1.22e-10, 9.3702]`): Robust Coupling Score $W_{AB} = (\mathrm{LESI}_A \cdot \mathrm{LESI}_B)(\log_2\text{FC}_A \cdot \log_2\text{FC}_B)$ and $|W_{AB}|$.
  - `edge_id` (`chr`, 109,584 unique): Canonical sorted `Prot1-Prot2` identifier.

### 4.2 `data/processed/spine/spine_edges_flux.rds`
- **Format / Size**: R serialized `data.frame` (`38,646,162` bytes), **109,584 rows $\times$ 24 columns**.
- **Provenance**: `src/03_spine_network/spine_2_flux_scoring.R` (sorted descending by `Systemic_Importance`).
- **Schema**: All 20 columns from `spine_edges_scored.rds` plus:
  - `y_pred_A`, `y_pred_B` (`num`): Steady-state diffusion potentials $(I - \alpha M)^{-1}\mathbf{y}_{\text{obs}}$ at $\alpha = 0.7$.
  - `Deformation_Flux` (`num`): $\Phi_{ij} = |\mathbf{y}_{\text{pred},A} - \mathbf{y}_{\text{pred},B}| \cdot p_{ij}$.
  - `Systemic_Importance` (`num`, max `9.826` at `MRPL53-GFM2`): $S_{ij} = \Phi_{ij} \cdot |W_{AB}|$.

### 4.3 `data/processed/spine/spine_edges_partitioned.rds` & `spine_edges_partitioned.csv`
- **Format / Size**: RDS (`31,631,083` bytes) and CSV (`30,886,333` bytes), **109,584 rows $\times$ 23 columns**.
- **Provenance**: `src/03_spine_network/spine_3_partition_tree.R` (plus CSV export for Python GPU rewiring).
- **Schema**: All 20 columns from `spine_edges_scored.rds` plus:
  - `Delta_E` (`float64`, 109,574 NAs; 10 non-NA ablation values in `[-2.4646e-5, 5.2048e-6]`): MSE shift upon synthetic edge knockout.
  - `quadrant_mean_E` (`float64`, `[-1.7045e-5, -7.8308e-6]`): `rpart` regression tree leaf prediction.
  - `is_Q1_hub` (`bool` / `logi`): Indicator for top-impact partition leaf (`quadrant_mean_E == max_E`).

### 4.4 `data/processed/spine/tic10_rewiring_results.csv`
- **Format / Size**: CSV (`1,098` bytes), **10 rows $\times$ 8 columns** (0 NAs).
- **Provenance**: `src/03_spine_network/spine_4_tic10_rewiring.R` (CPU pilot test on top-10 target edges).
- **Schema**: `ProtA` (`str`), `ProtB` (`str`), `baseline_p_ij` (`float64`, `[0.457, 0.954]`), `optimized_p_ij` (`float64`, `[0.457, 0.954]`), `delta_p` (`float64`, `[-9.59e-7, 3.57e-6]`), `rewiring_status` (`str`, `"Stable"`), `edge_type` (`str`), `W_AB` (`float64`).

### 4.5 `data/processed/spine/tic10_rewiring_results_gpu.csv`
- **Format / Size**: CSV (`91,326` bytes), **962 rows $\times$ 8 columns** (0 NAs).
- **Provenance**: `src/03_spine_network/spine_4_tic10_rewiring_gpu.py` (PyTorch L-BFGS-B across all 962 edges incident to 8 TIC10 targets: `DRD2`, `CLPP`, `ATF4`, `DDIT3`, `FOXO3`, `TNFSF10`, `AKT1`, `MAPK1`).
- **Schema**:
  - `ProtA` (`str`, 479 unique), `ProtB` (`str`, 457 unique): Edge endpoints.
  - `baseline_p_ij` (`float64`, `[0.400, 0.999]`), `optimized_p_ij` (`float64`, `[0.000, 1.000]`): Pre- and post-optimization interaction weights.
  - `delta_p` (`float64`, `[-0.999, 0.600]`): $\Delta p_{ij} = \text{optimized} - \text{baseline}$.
  - `rewiring_status` (`str`): `Stable` ($n=717$), `Suppressed Interaction` ($n=133$, $\Delta p \le -0.30$), `Induced Interaction` ($n=112$, $\Delta p \ge 0.30$).
  - `edge_type` (`str`), `W_AB` (`float64`, `[-0.0391, 0.0363]`).

### 4.6 `data/processed/spine/tic10_rewiring_flux_results.csv`
- **Format / Size**: CSV (`354,903` bytes), **962 rows $\times$ 27 columns** (0 NAs).
- **Provenance**: `src/03_spine_network/spine_5_tic10_rewiring_flux.R` (Taylor deformation flux computed on the 962 TIC10 target-incident edges).
- **Schema**: All 24 columns analogous to `spine_edges_flux.rds` (`from`..`Systemic_Importance`) plus:
  - `Topological_Gradient` (`float64`, `[5.75e-4, 3.2524]`): $|\mathbf{y}_{\text{pred},A} - \mathbf{y}_{\text{pred},B}|$.
  - `Suppression_Pressure` (`float64`, `[1.74e-10, 0.0938]`): $p_{ij} \cdot \nabla \mathbf{y}_{ij} \cdot |W_{AB}|$.
  - `Induction_Pressure` (`float64`, `[6.20e-11, 0.0106]`): $(1 - p_{ij}) \cdot (1 + \nabla \mathbf{y}_{ij})^{-1} \cdot |W_{AB}|$.

---

## 5. Interim HIMP, Pareto Sweep & Subnetwork Artifacts (`data/interim/`)

### 5.1 `data/interim/himp_optimized_network.csv`
- **Format / Size**: CSV (`30,935,802` bytes), **109,584 rows $\times$ 17 columns** (0 NAs).
- **Provenance**: `src/04_himp_inverse_optimization/HIMP_pipeline.R` (joint Level I L-BFGS-B at $\alpha = 0.315$ and Level P sep-CMA-ES at $\gamma = 0.3$).
- **Schema**:
  - `ProtA` (`str`, 2,696 unique), `ProtB` (`str`, 2,709 unique): Gene symbols.
  - `p_ij` (`float64`, `[0.400, 0.999]`): Baseline STRING prior.
  - `FC_A`, `FC_B` (`float64`, `[-3.7522, 1.7406]`): Empirical $\log_2\text{FC}$.
  - `adj.P.Val.x`, `adj.P.Val.y` (`float64`, `[1.52e-5, 0.9997]`): Benjamini–Hochberg FDR.
  - `LESI_A`, `LESI_B` (`float64`, `[1.33e-4, 4.8175]`): Here defined as $-\log_{10}(\text{adj.P.Val} + 10^{-300})$.
  - `W_ij` (`float64`, `[-35.1097, 163.9816]`): HIMP coupling score.
  - `theta` (`float64`, `[0.010, 0.999]`): HIMP-optimized edge transmission weight (57 severe bridge edges pruned to `0.010`).
  - `y_A`, `y_B` (`float64`, `[-3.9928, 1.7456]`): Steady-state HIMP diffused values.
  - `Gradient` (`float64`, `[1.56e-6, 4.6323]`): $|y_A - y_B|$.
  - `Flux` (`float64`, `[8.38e-7, 3.5211]`): $\theta \cdot |y_A - y_B|$.
  - `Systemic_Score` (`float64`, `[1.56e-17, 194.4802]`): $\text{Flux} \cdot |W_{ij}|$.
  - `Cost` (`float64`, `[0.00514, 1e6]`): Dijkstra traversal cost $1 / (\text{Systemic\_Score} + 10^{-6})$.

### 5.2 `data/interim/Theta_I.rds`
- **Format / Size**: R serialized `numeric` vector (`67` bytes), **length 57** (`typeof: double`), all values equal to `0.01`.
- **Provenance**: `src/04_himp_inverse_optimization/HIMP_pipeline.R` (optimized Level I weights for the 57 severe bridge edges connecting the 8 TIC10 targets to the 194 sink genes).

### 5.3 `data/interim/target_sweep_results.csv`
- **Format / Size**: CSV (`396` bytes), **13 rows $\times$ 4 columns** (0 NAs).
- **Provenance**: `src/04_himp_inverse_optimization/prove_target_count.py` ($K=150$ subgraph extraction, $N_{\text{null}} = 50$).
- **Schema**:
  - `T` (`int64`): Target count (`1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 75, 100`).
  - `Loss` (`float64`, `[3.0596, 44.9141]`): Minimized Elastic-Net Log-Cosh objective at `T` (at $T=20$, `Loss = 10.1345` vs `Base_Loss = 29.4446`, i.e., **65.58%** explained variance).
  - `Complexity` (`int64`, `[0, 50]`): Count of active upstream sources with $|x_j| > 0.01$ (`50` at $T=20$).
  - `P_Value` (`float64`, `[0.02, 0.14]`): Empirical permutation $p$-value floored at $1/50 = 0.02$.

### 5.4 `data/interim/tic10_t20_nodes.csv`
- **Format / Size**: CSV (`2,561` bytes), **72 rows $\times$ 3 columns** (0 NAs).
- **Provenance**: `src/04_himp_inverse_optimization/extract_subnetwork_t20.py` ($\alpha = 0.1, \rho_{\text{L1}} = 0.95$).
- **Schema**:
  - `node` (`str`, 72 unique): Gene symbol.
  - `type` (`str`): `Source (Negative)` ($n=42$), `Target` ($n=20$), `Mediator` ($n=10$).
  - `x_score` (`float64`, `[-5.000, 0.02654]`): Recovered upstream perturbation score ($x_t = 0$ for targets; `-5.000` for `SDHA`, `-2.562` for `CLPP`).

### 5.5 `data/interim/tic10_t20_edges.csv`
- **Format / Size**: CSV (`1,371` bytes), **75 rows $\times$ 3 columns** (0 NAs).
- **Provenance**: `src/04_himp_inverse_optimization/extract_subnetwork_t20.py`.
- **Schema**:
  - `source` (`str`, 45 unique), `target` (`str`, 42 unique): Gene symbols defining directed/backtracked edges in the $T=20$ subnetwork.
  - `weight` (`float64`, `[72.0, 436.0]`): Geodesic backtracking edge temperature (count of shortest-path traversals).

### 5.6 `data/interim/top10_pathway_genes.txt`
- **Format / Size**: Plain text (`1,500` bytes), **194 lines** (one HGNC gene symbol per line, e.g., `NDUFS1`..`MTRES1`).
- **Provenance**: `src/02_pathway_enrichment/get_top10_genes.R` (union of member genes from the top 10 ranked pathways in `lesi_results.rds`, used as sink set $P_B$ in `HIMP_pipeline.R`).

### 5.7 `data/interim/lbfgs_rewiring_results.csv`
- **Format / Size**: CSV (`1,638` bytes), **30 rows $\times$ 5 columns** (0 NAs).
- **Provenance**: `src/05_forward_benchmarks/optimize_lbfgs_alpha_edges.R`.
- **Schema**: `ProtA` (`str`), `ProtB` (`str`), `Baseline_p` (`float64`, `[0.406, 0.995]`), `Optimized_p` (`float64`, `[0.0, 1.0]`), `Delta` (`float64`, `[-0.601, 0.2042]`).

### 5.8 `data/interim/lbfgs_signed_rewiring.csv`
- **Format / Size**: CSV (`1,659` bytes), **30 rows $\times$ 6 columns** (0 NAs).
- **Provenance**: `src/05_forward_benchmarks/optimize_signed_lbfgs.R`.
- **Schema**: `ProtA` (`str`), `ProtB` (`str`), `Original_Sign` (`int64`, `{-1, 1}`), `Baseline_p` (`float64`, `[0.406, 0.995]`), `Optimized_p` (`float64`, `[0.0, 1.0]`), `Delta` (`float64`, `[-0.631, 0.339]`).

### 5.9 `data/interim/null_dist.log`
- **Format / Size**: Plain-text execution log (`584` bytes), **15 lines**.
- **Provenance**: Power-iteration LOOCV + 1,000-permutation null run ($\alpha = 0.30$): records `Spearman rho = 0.2583 | Pearson r = 0.4972` and generation of `figures/spine/spine_null_distribution.pdf` (noting `NA` permutation p-value / non-finite null warning in that diagnostic run).
