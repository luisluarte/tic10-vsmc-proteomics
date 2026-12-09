# ==============================================================================
# Anti-Sycophancy Step 2: Post-Audit Diagnostic Visualizations (ggplot2)
# Executed strictly AFTER auditing all raw numerical CSV/JSON tables in
# data/interim/topological_manifold/.
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
  library(tidyr)
  library(jsonlite)
})

in_dir  <- "data/interim/topological_manifold"
out_dir <- "figures/winner_model"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------------------
# Figure 1: Pillar 1 Ground-Truth Paired Multi-Omic ODE & GFlowNet Convergence
# ------------------------------------------------------------------------------
p1_df <- read_csv(file.path(in_dir, "pillar1_synthetic_ode_results.csv"), show_col_types = FALSE) %>%
  filter(!is.na(loocv_pearson_r)) %>%
  mutate(
    model_clean = recode(
      model,
      "Linear_Diffusion_alpha_0.315" = "Linear Diffusion (alpha = 0.315)",
      "Linear_Diffusion_alpha_0.700" = "Linear Diffusion (alpha = 0.700)",
      "TCM_Verbatim_Eq11_Unprojected" = "TCM Verbatim Eq. 11 (Inverted Bug)",
      "TCM_Frobenius_Prior_Unprojected" = "TCM Frobenius Prior (Stages 1-4)",
      "TCM_Harmonic_Prior_Unprojected" = "TCM Harmonic Prior (Stages 1-4)",
      "TCM_Harmonic_Prior_Stage5D_PairedRNA" = "TCM Harmonic + Stage 5 Paired RNA-seq"
    ),
    family_grp = ifelse(grepl("Linear", model), "Linear Diffusion",
                 ifelse(grepl("Verbatim", model), "Verbatim Eq. 11 (Inverted)", "Corrected TCM"))
  )

p1_long <- p1_df %>%
  select(model_clean, family_grp, loocv_pearson_r, loocv_nrmse_pct, rel_precision_frob_err) %>%
  mutate(rel_precision_frob_pct = 100 * rel_precision_frob_err) %>%
  select(-rel_precision_frob_err) %>%
  pivot_longer(
    cols = c(loocv_pearson_r, loocv_nrmse_pct, rel_precision_frob_pct),
    names_to = "metric",
    values_to = "value"
  ) %>%
  filter(!is.na(value)) %>%
  mutate(
    metric_label = recode(
      metric,
      "loocv_pearson_r" = "LOOCV Pearson r (Higher = Better)",
      "loocv_nrmse_pct" = "Calibrated NRMSE % (Lower = Better)",
      "rel_precision_frob_pct" = "Precision Frobenius Error % (Lower = Better)"
    )
  )

fig1 <- ggplot(p1_long, aes(x = reorder(model_clean, value), y = value, fill = family_grp)) +
  geom_col(width = 0.68, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.2f", value)), hjust = -0.1, size = 3.1) +
  coord_flip(clip = "off") +
  facet_wrap(~metric_label, scales = "free_x", ncol = 1) +
  scale_fill_manual(values = c(
    "Linear Diffusion" = "#4575b4",
    "Verbatim Eq. 11 (Inverted)" = "#d73027",
    "Corrected TCM" = "#1a9850"
  )) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.18))) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title.position = "plot",
    legend.position = "top",
    strip.text = element_text(face = "bold", size = 11),
    panel.grid.minor = element_blank()
  ) +
  labs(
    title = "Controlled Paired Multi-Omic ODE Benchmark (D = 24, N = 5/arm)",
    subtitle = "Fixing Eq. 11 & adding paired RNA-seq cuts precision error: 93.1% -> 57.2% -> 23.5%",
    x = NULL, y = "Metric Value", fill = "Architecture"
  )

ggsave(file.path(out_dir, "fig1_synthetic_ode_ground_truth.png"), fig1, width = 9.5, height = 7.5, dpi = 300)
ggsave(file.path(out_dir, "fig1_synthetic_ode_ground_truth.pdf"), fig1, width = 9.5, height = 7.5)

# ------------------------------------------------------------------------------
# Figure 2: Real VSMC TIC10 Forward Benchmarks (D = 2,807 STRING v12.0 Network)
# ------------------------------------------------------------------------------
p2_base <- read_csv(file.path(in_dir, "pillar2_vsmc_forward_benchmarks.csv"), show_col_types = FALSE)
p2_abl  <- read_csv(file.path(in_dir, "pillar2_ablation_coverage_and_stage5.csv"), show_col_types = FALSE)

sel_base <- p2_base %>%
  filter(model %in% c(
    "LinearDiff_STRING_Katz_a0.70_exact",
    "LinearDiff_STRING_Katz_a0.3171_exact",
    "LinearDiff_HIMP_Undir_a0.315_iter15",
    "LinearDiff_STRING_SymNorm_a0.315_iter15",
    "Global_Simplex_Laplacian_tau0.700",
    "TCM_verbatim_eq11_g1_0.25_WithinArm_Replicate_Cov_none",
    "TCM_harmonic_prior_g1_1.00_WithinArm_Replicate_Cov_none",
    "TCM_frobenius_precision_g1_0.50_WithinArm_Replicate_Cov_none"
  )) %>%
  transmute(
    label = recode(
      model,
      "LinearDiff_STRING_Katz_a0.70_exact" = "Linear Diffusion (Katz, a=0.70)",
      "LinearDiff_STRING_Katz_a0.3171_exact" = "Linear Diffusion (Opt Katz, a=0.317)",
      "LinearDiff_HIMP_Undir_a0.315_iter15" = "HIMP Bridge-Rewired Diffusion",
      "LinearDiff_STRING_SymNorm_a0.315_iter15" = "Symmetric Normalized Diffusion",
      "Global_Simplex_Laplacian_tau0.700" = "TCM Global Simplex Limit (Theorem 1)",
      "TCM_verbatim_eq11_g1_0.25_WithinArm_Replicate_Cov_none" = "TCM Verbatim Eq. 11 (M=360, Inverted)",
      "TCM_harmonic_prior_g1_1.00_WithinArm_Replicate_Cov_none" = "TCM Harmonic Prior (M=360, N=5 Cov)",
      "TCM_frobenius_precision_g1_0.50_WithinArm_Replicate_Cov_none" = "TCM Frobenius Prior (M=360, N=5 Cov)"
    ),
    group = ifelse(grepl("verbatim", model, ignore.case = TRUE), "Verbatim Eq. 11 (Bug)",
            ifelse(grepl("Global_Simplex", model), "TCM Simplex Limit",
            ifelse(grepl("LinearDiff", model), "Linear Diffusion", "Finite-Chart TCM (N=5)"))),
    pearson_r, spearman_rho, top20_effector_nrmse_pct, sink_single_loocv_r
  )

sel_abl <- p2_abl %>%
  filter(M_charts == 900, gamma1 == 0.50, mode == "frobenius_precision") %>%
  transmute(
    label = recode(
      stage5,
      "none" = "TCM Frobenius (M=900, Unprojected 5A)",
      "stoich_only_lam2" = "TCM Frobenius (M=900 + Complex Stoich lam=2)",
      "stoich_only_lam10" = "TCM Frobenius (M=900 + Complex Stoich lam=10)",
      "dorothea_only_lam10" = "TCM Frobenius (M=900 + DoRothEA TF Only)",
      "geo_only_lam10" = "TCM Frobenius (M=900 + Unpaired GEO RNA-seq)"
    ),
    group = "Finite-Chart TCM (N=5)",
    pearson_r, spearman_rho, top20_effector_nrmse_pct, sink_single_loocv_r
  ) %>%
  filter(label != "TCM Frobenius (M=900 + Complex Stoich lam=2)")

p2_comb <- bind_rows(sel_base, sel_abl) %>%
  pivot_longer(
    cols = c(pearson_r, spearman_rho, sink_single_loocv_r, top20_effector_nrmse_pct),
    names_to = "metric",
    values_to = "val"
  ) %>%
  mutate(
    metric_name = recode(
      metric,
      "pearson_r" = "Global LOOCV Pearson r",
      "spearman_rho" = "Global LOOCV Spearman rho",
      "sink_single_loocv_r" = "Top-10 Pathway Sink (P_B) LOOCV r",
      "top20_effector_nrmse_pct" = "Top-20 Extreme Effector NRMSE (%)"
    )
  )

fig2 <- ggplot(p2_comb, aes(x = reorder(label, val), y = val, fill = group)) +
  geom_col(width = 0.72, alpha = 0.92) +
  geom_hline(yintercept = 0, color = "gray30", linewidth = 0.4) +
  coord_flip() +
  facet_wrap(~metric_name, scales = "free_x", ncol = 2) +
  scale_fill_manual(values = c(
    "Linear Diffusion" = "#4575b4",
    "TCM Simplex Limit" = "#008837",
    "Finite-Chart TCM (N=5)" = "#66bd63",
    "Verbatim Eq. 11 (Bug)" = "#d73027"
  )) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title.position = "plot",
    legend.position = "top",
    strip.text = element_text(face = "bold", size = 10.5),
    panel.grid.minor = element_blank()
  ) +
  labs(
    title = "VSMC TIC10 Forward Benchmarks Across 2,807 STRING Proteins (109,584 Edges)",
    subtitle = "Simplex GMRF limit tops Spearman rho (0.289); Complex Stoichiometry lifts Sink r (0.355); Verbatim Eq. 11 inverts (r = -0.324)",
    x = NULL, y = "Score", fill = "Model Class"
  )

ggsave(file.path(out_dir, "fig2_vsmc_forward_benchmarks.png"), fig2, width = 12.5, height = 8.0, dpi = 300)
ggsave(file.path(out_dir, "fig2_vsmc_forward_benchmarks.pdf"), fig2, width = 12.5, height = 8.0)

# ------------------------------------------------------------------------------
# Figure 3: GFlowNet TB Convergence & Extreme-Effector Forward Ceiling Curve
# ------------------------------------------------------------------------------
tb_df <- read_csv(file.path(in_dir, "gflownet_tb_training_curve.csv"), show_col_types = FALSE) %>%
  mutate(smooth_loss = stats::filter(tb_loss, rep(1/10, 10), sides = 1))

pred_df <- read_csv(file.path(in_dir, "active_node_predictions_comparison.csv"), show_col_types = FALSE)
y_rng <- max(pred_df$observed_log2FC) - min(pred_df$observed_log2FC)
slope_ld <- sum(pred_df$observed_log2FC * pred_df$pred_linear_diff_opt) / sum(pred_df$pred_linear_diff_opt^2)
slope_tcm <- sum(pred_df$observed_log2FC * pred_df$pred_tcm_harmonic_geo) / sum(pred_df$pred_tcm_harmonic_geo^2)

err_df <- bind_rows(
  tibble(
    gene = pred_df$gene,
    obs = pred_df$observed_log2FC,
    nrmse_node = 100 * abs(pred_df$observed_log2FC - slope_ld * pred_df$pred_linear_diff_opt) / y_rng,
    method = "Optimal Linear Diffusion (a = 0.3171)"
  ),
  tibble(
    gene = pred_df$gene,
    obs = pred_df$observed_log2FC,
    nrmse_node = 100 * abs(pred_df$observed_log2FC - slope_tcm * pred_df$pred_tcm_harmonic_geo) / y_rng,
    method = "Finite-Chart TCM (Harmonic + Public GEO)"
  )
)

fig3 <- ggplot(err_df, aes(x = obs, y = nrmse_node, color = method)) +
  geom_point(alpha = 0.14, size = 1.1) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), se = TRUE, linewidth = 1.2) +
  scale_color_manual(values = c(
    "Optimal Linear Diffusion (a = 0.3171)" = "#2b83ba",
    "Finite-Chart TCM (Harmonic + Public GEO)" = "#d95f02"
  )) +
  theme_minimal(base_size = 12) +
  theme(plot.title.position = "plot", legend.position = "top") +
  labs(
    title = "Persistence of the V-Shaped Forward Error Ceiling at Extreme VSMC Effectors",
    subtitle = "Both Linear Diffusion and forward TCM exceed 60% per-node NRMSE at TXN2 & GFM2 (-3.75)",
    x = "Observed VSMC log2 Fold Change (TIC10 vs. Control)",
    y = "Per-Node Calibrated NRMSE (%)",
    color = "Forward Estimator"
  )

ggsave(file.path(out_dir, "fig3_effector_ceiling_gam.png"), fig3, width = 8.5, height = 6.0, dpi = 300)
ggsave(file.path(out_dir, "fig3_effector_ceiling_gam.pdf"), fig3, width = 8.5, height = 6.0)

# ------------------------------------------------------------------------------
# Figure 4: Anti-Sycophancy Degree-Confound Audit on Abundance-Silent Targets
# ------------------------------------------------------------------------------
conf_json <- fromJSON(file.path(in_dir, "pillar3_degree_confound_audit.json"))
conf_df <- tibble(
  metric = c(
    "Univariate |log2FC| (Target Paradox Baseline)",
    "TCM Relative Baseline-Normed Diff. Stiffness (N=5)",
    "Linear Diffusion Potential |(I - aM)^-1 y|",
    "TCM Raw Differential Stiffness ||dOmega_i||_2",
    "Static STRING Weighted Node Degree Alone (Confound)"
  ),
  auroc = c(
    conf_json$abs_log2FC$auroc,
    conf_json$tcm_relative_baseline_normed_diff_stiffness$auroc,
    conf_json$linear_diffusion_potential$auroc,
    conf_json$tcm_raw_diff_stiffness_harmonic$auroc,
    conf_json$node_weighted_degree_alone$auroc
  ),
  pval = c(
    conf_json$abs_log2FC$mann_whitney_p,
    conf_json$tcm_relative_baseline_normed_diff_stiffness$mann_whitney_p,
    conf_json$linear_diffusion_potential$mann_whitney_p,
    conf_json$tcm_raw_diff_stiffness_harmonic$mann_whitney_p,
    conf_json$node_weighted_degree_alone$mann_whitney_p
  ),
  role = c("Null / Underpowered", "Null / Underpowered", "First-Order Diffusion", "Confounded Raw TCM", "Pure Topology Confound")
)

fig4 <- ggplot(conf_df, aes(x = reorder(metric, auroc), y = auroc, fill = role)) +
  geom_col(width = 0.65, alpha = 0.92) +
  geom_hline(yintercept = 0.50, linetype = "dashed", color = "gray25", linewidth = 0.7) +
  geom_text(
    aes(label = sprintf("AUROC = %.4f (p = %.2g)", auroc, pval)),
    hjust = -0.05, size = 3.5, fontface = "bold"
  ) +
  coord_flip(clip = "off") +
  scale_fill_manual(values = c(
    "Null / Underpowered" = "#999999",
    "First-Order Diffusion" = "#4575b4",
    "Confounded Raw TCM" = "#fdae61",
    "Pure Topology Confound" = "#d73027"
  )) +
  scale_y_continuous(limits = c(0, 1.32), breaks = seq(0, 1.0, 0.2)) +
  theme_minimal(base_size = 11.5) +
  theme(
    plot.title.position = "plot",
    legend.position = "top",
    panel.grid.minor = element_blank(),
    plot.margin = margin(10, 20, 10, 10)
  ) +
  labs(
    title = "Anti-Sycophancy Audit: Silent Upstream Driver Recovery (30 Targets vs. 2,275 Silent)",
    subtitle = "Raw stiffness (0.7655) reflects hub degree (0.8915); baseline normalization drops to 0.4471 at N = 5",
    x = NULL, y = "AUROC (Dashed Line = 0.50 Random)", fill = "Category"
  )

ggsave(file.path(out_dir, "fig4_silent_target_degree_confound.png"), fig4, width = 10.5, height = 5.8, dpi = 300)
ggsave(file.path(out_dir, "fig4_silent_target_degree_confound.pdf"), fig4, width = 10.5, height = 5.8)

# ------------------------------------------------------------------------------
# Figure 5: Phase 2 Objective-Guided EBI Complex Portal & VSMC GSE334841 Audit
# ------------------------------------------------------------------------------
p5_file <- file.path(in_dir, "phase2_stage5_ebi_vsmc_ablation.csv")
t5_file <- file.path(in_dir, "phase2_vsmc_target_expression_audit.csv")

if (file.exists(p5_file) && file.exists(t5_file)) {
  s5_df <- read_csv(p5_file, show_col_types = FALSE) %>%
    mutate(
      clean_name = recode(
        config,
        "5C_NegControl_Cancer_GSE221327_M900" = "TCM (M=900) + Cancer GSE221327 [Reject]",
        "5A_Unprojected_TCM_M900" = "TCM (M=900) Unprojected [5A]",
        "5E_EBI_StrictPhysical_ECO353_M900" = "TCM (M=900) + EBI Strict ECO:353 (90 rows)",
        "5G_VSMC_Selective_EBI_plus_GSE334841_Silenced_M900" = "TCM (M=900) + EBI + VSMC Silenced Gate",
        "5H_VSMC_GSE334841_CoExprPrior_plus_EBI_M900" = "TCM (M=900) + VSMC CoExpr + EBI",
        "5B_HandCurated_10Complexes_M900" = "TCM (M=900) + Hand-Curated 10 Complexes",
        "5F_EBI_AllCurated_Obligate_M900" = "TCM (M=900) + Unbiased EBI Obligate (403 rows)",
        "Ref_LinearDiffusion_OptKatz_a0.3171" = "Optimal Katz Linear Diffusion (a = 0.3171)",
        "SimplexLimit_Unprojected_tau0.70" = "TCM Simplex Limit (Unprojected)",
        "SimplexLimit_plus_VSMC_Selective_EBI_GSE334841_tau0.70" = "TCM Simplex Limit + EBI + VSMC Gate",
        "SimplexLimit_plus_EBI_AllCurated_Obligate_tau0.70" = "TCM Simplex Limit + Unbiased EBI Obligate"
      ),
      tier = case_when(
        grepl("NegControl", config) ~ "Cross-Lineage Cancer (Rejected)",
        grepl("Ref_Linear", config) ~ "Linear Diffusion Baseline",
        grepl("SimplexLimit", config) ~ "TCM Simplex Limit + Stage 5",
        TRUE ~ "Finite-Chart TCM (M=900, N=5) + Stage 5"
      )
    ) %>%
    pivot_longer(
      cols = c(pearson_r, spearman_rho, bridge_loocv_r, sink_single_loocv_r),
      names_to = "metric",
      values_to = "val"
    ) %>%
    mutate(
      metric_label = recode(
        metric,
        "pearson_r" = "Global LOOCV Pearson r",
        "spearman_rho" = "Global LOOCV Spearman rho",
        "bridge_loocv_r" = "Bridge Nodes LOOCV r",
        "sink_single_loocv_r" = "Top-10 Pathway Sink (P_B) LOOCV r"
      )
    )

  fig5a <- ggplot(s5_df, aes(x = reorder(clean_name, val), y = val, fill = tier)) +
    geom_col(width = 0.72, alpha = 0.92) +
    geom_text(aes(label = sprintf("%.3f", val)), hjust = -0.08, size = 2.8) +
    coord_flip(clip = "off") +
    facet_wrap(~metric_label, scales = "free_x", ncol = 2) +
    scale_fill_manual(values = c(
      "Cross-Lineage Cancer (Rejected)" = "#d73027",
      "Linear Diffusion Baseline" = "#4575b4",
      "Finite-Chart TCM (M=900, N=5) + Stage 5" = "#66bd63",
      "TCM Simplex Limit + Stage 5" = "#006837"
    )) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.20))) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      strip.text = element_text(face = "bold", size = 10.5),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Phase 2 Stage 5 Upgrade: Unbiased EMBL-EBI Complex Portal (9606.tsv) & VSMC GSE334841",
      subtitle = "64 unbiased EBI obligate assemblies (403 rows) lift M=900 TCM to r=0.494 and Simplex+EBI to r=0.544, Sink r=0.401",
      x = NULL, y = "Correlation", fill = "Regime"
    )

  ggsave(file.path(out_dir, "fig5_vsmc_ebi_and_gse334841_audit.png"), fig5a, width = 12.8, height = 7.8, dpi = 300)
  ggsave(file.path(out_dir, "fig5_vsmc_ebi_and_gse334841_audit.pdf"), fig5a, width = 12.8, height = 7.8)

  t_df <- read_csv(t5_file, show_col_types = FALSE) %>%
    mutate(log2_tpm = log2(vsmc_static_tpm + 1.0))

  fig6 <- ggplot(t_df, aes(x = reorder(gene, log2_tpm), y = log2_tpm, fill = vsmc_feasibility_status)) +
    geom_col(width = 0.70, alpha = 0.92) +
    geom_hline(yintercept = log2(0.5 + 1.0), linetype = "dashed", color = "#d73027", linewidth = 0.7) +
    geom_text(
      aes(label = sprintf("%.1f TPM", vsmc_static_tpm)),
      hjust = -0.08, size = 3.1
    ) +
    coord_flip(clip = "off") +
    scale_fill_manual(values = c(
      "Silenced in VSMCs (Exclude Target)" = "#d73027",
      "Expressed in VSMCs (MS-Undetected Latent Regulator)" = "#fdae61",
      "Expressed & Quantified in VSMC Proteomics" = "#1a9850"
    )) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.22))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_minimal(base_size = 11.5) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Primary Human Aortic VSMC Lineage Target Gate (GSE334841 Basal RNA-seq)",
      subtitle = "DRD2 (0.02 TPM) & DRD5 (0.0 TPM) are silenced in VSMCs; CLPP, SIRT1, FOXO3, ATF4 & DDIT3 are actively transcribed",
      x = NULL, y = "Basal Human Aortic VSMC Expression log2(Static TPM + 1)", fill = "VSMC Status"
    )

  ggsave(file.path(out_dir, "fig6_gse334841_vsmc_target_gate.png"), fig6, width = 10.5, height = 6.5, dpi = 300)
  ggsave(file.path(out_dir, "fig6_gse334841_vsmc_target_gate.pdf"), fig6, width = 10.5, height = 6.5)
}

# ------------------------------------------------------------------------------
# Figure 7: Phase 3 2x2 Factorial Ablation (Partitioning x VSMC scRNA Metacells)
# ------------------------------------------------------------------------------
p7_file <- file.path(in_dir, "phase3_factorial_results.csv")
if (file.exists(p7_file)) {
  f3_df <- read_csv(p7_file, show_col_types = FALSE) %>%
    filter(!model %in% c("TCM_Charts_Cell2_scRNA_eta0.35_EBI", "TCM_Charts_Cell3_Combined_eta0.65_EBI")) %>%
    mutate(
      cell_label = recode(
        factorial_cell,
        "Cell0_Base" = "0. Base (Full + No scRNA)",
        "Cell1_PartitionOnly" = "1. Partition Only",
        "Cell2_scRNAOnly" = "2. VSMC scRNA Metacells Only",
        "Cell3_Combined_Partition_scRNA" = "3. Combined (Partition + scRNA)"
      ),
      family_label = case_when(
        grepl("OptKatz", model) ~ "Linear Diffusion (Opt Katz a=0.317)",
        grepl("SymNorm", model) ~ "Linear Diffusion (SymNorm a=0.315)",
        family == "FiniteChart_TCM" ~ "Finite-Chart TCM (M=900, N=5) + EBI",
        family == "SimplexLimit_TCM" ~ "High-gamma1 Simplex TCM + EBI"
      )
    ) %>%
    pivot_longer(
      cols = c(all2807_pearson_r, core_set_pearson_r, core_set_spearman_rho, sink_PB_pearson_r),
      names_to = "eval_metric",
      values_to = "score"
    ) %>%
    mutate(
      panel = recode(
        eval_metric,
        "all2807_pearson_r" = "Set A: All 2,807 Proteins (Pearson r)",
        "core_set_pearson_r" = "Set B: 921-Protein TIC10 Core (Pearson r)",
        "core_set_spearman_rho" = "Set B: 921-Protein TIC10 Core (Spearman rho)",
        "sink_PB_pearson_r" = "Set C: 192 Top-10 Pathway Sinks P_B (Pearson r)"
      )
    )

  fig7 <- ggplot(f3_df, aes(x = cell_label, y = score, color = family_label, group = family_label)) +
    geom_line(linewidth = 1.1) +
    geom_point(size = 3.0) +
    geom_text(aes(label = sprintf("%.3f", score)), vjust = -0.75, size = 2.9, show.legend = FALSE) +
    facet_wrap(~panel, scales = "free_y", ncol = 2) +
    scale_color_manual(values = c(
      "Linear Diffusion (Opt Katz a=0.317)" = "#4575b4",
      "Linear Diffusion (SymNorm a=0.315)" = "#74add1",
      "Finite-Chart TCM (M=900, N=5) + EBI" = "#f46d43",
      "High-gamma1 Simplex TCM + EBI" = "#006837"
    )) +
    scale_y_continuous(expand = expansion(mult = c(0.08, 0.18))) +
    guides(color = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_minimal(base_size = 11) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      strip.text = element_text(face = "bold", size = 10.5),
      axis.text.x = element_text(angle = 16, hjust = 1),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Phase 3 2x2 Factorial Benchmark: Compartment Partitioning vs. GSE222318 VSMC scRNA Metacells",
      subtitle = "Option 2 (VSMC scRNA Metacells) peaks at Core r=0.607, rho=0.542 (Global r=0.545); Hard Partitioning helps N=5 Charts globally but cuts cytosol-mito sink bridges",
      x = "Factorial Design Cell", y = "LOOCV Correlation", color = "Model Family"
    )

  ggsave(file.path(out_dir, "fig7_phase3_factorial_ablation.png"), fig7, width = 12.2, height = 8.2, dpi = 300)
  ggsave(file.path(out_dir, "fig7_phase3_factorial_ablation.pdf"), fig7, width = 12.2, height = 8.2)
}

# ------------------------------------------------------------------------------
# Figure 8: Phase 4 Standalone Generative RNA vs. Option 2 TCM vs. Combined
# ------------------------------------------------------------------------------
p8_file <- file.path(in_dir, "phase4_generative_proteomics_benchmark.csv")
if (file.exists(p8_file)) {
  keep_models <- c(
    "GenRNA_Alone_scGPT_ZeroShot",
    "GenRNA_Alone_Causal_ChemCPA",
    "GenRNA_Alone_scGPT_human",
    "GenRNA_Alone_STATE_OT",
    "LinearDiff_OptKatz_a0.3171",
    "LinearDiff_SymNorm_a0.315",
    "LinearDiff_SymNorm_Plus_STATE_OT",
    "Phase3_Opt2_TCM_Charts_scRNA_EBI",
    "TCM_Opt2_Charts_SoftEnv_scGPT_human",
    "Phase3_Opt2_TCM_Simplex_scRNA_EBI",
    "Ablation_TCM_UniformLock_NoMitoRelax_g0.10_STATE_OT",
    "TCM_Opt2_Simplex_SoftEnv_g0.10_Causal_ChemCPA",
    "TCM_Opt2_Simplex_SoftEnv_g0.10_STATE_OT",
    "TCM_Opt2_Simplex_SoftEnv_g0.10_scGPT_human"
  )

  p8_df <- read_csv(p8_file, show_col_types = FALSE) %>%
    filter(model %in% keep_models) %>%
    mutate(
      model_label = recode(
        model,
        "GenRNA_Alone_scGPT_ZeroShot" = "scGPT-human Zero-Shot Alone",
        "GenRNA_Alone_Causal_ChemCPA" = "Causal-ChemCPA RNA Alone",
        "GenRNA_Alone_scGPT_human" = "scGPT-human Adapter RNA Alone",
        "GenRNA_Alone_STATE_OT" = "STATE-OT RNA Alone (LOCO Winner)",
        "LinearDiff_OptKatz_a0.3171" = "Linear Diffusion (Opt Katz a=0.317)",
        "LinearDiff_SymNorm_a0.315" = "Linear Diffusion (SymNorm a=0.315)",
        "LinearDiff_SymNorm_Plus_STATE_OT" = "Linear Diffusion (SymNorm) + STATE-OT",
        "Phase3_Opt2_TCM_Charts_scRNA_EBI" = "Option 2 Finite-Chart TCM (Phase 3)",
        "TCM_Opt2_Charts_SoftEnv_scGPT_human" = "Option 2 Finite-Chart TCM + scGPT Env",
        "Phase3_Opt2_TCM_Simplex_scRNA_EBI" = "Option 2 Simplex TCM (Phase 3 Base)",
        "Ablation_TCM_UniformLock_NoMitoRelax_g0.10_STATE_OT" = "Ablation: TCM + STATE-OT (No Mito Relax)",
        "TCM_Opt2_Simplex_SoftEnv_g0.10_Causal_ChemCPA" = "Option 2 TCM + Causal-ChemCPA Env",
        "TCM_Opt2_Simplex_SoftEnv_g0.10_STATE_OT" = "Option 2 TCM + STATE-OT Env",
        "TCM_Opt2_Simplex_SoftEnv_g0.10_scGPT_human" = "Option 2 TCM + scGPT-human Env"
      ),
      tier = case_when(
        grepl("^GenRNA_Alone", model) ~ "1. Generative RNA Predictor Alone",
        grepl("^LinearDiff", model) ~ "2. Linear Diffusion (+/- GenRNA)",
        grepl("^Phase3_Opt2", model) ~ "3. Phase 3 Option 2 TCM Alone",
        grepl("^Ablation_", model) ~ "4. Ablation: Uniform RNA Lock (No Mito Compliance)",
        TRUE ~ "5. Combined Option 2 TCM + Soft RNA Envelope"
      )
    )

  lvl_order <- c(
    "scGPT-human Zero-Shot Alone",
    "Causal-ChemCPA RNA Alone",
    "scGPT-human Adapter RNA Alone",
    "STATE-OT RNA Alone (LOCO Winner)",
    "Linear Diffusion (Opt Katz a=0.317)",
    "Linear Diffusion (SymNorm a=0.315)",
    "Linear Diffusion (SymNorm) + STATE-OT",
    "Option 2 Finite-Chart TCM (Phase 3)",
    "Option 2 Finite-Chart TCM + scGPT Env",
    "Ablation: TCM + STATE-OT (No Mito Relax)",
    "Option 2 Simplex TCM (Phase 3 Base)",
    "Option 2 TCM + Causal-ChemCPA Env",
    "Option 2 TCM + STATE-OT Env",
    "Option 2 TCM + scGPT-human Env"
  )
  p8_df$model_label <- factor(p8_df$model_label, levels = lvl_order)

  p8_long <- p8_df %>%
    pivot_longer(
      cols = c(all2807_pearson_r, core921_pearson_r, sink_PB_spearman_rho, nonmito_regulon_pearson_r),
      names_to = "metric_key",
      values_to = "val"
    ) %>%
    mutate(
      panel = recode(
        metric_key,
        "all2807_pearson_r" = "A. All 2,807 Proteins (Pearson r)",
        "core921_pearson_r" = "B. 921-Protein TIC10 Core (Pearson r)",
        "sink_PB_spearman_rho" = "C. 192 Top-10 Pathway Sinks P_B (Spearman rho)",
        "nonmito_regulon_pearson_r" = "D. 886 Non-Mito DoRothEA Targets (Pearson r)"
      )
    )

  fig8 <- ggplot(p8_long, aes(x = val, y = model_label, fill = tier)) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "grey55") +
    geom_col(width = 0.72) +
    geom_text(
      aes(
        label = sprintf("%.3f", val),
        hjust = ifelse(val >= 0, -0.12, 1.12)
      ),
      size = 2.85
    ) +
    facet_wrap(~panel, scales = "free_x", ncol = 2) +
    scale_fill_manual(values = c(
      "1. Generative RNA Predictor Alone" = "#8073ac",
      "2. Linear Diffusion (+/- GenRNA)" = "#4575b4",
      "3. Phase 3 Option 2 TCM Alone" = "#66bd63",
      "4. Ablation: Uniform RNA Lock (No Mito Compliance)" = "#d73027",
      "5. Combined Option 2 TCM + Soft RNA Envelope" = "#006837"
    )) +
    scale_x_continuous(expand = expansion(mult = c(0.16, 0.22))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_minimal(base_size = 10.5) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      strip.text = element_text(face = "bold", size = 10.5),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Phase 4 Benchmark: Generative Counterfactual RNA Alone vs. Option 2 TCM + Soft Flux Envelope",
      subtitle = "Standalone RNA hits a post-translational ClpP ceiling (r <= 0.069); Option 2 TCM + Soft Envelope peaks at r = 0.549 (Core r = 0.609, p < 0.0005)",
      x = "Forward Out-of-Sample Correlation",
      y = NULL,
      fill = "Model Class"
    )

  ggsave(file.path(out_dir, "fig8_phase4_generative_rna_vs_tcm.png"), fig8, width = 13.5, height = 9.0, dpi = 300)
  ggsave(file.path(out_dir, "fig8_phase4_generative_rna_vs_tcm.pdf"), fig8, width = 13.5, height = 9.0)
}

# ------------------------------------------------------------------------------
# Figure 9: Phase 4 Leave-One-Cell-Line-Out (LOCO) Unseen ONC201 RNA Validation
# ------------------------------------------------------------------------------
p9_file <- file.path(in_dir, "phase4_loco_rna_validation.csv")
if (file.exists(p9_file)) {
  loco_raw <- read_csv(p9_file, show_col_types = FALSE)
  loco_mean <- loco_raw %>%
    group_by(generator) %>%
    summarise(
      all_genes_pearson_r = mean(all_genes_pearson_r),
      top100_de_pearson_r = mean(top100_de_pearson_r),
      .groups = "drop"
    ) %>%
    mutate(held_out_cell_line = "MEAN (5 Held-Out Lines)")

  p9_df <- bind_rows(
    loco_raw %>% select(held_out_cell_line, generator, all_genes_pearson_r, top100_de_pearson_r),
    loco_mean
  ) %>%
    mutate(
      cell_clean = recode(
        held_out_cell_line,
        "SUM159_WT_ONC201" = "SUM159 (Breast)",
        "DIPG13_Batch1_ONC201" = "DIPG13 (Pediatric Glioma)",
        "DIPG4_Batch1_ONC201" = "DIPG4 (Pediatric Glioma)",
        "DIPG7_Batch1_ONC201" = "DIPG7 (Pediatric Glioma)",
        "HK374_ONC201" = "HK-374 (Patient GBM)",
        "MEAN (5 Held-Out Lines)" = "MEAN (All 5 Lines)"
      ),
      gen_clean = recode(
        generator,
        "scGPT_human_ZeroShot_FlagCLPP" = "scGPT-human (Zero-Shot CLPP Flag)",
        "scGPT_human_Adapter" = "scGPT-human (Fine-Tuned Adapter)",
        "Causal_ChemCPA" = "Causal-ChemCPA (WT vs. ClpP-KO + Gate)",
        "STATE_OT_scGPT_DoRothEA" = "STATE-OT (scGPT-512d + DoRothEA + OT)"
      )
    ) %>%
    pivot_longer(
      cols = c(all_genes_pearson_r, top100_de_pearson_r),
      names_to = "eval_type",
      values_to = "r_val"
    ) %>%
    mutate(
      panel = recode(
        eval_type,
        "all_genes_pearson_r" = "A. Unseen Cell Line: All Quantified Network Transcripts (Pearson r)",
        "top100_de_pearson_r" = "B. Unseen Cell Line: Top-100 Most Responsive DE Transcripts (Pearson r)"
      ),
      cell_clean = factor(
        cell_clean,
        levels = c(
          "SUM159 (Breast)",
          "DIPG13 (Pediatric Glioma)",
          "DIPG4 (Pediatric Glioma)",
          "DIPG7 (Pediatric Glioma)",
          "HK-374 (Patient GBM)",
          "MEAN (All 5 Lines)"
        )
      ),
      gen_clean = factor(
        gen_clean,
        levels = c(
          "scGPT-human (Zero-Shot CLPP Flag)",
          "scGPT-human (Fine-Tuned Adapter)",
          "Causal-ChemCPA (WT vs. ClpP-KO + Gate)",
          "STATE-OT (scGPT-512d + DoRothEA + OT)"
        )
      )
    )

  fig9 <- ggplot(p9_df, aes(x = cell_clean, y = r_val, fill = gen_clean)) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
    geom_col(position = position_dodge(width = 0.82), width = 0.74) +
    geom_text(
      aes(
        label = sprintf("%.2f", r_val),
        vjust = ifelse(r_val >= 0, -0.35, 1.25)
      ),
      position = position_dodge(width = 0.82),
      size = 2.65
    ) +
    facet_wrap(~panel, ncol = 1, scales = "free_y") +
    scale_fill_manual(values = c(
      "scGPT-human (Zero-Shot CLPP Flag)" = "#b2abd2",
      "scGPT-human (Fine-Tuned Adapter)" = "#5e3c99",
      "Causal-ChemCPA (WT vs. ClpP-KO + Gate)" = "#e66101",
      "STATE-OT (scGPT-512d + DoRothEA + OT)" = "#1b7837"
    )) +
    scale_y_continuous(expand = expansion(mult = c(0.16, 0.20))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_minimal(base_size = 10.5) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      strip.text = element_text(face = "bold", size = 10.5),
      axis.text.x = element_text(angle = 12, hjust = 1),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Stage A Validation: Leave-One-Cell-Line-Out (LOCO) Unseen Human ONC201 RNA-seq Transfer",
      subtitle = "Zero-shot scGPT fails on chemical ClpP agonism (mean r = -0.09); STATE-OT (mean r = 0.260, HK-374 r = 0.517) & Causal-ChemCPA lead transfer",
      x = "Held-Out Human ONC201 RNA-seq Cohort (Zero Training Overlap)",
      y = "Out-of-Sample Transcriptional Pearson r",
      fill = "Counterfactual RNA Generator"
    )

  ggsave(file.path(out_dir, "fig9_phase4_loco_rna_validation.png"), fig9, width = 12.2, height = 8.4, dpi = 300)
  ggsave(file.path(out_dir, "fig9_phase4_loco_rna_validation.pdf"), fig9, width = 12.2, height = 8.4)
}

# ------------------------------------------------------------------------------
# Figure 10: Phase 5 Two-Tier Ablation Ladder Improving TCM_Simplex_Cell2_scRNA_EBI
# ------------------------------------------------------------------------------
p10_file <- file.path(in_dir, "phase5_ablation_ladder_results.csv")
if (file.exists(p10_file)) {
  keep10 <- c(
    "Ref_LinearDiff_OptKatz_a0.3171",
    "Ref_LinearDiff_SymNorm_a0.315",
    "Rung0_TCM_Simplex_Cell2_scRNA_EBI",
    "Tier1_Only_B2_WithinArm_MS_Reliability",
    "Tier1_Only_B3_Metabolic_Heterodimers",
    "Tier1_Only_D_Catalytic_ClpP_Sink",
    "Tier1_Only_B1_MultiHop_Polyharmonic",
    "Tier1_Cum_AB_Membrane_PolyHarm_MS_Dimers",
    "Tier1_Only_A_Membrane_Insulation",
    "Tier1_Clean_AB1_Membrane_MultiHop",
    "Tier2_Standalone_PXD067842_ClpP_Degradome_Alone",
    "Tier2_Control_LinearDiff_OptKatz_Plus_PXD067842",
    "Tier2_Control_LinearDiff_SymNorm_Plus_PXD067842",
    "Tier2_Rung0_TCM_Plus_PXD067842",
    "Tier2_Clean_TCM_A_Plus_PXD067842",
    "Tier2_Clean_TCM_AB1_Plus_PXD067842"
  )

  p10_df <- read_csv(p10_file, show_col_types = FALSE) %>%
    filter(model %in% keep10) %>%
    mutate(
      model_label = recode(
        model,
        "Ref_LinearDiff_OptKatz_a0.3171" = "Linear Diffusion (Opt Katz a=0.317)",
        "Ref_LinearDiff_SymNorm_a0.315" = "Linear Diffusion (SymNorm a=0.315)",
        "Rung0_TCM_Simplex_Cell2_scRNA_EBI" = "Rung 0: TCM_Simplex_Cell2_scRNA_EBI (Base)",
        "Tier1_Only_B2_WithinArm_MS_Reliability" = "Tier 1 (+B2): Within-Arm MS Weights (rho=0.314)",
        "Tier1_Only_B3_Metabolic_Heterodimers" = "Tier 1 (+B3): EBI Metabolic Dimers",
        "Tier1_Only_D_Catalytic_ClpP_Sink" = "Tier 1 (+D): Driven ClpP Sink (Block Specialist)",
        "Tier1_Only_B1_MultiHop_Polyharmonic" = "Tier 1 (+B1): 2-Hop Polyharmonic Precision",
        "Tier1_Cum_AB_Membrane_PolyHarm_MS_Dimers" = "Tier 1 (+A+B): Membrane + All Math (rho=0.331)",
        "Tier1_Only_A_Membrane_Insulation" = "Tier 1 (+A): Submitochondrial Bilayer Insulation",
        "Tier1_Clean_AB1_Membrane_MultiHop" = "Tier 1 Winner (+A+B1): Pure Intrinsic TCM",
        "Tier2_Standalone_PXD067842_ClpP_Degradome_Alone" = "Tier 2: PXD067842 ClpP Degradome Alone (No Graph)",
        "Tier2_Control_LinearDiff_OptKatz_Plus_PXD067842" = "Control: Katz Diffusion + PXD067842",
        "Tier2_Control_LinearDiff_SymNorm_Plus_PXD067842" = "Control: SymNorm Diffusion + PXD067842",
        "Tier2_Rung0_TCM_Plus_PXD067842" = "Tier 2 (+C): Rung 0 TCM + PXD067842",
        "Tier2_Clean_TCM_A_Plus_PXD067842" = "Tier 2 (+A+C): Membrane TCM + PXD067842",
        "Tier2_Clean_TCM_AB1_Plus_PXD067842" = "Tier 2 Winner (+A+B1+C): Full Post-Trans TCM"
      ),
      group_cat = case_when(
        model == "Rung0_TCM_Simplex_Cell2_scRNA_EBI" ~ "1. Rung 0 Baseline (Phase 3 Winner)",
        grepl("^Ref_LinearDiff|^Tier2_Control_LinearDiff", model) ~ "2. Linear Diffusion (+/- PXD067842)",
        model == "Tier2_Standalone_PXD067842_ClpP_Degradome_Alone" ~ "3. Standalone PXD067842 Degradome Alone",
        grepl("^Tier1_", model) ~ "4. Tier 1: Pure Intrinsic TCM Upgrades (0 Ext. Data)",
        TRUE ~ "5. Tier 2: TCM + PXD067842 ClpP Degradome"
      )
    )

  lvl10 <- c(
    "Linear Diffusion (Opt Katz a=0.317)",
    "Linear Diffusion (SymNorm a=0.315)",
    "Tier 2: PXD067842 ClpP Degradome Alone (No Graph)",
    "Control: Katz Diffusion + PXD067842",
    "Control: SymNorm Diffusion + PXD067842",
    "Rung 0: TCM_Simplex_Cell2_scRNA_EBI (Base)",
    "Tier 1 (+B2): Within-Arm MS Weights (rho=0.314)",
    "Tier 1 (+B3): EBI Metabolic Dimers",
    "Tier 1 (+D): Driven ClpP Sink (Block Specialist)",
    "Tier 1 (+B1): 2-Hop Polyharmonic Precision",
    "Tier 1 (+A+B): Membrane + All Math (rho=0.331)",
    "Tier 1 (+A): Submitochondrial Bilayer Insulation",
    "Tier 1 Winner (+A+B1): Pure Intrinsic TCM",
    "Tier 2 (+C): Rung 0 TCM + PXD067842",
    "Tier 2 (+A+C): Membrane TCM + PXD067842",
    "Tier 2 Winner (+A+B1+C): Full Post-Trans TCM"
  )
  p10_df$model_label <- factor(p10_df$model_label, levels = lvl10)

  p10_long <- p10_df %>%
    pivot_longer(
      cols = c(all2807_pearson_r, core921_pearson_r, top20_effector_nrmse_pct, sink192_block_mask_r),
      names_to = "m_key",
      values_to = "val"
    ) %>%
    mutate(
      panel = recode(
        m_key,
        "all2807_pearson_r" = "A. All 2,807 Proteins: Pearson r (n=5 Ceiling = 0.741)",
        "core921_pearson_r" = "B. 921-Protein TIC10 Core: Pearson r (n=5 Ceiling = 0.855)",
        "top20_effector_nrmse_pct" = "C. Top-20 Extreme Effectors: NRMSE % (Lower = Better)",
        "sink192_block_mask_r" = "D. Simultaneous 192-Sink Block Masking: Pearson r"
      )
    )

  fig10 <- ggplot(p10_long, aes(x = val, y = model_label, fill = group_cat)) +
    geom_col(width = 0.72) +
    geom_text(
      aes(label = sprintf("%.3f", val)),
      hjust = -0.10,
      size = 2.75
    ) +
    facet_wrap(~panel, scales = "free_x", ncol = 2) +
    scale_fill_manual(values = c(
      "1. Rung 0 Baseline (Phase 3 Winner)" = "#66bd63",
      "2. Linear Diffusion (+/- PXD067842)" = "#4575b4",
      "3. Standalone PXD067842 Degradome Alone" = "#8c510a",
      "4. Tier 1: Pure Intrinsic TCM Upgrades (0 Ext. Data)" = "#1b7837",
      "5. Tier 2: TCM + PXD067842 ClpP Degradome" = "#00441b"
    )) +
    scale_x_continuous(expand = expansion(mult = c(0.02, 0.22))) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_minimal(base_size = 10.2) +
    theme(
      plot.title.position = "plot",
      legend.position = "top",
      strip.text = element_text(face = "bold", size = 10.3),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "Phase 5 Two-Tier Ablation Ladder: Improving TCM_Simplex_Cell2_scRNA_EBI (Intrinsic Biophysics vs. PXD067842 Degradome)",
      subtitle = "Pure Intrinsic (+A+B1) jumps r: 0.545 -> 0.561 (Top-20 NRMSE 30.66%); +PXD067842 Degradome reaches r = 0.570 (77.0% of n=5 ceiling, Core r = 0.626, Block r = 0.229-0.246)",
      x = "Metric Value",
      y = NULL,
      fill = "Ablation Tier"
    )

  ggsave(file.path(out_dir, "fig10_phase5_ablation_ladder.png"), fig10, width = 14.2, height = 9.6, dpi = 300)
  ggsave(file.path(out_dir, "fig10_phase5_ablation_ladder.pdf"), fig10, width = 14.2, height = 9.6)
}

# ------------------------------------------------------------------------------
# Figure 11: Phase 7 Direct Manifold-Native Test of CLPX-Uncoupled CLPP Selectivity
# ------------------------------------------------------------------------------
p11_curr_file <- file.path(in_dir, "phase7_deconvolved_matrix_currents.csv")
p11_scan_file <- file.path(in_dir, "phase7_direct_selectivity_scan.csv")
p11_frac_file <- file.path(in_dir, "phase7_per_complex_fracture.csv")

if (file.exists(p11_curr_file) && file.exists(p11_scan_file) && file.exists(p11_frac_file)) {
  library(grid)

  curr_df <- read_csv(p11_curr_file, show_col_types = FALSE)
  scan_df <- read_csv(p11_scan_file, show_col_types = FALSE)
  frac_df <- read_csv(p11_frac_file, show_col_types = FALSE)

  # Panel A: Top-16 Deconvolved Primary Proteolytic Sinks (-K_CLR * y_post)
  top16_curr <- curr_df %>%
    arrange(desc(z_direct_sink)) %>%
    slice_head(n = 16) %>%
    mutate(
      clpx_group = ifelse(is_clpx_1hop, "CLPX 1-Hop Interactor (16.3% Total Flux)", "CLPX-Disconnected Substrate (83.7% Total Flux)"),
      gene_label = ifelse(in_ebi_obligate_complex, paste0(gene_symbol, " [EBI]"), gene_symbol),
      gene_label = factor(gene_label, levels = rev(gene_label))
    )

  p11_a <- ggplot(top16_curr, aes(x = z_direct_sink, y = gene_label, fill = clpx_group)) +
    geom_vline(xintercept = 1.96, linetype = "dashed", color = "grey45") +
    geom_col(width = 0.72) +
    geom_text(aes(label = sprintf("z=%.1f", z_direct_sink)), hjust = -0.10, size = 2.65) +
    scale_fill_manual(values = c(
      "CLPX-Disconnected Substrate (83.7% Total Flux)" = "#b2182b",
      "CLPX 1-Hop Interactor (16.3% Total Flux)" = "#4393c3"
    )) +
    scale_x_continuous(expand = expansion(mult = c(0.02, 0.22))) +
    theme_minimal(base_size = 9.6) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title = element_text(face = "bold", size = 10.2),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "A. Inverse Deconvolution (-K_CLR * y_post): Top Primary Sinks",
      subtitle = "N_eff = 107.9 vs. 58.4 ClpXP-selective null (p = 0.0010); 68/272 non-CLPX z > 1.96",
      x = "Noise-Calibrated Primary Proteolytic Sink z_direct",
      y = NULL
    )

  # Panel B: Continuous Chamber Selectivity-Collapse Scan (Delta r relative to rho_unsel = 0)
  t2_base <- scan_df %>%
    filter(tier == "Tier2_WinnerModel", variant_group == "Selectivity_Scan_WithEBI", rho_unselective == 0) %>%
    slice_head(n = 1)

  t2_curve <- scan_df %>%
    filter(tier == "Tier2_WinnerModel", variant_group == "Selectivity_Scan_WithEBI") %>%
    mutate(
      d_non_clpx = non_clpx272_r - t2_base$non_clpx272_r,
      d_monomer  = non_clpx_monomer_r - t2_base$non_clpx_monomer_r,
      d_block192 = sink192_block_r - t2_base$sink192_block_r
    ) %>%
    select(rho_unselective, d_non_clpx, d_monomer, d_block192) %>%
    pivot_longer(
      cols = c(d_non_clpx, d_monomer, d_block192),
      names_to = "subset_key",
      values_to = "delta_r"
    ) %>%
    mutate(
      subset_label = recode(
        subset_key,
        "d_non_clpx" = "272 Non-CLPX Chamber Substrates (Peaks rho=0.30, r=0.548)",
        "d_monomer"  = "122 Non-CLPX Soluble Monomers (Peaks rho=0.45, r=0.387)",
        "d_block192" = "192-Sink Simultaneous Block Masking (Peaks rho=0.30, r=0.237)"
      )
    )

  p11_b <- ggplot(t2_curve, aes(x = rho_unselective, y = delta_r, color = subset_label)) +
    geom_hline(yintercept = 0, linetype = "dotted", color = "grey40", linewidth = 0.6) +
    geom_vline(xintercept = 0.30, linetype = "dashed", color = "#1b7837", linewidth = 0.6) +
    geom_line(linewidth = 1.0) +
    geom_point(size = 2.1) +
    scale_color_manual(values = c(
      "272 Non-CLPX Chamber Substrates (Peaks rho=0.30, r=0.548)" = "#00441b",
      "122 Non-CLPX Soluble Monomers (Peaks rho=0.45, r=0.387)" = "#d95f02",
      "192-Sink Simultaneous Block Masking (Peaks rho=0.30, r=0.237)" = "#7570b3"
    )) +
    coord_cartesian(ylim = c(-0.055, 0.012)) +
    guides(color = guide_legend(ncol = 1)) +
    theme_minimal(base_size = 9.6) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 14, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "B. Forward Selectivity-Collapse Scan (Gain Over rho = 0 Specific PPI)",
      subtitle = "Inverted-U peak at ~30% unselective chamber mixing; 100% blind lawnmower plunges",
      x = "Unselective Shared-Chamber Mixing rho_unsel (0 = Specific PPI, 1 = Flat Chamber)",
      y = "Out-of-Sample Correlation Gain Delta r vs. rho = 0"
    )

  # Panel C: Cross-Agonist Reproducibility on 122 Non-CLPX Soluble Matrix Monomers
  mon_cross <- curr_df %>%
    filter(!is_clpx_1hop, !in_ebi_obligate_complex, abs(pxd067842_j_direct) > 1e-8) %>%
    mutate(
      top_annot = ifelse(
        gene_symbol %in% c("PCK2", "TACO1", "ETFA", "DLD", "HIBADH", "ACOT9", "PYCR1", "ECSIT", "GFM2", "MCCC1"),
        gene_symbol,
        ""
      )
    )

  p11_c <- ggplot(mon_cross, aes(x = pxd067842_j_direct, y = j_direct_sink)) +
    geom_hline(yintercept = 0, linetype = "dotted", color = "grey55") +
    geom_vline(xintercept = 0, linetype = "dotted", color = "grey55") +
    geom_smooth(method = "lm", se = TRUE, color = "#1b7837", fill = "#a6dba0", alpha = 0.28, linewidth = 0.8) +
    geom_point(color = "#b2182b", alpha = 0.72, size = 2.0) +
    geom_text(
      data = mon_cross %>% filter(top_annot != ""),
      aes(label = top_annot),
      nudge_y = 0.14,
      size = 2.65,
      fontface = "bold",
      check_overlap = TRUE
    ) +
    theme_minimal(base_size = 9.6) +
    theme(
      plot.title = element_text(face = "bold", size = 10.2),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "C. Cross-Agonist Primary Cleavage on 122 Non-CLPX Monomers",
      subtitle = "VSMC TIC10 vs. PRIDE PXD067842 TR-57: Spearman rho = 0.308 (p = 0.00056)",
      x = "PRIDE PXD067842 (TR-57 Agonist) Deconvolved Sink j_direct",
      y = "VSMC (TIC10 Agonist) Deconvolved Sink j_direct"
    )

  # Panel D: Per-Complex Stoichiometric Fracture Ratio F_EBI(E_c)
  top12_frac <- frac_df %>%
    slice_head(n = 12) %>%
    mutate(
      short_name = substr(complex_name, 1, 34),
      cpx_label = paste0(short_name, " (n=", n_subunits, ")"),
      cpx_label = make.unique(cpx_label),
      cpx_label = factor(cpx_label, levels = rev(cpx_label)),
      comp_clean = ifelse(compartment == "Mitochondrial", "Mitochondrial Complex", "Cytosolic / Nuclear Complex")
    )

  p11_d <- ggplot(top12_frac, aes(x = fracture_F_ratio, y = cpx_label, fill = comp_clean)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", color = "grey45") +
    geom_col(width = 0.72) +
    geom_text(aes(label = sprintf("%.1fx", fracture_F_ratio)), hjust = -0.10, size = 2.65) +
    scale_fill_manual(values = c(
      "Mitochondrial Complex" = "#b2182b",
      "Cytosolic / Nuclear Complex" = "#4d4d4d"
    )) +
    scale_x_continuous(expand = expansion(mult = c(0.02, 0.24))) +
    theme_minimal(base_size = 9.6) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 16, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "D. Intra-Complex 1:1 Stoichiometric Fracture (y^T K_EBI y)",
      subtitle = "TIM23 (22.9x), Complex II (19.2x) & NIAUFX Fe-S (16.8x) fracture first",
      x = "Stoichiometric Fracture Ratio F_EBI (1.0x = Replicate Noise Floor)",
      y = NULL
    )

  render_fig11 <- function() {
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(
      nrow = 3, ncol = 2,
      heights = unit(c(0.08, 0.46, 0.46), "npc")
    )))
    grid.text(
      "Direct Manifold-Native Audit of CLPX-Uncoupled CLPP Selectivity (winner_model K_CLR * y = -j)",
      x = 0.015, y = 0.68, just = "left",
      gp = gpar(fontface = "bold", fontsize = 13.5),
      vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2)
    )
    grid.text(
      "CLPX gating is bypassed (83.7% non-CLPX primary sink flux; ClpXP lock hurts), shifting to ~30% chamber mixing + reproducible Fe-S/matrix-protruding selectivity",
      x = 0.015, y = 0.24, just = "left",
      gp = gpar(fontsize = 10.0, col = "grey25"),
      vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2)
    )
    print(p11_a, vp = viewport(layout.pos.row = 2, layout.pos.col = 1))
    print(p11_b, vp = viewport(layout.pos.row = 2, layout.pos.col = 2))
    print(p11_c, vp = viewport(layout.pos.row = 3, layout.pos.col = 1))
    print(p11_d, vp = viewport(layout.pos.row = 3, layout.pos.col = 2))
  }

  png(file.path(out_dir, "fig11_direct_manifold_selectivity_audit.png"), width = 14.8, height = 10.2, units = "in", res = 300)
  render_fig11()
  dev.off()

  pdf(file.path(out_dir, "fig11_direct_manifold_selectivity_audit.pdf"), width = 14.8, height = 10.2)
  render_fig11()
  dev.off()
}

# ------------------------------------------------------------------------------
# Figure 12: Phase 8 Manifold-Native Long-Term Compositional Dynamics & Hysteresis
# ------------------------------------------------------------------------------
p12_traj_file <- file.path(in_dir, "phase8_trajectory_compartments.csv")
p12_orph_file <- file.path(in_dir, "phase8_orphan_subunit_catchup_validation.csv")
p12_cpx_file  <- file.path(in_dir, "phase8_complex_equilibration_and_hysteresis.csv")

if (file.exists(p12_traj_file) && file.exists(p12_orph_file) && file.exists(p12_cpx_file)) {
  library(grid)

  traj_df <- read_csv(p12_traj_file, show_col_types = FALSE)
  orph_df <- read_csv(p12_orph_file, show_col_types = FALSE)
  cpx_df  <- read_csv(p12_cpx_file, show_col_types = FALSE)

  comp_palette <- c(
    "Cytosolic ATF4/ISR Stress Targets" = "#1b7837",
    "Cytosolic Housekeeping Proteome"   = "#7f7f7f",
    "Nuclear Matrix/IMM Substrates"     = "#4393c3",
    "Mitoribosome + GFM2 Gate"          = "#d95f02",
    "mtDNA OXPHOS Core (13 Subunits)"   = "#7570b3",
    "TIM23 Import Gate (CPX-6129)"      = "#b2182b"
  )

  # Panel A: Regime 1 Sustained Chronic TIC10 Relaxation (t in [0, 24])
  chr_traj <- traj_df %>%
    filter(regime == "1_Sustained_Chronic_TIC10", pseudotime <= 24.0)

  p12_a <- ggplot(chr_traj, aes(x = pseudotime, y = mean_clr_log2fc, color = compartment)) +
    geom_hline(yintercept = 0, linetype = "dotted", color = "grey45") +
    geom_line(linewidth = 1.05) +
    scale_color_manual(values = comp_palette) +
    guides(color = guide_legend(ncol = 2)) +
    theme_minimal(base_size = 9.5) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 14, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "A. Regime 1: Sustained Chronic TIC10 Balance (Drug Stays ON)",
      subtitle = "Mito pie share drops 6.81% -> 5.19% -> 3.90%; Cytosolic ATF4/ISR rises +19.1%",
      x = "Manifold Turnover Pseudotime t (0 = Observed Acute VSMC Snapshot)",
      y = "Compartment Mean CLR Abundance (log2FC)"
    )

  # Panel B: Out-of-Sample Withheld 48h PXD067842 Orphan-Subunit Catch-Up Audit
  orph_plot <- orph_df %>%
    mutate(
      obs_48h_catchup = pxd48h_excess_over_complex - acute_excess_over_complex,
      is_exception = ifelse(gene == "TIMM23", "Bilayer-Protected Pore Exception (TIMM23)", "Soluble / Matrix-Exposed Complex Orphan"),
      label_txt = ifelse(
        gene %in% c("MRPL17", "NDUFB11", "MRPL15", "MRPS7", "MRPS28", "MRPS23", "TIMM23", "MRPL1"),
        gene,
        ""
      )
    )

  p12_b <- ggplot(orph_plot, aes(x = predicted_chronic_shift, y = obs_48h_catchup)) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
    geom_smooth(method = "lm", se = TRUE, color = "#1b7837", fill = "#a6dba0", alpha = 0.25, linewidth = 0.8) +
    geom_point(aes(color = is_exception), size = 2.3, alpha = 0.85) +
    geom_text(
      data = orph_plot %>% filter(label_txt != ""),
      aes(label = label_txt, color = is_exception),
      nudge_y = 0.14,
      size = 2.65,
      fontface = "bold",
      show.legend = FALSE,
      check_overlap = TRUE
    ) +
    scale_color_manual(values = c(
      "Soluble / Matrix-Exposed Complex Orphan" = "#2166ac",
      "Bilayer-Protected Pore Exception (TIMM23)" = "#b2182b"
    )) +
    theme_minimal(base_size = 9.5) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 14, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "B. Out-of-Sample Orphan Catch-Up vs. Withheld 48h PXD067842",
      subtitle = "25/39 acute orphans equilibrate (Wilcoxon p=0.0071; all-subunit r=0.476, p=6.4e-9)",
      x = "Predicted Chronic Orphan Catch-Up Shift (y_inf - y_obs, 0.0 PXD067842 Data)",
      y = "Observed 48h TR-57 Excess Reduction (PXD067842)"
    )

  # Panel C: Regime 2 Post-Washout Homeostatic Recovery (Gated vs. Linear Markov)
  wash_traj <- traj_df %>%
    filter(
      regime %in% c("2A_PostWashout_BiogenesisGated", "2B_PostWashout_UngatedLinear"),
      pseudotime <= 12.0,
      compartment %in% c(
        "Cytosolic ATF4/ISR Stress Targets",
        "Nuclear Matrix/IMM Substrates",
        "Mitoribosome + GFM2 Gate",
        "mtDNA OXPHOS Core (13 Subunits)"
      )
    ) %>%
    mutate(
      flow_type = ifelse(
        regime == "2A_PostWashout_BiogenesisGated",
        "Biogenesis-Gated Flow (TIM23 + Mitoribo)",
        "Un-Gated Linear Markov Decay"
      )
    )

  p12_c <- ggplot(
    wash_traj,
    aes(x = pseudotime, y = mean_clr_log2fc, color = compartment, linetype = flow_type)
  ) +
    geom_hline(yintercept = 0, linetype = "dotted", color = "grey45") +
    geom_line(linewidth = 0.95) +
    scale_color_manual(values = comp_palette) +
    scale_linetype_manual(values = c(
      "Biogenesis-Gated Flow (TIM23 + Mitoribo)" = "solid",
      "Un-Gated Linear Markov Decay" = "dashed"
    )) +
    guides(color = "none", linetype = guide_legend(ncol = 1)) +
    theme_minimal(base_size = 9.5) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 14, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "C. Regime 2: Post-Washout Homeostatic Recovery (Drug OFF)",
      subtitle = "Solid = TIM23/Mitoribo-gated lag vs. Dashed = un-gated exponential return to 0",
      x = "Post-Washout Recovery Pseudotime t (Lyapunov V(z) -> 0)",
      y = "Compartment Mean CLR Abundance (log2FC)"
    )

  # Panel D: Top Obligate Complex Hysteresis Lag Ratios H_lag
  top_hyst <- bind_rows(
    cpx_df %>% filter(compartment == "Mitochondrial", !is.na(washout_t50_gated)) %>% slice_head(n = 9),
    cpx_df %>% filter(compartment == "Cytosolic_Nuclear", !is.na(washout_t50_gated), n_subunits >= 6) %>% slice_head(n = 3)
  ) %>%
    arrange(desc(hysteresis_lag_ratio)) %>%
    mutate(
      clean_cpx = gsub("Mitochondrial respiratory chain complex", "Respiratory Complex", complex_name),
      clean_cpx = gsub("Mitochondrial proton-transporting ", "", clean_cpx),
      clean_cpx = gsub("Mitochondrial ", "Mito ", clean_cpx),
      short_cpx = substr(clean_cpx, 1, 34),
      cpx_lbl = make.unique(paste0(short_cpx, " (n=", n_subunits, ")")),
      cpx_lbl = factor(cpx_lbl, levels = rev(cpx_lbl)),
      comp_tag = ifelse(compartment == "Mitochondrial", "Mitochondrial Complex (+20% to +32% Lag)", "Cytosolic Reference (~5% Lag)")
    )

  p12_d <- ggplot(top_hyst, aes(x = hysteresis_lag_ratio, y = cpx_lbl, fill = comp_tag)) +
    geom_vline(xintercept = 1.0, linetype = "dashed", color = "grey40") +
    geom_col(width = 0.72) +
    geom_text(aes(label = sprintf("%.2fx", hysteresis_lag_ratio)), hjust = -0.10, size = 2.65) +
    scale_fill_manual(values = c(
      "Mitochondrial Complex (+20% to +32% Lag)" = "#7570b3",
      "Cytosolic Reference (~5% Lag)" = "#7f7f7f"
    )) +
    coord_cartesian(xlim = c(0.95, 1.44)) +
    theme_minimal(base_size = 9.5) +
    theme(
      legend.position = "top",
      legend.title = element_blank(),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = 10.2),
      plot.margin = margin(6, 16, 6, 8),
      panel.grid.minor = element_blank()
    ) +
    labs(
      title = "D. Post-Washout Kinetic Hysteresis Lag Ratio (t50_gated / t50_linear)",
      subtitle = "OXPHOS Complexes I/II/IV & NIAUFX Fe-S lag +24-32% behind TIM23 reopening",
      x = "Hysteresis Lag Ratio H_lag (1.00x = No Import/Translation Bottleneck)",
      y = NULL
    )

  render_fig12 <- function() {
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(
      nrow = 3, ncol = 2,
      heights = unit(c(0.08, 0.46, 0.46), "npc")
    )))
    grid.text(
      "Manifold-Native Forward Dynamical Forecast of Long-Term Proteome Balance on the Aitchison Simplex S^D",
      x = 0.015, y = 0.68, just = "left",
      gp = gpar(fontface = "bold", fontsize = 13.5),
      vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2)
    )
    grid.text(
      "Chronic TIC10 heals 99% of complex fractures & cuts mito proteome share by 42.7% (validated on 48h PXD067842, p=6.4e-9); washout shows +27% OXPHOS hysteresis",
      x = 0.015, y = 0.24, just = "left",
      gp = gpar(fontsize = 10.0, col = "grey25"),
      vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2)
    )
    print(p12_a, vp = viewport(layout.pos.row = 2, layout.pos.col = 1))
    print(p12_b, vp = viewport(layout.pos.row = 2, layout.pos.col = 2))
    print(p12_c, vp = viewport(layout.pos.row = 3, layout.pos.col = 1))
    print(p12_d, vp = viewport(layout.pos.row = 3, layout.pos.col = 2))
  }

  png(file.path(out_dir, "fig12_long_term_compositional_dynamics.png"), width = 14.8, height = 10.4, units = "in", res = 300)
  render_fig12()
  dev.off()

  pdf(file.path(out_dir, "fig12_long_term_compositional_dynamics.pdf"), width = 14.8, height = 10.4)
  render_fig12()
  dev.off()
}

cat("Generated diagnostic figures (PNG + PDF) in", out_dir, "\n")
