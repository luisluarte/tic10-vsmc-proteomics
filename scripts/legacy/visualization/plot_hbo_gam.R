
pacman::p_load(tidyverse, ggplot2, mgcv, scales)

# Load global baseline
himp_net <- read_csv("data/scratch/himp_optimized_network.csv", show_col_types = FALSE)
nodes <- unique(c(himp_net$ProtA, himp_net$ProtB))
de_res <- read_csv("data/DE_analysis.csv", show_col_types = FALSE) %>% distinct(ID, logFC) %>% rename(SYMBOL = ID)
y_obs <- numeric(length(nodes))
names(y_obs) <- nodes
matched_nodes <- intersect(nodes, de_res$SYMBOL)
y_obs[matched_nodes] <- de_res$logFC[match(matched_nodes, de_res$SYMBOL)]
active_idx <- which(y_obs != 0)

# Load HBO predictions
df_hbo <- read_csv("data/scratch/hbo_predictions.csv", show_col_types = FALSE)

# Load Baseline predictions
cal_model <- lm(Observed ~ Predicted - 1, data = df_hbo)
df_hbo$Calibrated_Pred <- predict(cal_model, df_hbo)
y_range <- max(df_hbo$Observed) - min(df_hbo$Observed)
df_hbo$NRMSE_HBO <- abs(df_hbo$Observed - df_hbo$Calibrated_Pred) / y_range

# Plot
p <- ggplot(df_hbo, aes(x = Observed, y = NRMSE_HBO)) +
  geom_point(alpha = 0.3, color = "#984ea3") +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), size = 1.5, color = "#e41a1c", fill = "#ff7f00", alpha = 0.2) +
  theme_minimal(base_size = 15) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title = "Hierarchical Bayesian Optimization (Data-Driven Subgraphs)",
    subtitle = "Calibrated NRMSE across the biological spectrum",
    x = "Observed Node log2 Fold Change",
    y = "Per-Node NRMSE (% of Full Range)"
  )

ggsave("figures/hbo_gam.png", p, width = 9, height = 6, dpi=300)
cat("Plot saved to figures/hbo_gam.png\n")

