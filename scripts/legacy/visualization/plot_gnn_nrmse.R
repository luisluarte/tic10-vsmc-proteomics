
pacman::p_load(tidyverse, ggplot2, mgcv, scales)

res_df <- read_csv("data/scratch/gnn_oob_predictions.csv", show_col_types = FALSE)

# We calibrate to match global variance just like before, so the NRMSE is comparable
cal_model <- lm(Observed ~ Predicted - 1, data = res_df)
res_df$Calibrated_Pred <- predict(cal_model, res_df)
scale_factor <- coef(cal_model)[1]

y_range <- 6.7086 # From our previous calculation of the full spectrum
res_df$PerNode_NRMSE <- abs(res_df$Observed - res_df$Calibrated_Pred) / y_range

global_rmse <- sqrt(mean((res_df$Observed - res_df$Calibrated_Pred)^2))
global_nrmse <- global_rmse / y_range

p <- ggplot(res_df, aes(x = Observed, y = PerNode_NRMSE)) +
  geom_point(alpha = 0.4, color = "#1b9e77", size = 2) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"), color = "#d95f02", fill = "#e6ab02", size = 1.2, alpha = 0.3) +
  theme_minimal(base_size = 14) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1)) +
  labs(
    title = "GraphSAGE: NRMSE vs. Fold Change",
    subtitle = sprintf("Global OOB NRMSE = %.2f%% | Scale Factor = %.1fx", global_nrmse * 100, scale_factor),
    x = "Observed Node log2 Fold Change",
    y = "Per-Node NRMSE (% of Full Biological Range)"
  )

ggsave("figures/gnn_nrmse_gam.png", p, width = 8, height = 6, dpi=300)
cat("Plot saved to figures/gnn_nrmse_gam.png\n")

